"""Controlled optimization-matched pure masking ablation & TF simplification paired per-seed suite.
1. Locks optimizer hyperparameters (lr=6e-5, rpn_lr_mult=0.50, rpn_w_val=0.45, steps=65) IDENTICALLY across:
   - mask_none (Naive FT)
   - mask_uniform (Uniform static threshold)
   - mask_proto_only (Prototype affinity only)
   - mask_spa_fixedopt (SPA mask under IDENTICAL optimizer hyperparams)
   Plus mask_spa_adaptopt (SPA mask + rho_sq-adaptive rpn_lr_mult/rpn_w_val) to isolate mask vs optimizer!
2. Evaluates simplified TF variants on all 5 seeds {42, 1234, 2023, 7, 99} with paired per-seed delta statistics:
   - tf_adaptive (piecewise-linear w_spec(s_i))
   - tf_fixed_05 (simple fixed w_spec=0.50)
   - tf_fixed_05_nolrd (w_spec=0.50, lambda=0)
   - tf_fixed_05_norefine (w_spec=0.50, no BoxRefine)
"""
import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch
from pycocotools.coco import COCO

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from specpro_net import SpecProNet
from specpro_adapt import (
    build_support_prototypes,
    evaluate_multi_models_streaming,
    sparse_safe_few_shot_adapt,
)
from eval_specpro_fsod import (
    get_dataset_spec,
    load_coco_support,
    load_dino,
    merge_dota_chip_dets_to_parents,
)
from eval_tpami_revision_suite import run_cocoeval_detailed, summarize_runs


_COCO_GT = None
_IMG_IDS = None
_MAX_DETS = 100
_IS_DOTA = False
_CHIP_META = None


def _worker(task):
    hk, dets = task
    if _IS_DOTA:
        dets = merge_dota_chip_dets_to_parents(dets, _CHIP_META, parent_max_dets=_MAX_DETS, nms_iou=0.45)
    m = run_cocoeval_detailed(_COCO_GT, dets, img_ids=_IMG_IDS, max_dets=_MAX_DETS, compute_per_class=False)
    return hk, m


def paired_stats(runs_a, runs_b, key="AP"):
    """Compute exact per-seed paired difference (A - B): mean, paired SE, min, max, wins."""
    by_s_a = {r["seed"]: r[key] for r in runs_a}
    by_s_b = {r["seed"]: r[key] for r in runs_b}
    common = sorted(set(by_s_a.keys()) & set(by_s_b.keys()))
    diffs = np.array([by_s_a[s] - by_s_b[s] for s in common], dtype=np.float64)
    n = len(diffs)
    mean_d = float(diffs.mean()) if n else 0.0
    sd_d = float(diffs.std(ddof=1)) if n > 1 else 0.0
    se_d = sd_d / np.sqrt(n) if n > 1 else 0.0
    return {
        "n": n,
        "mean_delta": round(mean_d, 3),
        "paired_se": round(se_d, 3),
        "ci95_half": round(1.96 * se_d, 3),
        "min_delta": round(float(diffs.min()), 3) if n else 0.0,
        "max_delta": round(float(diffs.max()), 3) if n else 0.0,
        "wins": int((diffs > 0).sum()),
        "per_seed": {str(s): round(float(by_s_a[s] - by_s_b[s]), 3) for s in common},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["dior", "aitod", "dota"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1234, 2023, 7, 99])
    parser.add_argument("--eval-size", type=int, default=896)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    device = "cuda:0"
    spec = get_dataset_spec(args.dataset)
    coco_gt = COCO(spec["test_json"])
    cat_ids = sorted(coco_gt.getCatIds())
    eval_img_ids = sorted(coco_gt.getImgIds())

    is_dota = args.dataset == "dota"
    chip_meta = None
    if is_dota:
        data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "./data_root")
        chips = json.load(open(spec["chips_json"], "r"))["chips"]
        chip_meta = {}
        query_items = []
        for idx, c in enumerate(chips, start=1):
            p = c["image_path"]
            if not os.path.exists(p):
                p = os.path.join(f"{data_prefix}/datasets/DOTA-v1.0/chips_1024_gap200/val", os.path.basename(p))
            chip_meta[idx] = c
            query_items.append((idx, p, (c["height"], c["width"])))
        eval_img_ids = sorted(list({c["parent_id"] for c in chips}))
    else:
        query_items = []
        for iid in eval_img_ids:
            info = coco_gt.loadImgs(iid)[0]
            query_items.append((iid, os.path.join(spec["test_img_dir"], info["file_name"]), (info["height"], info["width"])))

    dino = load_dino(device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg = ck.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
    base_state = ck["model"]
    base_model = SpecProNet(**mcfg).to(device).eval()
    base_model.load_state_dict(base_state, strict=True)

    # 1. Build TF heads (5 seeds)
    tf_heads_dec, tf_heads_raw = [], []
    sup_by_seed = {}
    for seed in args.seeds:
        sup_rec, _ = load_coco_support(spec["sup_tmpl"].format(shot=args.shot, seed=seed), spec["sup_img_dir"])
        sup_by_seed[seed] = sup_rec
        p_dec, v_dec, _ = build_support_prototypes(base_model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device, use_decontam=True)
        p_raw, v_raw, _ = build_support_prototypes(base_model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device, use_decontam=False)
        tf_heads_dec.append((f"tf_adaptive_s{seed}", p_dec, v_dec))
        tf_heads_raw.append((f"tf_fixed05_nolrd_s{seed}", p_raw, v_raw))

    tf_heads_f05 = [(f"tf_fixed05_s{seed}", p, v) for (_, p, v), seed in zip(tf_heads_dec, args.seeds)]
    tf_heads_f05_noref = [(f"tf_fixed05_noref_s{seed}", p, v) for (_, p, v), seed in zip(tf_heads_dec, args.seeds)]

    model_groups = [
        {"model": base_model, "use_decontam": True, "use_box_refine": True, "dual_space_mode": "adaptive", "heads": tf_heads_dec},
        {"model": base_model, "use_decontam": True, "use_box_refine": True, "dual_space_mode": "uniform_0.5", "heads": tf_heads_f05},
        {"model": base_model, "use_decontam": False, "use_box_refine": True, "dual_space_mode": "uniform_0.5", "heads": tf_heads_raw},
        {"model": base_model, "use_decontam": True, "use_box_refine": False, "dual_space_mode": "uniform_0.5", "heads": tf_heads_f05_noref},
    ]

    # 2. Controlled Optimization-Matched Pure Masking Ablation (5 seeds!)
    mask_specs = [
        ("mask_none_fixedopt", "none", 0.50, 0.45),
        ("mask_uniform_fixedopt", "uniform", 0.50, 0.45),
        ("mask_proto_fixedopt", "proto_only", 0.50, 0.45),
        ("mask_spa_fixedopt", "spa", 0.50, 0.45),
        ("mask_spa_adaptopt", "spa", None, None),
    ]
    for mname, smode, lr_ov, rw_ov in mask_specs:
        for seed in args.seeds:
            ft_m, ft_p, ft_v = sparse_safe_few_shot_adapt(
                base_state,
                dino,
                sup_by_seed[seed],
                cat_ids,
                eval_size=args.eval_size,
                steps=65,
                lr=6e-5,
                device=device,
                seed=seed,
                use_sparse_safe=(smode != "none"),
                use_decontam=True,
                sparse_safe_mode=smode,
                model_cfg=mcfg,
                rpn_lr_mult_override=lr_ov,
                rpn_w_val_override=rw_ov,
            )
            ft_m.eval()
            # Evaluate under BOTH adaptive and simple fixed-0.5 routing on the same adapted model!
            model_groups.append({
                "model": ft_m,
                "use_decontam": True,
                "use_box_refine": True,
                "dual_space_mode": "uniform_0.5",
                "heads": [(f"{mname}_f05_s{seed}", ft_p, ft_v)],
            })
            if mname == "mask_spa_fixedopt":
                model_groups.append({
                    "model": ft_m,
                    "use_decontam": True,
                    "use_box_refine": True,
                    "dual_space_mode": "adaptive",
                    "heads": [(f"{mname}_adap_s{seed}", ft_p, ft_v)],
                })

    print(f"[ControlledMask {args.dataset}] Streaming {len(model_groups)} model groups over {len(query_items)} items...", flush=True)
    dets_by_key, eff = evaluate_multi_models_streaming(
        dino,
        model_groups,
        query_items,
        cat_ids,
        eval_size=args.eval_size,
        batch_size=args.batch_size,
        per_level_top=300 if args.dataset in ("aitod", "dota") else 220,
        max_dets=spec["max_dets"],
        device=device,
    )
    del model_groups
    gc.collect()
    torch.cuda.empty_cache()

    global _COCO_GT, _IMG_IDS, _MAX_DETS, _IS_DOTA, _CHIP_META
    _COCO_GT = coco_gt
    _IMG_IDS = eval_img_ids
    _MAX_DETS = spec["max_dets"]
    _IS_DOTA = is_dota
    _CHIP_META = chip_meta

    tasks = list(dets_by_key.items())
    del dets_by_key
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(24, len(tasks))) as pool:
        eval_outs = pool.map(_worker, tasks)
    raw = dict(eval_outs)

    families = [
        "tf_adaptive",
        "tf_fixed05",
        "tf_fixed05_nolrd",
        "tf_fixed05_noref",
        "mask_none_fixedopt_f05",
        "mask_uniform_fixedopt_f05",
        "mask_proto_fixedopt_f05",
        "mask_spa_fixedopt_f05",
        "mask_spa_fixedopt_adap",
        "mask_spa_adaptopt_f05",
    ]
    summary = {}
    runs_by_fam = {}
    for fam in families:
        runs = [{"seed": s, **raw[f"{fam}_s{s}"]} for s in args.seeds if f"{fam}_s{s}" in raw]
        runs_by_fam[fam] = runs
        summary[fam] = summarize_runs(runs)

    # Paired comparisons
    paired = {
        "tf_fixed05_vs_adaptive": {k: paired_stats(runs_by_fam["tf_fixed05"], runs_by_fam["tf_adaptive"], k) for k in ("AP", "APs", "APt")},
        "tf_fixed05_vs_nolrd": {k: paired_stats(runs_by_fam["tf_fixed05"], runs_by_fam["tf_fixed05_nolrd"], k) for k in ("AP", "APs", "APt")},
        "tf_fixed05_vs_noref": {k: paired_stats(runs_by_fam["tf_fixed05"], runs_by_fam["tf_fixed05_noref"], k) for k in ("AP", "APs", "APt")},
        "mask_spa_vs_none_fixedopt": {k: paired_stats(runs_by_fam["mask_spa_fixedopt_f05"], runs_by_fam["mask_none_fixedopt_f05"], k) for k in ("AP", "APs", "APt")},
        "mask_uniform_vs_none_fixedopt": {k: paired_stats(runs_by_fam["mask_uniform_fixedopt_f05"], runs_by_fam["mask_none_fixedopt_f05"], k) for k in ("AP", "APs", "APt")},
        "mask_proto_vs_none_fixedopt": {k: paired_stats(runs_by_fam["mask_proto_fixedopt_f05"], runs_by_fam["mask_none_fixedopt_f05"], k) for k in ("AP", "APs", "APt")},
        "mask_spa_adaptopt_vs_fixedopt": {k: paired_stats(runs_by_fam["mask_spa_adaptopt_f05"], runs_by_fam["mask_spa_fixedopt_f05"], k) for k in ("AP", "APs", "APt")},
    }

    out = {"dataset": args.dataset, "ckpt": args.ckpt, "model_cfg": mcfg, "summary": summary, "paired": paired}
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved Controlled Mask & Paired Suite] {args.out_json}", flush=True)
    for fam in families:
        m = summary[fam]["mean"]
        s = summary[fam]["std"]
        print(f"  {fam:28s}: AP={m['AP']:.2f}+-{s['AP']:.2f} | AP50={m['AP50']:.2f} | APs={m['APs']:.2f} | APvt={m['APvt']:.2f} | APt={m['APt']:.2f}", flush=True)


if __name__ == "__main__":
    main()
