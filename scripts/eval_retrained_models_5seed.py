"""Evaluate multiple COCO-4,500 retrained SpecProNet variants across all 5 seeds on DIOR, AI-TOD-v2, and DOTA-v1.0.
Computes exact 5-seed mean+-std AND paired per-seed delta statistics across variants:
  - SpecPro-Haar-cxcywh (Fixed unbiased signed cxcywh + NWD-IoU quality)
  - RGB-ConvStem-cxcywh (Parameter-matched standard RGB CNN stem without Haar DWT)
  - NoAnchor-cxcywh (w/o L24 anchor skip & w/o L_L24)
  - UnregAnchor-cxcywh (Unregularized linear L24 anchor, w/o ortho reg & w/o L_L24)
  - Legacy SpecPro-Haar-ltrb (For direct cxcywh vs ltrb paired comparison)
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
from exp_controlled_masking_and_paired_abl import paired_stats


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["dior", "aitod", "dota"])
    parser.add_argument("--ckpts", type=str, nargs="+", required=True, help="Pairs of name=path")
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1234, 2023, 7, 99])
    parser.add_argument("--dual-mode", type=str, default="uniform_0.5")
    parser.add_argument("--eval-size", type=int, default=896)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--eval-ft-shots", type=int, nargs="*", default=[5])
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
        data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "/mnt/ssd2/specpro_root")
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
    sup_cache = {}
    for sh in args.shots:
        for seed in args.seeds:
            sup_cache[(sh, seed)], _ = load_coco_support(spec["sup_tmpl"].format(shot=sh, seed=seed), spec["sup_img_dir"])

    named_ckpts = []
    for item in args.ckpts:
        name, path = item.split("=", 1)
        named_ckpts.append((name, path))

    out = {"dataset": args.dataset, "dual_mode": args.dual_mode, "models": {}, "paired_vs_first": {}}

    global _COCO_GT, _IMG_IDS, _MAX_DETS, _IS_DOTA, _CHIP_META
    _COCO_GT = coco_gt
    _IMG_IDS = eval_img_ids
    _MAX_DETS = spec["max_dets"]
    _IS_DOTA = is_dota
    _CHIP_META = chip_meta

    # Also evaluate 5-seed TF simplification heads (adaptive vs uniform_0.5 vs no_lrd vs no_refine) on the first model!
    for m_idx, (name, path) in enumerate(named_ckpts):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        mcfg = ck.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
        base_state = ck["model"]
        model = SpecProNet(**mcfg).to(device).eval()
        model.load_state_dict(base_state, strict=True)
        n_params_train = sum(p.numel() for p in model.parameters() if p.requires_grad)

        tf_heads = []
        tf_heads_adap5 = []
        tf_heads_nolrd5 = []
        tf_heads_noref5 = []
        for sh in args.shots:
            for seed in args.seeds:
                p_dec, v_dec, _ = build_support_prototypes(model, dino, sup_cache[(sh, seed)], cat_ids, eval_size=args.eval_size, device=device, use_decontam=True)
                tf_heads.append((f"tf_{sh}s_s{seed}", p_dec, v_dec, {"dual_space_mode": args.dual_mode}))
                if m_idx == 0 and sh == 5:
                    tf_heads_adap5.append((f"tf_5s_adap_s{seed}", p_dec, v_dec, {"dual_space_mode": "adaptive"}))
                    tf_heads_noref5.append((f"tf_5s_noref_s{seed}", p_dec, v_dec, {"dual_space_mode": args.dual_mode}))
                    p_raw, v_raw, _ = build_support_prototypes(model, dino, sup_cache[(sh, seed)], cat_ids, eval_size=args.eval_size, device=device, use_decontam=False)
                    tf_heads_nolrd5.append((f"tf_5s_nolrd_s{seed}", p_raw, v_raw, {"dual_space_mode": args.dual_mode}))

        model_groups = [
            {"model": model, "use_decontam": True, "use_box_refine": True, "dual_space_mode": args.dual_mode, "heads": tf_heads + tf_heads_adap5}
        ]
        if tf_heads_nolrd5:
            model_groups.append({"model": model, "use_decontam": False, "use_box_refine": True, "dual_space_mode": args.dual_mode, "heads": tf_heads_nolrd5})
            model_groups.append({"model": model, "use_decontam": True, "use_box_refine": False, "dual_space_mode": args.dual_mode, "heads": tf_heads_noref5})

        # FT groups (fixed matched optimizer hyperparams for fair cross-backbone comparison!)
        for sh in args.eval_ft_shots:
            for seed in args.seeds:
                ft_m, ft_p, ft_v = sparse_safe_few_shot_adapt(
                    base_state,
                    dino,
                    sup_cache[(sh, seed)],
                    cat_ids,
                    eval_size=args.eval_size,
                    steps=65,
                    lr=6e-5,
                    device=device,
                    seed=seed,
                    use_sparse_safe=True,
                    use_decontam=True,
                    sparse_safe_mode="spa",
                    model_cfg=mcfg,
                    rpn_lr_mult_override=0.50,
                    rpn_w_val_override=0.45,
                )
                ft_m.eval()
                model_groups.append({
                    "model": ft_m,
                    "use_decontam": True,
                    "use_box_refine": True,
                    "dual_space_mode": args.dual_mode,
                    "heads": [(f"ft_{sh}s_s{seed}", ft_p, ft_v)],
                })

        print(f"[EvalRetrained {args.dataset}] {name} ({n_params_train/1e6:.2f}M trainable, cfg={mcfg})...", flush=True)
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
        del model_groups, model
        gc.collect()
        torch.cuda.empty_cache()

        tasks = list(dets_by_key.items())
        del dets_by_key
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=min(24, len(tasks))) as pool:
            raw = dict(pool.map(_worker, tasks))

        m_res = {"ckpt": path, "model_cfg": mcfg, "trainable_params": int(n_params_train), "efficiency": eff, "tf": {}, "ft": {}}
        for sh in args.shots:
            runs = [{"seed": s, **raw[f"tf_{sh}s_s{s}"]} for s in args.seeds]
            m_res["tf"][str(sh)] = summarize_runs(runs)
        for sh in args.eval_ft_shots:
            runs = [{"seed": s, **raw[f"ft_{sh}s_s{s}"]} for s in args.seeds]
            m_res["ft"][str(sh)] = summarize_runs(runs)
        if m_idx == 0 and f"tf_5s_adap_s{args.seeds[0]}" in raw:
            r_u05 = m_res["tf"]["5"]["runs"]
            r_adap = [{"seed": s, **raw[f"tf_5s_adap_s{s}"]} for s in args.seeds]
            r_nolrd = [{"seed": s, **raw[f"tf_5s_nolrd_s{s}"]} for s in args.seeds]
            r_noref = [{"seed": s, **raw[f"tf_5s_noref_s{s}"]} for s in args.seeds]
            m_res["simplification_5s"] = {
                "tf_fixed05": m_res["tf"]["5"],
                "tf_adaptive": summarize_runs(r_adap),
                "tf_fixed05_nolrd": summarize_runs(r_nolrd),
                "tf_fixed05_noref": summarize_runs(r_noref),
                "paired_fixed05_vs_adaptive": {k: paired_stats(r_u05, r_adap, k) for k in ("AP", "APs", "APt", "APvt")},
                "paired_fixed05_vs_nolrd": {k: paired_stats(r_u05, r_nolrd, k) for k in ("AP", "APs", "APt", "APvt")},
                "paired_fixed05_vs_noref": {k: paired_stats(r_u05, r_noref, k) for k in ("AP", "APs", "APt", "APvt")},
            }
        out["models"][name] = m_res
        print(f"  -> {name} 5s TF AP={m_res['tf']['5']['mean']['AP']:.2f} (APs={m_res['tf']['5']['mean']['APs']:.2f}, APt={m_res['tf']['5']['mean']['APt']:.2f})"
              + (f" | 5s FT AP={m_res['ft']['5']['mean']['AP']:.2f}" if "5" in m_res["ft"] else ""), flush=True)

    # Compute paired stats against the first model (main SpecPro-Haar-cxcywh)
    ref_name = named_ckpts[0][0]
    for name, _ in named_ckpts[1:]:
        out["paired_vs_first"][name] = {}
        for sh in args.shots:
            sk = str(sh)
            ra = out["models"][ref_name]["tf"][sk]["runs"]
            rb = out["models"][name]["tf"][sk]["runs"]
            out["paired_vs_first"][name][f"tf_{sk}s"] = {k: paired_stats(ra, rb, k) for k in ("AP", "APs", "APt", "APvt")}
        for sh in args.eval_ft_shots:
            sk = str(sh)
            ra = out["models"][ref_name]["ft"][sk]["runs"]
            rb = out["models"][name]["ft"][sk]["runs"]
            out["paired_vs_first"][name][f"ft_{sk}s"] = {k: paired_stats(ra, rb, k) for k in ("AP", "APs", "APt", "APvt")}

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved Retrained 5-Seed Comparison] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
