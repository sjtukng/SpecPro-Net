"""Matched canonical Proto-Mask evaluation for Haar vs. RGB-Conv Set A (5-shot & 10-shot).

Runs zero source retraining using existing Set-A Stage-2 checkpoints:
  - checkpoints/specpro_haar_cxcywh_s2_best.pth
  - checkpoints/specpro_rgbconv_cxcywh_s2_best.pth

Evaluates both checkpoints across 5 seeds x {5, 10}-shot under identical
canonical Proto-Mask FT hyperparameters (`sparse_safe_mode="proto_only"`,
steps=65, lr=6e-5, rpn_lr_mult_override=0.50, rpn_w_val_override=0.45,
dual_space_mode="uniform_0.5", ring_keep_ratio=0.60, adapt seed=42) in a
single shared DINOv2 query stream per dataset, and verifies Haar 5-shot parity
against results/unified_ft_{dataset}.json.
"""
import argparse
import copy
import json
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
from specpro_adapt import evaluate_multi_models_streaming, sparse_safe_few_shot_adapt
from eval_specpro_fsod import get_dataset_spec, load_coco_support, load_dino
from eval_final_unified import (
    DEFAULT_SEEDS,
    build_query_items,
    evaluate_dets_parallel,
    paired_stats,
    sha256_file,
    summarize_group,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["aitod", "dior", "dota"])
    parser.add_argument(
        "--haar-ckpt",
        type=str,
        default=os.path.join(ROOT_DIR, "checkpoints", "specpro_haar_cxcywh_s2_best.pth"),
    )
    parser.add_argument(
        "--rgb-ckpt",
        type=str,
        default=os.path.join(ROOT_DIR, "checkpoints", "specpro_rgbconv_cxcywh_s2_best.pth"),
    )
    parser.add_argument("--shots", type=int, nargs="+", default=[5, 10])
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--eval-size", type=int, default=896)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--max-imgs", type=int, default=0)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    device = "cuda:0"
    spec = get_dataset_spec(args.dataset)
    coco_gt = COCO(spec["test_json"])
    cat_ids = sorted(coco_gt.getCatIds())
    query_items, eval_img_ids, chip_meta_by_id = build_query_items(
        args.dataset, spec, coco_gt, args.max_imgs
    )
    per_level_top = 300 if args.dataset in ("aitod", "dota") else 220
    max_dets = spec["max_dets"]

    dino = load_dino(device)

    ckpts = {}
    for stem_key, ckpt_path in [("haar", args.haar_ckpt), ("rgbconv", args.rgb_ckpt)]:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = ckpt.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
        ckpts[stem_key] = {
            "path": os.path.abspath(ckpt_path),
            "sha256": sha256_file(ckpt_path),
            "model_cfg": mcfg,
            "base_state": ckpt["model"],
        }

    sup_cache = {}
    sup_sha256 = {}
    for shot in args.shots:
        for seed in args.seeds:
            sup_json = spec["sup_tmpl"].format(shot=shot, seed=seed)
            sup_sha256[f"{shot}s_s{seed}"] = sha256_file(sup_json)
            sup_cache[(shot, seed)], _ = load_coco_support(sup_json, spec["sup_img_dir"])

    model_groups = []
    raw_keys_by_group = {}
    adapt_times = {}

    for stem_key in ("haar", "rgbconv"):
        cinfo = ckpts[stem_key]
        mcfg = cinfo["model_cfg"]
        base_state = cinfo["base_state"]
        for shot in args.shots:
            gname = f"{stem_key}_proto_{shot}s"
            raw_keys_by_group[gname] = []
            t_list = []
            for seed in args.seeds:
                hk = f"{stem_key}_proto_{shot}s_s{seed}"
                raw_keys_by_group[gname].append(hk)
                t0 = time.perf_counter()
                m_ad, p_ad, v_ad = sparse_safe_few_shot_adapt(
                    copy.deepcopy(base_state),
                    dino,
                    sup_cache[(shot, seed)],
                    cat_ids,
                    eval_size=args.eval_size,
                    steps=65,
                    lr=6e-5,
                    device=device,
                    seed=42,
                    use_decontam=True,
                    sparse_safe_mode="proto_only",
                    model_cfg=mcfg,
                    rpn_lr_mult_override=0.50,
                    rpn_w_val_override=0.45,
                )
                t_list.append(time.perf_counter() - t0)
                model_groups.append(
                    {
                        "model": m_ad.eval(),
                        "gate_mode": "learned",
                        "use_decontam": True,
                        "use_box_refine": True,
                        "ring_keep_ratio": 0.60,
                        "bg_mode": "ring",
                        "dual_space_mode": "uniform_0.5",
                        "heads": [(hk, p_ad, v_ad, {})],
                    }
                )
            adapt_times[gname] = round(float(np.mean(t_list)), 2)

    print(
        f"[R7 Stem Proto-Mask {args.dataset}] Streaming {len(model_groups)} adapted models "
        f"over {len(query_items)} query items...",
        flush=True,
    )
    dets_by_key, eff = evaluate_multi_models_streaming(
        dino,
        model_groups,
        query_items,
        cat_ids,
        eval_size=args.eval_size,
        batch_size=args.batch_size,
        per_level_top=per_level_top,
        max_dets=max_dets,
        device=device,
    )
    metrics_by_key, avg_merge = evaluate_dets_parallel(
        coco_gt, dets_by_key, eval_img_ids, max_dets, args.dataset, chip_meta_by_id=chip_meta_by_id
    )

    summary = {}
    runs_by_group = {}
    for gname, keys in raw_keys_by_group.items():
        rlist = [metrics_by_key[k] for k in keys]
        runs_by_group[gname] = rlist
        s_obj = summarize_group(rlist)
        s_obj["per_seed"] = {str(s): metrics_by_key[k] for s, k in zip(args.seeds, keys)}
        summary[gname] = s_obj

    paired = {}
    for shot in args.shots:
        paired[f"haar_minus_rgbconv_{shot}s"] = paired_stats(
            runs_by_group[f"rgbconv_proto_{shot}s"],
            runs_by_group[f"haar_proto_{shot}s"],
        )

    parity_check = None
    ref_path = os.path.join(ROOT_DIR, "results", f"unified_ft_{args.dataset}.json")
    if os.path.exists(ref_path) and 5 in args.shots and args.max_imgs == 0:
        with open(ref_path, "r") as f:
            ref = json.load(f)
        ref_5s = ref.get("summary", {}).get("ft_proto_5s", {})
        cur_5s = summary["haar_proto_5s"]
        diffs = {
            m: round(abs(float(cur_5s[m]) - float(ref_5s[m])), 4)
            for m in ("AP", "AP50", "AP75", "APs", "APt", "APm", "APl")
            if m in ref_5s
        }
        parity_check = {
            "ref_json": ref_path,
            "max_abs_diff": max(diffs.values()) if diffs else None,
            "per_metric_abs_diff": diffs,
            "matches_within_0_02": bool(diffs and max(diffs.values()) <= 0.02),
        }

    payload = {
        "meta": {
            "dataset": args.dataset,
            "protocol": "Proto-Mask (proto_only, steps=65, lr=6e-5, rpn_lr_mult=0.50, rpn_w_val=0.45, adapt_seed=42)",
            "shots": args.shots,
            "seeds": args.seeds,
            "eval_size": args.eval_size,
            "batch_size": args.batch_size,
            "per_level_top": per_level_top,
            "max_dets": max_dets,
            "max_imgs": args.max_imgs,
            "checkpoints": {
                k: {
                    "path": v["path"],
                    "sha256": v["sha256"],
                    "model_cfg": v["model_cfg"],
                }
                for k, v in ckpts.items()
            },
            "support_sha256": sup_sha256,
        },
        "raw": metrics_by_key,
        "summary": summary,
        "paired": paired,
        "adapt_time_mean_sec": adapt_times,
        "avg_dota_merge_sec": round(avg_merge, 3),
        "efficiency_multi": eff,
        "haar_5s_parity_check": parity_check,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[Saved] {args.out_json}", flush=True)
    if parity_check is not None:
        print(f"[Parity vs unified_ft_{args.dataset}] {parity_check}", flush=True)


if __name__ == "__main__":
    main()
