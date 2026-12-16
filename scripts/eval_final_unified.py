"""Unified final evaluation suite for SpecPro-Net (TF, Ablations, FT, Timing, Paired Stats).

Single final checkpoint: checkpoints/specpro_haar_cxcywh_s2_best.pth
All TF/ablation/FT numbers in the revised TPAMI manuscript derive from this script
so that main tables, ablation tables, and masking sensitivity tables are bit-identical.
"""
import argparse
import contextlib
import copy
import hashlib
import io
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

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


DEFAULT_SEEDS = [42, 1234, 2023, 7, 99]
CORE_METRICS = ["AP", "AP50", "AP75", "APs", "APm", "APl", "APvt", "APt", "APs_only"]
T_CRIT_95 = {2: 12.7062, 3: 4.3027, 4: 3.1824, 5: 2.7764, 6: 2.5706, 10: 2.2622}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cocoeval_unified(coco_gt, dets, img_ids=None, max_dets=100):
    if dets is None or len(dets) == 0:
        return {k: 0.0 for k in CORE_METRICS}

    def _mean_ap(prec, iou_idx=None, area_idx=0, maxd_idx=2):
        s = (
            prec[:, :, :, area_idx, maxd_idx]
            if iou_idx is None
            else prec[iou_idx : iou_idx + 1, :, :, area_idx, maxd_idx]
        )
        v = s[s > -1]
        return round(float(np.mean(v)) * 100.0, 2) if v.size > 0 else 0.0

    def _run():
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        if img_ids is not None:
            ev.params.imgIds = img_ids
        ev.params.maxDets = [1, 10, max_dets]
        ev.params.areaRng = [
            [0.0, 1e10],
            [0.0, 1024.0],
            [1024.0, 9216.0],
            [9216.0, 1e10],
            [0.0, 64.0],
            [64.0, 256.0],
            [256.0, 1024.0],
        ]
        ev.params.areaRngLbl = ["all", "small", "medium", "large", "vt", "t", "s_only"]
        ev.evaluate()
        ev.accumulate()
        p = ev.eval["precision"]
        return {
            "AP": _mean_ap(p, None, 0, 2),
            "AP50": _mean_ap(p, 0, 0, 2),
            "AP75": _mean_ap(p, 5, 0, 2),
            "APs": _mean_ap(p, None, 1, 2),
            "APm": _mean_ap(p, None, 2, 2),
            "APl": _mean_ap(p, None, 3, 2),
            "APvt": _mean_ap(p, None, 4, 2),
            "APt": _mean_ap(p, None, 5, 2),
            "APs_only": _mean_ap(p, None, 6, 2),
        }

    with contextlib.redirect_stdout(io.StringIO()):
        return _run()


_FORK_CTX = {}


def _eval_worker(item):
    hk, dets_arr = item
    m = run_cocoeval_unified(
        _FORK_CTX["coco_gt"],
        dets_arr,
        img_ids=_FORK_CTX["img_ids"],
        max_dets=_FORK_CTX["max_dets"],
    )
    return hk, m


def evaluate_dets_parallel(coco_gt, dets_by_key, eval_img_ids, max_dets, dataset, chip_meta_by_id=None, n_workers=8):
    processed = {}
    merge_times = []
    for hk, dets in dets_by_key.items():
        if dataset == "dota":
            t0 = time.perf_counter()
            merged = merge_dota_chip_dets_to_parents(
                dets, chip_meta_by_id, parent_max_dets=max_dets, nms_iou=0.45
            )
            merge_times.append(time.perf_counter() - t0)
            processed[hk] = merged
        else:
            processed[hk] = dets

    _FORK_CTX["coco_gt"] = coco_gt
    _FORK_CTX["img_ids"] = eval_img_ids
    _FORK_CTX["max_dets"] = max_dets
    items = list(processed.items())
    results = {}
    if len(items) > 1 and n_workers > 1:
        ctx = mp.get_context("fork")
        with ctx.Pool(processes=min(n_workers, len(items))) as pool:
            for hk, m in pool.map(_eval_worker, items):
                results[hk] = m
    else:
        for hk, m in map(_eval_worker, items):
            results[hk] = m
    _FORK_CTX.clear()
    avg_merge = float(np.mean(merge_times)) if merge_times else 0.0
    return results, avg_merge


def summarize_group(run_list):
    if not run_list:
        return {}
    out = {"n": len(run_list), "per_seed": {}}
    n = len(run_list)
    for k in CORE_METRICS:
        vals = [float(r[k]) for r in run_list]
        mean = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        se = sd / np.sqrt(n) if n > 0 else 0.0
        out[k] = round(mean, 2)
        out[f"{k}_std"] = round(sd, 2)
        out[f"{k}_se"] = round(se, 2)
    return out


def paired_stats(runs_a, runs_b):
    """Compute B - A paired stats across matched seeds."""
    assert len(runs_a) == len(runs_b) and len(runs_a) > 0
    n = len(runs_a)
    t_crit = T_CRIT_95.get(n, 2.7764)
    out = {"n": n}
    for k in ["AP", "AP50", "AP75", "APs", "APm", "APl", "APvt", "APt"]:
        deltas = np.array([float(b[k]) - float(a[k]) for a, b in zip(runs_a, runs_b)], dtype=np.float64)
        mean_d = float(np.mean(deltas))
        sd = float(np.std(deltas, ddof=1)) if n > 1 else 0.0
        se = sd / np.sqrt(n)
        out[k] = {
            "mean_delta": round(mean_d, 2),
            "paired_sd": round(sd, 2),
            "paired_se": round(se, 2),
            "ci95_t_half": round(t_crit * se, 2),
            "ci95_z_half": round(1.96 * se, 2),
            "min_delta": round(float(np.min(deltas)), 2),
            "max_delta": round(float(np.max(deltas)), 2),
            "wins": int((deltas > 0).sum()),
            "per_seed": [round(float(x), 2) for x in deltas],
        }
    return out


def build_query_items(dataset, spec, coco_gt, max_imgs):
    chip_meta_by_id = None
    if dataset == "dota":
        with open(spec["chips_json"], "r") as f:
            chips = json.load(f)["chips"]
        if max_imgs > 0:
            keep_pids = set(sorted(coco_gt.getImgIds())[:max_imgs])
            chips = [c for c in chips if c["parent_id"] in keep_pids]
        chip_meta_by_id = {}
        query_items = []
        prefix = os.environ.get("SPECPRO_DATA_PREFIX", "./data_root")
        for idx, c in enumerate(chips, start=1):
            p = c["image_path"]
            if not os.path.exists(p):
                if p.startswith(os.environ.get("SPECPRO_DATA_PREFIX", "./data_root")):
                    cand = p.replace(os.environ.get("SPECPRO_DATA_PREFIX", "./data_root"), prefix, 1)
                    if os.path.exists(cand):
                        p = cand
                if not os.path.exists(p):
                    p = os.path.join(prefix, "datasets/DOTA-v1.0/chips_1024_gap200/val", os.path.basename(p))
            chip_meta_by_id[idx] = c
            query_items.append((idx, p, (c["height"], c["width"])))
        eval_img_ids = sorted(list({c["parent_id"] for c in chips}))
    else:
        eval_img_ids = sorted(coco_gt.getImgIds())
        if max_imgs > 0:
            eval_img_ids = eval_img_ids[:max_imgs]
        query_items = []
        for iid in eval_img_ids:
            info = coco_gt.loadImgs(iid)[0]
            p = os.path.join(spec["test_img_dir"], info["file_name"])
            query_items.append((iid, p, (info["height"], info["width"])))
    return query_items, eval_img_ids, chip_meta_by_id


def run_tfabl(args, spec, model, base_state, mcfg, dino, coco_gt, cat_ids, query_items, eval_img_ids, chip_meta_by_id, device):
    del base_state, mcfg
    seeds = args.seeds
    per_level_top = 300 if args.dataset in ("aitod", "dota") else 220
    max_dets = spec["max_dets"]

    # Build prototypes once per configuration/seed
    g0_heads = []
    g0_adap_heads = []
    g0_sem_heads = []
    g0_l24_heads = []
    g1_nolrd_heads = []
    g2_noref_heads = []
    g3_gzero_heads = []
    g4_gones_heads = []
    g5_gmean_heads = []
    g6_q30_heads = []
    g7_q100_heads = []

    p5_default = None
    v5_default = None

    for seed in seeds:
        for shot in (1, 5, 10):
            sup_rec, _ = load_coco_support(spec["sup_tmpl"].format(shot=shot, seed=seed), spec["sup_img_dir"])
            model.set_gate_mode("learned")
            p, v, _ = build_support_prototypes(
                model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device,
                use_decontam=True, use_scale_routing=True, ring_keep_ratio=0.60, bg_mode="ring",
            )
            g0_heads.append((f"tf_{shot}s_s{seed}", p, v, {}))

            if shot == 5:
                if p5_default is None:
                    p5_default, v5_default = p, v
                g0_adap_heads.append((f"tf5_adap_s{seed}", p, v, {}))
                g0_sem_heads.append((f"tf5_semonly_s{seed}", p, v, {}))
                g0_l24_heads.append((f"tf5_l24only_s{seed}", p, v, {}))
                g2_noref_heads.append((f"abl_noref_5s_s{seed}", p, v, {}))

                # LRD off
                p_nl, v_nl, _ = build_support_prototypes(
                    model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device,
                    use_decontam=False, use_scale_routing=True, ring_keep_ratio=0.60, bg_mode="ring",
                )
                g1_nolrd_heads.append((f"abl_nolrd_5s_s{seed}", p_nl, v_nl, {}))

                # Gate zero & Gate ones (MUST set gate mode during prototype build!)
                model.set_gate_mode("zero")
                p_gz, v_gz, _ = build_support_prototypes(
                    model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device,
                    use_decontam=True, use_scale_routing=True, ring_keep_ratio=0.60, bg_mode="ring",
                )
                g3_gzero_heads.append((f"abl_gatezero_5s_s{seed}", p_gz, v_gz, {}))

                model.set_gate_mode("ones")
                p_go, v_go, _ = build_support_prototypes(
                    model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device,
                    use_decontam=True, use_scale_routing=True, ring_keep_ratio=0.60, bg_mode="ring",
                )
                g4_gones_heads.append((f"abl_gateones_5s_s{seed}", p_go, v_go, {}))
                model.set_gate_mode("learned")

                # Global mean background
                p_gm, v_gm, _ = build_support_prototypes(
                    model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device,
                    use_decontam=True, use_scale_routing=True, ring_keep_ratio=0.60, bg_mode="global_mean",
                )
                g5_gmean_heads.append((f"abl_gmean_5s_s{seed}", p_gm, v_gm, {}))

                # Ring quantile q=30% and q=100%
                p_q30, v_q30, _ = build_support_prototypes(
                    model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device,
                    use_decontam=True, use_scale_routing=True, ring_keep_ratio=0.30, bg_mode="ring",
                )
                g6_q30_heads.append((f"abl_q30_5s_s{seed}", p_q30, v_q30, {}))

                p_q100, v_q100, _ = build_support_prototypes(
                    model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device,
                    use_decontam=True, use_scale_routing=True, ring_keep_ratio=1.00, bg_mode="ring",
                )
                g7_q100_heads.append((f"abl_q100_5s_s{seed}", p_q100, v_q100, {}))

    if args.eval_official and spec.get("sup_official"):
        model.set_gate_mode("learned")
        for shot in (1, 5, 10):
            sup_path = spec["sup_official"].format(shot=shot)
            if os.path.exists(sup_path):
                sup_rec, _ = load_coco_support(sup_path, spec["sup_img_dir"])
                p_off, v_off, _ = build_support_prototypes(
                    model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device,
                    use_decontam=True, use_scale_routing=True, ring_keep_ratio=0.60, bg_mode="ring",
                )
                g0_heads.append((f"tf_official_{shot}s", p_off, v_off, {}))

    model_groups = [
        {"model": model, "gate_mode": "learned", "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 0.60, "bg_mode": "ring", "dual_space_mode": "uniform_0.5", "heads": g0_heads},
        {"model": model, "gate_mode": "learned", "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 0.60, "bg_mode": "ring", "dual_space_mode": "adaptive", "heads": g0_adap_heads},
        {"model": model, "gate_mode": "learned", "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 0.60, "bg_mode": "ring", "dual_space_mode": "sem_only", "heads": g0_sem_heads},
        {"model": model, "gate_mode": "learned", "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 0.60, "bg_mode": "ring", "dual_space_mode": "l24_only", "heads": g0_l24_heads},
        {"model": model, "gate_mode": "learned", "use_decontam": False, "use_box_refine": True, "ring_keep_ratio": 0.60, "bg_mode": "ring", "dual_space_mode": "uniform_0.5", "heads": g1_nolrd_heads},
        {"model": model, "gate_mode": "learned", "use_decontam": True, "use_box_refine": False, "ring_keep_ratio": 0.60, "bg_mode": "ring", "dual_space_mode": "uniform_0.5", "heads": g2_noref_heads},
        {"model": model, "gate_mode": "zero", "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 0.60, "bg_mode": "ring", "dual_space_mode": "uniform_0.5", "heads": g3_gzero_heads},
        {"model": model, "gate_mode": "ones", "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 0.60, "bg_mode": "ring", "dual_space_mode": "uniform_0.5", "heads": g4_gones_heads},
        {"model": model, "gate_mode": "learned", "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 0.60, "bg_mode": "global_mean", "dual_space_mode": "uniform_0.5", "heads": g5_gmean_heads},
        {"model": model, "gate_mode": "learned", "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 0.30, "bg_mode": "ring", "dual_space_mode": "uniform_0.5", "heads": g6_q30_heads},
        {"model": model, "gate_mode": "learned", "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 1.00, "bg_mode": "ring", "dual_space_mode": "uniform_0.5", "heads": g7_q100_heads},
    ]

    print(f"[Unified TF+Abl {args.dataset}] Streaming {len(model_groups)} groups over {len(query_items)} query items...", flush=True)
    dets_by_key, eff_multi = evaluate_multi_models_streaming(
        dino, model_groups, query_items, cat_ids,
        eval_size=args.eval_size, batch_size=args.batch_size,
        per_level_top=per_level_top, max_dets=max_dets, device=device,
    )
    metrics_by_key, _ = evaluate_dets_parallel(
        coco_gt, dets_by_key, eval_img_ids, max_dets, args.dataset, chip_meta_by_id=chip_meta_by_id
    )

    # Clean single-model single-head timing pass on warm GPU over all query_items
    model.set_gate_mode("learned")
    timing_groups = [
        {"model": model, "gate_mode": "learned", "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 0.60, "bg_mode": "ring", "dual_space_mode": "uniform_0.5", "heads": [("timing_head", p5_default, v5_default, {})]}
    ]
    torch.cuda.synchronize()
    t_start = time.perf_counter()
    dets_timing, eff_single = evaluate_multi_models_streaming(
        dino, timing_groups, query_items, cat_ids,
        eval_size=args.eval_size, batch_size=args.batch_size,
        per_level_top=per_level_top, max_dets=max_dets, device=device,
    )
    torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t_start

    single_timing = {
        "n_query_items": len(query_items),
        "n_parent_imgs": len(eval_img_ids),
        "batch_size": args.batch_size,
        "eval_size": args.eval_size,
        "infer_sec": round(infer_sec, 3),
        "fps_items": round(len(query_items) / max(infer_sec, 1e-6), 2),
        "ms_per_item": round(1000.0 * infer_sec / max(len(query_items), 1), 2),
        "eff_reported_fps": round(float(eff_single.get("fps", 0.0)), 2),
    }
    if args.dataset == "dota":
        t_m0 = time.perf_counter()
        _ = merge_dota_chip_dets_to_parents(
            dets_timing["timing_head"], chip_meta_by_id, parent_max_dets=max_dets, nms_iou=0.45
        )
        merge_sec = time.perf_counter() - t_m0
        single_timing["chips_per_s"] = single_timing["fps_items"]
        single_timing["merge_sec"] = round(merge_sec, 3)
        single_timing["scenes_per_s"] = round(len(eval_img_ids) / max(infer_sec + merge_sec, 1e-6), 2)

    groups_prefixes = {
        "tf_1s": [f"tf_1s_s{s}" for s in seeds],
        "tf_5s": [f"tf_5s_s{s}" for s in seeds],
        "tf_10s": [f"tf_10s_s{s}" for s in seeds],
        "tf5_adaptive": [f"tf5_adap_s{s}" for s in seeds],
        "tf5_semonly": [f"tf5_semonly_s{s}" for s in seeds],
        "tf5_l24only": [f"tf5_l24only_s{s}" for s in seeds],
        "abl_nolrd_5s": [f"abl_nolrd_5s_s{s}" for s in seeds],
        "abl_noref_5s": [f"abl_noref_5s_s{s}" for s in seeds],
        "abl_gatezero_5s": [f"abl_gatezero_5s_s{s}" for s in seeds],
        "abl_gateones_5s": [f"abl_gateones_5s_s{s}" for s in seeds],
        "abl_gmean_5s": [f"abl_gmean_5s_s{s}" for s in seeds],
        "abl_q30_5s": [f"abl_q30_5s_s{s}" for s in seeds],
        "abl_q100_5s": [f"abl_q100_5s_s{s}" for s in seeds],
    }

    summary = {}
    runs_by_group = {}
    for gname, keys in groups_prefixes.items():
        rlist = [metrics_by_key[k] for k in keys]
        runs_by_group[gname] = rlist
        s_obj = summarize_group(rlist)
        s_obj["per_seed"] = {str(s): metrics_by_key[k] for s, k in zip(seeds, keys)}
        summary[gname] = s_obj

    paired = {}
    ref_5s = runs_by_group["tf_5s"]
    for gname in [
        "tf5_adaptive", "tf5_semonly", "tf5_l24only",
        "abl_nolrd_5s", "abl_noref_5s", "abl_gatezero_5s", "abl_gateones_5s",
        "abl_gmean_5s", "abl_q30_5s", "abl_q100_5s",
    ]:
        # delta = full (tf_5s) minus ablated/variant, plus variant minus full clearly named
        paired[f"full_minus_{gname}"] = paired_stats(runs_by_group[gname], ref_5s)

    official = {}
    for shot in (1, 5, 10):
        k = f"tf_official_{shot}s"
        if k in metrics_by_key:
            official[k] = metrics_by_key[k]

    return {
        "raw": metrics_by_key,
        "summary": summary,
        "paired": paired,
        "official": official,
        "efficiency_multi": eff_multi,
        "single_model_timing": single_timing,
    }


def run_ft(args, spec, model, base_state, mcfg, dino, coco_gt, cat_ids, query_items, eval_img_ids, chip_meta_by_id, device):
    seeds = args.seeds
    per_level_top = 300 if args.dataset in ("aitod", "dota") else 220
    max_dets = spec["max_dets"]

    # Sanity verification that K=1 FT is strictly identical to TF
    sup_1s_0, _ = load_coco_support(spec["sup_tmpl"].format(shot=1, seed=seeds[0]), spec["sup_img_dir"])
    p1_tf, v1_tf, _ = build_support_prototypes(
        model, dino, sup_1s_0, cat_ids, eval_size=args.eval_size, device=device,
        use_decontam=True, use_scale_routing=True, ring_keep_ratio=0.60, bg_mode="ring",
    )
    m_1s_chk, p1_ft, v1_ft = sparse_safe_few_shot_adapt(
        copy.deepcopy(base_state), dino, sup_1s_0, cat_ids,
        eval_size=args.eval_size, steps=65, lr=6e-5, device=device,
        use_decontam=True, sparse_safe_mode="proto_only", model_cfg=mcfg,
        rpn_lr_mult_override=0.50, rpn_w_val_override=0.45,
    )
    max_param_diff = max(
        float((p_a - p_b).abs().max().item())
        for (_, p_a), (_, p_b) in zip(model.state_dict().items(), m_1s_chk.state_dict().items())
    )
    max_proto_diff = max(
        float((p1_tf["sem"] - p1_ft["sem"]).abs().max().item()),
        float((p1_tf["l24"] - p1_ft["l24"]).abs().max().item()),
    )
    del m_1s_chk
    torch.cuda.empty_cache()

    ft_specs = [
        ("proto", 5, "proto_only"),
        ("proto", 10, "proto_only"),
        ("none", 5, "none"),
        ("uniform", 5, "uniform"),
        ("spa", 5, "spa"),
    ]

    model_groups = []
    adapt_times_proto_5s = []
    raw_keys_by_group = {f"ft_{tag}_{shot}s": [] for tag, shot, _ in ft_specs}

    for seed in seeds:
        sup_cache = {}
        for shot in (5, 10):
            sup_cache[shot], _ = load_coco_support(spec["sup_tmpl"].format(shot=shot, seed=seed), spec["sup_img_dir"])

        for tag, shot, ssm in ft_specs:
            hk = f"ft_{tag}_{shot}s_s{seed}"
            raw_keys_by_group[f"ft_{tag}_{shot}s"].append(hk)
            t0 = time.perf_counter()
            m_ad, p_ad, v_ad = sparse_safe_few_shot_adapt(
                copy.deepcopy(base_state), dino, sup_cache[shot], cat_ids,
                eval_size=args.eval_size, steps=65, lr=6e-5, device=device,
                use_decontam=True, sparse_safe_mode=ssm, model_cfg=mcfg,
                rpn_lr_mult_override=0.50, rpn_w_val_override=0.45,
            )
            dt = time.perf_counter() - t0
            if tag == "proto" and shot == 5:
                adapt_times_proto_5s.append(dt)
            m_ad.eval()
            model_groups.append({
                "model": m_ad,
                "gate_mode": "learned",
                "use_decontam": True,
                "use_box_refine": True,
                "ring_keep_ratio": 0.60,
                "bg_mode": "ring",
                "dual_space_mode": "uniform_0.5",
                "heads": [(hk, p_ad, v_ad, {})],
            })
            print(f"[Adapt {args.dataset}] {hk} done in {dt:.2f}s", flush=True)

    if args.eval_official and spec.get("sup_official"):
        for shot in (5, 10):
            sup_path = spec["sup_official"].format(shot=shot)
            if os.path.exists(sup_path):
                sup_rec, _ = load_coco_support(sup_path, spec["sup_img_dir"])
                m_off, p_off, v_off = sparse_safe_few_shot_adapt(
                    copy.deepcopy(base_state), dino, sup_rec, cat_ids,
                    eval_size=args.eval_size, steps=65, lr=6e-5, device=device,
                    use_decontam=True, sparse_safe_mode="proto_only", model_cfg=mcfg,
                    rpn_lr_mult_override=0.50, rpn_w_val_override=0.45,
                )
                m_off.eval()
                model_groups.append({
                    "model": m_off,
                    "gate_mode": "learned",
                    "use_decontam": True,
                    "use_box_refine": True,
                    "ring_keep_ratio": 0.60,
                    "bg_mode": "ring",
                    "dual_space_mode": "uniform_0.5",
                    "heads": [(f"ft_official_{shot}s", p_off, v_off, {})],
                })

    print(f"[Unified FT {args.dataset}] Streaming {len(model_groups)} adapted models over {len(query_items)} query items...", flush=True)
    dets_by_key, eff = evaluate_multi_models_streaming(
        dino, model_groups, query_items, cat_ids,
        eval_size=args.eval_size, batch_size=args.batch_size,
        per_level_top=per_level_top, max_dets=max_dets, device=device,
    )
    metrics_by_key, _ = evaluate_dets_parallel(
        coco_gt, dets_by_key, eval_img_ids, max_dets, args.dataset, chip_meta_by_id=chip_meta_by_id
    )

    summary = {}
    runs_by_group = {}
    for gname, keys in raw_keys_by_group.items():
        rlist = [metrics_by_key[k] for k in keys]
        runs_by_group[gname] = rlist
        s_obj = summarize_group(rlist)
        s_obj["per_seed"] = {str(s): metrics_by_key[k] for s, k in zip(seeds, keys)}
        summary[gname] = s_obj

    paired = {
        "uniform_minus_none": paired_stats(runs_by_group["ft_none_5s"], runs_by_group["ft_uniform_5s"]),
        "proto_minus_none": paired_stats(runs_by_group["ft_none_5s"], runs_by_group["ft_proto_5s"]),
        "spa_minus_none": paired_stats(runs_by_group["ft_none_5s"], runs_by_group["ft_spa_5s"]),
        "proto_minus_uniform": paired_stats(runs_by_group["ft_uniform_5s"], runs_by_group["ft_proto_5s"]),
        "proto_minus_spa": paired_stats(runs_by_group["ft_spa_5s"], runs_by_group["ft_proto_5s"]),
        "spa_minus_uniform": paired_stats(runs_by_group["ft_uniform_5s"], runs_by_group["ft_spa_5s"]),
    }

    official = {}
    for shot in (5, 10):
        k = f"ft_official_{shot}s"
        if k in metrics_by_key:
            official[k] = metrics_by_key[k]

    return {
        "raw": metrics_by_key,
        "summary": summary,
        "paired": paired,
        "official": official,
        "adapt_time_5s_mean_sec": round(float(np.mean(adapt_times_proto_5s)), 2),
        "k1_identity_check": {
            "max_param_diff": max_param_diff,
            "max_proto_diff": max_proto_diff,
            "identical": bool(max_param_diff == 0.0 and max_proto_diff < 1e-6),
        },
        "efficiency_multi": eff,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["dior", "aitod", "dota"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=["tfabl", "ft"])
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--eval-size", type=int, default=896)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--max-imgs", type=int, default=0)
    parser.add_argument("--eval-official", action="store_true")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    if args.max_imgs == 0 and os.path.exists(args.out_json):
        print(f"[Skip] {args.out_json} already exists.", flush=True)
        return

    device = "cuda:0"
    spec = get_dataset_spec(args.dataset)
    coco_gt = COCO(spec["test_json"])
    cat_ids = sorted(coco_gt.getCatIds())
    query_items, eval_img_ids, chip_meta_by_id = build_query_items(args.dataset, spec, coco_gt, args.max_imgs)

    dino = load_dino(device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg = ckpt.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
    base_state = ckpt["model"]
    model = SpecProNet(**mcfg).to(device)
    model.load_state_dict(base_state, strict=True)
    model.eval()

    meta = {
        "dataset": args.dataset,
        "mode": args.mode,
        "ckpt_path": os.path.abspath(args.ckpt),
        "ckpt_sha256": sha256_file(args.ckpt),
        "model_cfg": mcfg,
        "seeds": args.seeds,
        "eval_size": args.eval_size,
        "batch_size": args.batch_size,
        "per_level_top": 300 if args.dataset in ("aitod", "dota") else 220,
        "max_imgs": args.max_imgs,
        "ft_hyperparams": {
            "steps": 65, "lr": 6e-5, "rpn_lr_mult_override": 0.50,
            "rpn_w_val_override": 0.45, "dual_space_mode": "uniform_0.5",
            "ring_keep_ratio": "0.60 (prototype default)", "bg_mode": "ring (prototype default)",
            "use_box_refine": True, "adapt_rng_seed": 42,
        } if args.mode == "ft" else None,
    }

    if args.mode == "tfabl":
        res = run_tfabl(args, spec, model, base_state, mcfg, dino, coco_gt, cat_ids, query_items, eval_img_ids, chip_meta_by_id, device)
    else:
        res = run_ft(args, spec, model, base_state, mcfg, dino, coco_gt, cat_ids, query_items, eval_img_ids, chip_meta_by_id, device)

    payload = {"meta": meta, **res}
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"[Saved] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
