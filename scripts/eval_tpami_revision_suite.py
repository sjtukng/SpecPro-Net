import argparse
import contextlib
import gc
import io
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import batched_nms

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from specpro_net import SpecProNet
from specpro_losses import enable_dino_sdpa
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


def run_cocoeval_detailed(coco_gt, dets, img_ids=None, max_dets=100, compute_per_class=False):
    empty = {
        "AP": 0.0,
        "AP50": 0.0,
        "AP75": 0.0,
        "APs": 0.0,
        "APm": 0.0,
        "APl": 0.0,
        "APvt": 0.0,
        "APt": 0.0,
        "APs_only": 0.0,
    }
    if dets is None or len(dets) == 0:
        if compute_per_class:
            empty["per_class_ap"] = {}
            empty["per_class_ap50"] = {}
        return empty

    def _mean_ap(prec, iou_idx=None, area_idx=0, maxd_idx=2, cat_idx=None):
        s = prec[:, :, :, area_idx, maxd_idx] if iou_idx is None else prec[iou_idx : iou_idx + 1, :, :, area_idx, maxd_idx]
        if cat_idx is not None:
            s = s[:, :, cat_idx : cat_idx + 1]
        v = s[s > -1]
        return round(float(np.mean(v)) * 100.0, 3) if v.size > 0 else -100.0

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
        prec = ev.eval["precision"]
        out = {
            "AP": _mean_ap(prec, None, 0, 2),
            "AP50": _mean_ap(prec, 0, 0, 2),
            "AP75": _mean_ap(prec, 5, 0, 2),
            "APs": _mean_ap(prec, None, 1, 2),
            "APm": _mean_ap(prec, None, 2, 2),
            "APl": _mean_ap(prec, None, 3, 2),
            "APvt": _mean_ap(prec, None, 4, 2),
            "APt": _mean_ap(prec, None, 5, 2),
            "APs_only": _mean_ap(prec, None, 6, 2),
        }
        if compute_per_class:
            cats = coco_gt.loadCats(ev.params.catIds)
            pc_ap, pc_ap50 = {}, {}
            for k_idx, cat in enumerate(cats):
                cname = cat["name"]
                pc_ap[cname] = _mean_ap(prec, None, 0, 2, cat_idx=k_idx)
                pc_ap50[cname] = _mean_ap(prec, 0, 0, 2, cat_idx=k_idx)
            out["per_class_ap"] = pc_ap
            out["per_class_ap50"] = pc_ap50
        return out

    with contextlib.redirect_stdout(io.StringIO()):
        return _run()


_FORK_SUITE_CTX = {}


def _suite_cocoeval_worker(item):
    hk, dets, do_pc = item
    m = run_cocoeval_detailed(
        _FORK_SUITE_CTX["coco_gt"],
        dets,
        img_ids=_FORK_SUITE_CTX["eval_img_ids"],
        max_dets=_FORK_SUITE_CTX["max_dets"],
        compute_per_class=do_pc,
    )
    return hk, m


def summarize_runs(runs):
    if not runs:
        return {}
    scalar_keys = [k for k in runs[0].keys() if k not in ("seed", "per_class_ap", "per_class_ap50")]
    out = {
        "runs": runs,
        "mean": {k: round(float(np.mean([r[k] for r in runs])), 3) for k in scalar_keys},
        "std": {k: round(float(np.std([r[k] for r in runs])), 3) for k in scalar_keys},
    }
    if "per_class_ap" in runs[0] and runs[0]["per_class_ap"]:
        cnames = list(runs[0]["per_class_ap"].keys())
        pc_ap_mean, pc_ap50_mean = {}, {}
        for c in cnames:
            v_ap = [r["per_class_ap"][c] for r in runs if r["per_class_ap"].get(c, -100) > -50]
            v_50 = [r["per_class_ap50"][c] for r in runs if r["per_class_ap50"].get(c, -100) > -50]
            pc_ap_mean[c] = round(float(np.mean(v_ap)), 3) if v_ap else -100.0
            pc_ap50_mean[c] = round(float(np.mean(v_50)), 3) if v_50 else -100.0
        out["per_class_ap_mean"] = pc_ap_mean
        out["per_class_ap50_mean"] = pc_ap50_mean
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["dior", "aitod", "dota"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1234, 2023, 7, 99])
    parser.add_argument("--abl-seeds", type=int, nargs="+", default=[42, 1234, 2023])
    parser.add_argument("--eval-size", type=int, default=896)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-test-imgs", type=int, default=0)
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    device = "cuda:0"
    data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "./data_root")
    spec = get_dataset_spec(args.dataset)
    dino = load_dino(device)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg = ckpt.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
    base_state = ckpt["model"]
    base_model = SpecProNet(**mcfg).to(device)
    base_model.load_state_dict(base_state, strict=True)
    base_model.eval()

    coco_gt = COCO(spec["test_json"])
    cat_ids = sorted(coco_gt.getCatIds())

    if args.dataset == "dota":
        with open(spec["chips_json"], "r") as f:
            chips = json.load(f)["chips"]
        if args.max_test_imgs > 0:
            keep_pids = set(sorted(coco_gt.getImgIds())[: args.max_test_imgs])
            chips = [c for c in chips if c["parent_id"] in keep_pids]
        chip_meta_by_id = {}
        query_items = []
        for idx, c in enumerate(chips, start=1):
            p = c["image_path"]
            if not os.path.exists(p):
                p = os.path.join(f"{data_prefix}/datasets/DOTA-v1.0/chips_1024_gap200/val", os.path.basename(p))
            chip_meta_by_id[idx] = c
            query_items.append((idx, p, (c["height"], c["width"])))
        eval_img_ids = sorted(list({c["parent_id"] for c in chips}))
    else:
        eval_img_ids = sorted(coco_gt.getImgIds())
        if args.max_test_imgs > 0:
            eval_img_ids = eval_img_ids[: args.max_test_imgs]
        query_items = []
        for iid in eval_img_ids:
            info = coco_gt.loadImgs(iid)[0]
            query_items.append((iid, os.path.join(spec["test_img_dir"], info["file_name"]), (info["height"], info["width"])))
        chip_meta_by_id = None

    print(
        f"[TPAMI-Suite] dataset={args.dataset}, eval_imgs={len(eval_img_ids)}, frames={len(query_items)}, "
        f"eval_size={args.eval_size}, seeds={args.seeds}, abl_seeds={args.abl_seeds}",
        flush=True,
    )

    model_groups = []
    adapt_times = {}
    per_class_keys = set()

    # 1. Base TF 5-seed heads + Official split + Dual-Space routing ablations (all sharing group 0!)
    tf_group0_heads = []
    abl_wo_lrd_heads = []
    abl_wo_refine_heads = []
    abl_gate_zero_heads = []
    abl_gate_ones_heads = []
    abl_global_ncm_heads = []
    abl_q30_heads = []
    abl_q80_heads = []
    abl_q100_heads = []

    sup_cache = {}
    for shot in args.shots:
        for seed in args.seeds:
            sup_json = spec["sup_tmpl"].format(shot=shot, seed=seed)
            sup_records, _ = load_coco_support(sup_json, spec["sup_img_dir"])
            sup_cache[(shot, seed)] = sup_records
            p_dec, v_dec, _ = build_support_prototypes(
                base_model, dino, sup_records, cat_ids, eval_size=args.eval_size, device=device, use_decontam=True
            )
            hk = f"tf_{shot}s_seed{seed}"
            tf_group0_heads.append((hk, p_dec, v_dec))
            if shot in (5, 10):
                per_class_keys.add(hk)

        if "sup_official" in spec:
            off_json = spec["sup_official"].format(shot=shot)
            if os.path.exists(off_json):
                sup_records, _ = load_coco_support(off_json, spec["sup_img_dir"])
                sup_cache[(shot, "official")] = sup_records
                p_off, v_off, _ = build_support_prototypes(
                    base_model, dino, sup_records, cat_ids, eval_size=args.eval_size, device=device, use_decontam=True
                )
                tf_group0_heads.append((f"tf_official_{shot}s", p_off, v_off))

    # Multi-seed component & hyperparameter ablations at 5-shot
    if not args.skip_ablations and 5 in args.shots:
        for seed in args.abl_seeds:
            if (5, seed) not in sup_cache:
                sup_json = spec["sup_tmpl"].format(shot=5, seed=seed)
                sup_cache[(5, seed)], _ = load_coco_support(sup_json, spec["sup_img_dir"])
            sup_rec = sup_cache[(5, seed)]

            # Find p_dec from group0
            p_dec, v_dec = next((h[1], h[2]) for h in tf_group0_heads if h[0] == f"tf_5s_seed{seed}")

            # Dual-space routing variants (zero extra forward cost -> share group 0!)
            tf_group0_heads.append((f"abl_dual_sem_only_seed{seed}", p_dec, v_dec, {"dual_space_mode": "sem_only"}))
            tf_group0_heads.append((f"abl_dual_l24_only_seed{seed}", p_dec, v_dec, {"dual_space_mode": "l24_only"}))
            tf_group0_heads.append((f"abl_dual_uniform_seed{seed}", p_dec, v_dec, {"dual_space_mode": "uniform_0.5"}))

            # BoxRefine ablation
            abl_wo_refine_heads.append((f"abl_wo_refine_seed{seed}", p_dec, v_dec))

            # w/o LRD-Proto (q=0%)
            p_raw, v_raw, _ = build_support_prototypes(
                base_model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device, use_decontam=False
            )
            abl_wo_lrd_heads.append((f"abl_wo_lrd_seed{seed}", p_raw, v_raw))

            # Global NCM (Astigmatism-style image-level background mean subtraction)
            p_ncm, v_ncm, _ = build_support_prototypes(
                base_model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device,
                use_decontam=True, bg_mode="global_ncm"
            )
            abl_global_ncm_heads.append((f"abl_global_ncm_seed{seed}", p_ncm, v_ncm))

            # Ring keep-ratio sensitivity q in {30%, 80%, 100%}
            for q_tag, q_val, dst_list in (
                ("q30", 0.30, abl_q30_heads),
                ("q80", 0.80, abl_q80_heads),
                ("q100", 1.00, abl_q100_heads),
            ):
                pq, vq, _ = build_support_prototypes(
                    base_model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device,
                    use_decontam=True, ring_keep_ratio=q_val
                )
                dst_list.append((f"abl_ring_{q_tag}_seed{seed}", pq, vq))

            # Wavelet Gate ablations (gate=zero [w/o wavelet HF] and gate=ones [un-gated HF])
            base_model.set_gate_mode("zero")
            pz, vz, _ = build_support_prototypes(
                base_model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device, use_decontam=True
            )
            abl_gate_zero_heads.append((f"abl_gate_zero_seed{seed}", pz, vz))

            base_model.set_gate_mode("ones")
            po, vo, _ = build_support_prototypes(
                base_model, dino, sup_rec, cat_ids, eval_size=args.eval_size, device=device, use_decontam=True
            )
            abl_gate_ones_heads.append((f"abl_gate_ones_seed{seed}", po, vo))
            base_model.set_gate_mode("learned")

    model_groups.append(
        {"model": base_model, "use_decontam": True, "use_box_refine": True, "gate_mode": "learned", "heads": tf_group0_heads}
    )
    if abl_wo_lrd_heads:
        model_groups.append({"model": base_model, "use_decontam": False, "use_box_refine": True, "heads": abl_wo_lrd_heads})
    if abl_wo_refine_heads:
        model_groups.append({"model": base_model, "use_decontam": True, "use_box_refine": False, "heads": abl_wo_refine_heads})
    if abl_global_ncm_heads:
        model_groups.append(
            {"model": base_model, "use_decontam": True, "use_box_refine": True, "bg_mode": "global_ncm", "heads": abl_global_ncm_heads}
        )
    if abl_q30_heads:
        model_groups.append(
            {"model": base_model, "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 0.30, "heads": abl_q30_heads}
        )
    if abl_q80_heads:
        model_groups.append(
            {"model": base_model, "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 0.80, "heads": abl_q80_heads}
        )
    if abl_q100_heads:
        model_groups.append(
            {"model": base_model, "use_decontam": True, "use_box_refine": True, "ring_keep_ratio": 1.00, "heads": abl_q100_heads}
        )
    if abl_gate_zero_heads:
        model_groups.append(
            {"model": base_model, "use_decontam": True, "use_box_refine": True, "gate_mode": "zero", "heads": abl_gate_zero_heads}
        )
    if abl_gate_ones_heads:
        model_groups.append(
            {"model": base_model, "use_decontam": True, "use_box_refine": True, "gate_mode": "ones", "heads": abl_gate_ones_heads}
        )

    # 2. SPA-Sparse-Safe FT across all 5 seeds + Official DIOR split at consistent eval_size=896!
    shared_one_shot_heads = []
    for shot in args.shots:
        for seed in args.seeds:
            sup_records = sup_cache[(shot, seed)]
            t0 = time.time()
            ft_m, protos, valid = sparse_safe_few_shot_adapt(
                base_state,
                dino,
                sup_records,
                cat_ids,
                eval_size=args.eval_size,
                steps=65,
                lr=6e-5,
                device=device,
                seed=seed,
                use_sparse_safe=True,
                use_decontam=True,
                sparse_safe_mode="spa",
            )
            hk = f"ft_{shot}s_seed{seed}"
            adapt_times[hk] = round(time.time() - t0, 2)
            if shot in (5, 10):
                per_class_keys.add(hk)
            print(f"[Adapt SPA] {hk} done in {adapt_times[hk]}s (sz={args.eval_size})", flush=True)
            if shot <= 2:
                shared_one_shot_heads.append((hk, protos, valid))
                del ft_m
            else:
                model_groups.append({"model": ft_m, "use_decontam": True, "use_box_refine": True, "heads": [(hk, protos, valid)]})

        if (shot, "official") in sup_cache:
            sup_records = sup_cache[(shot, "official")]
            t0 = time.time()
            ft_off, p_off, v_off = sparse_safe_few_shot_adapt(
                base_state,
                dino,
                sup_records,
                cat_ids,
                eval_size=args.eval_size,
                steps=65,
                lr=6e-5,
                device=device,
                seed=42,
                use_sparse_safe=True,
                use_decontam=True,
                sparse_safe_mode="spa",
            )
            hk = f"ft_official_{shot}s"
            adapt_times[hk] = round(time.time() - t0, 2)
            print(f"[Adapt SPA Official] {hk} done in {adapt_times[hk]}s", flush=True)
            if shot <= 2:
                shared_one_shot_heads.append((hk, p_off, v_off))
                del ft_off
            else:
                model_groups.append({"model": ft_off, "use_decontam": True, "use_box_refine": True, "heads": [(hk, p_off, v_off)]})

    if shared_one_shot_heads:
        model_groups[0]["heads"].extend(shared_one_shot_heads)

    # 3. Adaptation Strategy Ablations (5-shot across abl_seeds: Naive FT vs Uniform Sparse-Safe vs SPA-Sparse-Safe)
    if not args.skip_ablations and 5 in args.shots:
        for seed in args.abl_seeds:
            sup_records = sup_cache[(5, seed)]
            for mode_tag, ss_mode in (("naive", "none"), ("uniform_ss", "uniform")):
                t0 = time.time()
                ft_ab, p_ab, v_ab = sparse_safe_few_shot_adapt(
                    base_state,
                    dino,
                    sup_records,
                    cat_ids,
                    eval_size=args.eval_size,
                    steps=65,
                    lr=6e-5,
                    device=device,
                    seed=seed,
                    use_sparse_safe=(ss_mode != "none"),
                    use_decontam=True,
                    sparse_safe_mode=ss_mode,
                )
                hk = f"abl_ft_{mode_tag}_seed{seed}"
                adapt_times[hk] = round(time.time() - t0, 2)
                print(f"[Adapt Abl] {hk} done in {adapt_times[hk]}s", flush=True)
                model_groups.append({"model": ft_ab, "use_decontam": True, "use_box_refine": True, "heads": [(hk, p_ab, v_ab)]})

    del sup_cache
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Shared-DINOv2 streaming inference across all groups!
    dets_by_key, efficiency = evaluate_multi_models_streaming(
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
    print(f"[Efficiency {args.dataset}] {efficiency}", flush=True)

    for mg in model_groups:
        mg["model"] = mg["model"].cpu()
    del dino, model_groups, base_model
    torch.cuda.empty_cache()
    gc.collect()

    raw_metrics = {}
    eval_tasks = []
    for hk in list(dets_by_key.keys()):
        dets = dets_by_key.pop(hk)
        if args.dataset == "dota":
            dets = merge_dota_chip_dets_to_parents(dets, chip_meta_by_id, parent_max_dets=300)
        eval_tasks.append((hk, dets, hk in per_class_keys))

    _FORK_SUITE_CTX["coco_gt"] = coco_gt
    _FORK_SUITE_CTX["eval_img_ids"] = eval_img_ids
    _FORK_SUITE_CTX["max_dets"] = spec["max_dets"]
    n_workers = min(32, max(1, len(eval_tasks)), os.cpu_count() or 8)
    print(f"[COCOeval {args.dataset}] Evaluating {len(eval_tasks)} heads across {n_workers} parallel CPU workers...", flush=True)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        for hk, m in pool.imap_unordered(_suite_cocoeval_worker, eval_tasks, chunksize=1):
            raw_metrics[hk] = m
            short_m = {k: v for k, v in m.items() if not k.startswith("per_class")}
            print(f"[Metric {args.dataset}] {hk}: {short_m}", flush=True)
    del eval_tasks
    _FORK_SUITE_CTX.clear()
    gc.collect()

    results = {
        "args": vars(args),
        "efficiency": efficiency,
        "adapt_times": adapt_times,
        "tf": {},
        "ft": {},
        "official": {"tf": {}, "ft": {}},
        "ablations_5s": {},
    }

    for shot in args.shots:
        tf_runs = [{"seed": s, **raw_metrics[f"tf_{shot}s_seed{s}"]} for s in args.seeds if f"tf_{shot}s_seed{s}" in raw_metrics]
        if tf_runs:
            results["tf"][str(shot)] = summarize_runs(tf_runs)
        ft_runs = [{"seed": s, **raw_metrics[f"ft_{shot}s_seed{s}"]} for s in args.seeds if f"ft_{shot}s_seed{s}" in raw_metrics]
        if ft_runs:
            results["ft"][str(shot)] = summarize_runs(ft_runs)
        if f"tf_official_{shot}s" in raw_metrics:
            results["official"]["tf"][str(shot)] = raw_metrics[f"tf_official_{shot}s"]
        if f"ft_official_{shot}s" in raw_metrics:
            results["official"]["ft"][str(shot)] = raw_metrics[f"ft_official_{shot}s"]

    if not args.skip_ablations and 5 in args.shots:
        abl_families = {
            "tf_full": "tf_5s_seed{seed}",
            "wo_lrd": "abl_wo_lrd_seed{seed}",
            "wo_refine": "abl_wo_refine_seed{seed}",
            "gate_zero_no_hf": "abl_gate_zero_seed{seed}",
            "gate_ones_ungated_hf": "abl_gate_ones_seed{seed}",
            "dual_sem_only": "abl_dual_sem_only_seed{seed}",
            "dual_l24_only": "abl_dual_l24_only_seed{seed}",
            "dual_uniform_05": "abl_dual_uniform_seed{seed}",
            "bg_global_ncm": "abl_global_ncm_seed{seed}",
            "ring_q30": "abl_ring_q30_seed{seed}",
            "ring_q60_ours": "tf_5s_seed{seed}",
            "ring_q80": "abl_ring_q80_seed{seed}",
            "ring_q100_unfiltered": "abl_ring_q100_seed{seed}",
            "ft_naive_no_mask": "abl_ft_naive_seed{seed}",
            "ft_uniform_sparsesafe": "abl_ft_uniform_ss_seed{seed}",
            "ft_spa_sparsesafe_ours": "ft_5s_seed{seed}",
        }
        for fam, tmpl in abl_families.items():
            runs = []
            for s in args.abl_seeds:
                k = tmpl.format(seed=s)
                if k in raw_metrics:
                    runs.append({"seed": s, **{mk: mv for mk, mv in raw_metrics[k].items() if not mk.startswith("per_class")}})
            if runs:
                results["ablations_5s"][fam] = summarize_runs(runs)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Saved TPAMI Suite] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
