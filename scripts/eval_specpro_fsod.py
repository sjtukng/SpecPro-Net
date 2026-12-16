import argparse
import contextlib
import io
import json
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import batched_nms

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from specpro_net import SpecProNet
from specpro_losses import enable_dino_sdpa
from specpro_adapt import (
    build_support_prototypes,
    evaluate_multi_models_streaming,
    sparse_safe_few_shot_adapt,
)


def load_dino(device):
    repo = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
    dino = torch.hub.load(repo, "dinov2_vitl14", source="local", pretrained=False)
    sd = torch.load(
        os.path.expanduser("~/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth"),
        map_location="cpu",
        weights_only=True,
    )
    dino.load_state_dict(sd, strict=True)
    dino = dino.to(device).eval()
    for p in dino.parameters():
        p.requires_grad = False
    enable_dino_sdpa(dino)
    return dino


def load_coco_support(ann_path, img_dir):
    coco = COCO(ann_path)
    cat_ids = sorted(coco.getCatIds())
    records = []
    for iid in sorted(coco.getImgIds()):
        info = coco.loadImgs(iid)[0]
        p = os.path.join(img_dir, info["file_name"])
        im = cv2.imread(p)
        if im is None:
            continue
        im = im[:, :, ::-1]
        anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False))
        boxes, cids = [], []
        for a in anns:
            x, y, w, h = a["bbox"]
            if w < 1.0 or h < 1.0:
                continue
            boxes.append([x, y, x + w, y + h])
            cids.append(a["category_id"])
        if boxes:
            records.append((im, boxes, cids))
    return records, cat_ids


def run_cocoeval(coco_gt, dets, img_ids=None, max_dets=100, compute_tiny=True):
    if dets is None or len(dets) == 0:
        return {"AP": 0.0, "AP50": 0.0, "AP75": 0.0, "APs": 0.0, "APm": 0.0, "APl": 0.0}
    def _mean_ap(prec, iou_idx=None, area_idx=0, maxd_idx=2):
        s = prec[:, :, :, area_idx, maxd_idx] if iou_idx is None else prec[iou_idx : iou_idx + 1, :, :, area_idx, maxd_idx]
        v = s[s > -1]
        return round(float(np.mean(v)) * 100.0, 3) if v.size > 0 else -100.0

    def _run():
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        if img_ids is not None:
            ev.params.imgIds = img_ids
        ev.params.maxDets = [1, 10, max_dets]
        # Extended areaRng covering COCO [all, s, m, l] + AI-TOD tiny [vt <8^2, t 8-16^2, s_only 16-32^2] in 1 pass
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
        }
        if compute_tiny:
            out["APvt"] = _mean_ap(prec, None, 4, 2)
            out["APt"] = _mean_ap(prec, None, 5, 2)
            out["APs_only"] = _mean_ap(prec, None, 6, 2)
        return out

    with contextlib.redirect_stdout(io.StringIO()):
        return _run()


def get_dataset_spec(name):
    p = os.environ.get("SPECPRO_DATA_PREFIX", "./data_root")
    if name == "dior":
        return {
            "test_json": f"{p}/projects/PF_RPN_SR/data/DIOR/annotations/test.json",
            "test_img_dir": f"{p}/projects/PF_RPN_SR/c0_datasets/DIOR/test",
            "sup_img_dir": f"{p}/projects/PF_RPN_SR/c0_datasets/DIOR/train",
            "sup_tmpl": f"{p}/projects/PF_RPN_SR/data/DIOR/annotations/{{shot}}_shot_seed{{seed}}.json",
            "sup_official": f"{p}/projects/PF_RPN_SR/data/DIOR/annotations/{{shot}}_shot.json",
            "max_dets": 100,
        }
    elif name == "aitod":
        return {
            "test_json": f"{p}/datasets/AI-TOD/annotations/aitod_val_v2.json",
            "test_img_dir": f"{p}/datasets/AI-TOD/val/images",
            "sup_img_dir": f"{p}/datasets/AI-TOD/train/images",
            "sup_tmpl": f"{p}/projects/specpro_fsod_2026/configs/aitod_splits/{{shot}}_shot_seed{{seed}}.json",
            "max_dets": 300,
        }
    elif name == "dota":
        return {
            "test_json": f"{p}/projects/PF_RPN_SR/runs/scqe_v1/splits/dota_v1_hbb/val_parents_hbb.json",
            "chips_json": f"{p}/projects/PF_RPN_SR/runs/scqe_v1/splits/dota_v1_hbb/val_chips_1024_gap200.json",
            "sup_img_dir": f"{p}/datasets/DOTA-v1.0/chips_1024_gap200/train",
            "sup_tmpl": f"{p}/projects/PF_RPN_SR/c0_datasets/DOTA/annotations/{{shot}}_shot_seed{{seed}}.json",
            "max_dets": 300,
        }
    raise ValueError(f"Unknown dataset {name}")


def _numpy_nms(boxes, scores, iou_thr):
    """Pure-NumPy greedy NMS (100% fork-safe, zero PyTorch/OpenMP calls)."""
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / np.maximum(areas[i] + areas[rest] - inter, 1e-6)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=np.int64)


def merge_dota_chip_dets_to_parents(chip_dets, chip_meta_by_id, parent_max_dets=300, nms_iou=0.45):
    """Merge chip detections to DOTA parent scenes using pure-NumPy per-class NMS (fork-safe)."""
    if chip_dets is None or len(chip_dets) == 0:
        return np.empty((0, 7), dtype=np.float32)
    by_parent = defaultdict(list)
    if isinstance(chip_dets, np.ndarray):
        for row in chip_dets:
            iid = int(row[0])
            cm = chip_meta_by_id[iid]
            ox, oy = cm["x"], cm["y"]
            x, y, w, h, sc, cid = float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]), float(row[6])
            by_parent[cm["parent_id"]].append([x + ox, y + oy, x + ox + w, y + oy + h, sc, cid])
    else:
        for d in chip_dets:
            cm = chip_meta_by_id[d["image_id"]]
            x, y, w, h = d["bbox"]
            ox, oy = cm["x"], cm["y"]
            by_parent[cm["parent_id"]].append([x + ox, y + oy, x + ox + w, y + oy + h, d["score"], d["category_id"]])

    chunks = []
    for pid, items in by_parent.items():
        arr = np.asarray(items, dtype=np.float32)
        boxes = arr[:, :4]
        scores = arr[:, 4]
        cids = arr[:, 5].astype(np.int64)
        kept_indices = []
        for c in np.unique(cids):
            idx_c = np.where(cids == c)[0]
            k_c = _numpy_nms(boxes[idx_c], scores[idx_c], nms_iou)
            kept_indices.append(idx_c[k_c])
        if not kept_indices:
            continue
        keep = np.concatenate(kept_indices, axis=0)
        if len(keep) > parent_max_dets:
            keep = keep[np.argsort(scores[keep])[::-1][:parent_max_dets]]
        bk = boxes[keep]
        sk = scores[keep]
        ck = cids[keep].astype(np.float32)
        out_arr = np.column_stack(
            [
                np.full((len(keep),), float(pid), dtype=np.float32),
                bk[:, 0],
                bk[:, 1],
                np.maximum(0.1, bk[:, 2] - bk[:, 0]),
                np.maximum(0.1, bk[:, 3] - bk[:, 1]),
                sk,
                ck,
            ]
        ).astype(np.float32, copy=False)
        chunks.append(out_arr)
    return np.concatenate(chunks, axis=0) if chunks else np.empty((0, 7), dtype=np.float32)


_FORK_STATE = {}


def _eval_worker(item):
    hk, dets_list = item
    m = run_cocoeval(
        _FORK_STATE["coco_gt"],
        dets_list,
        img_ids=_FORK_STATE["img_ids"],
        max_dets=_FORK_STATE["max_dets"],
        compute_tiny=True,
    )
    return hk, m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["dior", "aitod", "dota"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--mode", type=str, default="all", choices=["tf", "ft", "all"])
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1234, 2023, 7, 99])
    parser.add_argument("--ft-seeds", type=int, nargs="+", default=[42, 1234, 2023])
    parser.add_argument("--eval-size", type=int, default=896)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-test-imgs", type=int, default=0)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    device = "cuda:0"
    spec = get_dataset_spec(args.dataset)
    dino = load_dino(device)

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    base_state = ckpt["model"]
    base_model = SpecProNet(dino_dim=1024, fpn_dim=256, proto_dim=256).to(device)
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
                p = os.path.join("./datasets/DOTA-v1.0/chips_1024_gap200/val", os.path.basename(p))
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
        f"[Eval] dataset={args.dataset}, eval_imgs={len(eval_img_ids)}, frames={len(query_items)}, "
        f"eval_size={args.eval_size}, ckpt={os.path.basename(args.ckpt)}",
        flush=True,
    )

    model_groups = []
    adapt_times = {}

    # 1. TF heads + TF ablations (sharing base_model!)
    if args.mode in ("tf", "all"):
        tf_heads_full = []
        tf_heads_nodec = []
        for shot in args.shots:
            for seed in args.seeds:
                sup_json = spec["sup_tmpl"].format(shot=shot, seed=seed)
                sup_records, _ = load_coco_support(sup_json, spec["sup_img_dir"])
                p_dec, v_dec, _ = build_support_prototypes(
                    base_model, dino, sup_records, cat_ids, eval_size=args.eval_size, device=device, use_decontam=True
                )
                tf_heads_full.append((f"tf_{shot}s_seed{seed}", p_dec, v_dec))
                if args.mode == "all" and shot == 5 and seed == 42:
                    p_raw, v_raw, _ = build_support_prototypes(
                        base_model, dino, sup_records, cat_ids, eval_size=args.eval_size, device=device, use_decontam=False
                    )
                    tf_heads_nodec.append(("abl_tf_wo_lrd", p_raw, v_raw))

            if "sup_official" in spec:
                off_json = spec["sup_official"].format(shot=shot)
                if os.path.exists(off_json):
                    sup_records, _ = load_coco_support(off_json, spec["sup_img_dir"])
                    p_off, v_off, _ = build_support_prototypes(
                        base_model, dino, sup_records, cat_ids, eval_size=args.eval_size, device=device, use_decontam=True
                    )
                    tf_heads_full.append((f"tf_official_{shot}s", p_off, v_off))

        model_groups.append({"model": base_model, "use_decontam": True, "use_box_refine": True, "heads": tf_heads_full})
        if args.mode == "all":
            if tf_heads_nodec:
                model_groups.append({"model": base_model, "use_decontam": False, "use_box_refine": True, "heads": tf_heads_nodec})
            # TF w/o BoxRefine (5s seed42)
            head_5s = [h for h in tf_heads_full if h[0] == "tf_5s_seed42"]
            if head_5s:
                model_groups.append(
                    {"model": base_model, "use_decontam": True, "use_box_refine": False, "heads": [("abl_tf_wo_refine", head_5s[0][1], head_5s[0][2])]}
                )

    # 2. FT models + Naive (w/o Sparse-Safe) ablation (sharing single DINOv2 pass!)
    if args.mode in ("ft", "all"):
        shared_one_shot_heads = []
        adapt_sz = 672 if args.dataset in ("dior", "dota") else args.eval_size
        for shot in args.shots:
            for seed in args.ft_seeds:
                sup_json = spec["sup_tmpl"].format(shot=shot, seed=seed)
                sup_records, _ = load_coco_support(sup_json, spec["sup_img_dir"])
                t0 = time.time()
                ft_m, protos, valid = sparse_safe_few_shot_adapt(
                    base_state, dino, sup_records, cat_ids, eval_size=adapt_sz,
                    steps=65, lr=6e-5, device=device, seed=seed, use_sparse_safe=True, use_decontam=True,
                )
                if adapt_sz != args.eval_size:
                    # Extract crisp final prototypes at full eval_size
                    fresh_p, valid, _ = build_support_prototypes(
                        ft_m, dino, sup_records, cat_ids, eval_size=args.eval_size, device=device, use_decontam=True
                    )
                    protos = {
                        "sem": torch.nn.functional.normalize(0.55 * fresh_p["sem"] + 0.45 * protos["sem"], dim=1),
                        "l24": torch.nn.functional.normalize(0.45 * fresh_p["l24"] + 0.55 * protos["l24"], dim=1),
                    }
                hk = f"ft_{shot}s_seed{seed}"
                adapt_times[hk] = round(time.time() - t0, 2)
                print(f"[Adapt] {hk} done in {adapt_times[hk]}s (adapt_sz={adapt_sz})", flush=True)
                if shot <= 2 and model_groups:
                    # 1-shot keeps spatial weights frozen identically to base_model -> share pass!
                    shared_one_shot_heads.append((hk, protos, valid))
                    del ft_m
                else:
                    model_groups.append({"model": ft_m, "use_decontam": True, "use_box_refine": True, "heads": [(hk, protos, valid)]})

        if shared_one_shot_heads:
            model_groups[0]["heads"].extend(shared_one_shot_heads)

        if args.mode == "all":
            # Ablation: Naive fine-tuning WITHOUT Sparse-Safe negative masking on 5s seed42
            sup_json = spec["sup_tmpl"].format(shot=5, seed=42)
            sup_records, _ = load_coco_support(sup_json, spec["sup_img_dir"])
            ft_naive, p_naive, v_naive = sparse_safe_few_shot_adapt(
                base_state, dino, sup_records, cat_ids, eval_size=adapt_sz,
                steps=65, lr=6e-5, device=device, seed=42, use_sparse_safe=False, use_decontam=True,
            )
            if adapt_sz != args.eval_size:
                fresh_p, v_naive, _ = build_support_prototypes(
                    ft_naive, dino, sup_records, cat_ids, eval_size=args.eval_size, device=device, use_decontam=True
                )
                p_naive = {
                    "sem": torch.nn.functional.normalize(0.55 * fresh_p["sem"] + 0.45 * p_naive["sem"], dim=1),
                    "l24": torch.nn.functional.normalize(0.45 * fresh_p["l24"] + 0.55 * p_naive["l24"], dim=1),
                }
            model_groups.append({"model": ft_naive, "use_decontam": True, "use_box_refine": True, "heads": [("abl_ft_naive_no_sparsesafe", p_naive, v_naive)]})

    # 3. Single shared-DINOv2 streaming inference across all heads!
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

    # 4. Run sequential low-memory COCOeval on each head and free memory immediately
    import gc
    for mg in model_groups:
        mg["model"] = mg["model"].cpu()
    del dino, model_groups
    torch.cuda.empty_cache()
    gc.collect()

    raw_metrics = {}
    for hk in list(dets_by_key.keys()):
        dets = dets_by_key.pop(hk)
        if args.dataset == "dota":
            dets = merge_dota_chip_dets_to_parents(dets, chip_meta_by_id, parent_max_dets=300)
        m = run_cocoeval(coco_gt, dets, img_ids=eval_img_ids, max_dets=spec["max_dets"], compute_tiny=True)
        raw_metrics[hk] = m
        print(f"[Metric {args.dataset}] {hk}: {m}", flush=True)
        del dets
        gc.collect()

    results = {"args": vars(args), "efficiency": efficiency, "adapt_times": adapt_times, "tf": {}, "ft": {}, "ablation": {}, "official": {}}
    for shot in args.shots:
        tf_runs = [{"seed": s, **raw_metrics[f"tf_{shot}s_seed{s}"]} for s in args.seeds if f"tf_{shot}s_seed{s}" in raw_metrics]
        if tf_runs:
            results["tf"][str(shot)] = {
                "runs": tf_runs,
                "mean": {k: round(float(np.mean([r[k] for r in tf_runs])), 3) for k in tf_runs[0] if k != "seed"},
                "std": {k: round(float(np.std([r[k] for r in tf_runs])), 3) for k in tf_runs[0] if k != "seed"},
            }
        off_k = f"tf_official_{shot}s"
        if off_k in raw_metrics:
            results["official"][str(shot)] = raw_metrics[off_k]
        ft_runs = [{"seed": s, **raw_metrics[f"ft_{shot}s_seed{s}"]} for s in args.ft_seeds if f"ft_{shot}s_seed{s}" in raw_metrics]
        if ft_runs:
            results["ft"][str(shot)] = {
                "runs": ft_runs,
                "mean": {k: round(float(np.mean([r[k] for r in ft_runs])), 3) for k in ft_runs[0] if k != "seed"},
                "std": {k: round(float(np.std([r[k] for r in ft_runs])), 3) for k in ft_runs[0] if k != "seed"},
            }

    for k in ("tf_5s_seed42", "abl_tf_wo_lrd", "abl_tf_wo_refine", "ft_5s_seed42", "abl_ft_naive_no_sparsesafe"):
        if k in raw_metrics:
            results["ablation"][k] = raw_metrics[k]

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Saved] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
