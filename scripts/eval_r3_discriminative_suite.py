"""Round-3 Discriminative Experimental Suite for SpecPro-Net IEEE TPAMI Revision.

Parts:
  A: Class-agnostic proposal recall (AR@100, AR@300, R@0.50 All/Small/Tiny<16^2)
     comparing SpecPro-Haar, SpecPro-RGBConv, SpecPro-StaticFusion, SimpleFPN-RPN.
  B: FCOS tiny-box positive assignment coverage & out-of-box fallback diagnostics
     comparing strict in-GT FCOS vs SpecPro tiny_mask + lvl0 fallback on COCO-4500 & 5-shot targets.
  C: 5-seed TF (1/5/10s) + 5-shot FT evaluation of SpecPro-StaticFusion and SpecPro-NoGram
     with unified ddof=1 sample SDs and paired deltas vs SpecPro-Haar-cxcywh.
  D: Locked-proposal recognition benchmark:
     - D1 (5s TF): Native DINOv2 vs AnyUp vs SpecPro on identical SpecPro-Haar proposals (+/- LRD).
     - D2 (5s FT): Sem-only vs L24-only vs Uniform-0.5 on identical adapted SpecPro-Haar proposals.
"""
import argparse
import contextlib
import gc
import io
import json
import math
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
from torchvision.ops import nms

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from specpro_net import SpecProNet
from specpro_losses import extract_dino_l12_l24
from specpro_adapt import (
    _score_single_image_proposals,
    build_support_prototypes,
    evaluate_multi_models_streaming,
    extract_l24_routed_ring_batch,
    sparse_safe_few_shot_adapt,
)
from eval_specpro_fsod import (
    get_dataset_spec,
    load_coco_support,
    load_dino,
    merge_dota_chip_dets_to_parents,
)
from eval_tpami_revision_suite import run_cocoeval_detailed
from train_and_eval_modern_baselines import ViTSimpleFPNDetector


T_CRIT_95 = {
    1: 12.706205,
    2: 4.302653,
    3: 3.182446,
    4: 2.776445,
    5: 2.570582,
    6: 2.446912,
    7: 2.364624,
    8: 2.306004,
    9: 2.262157,
}


def sample_std(vals):
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr, ddof=1))


def summarize_runs_r3(runs):
    if not runs:
        return {}
    scalar_keys = [k for k in runs[0].keys() if k not in ("seed", "per_class_ap", "per_class_ap50")]
    return {
        "n": len(runs),
        "runs": runs,
        "mean": {k: round(float(np.mean([r[k] for r in runs])), 3) for k in scalar_keys},
        "std": {k: round(sample_std([r[k] for r in runs]), 3) for k in scalar_keys},
        "std_pop": {k: round(float(np.std([r[k] for r in runs], ddof=0)), 3) for k in scalar_keys},
    }


def paired_delta_r3(runs_a, runs_b, metrics=("AP", "AP50", "AP75", "APs", "APt", "APvt")):
    by_a = {r["seed"]: r for r in runs_a}
    by_b = {r["seed"]: r for r in runs_b}
    common = sorted(set(by_a.keys()) & set(by_b.keys()))
    out = {"seeds": common, "n": len(common)}
    t_crit = T_CRIT_95.get(max(len(common) - 1, 1), 1.96)
    for m in metrics:
        if m not in by_a[common[0]] or m not in by_b[common[0]]:
            continue
        diffs = [float(by_a[s][m]) - float(by_b[s][m]) for s in common]
        mu = float(np.mean(diffs))
        sd = sample_std(diffs)
        ci = t_crit * sd / math.sqrt(len(common)) if len(common) > 1 else 0.0
        out[m] = {
            "mean": round(mu, 3),
            "std": round(sd, 3),
            "ci95": round(ci, 3),
            "per_seed": {str(s): round(d, 3) for s, d in zip(common, diffs)},
        }
    return out


def prepare_dataset_queries(ds):
    spec = get_dataset_spec(ds)
    coco_gt = COCO(spec["test_json"])
    cat_ids = sorted(coco_gt.getCatIds())
    eval_img_ids = sorted(coco_gt.getImgIds())
    is_dota = ds == "dota"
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
            query_items.append(
                (iid, os.path.join(spec["test_img_dir"], info["file_name"]), (info["height"], info["width"]))
            )
    return spec, coco_gt, cat_ids, eval_img_ids, is_dota, chip_meta, query_items


def load_specpro_ckpt(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    mcfg = ck.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
    m = SpecProNet(**mcfg).to(device).eval()
    m.load_state_dict(ck["model"], strict=True)
    for p in m.parameters():
        p.requires_grad = False
    return m, ck["model"], mcfg


def _run_class_agnostic_recall(coco_gt, det_arr, img_ids):
    """Compute AR@100, AR@300, and R@0.50 on All, Small (<32^2), and Tiny (<16^2)."""
    if det_arr is None or len(det_arr) == 0:
        return {
            "AR@100": 0.0,
            "AR@300": 0.0,
            "AR@300_s": 0.0,
            "AR@300_tiny": 0.0,
            "R@0.50": 0.0,
            "R@0.50_s": 0.0,
            "R@0.50_tiny": 0.0,
        }
    dets = [
        {
            "image_id": int(r[0]),
            "category_id": int(coco_gt.getCatIds()[0]),
            "bbox": [float(r[1]), float(r[2]), float(r[3]), float(r[4])],
            "score": float(r[5]),
        }
        for r in det_arr
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.useCats = 0
        ev.params.imgIds = img_ids
        ev.params.maxDets = [1, 100, 300]
        ev.params.areaRng = [
            [0.0, 1e10],
            [0.0, 1024.0],
            [1024.0, 9216.0],
            [9216.0, 1e10],
            [0.0, 256.0],
        ]
        ev.params.areaRngLbl = ["all", "small", "medium", "large", "tiny_lt16"]
        ev.evaluate()
        ev.accumulate()

    rec = ev.eval["recall"]  # [T=10, K=1, A=5, M=3]

    def _mean_rec(iou_idx, area_idx, maxd_idx):
        s = rec[:, 0, area_idx, maxd_idx] if iou_idx is None else rec[iou_idx : iou_idx + 1, 0, area_idx, maxd_idx]
        v = s[s > -0.5]
        return round(float(np.mean(v)) * 100.0, 3) if v.size > 0 else -1.0

    return {
        "AR@100": _mean_rec(None, 0, 1),
        "AR@300": _mean_rec(None, 0, 2),
        "AR@300_s": _mean_rec(None, 1, 2),
        "AR@300_tiny": _mean_rec(None, 4, 2),
        "R@0.50": _mean_rec(0, 0, 2),
        "R@0.50_s": _mean_rec(0, 1, 2),
        "R@0.50_tiny": _mean_rec(0, 4, 2),
    }


def run_part_a(datasets, out_json, eval_size=896, batch_size=6):
    device = "cuda:0"
    dino = load_dino(device)
    ckpt_specs = [
        ("SpecPro-Haar", os.path.join(ROOT_DIR, "checkpoints/specpro_haar_cxcywh_s2_best.pth"), "specpro"),
        ("SpecPro-RGBConv", os.path.join(ROOT_DIR, "checkpoints/specpro_rgbconv_cxcywh_s2_best.pth"), "specpro"),
        ("SpecPro-StaticFusion", os.path.join(ROOT_DIR, "checkpoints/specpro_haar_static_cxcywh_s2_best.pth"), "specpro"),
        ("SimpleFPN-RPN", os.path.join(ROOT_DIR, "checkpoints/cdvito_coco4500.pth"), "simplefpn"),
    ]
    loaded_models = []
    for name, path, kind in ckpt_specs:
        if not os.path.exists(path):
            print(f"[Part A] Skip missing {path}", flush=True)
            continue
        if kind == "specpro":
            m, _, mcfg = load_specpro_ckpt(path, device)
            loaded_models.append((name, kind, m, path, mcfg))
        else:
            sd = torch.load(path, map_location="cpu", weights_only=False)["model"]
            m = ViTSimpleFPNDetector(dino_dim=1024, fpn_dim=256, proto_dim=256).to(device).eval()
            m.load_state_dict(sd, strict=True)
            loaded_models.append((name, kind, m, path, {"arch": "ViTSimpleFPNDetector"}))

    results = {"eval_size": eval_size, "datasets": {}}
    for ds in datasets:
        spec, coco_gt, _, eval_img_ids, is_dota, chip_meta, query_items = prepare_dataset_queries(ds)
        per_lvl = 300 if ds in ("aitod", "dota") else 220
        pre_cap = 300 if ds in ("aitod", "dota") else 220
        prop_store = {}
        for name, kind, _, _, _ in loaded_models:
            prop_store[f"{name}_raw_rpn"] = []
            if kind == "specpro":
                prop_store[f"{name}_refined"] = []

        t0 = time.time()
        with torch.no_grad():
            for i0 in range(0, len(query_items), batch_size):
                chunk = query_items[i0 : i0 + batch_size]
                imgs_t, meta = [], []
                for iid, path, _ in chunk:
                    im = cv2.imread(path)
                    im = np.zeros((eval_size, eval_size, 3), dtype=np.uint8) if im is None else im[:, :, ::-1]
                    H0, W0 = im.shape[:2]
                    im_r = cv2.resize(im, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
                    imgs_t.append(torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float() / 255.0)
                    meta.append((iid, H0, W0))
                b_img = torch.stack(imgs_t, 0).to(device, non_blocking=True)
                f12, f24 = extract_dino_l12_l24(dino, b_img)

                for name, kind, m, _, _ in loaded_models:
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        if kind == "specpro":
                            fpn_f, sem_maps, _, (objs, ctrs, regs) = m(b_img, f12, f24)
                        else:
                            _, _, (objs, ctrs, regs) = m((eval_size, eval_size), f12, f24)
                    p_boxes, p_scores = m.rpn_head.decode_proposals(
                        objs, ctrs, regs, (eval_size, eval_size), per_level_top=per_lvl, min_size=3.0
                    )

                    # Raw decoded RPN proposals
                    for b, (iid, H0, W0) in enumerate(meta):
                        pb = p_boxes[b]
                        ps = p_scores[b]
                        if len(pb) == 0:
                            continue
                        k_raw = nms(pb, ps, 0.65)[:300]
                        pb_o = pb[k_raw].clone()
                        pb_o[:, [0, 2]] *= W0 / float(eval_size)
                        pb_o[:, [1, 3]] *= H0 / float(eval_size)
                        ps_o = ps[k_raw].cpu().numpy()
                        bk = pb_o.cpu().numpy()
                        arr = np.column_stack(
                            [
                                np.full((len(bk),), float(iid), dtype=np.float32),
                                bk[:, 0],
                                bk[:, 1],
                                np.maximum(0.1, bk[:, 2] - bk[:, 0]),
                                np.maximum(0.1, bk[:, 3] - bk[:, 1]),
                                ps_o.astype(np.float32),
                                np.ones((len(bk),), dtype=np.float32),
                            ]
                        )
                        prop_store[f"{name}_raw_rpn"].append(arr)

                    # SpecPro refined proposals (matching eval pipeline exactly)
                    if kind == "specpro":
                        cand_b, cand_s = [], []
                        pre_c = 260 if ds in ("aitod", "dota") else 220
                        for b in range(len(meta)):
                            pb, ps = p_boxes[b][:pre_c], p_scores[b][:pre_c]
                            if len(pb) > 0:
                                k1 = nms(pb, ps, 0.65)
                                cand_b.append(pb[k1])
                                cand_s.append(ps[k1])
                            else:
                                cand_b.append(pb)
                                cand_s.append(ps)
                        with torch.amp.autocast("cuda", dtype=torch.float16):
                            _, _, _, all_fpn = m.extract_routed_roi_and_ring_batch(
                                fpn_f, sem_maps, cand_b, (eval_size, eval_size), base_lam=0.0
                            )
                        off = 0
                        for b, (iid, H0, W0) in enumerate(meta):
                            n = len(cand_b[b])
                            if n == 0:
                                continue
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                rb = m.refine_boxes(cand_b[b], all_fpn[off : off + n], (eval_size, eval_size))
                            rs = cand_s[b]
                            off += n
                            k2 = nms(rb, rs, 0.62)[:300]
                            rb_o = rb[k2].clone()
                            rb_o[:, [0, 2]] *= W0 / float(eval_size)
                            rb_o[:, [1, 3]] *= H0 / float(eval_size)
                            bk = rb_o.cpu().numpy()
                            ps_o = rs[k2].cpu().numpy()
                            arr = np.column_stack(
                                [
                                    np.full((len(bk),), float(iid), dtype=np.float32),
                                    bk[:, 0],
                                    bk[:, 1],
                                    np.maximum(0.1, bk[:, 2] - bk[:, 0]),
                                    np.maximum(0.1, bk[:, 3] - bk[:, 1]),
                                    ps_o.astype(np.float32),
                                    np.ones((len(bk),), dtype=np.float32),
                                ]
                            )
                            prop_store[f"{name}_refined"].append(arr)

        ds_out = {}
        for k, chunks in prop_store.items():
            cat_arr = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 7), dtype=np.float32)
            if is_dota:
                cat_arr = merge_dota_chip_dets_to_parents(cat_arr, chip_meta, parent_max_dets=300, nms_iou=0.65)
            ds_out[k] = _run_class_agnostic_recall(coco_gt, cat_arr, eval_img_ids)
            print(f"[Part A {ds}] {k}: {ds_out[k]}", flush=True)
        results["datasets"][ds] = ds_out
        print(f"[Part A {ds}] done in {time.time() - t0:.1f}s", flush=True)

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Saved Part A] {out_json}", flush=True)


def _eval_fcos_assignment_batch(boxes_px_list, img_hw):
    """Exact replica of compute_fcos_loss positive assignment rules, recording strict vs SpecPro coverage."""
    H, W = img_hw
    strides = [4, 8, 16, 32]
    scale_ranges = [(0.0, 28.0), (20.0, 68.0), (52.0, 156.0), (120.0, 2000.0)]

    stats = defaultdict(int)
    dx_fb, dy_fb = [], []
    dx_oob_tiny, dy_oob_tiny = [], []

    grid_pts = []
    for s in strides:
        hl, wl = H // s, W // s
        ys = (torch.arange(hl, dtype=torch.float32) + 0.5) * s
        xs = (torch.arange(wl, dtype=torch.float32) + 0.5) * s
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        grid_pts.append((s, gx.reshape(-1), gy.reshape(-1)))

    for gt in boxes_px_list:
        if len(gt) == 0:
            continue
        gt_t = torch.tensor(gt, dtype=torch.float32)
        M = len(gt_t)
        bw = (gt_t[:, 2] - gt_t[:, 0]).clamp(min=1.0)
        bh = (gt_t[:, 3] - gt_t[:, 1]).clamp(min=1.0)
        areas = bw * bh
        gt_sz = torch.sqrt(areas)
        cx = 0.5 * (gt_t[:, 0] + gt_t[:, 2])
        cy = 0.5 * (gt_t[:, 1] + gt_t[:, 3])
        is_tiny_lt16 = areas < 256.0

        gt_cov_strict = torch.zeros((M,), dtype=torch.bool)
        gt_cov_specpro = torch.zeros((M,), dtype=torch.bool)
        gt_has_inbox = torch.zeros((M,), dtype=torch.bool)
        gt_has_oob = torch.zeros((M,), dtype=torch.bool)

        for lvl_i, (stride, pts_x, pts_y) in enumerate(grid_pts):
            lo, hi = scale_ranges[lvl_i]
            l = pts_x[:, None] - gt_t[None, :, 0]
            t = pts_y[:, None] - gt_t[None, :, 1]
            r = gt_t[None, :, 2] - pts_x[:, None]
            b_d = gt_t[None, :, 3] - pts_y[:, None]
            in_gt = torch.minimum(torch.minimum(l, t), torch.minimum(r, b_d)) > 0.0

            radius = 1.5 * stride
            in_center = (
                (torch.abs(pts_x[:, None] - cx[None, :]) <= radius)
                & (torch.abs(pts_y[:, None] - cy[None, :]) <= radius)
            )
            in_scale = (gt_sz[None, :] >= lo) & (gt_sz[None, :] <= hi)

            valid_strict = in_gt & in_center & in_scale
            tiny_mask = (bw < 2.0 * stride) | (bh < 2.0 * stride)
            in_box = torch.where(tiny_mask[None, :], in_center, in_gt & in_center)
            valid_sp = in_box & in_scale

            if lvl_i == 0:
                tiny_unmatched = (gt_sz <= hi) & (valid_sp.sum(dim=0) == 0)
                if tiny_unmatched.any():
                    d2 = (pts_x[:, None] - cx[None, :]) ** 2 + (pts_y[:, None] - cy[None, :]) ** 2
                    best_pt = d2[:, tiny_unmatched].argmin(dim=0)
                    valid_sp[best_pt, tiny_unmatched] = True

            # Strict FCOS winning matches
            cand_st = torch.where(valid_strict, areas[None, :], torch.full_like(valid_strict, 1e12, dtype=torch.float32))
            min_st, m_gt_st = cand_st.min(dim=1)
            pm_st = min_st < 1e11
            if pm_st.any():
                gt_cov_strict[m_gt_st[pm_st]] = True
                stats["strict_pos_pts"] += int(pm_st.sum().item())

            # SpecPro winning matches
            cand_sp = torch.where(valid_sp, areas[None, :], torch.full_like(valid_sp, 1e12, dtype=torch.float32))
            min_sp, m_gt_sp = cand_sp.min(dim=1)
            pm_sp = min_sp < 1e11
            if pm_sp.any():
                p_idx = pm_sp.nonzero(as_tuple=True)[0]
                g_idx = m_gt_sp[pm_sp]
                inside_flags = in_gt[p_idx, g_idx]
                gt_cov_specpro[g_idx] = True
                gt_has_inbox[g_idx[inside_flags]] = True
                gt_has_oob[g_idx[~inside_flags]] = True

                stats["specpro_pos_pts"] += int(len(p_idx))
                stats["specpro_inbox_pts"] += int(inside_flags.sum().item())
                stats["specpro_oob_pts"] += int((~inside_flags).sum().item())

                if (~inside_flags).any():
                    op = p_idx[~inside_flags]
                    og = g_idx[~inside_flags]
                    adx = torch.abs(cx[og] - pts_x[op]).tolist()
                    ady = torch.abs(cy[og] - pts_y[op]).tolist()
                    dx_fb.extend(adx)
                    dy_fb.extend(ady)
                    tm = is_tiny_lt16[og]
                    if tm.any():
                        dx_oob_tiny.extend(torch.abs(cx[og[tm]] - pts_x[op[tm]]).tolist())
                        dy_oob_tiny.extend(torch.abs(cy[og[tm]] - pts_y[op[tm]]).tolist())

        stats["total_gt"] += M
        stats["strict_gt_cov"] += int(gt_cov_strict.sum().item())
        stats["specpro_gt_cov"] += int(gt_cov_specpro.sum().item())
        stats["gt_has_inbox"] += int(gt_has_inbox.sum().item())
        stats["gt_has_oob"] += int(gt_has_oob.sum().item())
        stats["gt_oob_only"] += int((gt_cov_specpro & ~gt_has_inbox).sum().item())

        n_t = int(is_tiny_lt16.sum().item())
        stats["tiny_gt"] += n_t
        stats["tiny_strict_gt_cov"] += int((gt_cov_strict & is_tiny_lt16).sum().item())
        stats["tiny_specpro_gt_cov"] += int((gt_cov_specpro & is_tiny_lt16).sum().item())
        stats["tiny_gt_oob_only"] += int((gt_cov_specpro & ~gt_has_inbox & is_tiny_lt16).sum().item())
        stats["tiny_gt_any_oob"] += int((gt_has_oob & is_tiny_lt16).sum().item())

    tot_gt = max(stats["total_gt"], 1)
    tiny_gt = max(stats["tiny_gt"], 1)
    sp_pts = max(stats["specpro_pos_pts"], 1)
    return {
        "total_gt": stats["total_gt"],
        "tiny_gt_lt16": stats["tiny_gt"],
        "strict_gt_coverage_pct": round(100.0 * stats["strict_gt_cov"] / tot_gt, 3),
        "specpro_gt_coverage_pct": round(100.0 * stats["specpro_gt_cov"] / tot_gt, 3),
        "tiny_strict_gt_coverage_pct": round(100.0 * stats["tiny_strict_gt_cov"] / tiny_gt, 3),
        "tiny_specpro_gt_coverage_pct": round(100.0 * stats["tiny_specpro_gt_cov"] / tiny_gt, 3),
        "gt_oob_only_pct": round(100.0 * stats["gt_oob_only"] / tot_gt, 3),
        "tiny_gt_oob_only_pct": round(100.0 * stats["tiny_gt_oob_only"] / tiny_gt, 3),
        "tiny_gt_any_oob_pct": round(100.0 * stats["tiny_gt_any_oob"] / tiny_gt, 3),
        "strict_pos_pts": stats["strict_pos_pts"],
        "specpro_pos_pts": stats["specpro_pos_pts"],
        "specpro_inbox_pts": stats["specpro_inbox_pts"],
        "specpro_oob_pts": stats["specpro_oob_pts"],
        "oob_pts_fraction_pct": round(100.0 * stats["specpro_oob_pts"] / sp_pts, 3),
        "oob_mean_abs_dx_px": round(float(np.mean(dx_fb)), 3) if dx_fb else 0.0,
        "oob_mean_abs_dy_px": round(float(np.mean(dy_fb)), 3) if dy_fb else 0.0,
        "tiny_oob_mean_abs_dx_px": round(float(np.mean(dx_oob_tiny)), 3) if dx_oob_tiny else 0.0,
        "tiny_oob_mean_abs_dy_px": round(float(np.mean(dy_oob_tiny)), 3) if dy_oob_tiny else 0.0,
    }


def run_part_b(out_json):
    import random

    data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "./data_root")
    coco = COCO(f"{data_prefix}/datasets/COCO2017_K/annotations/instances_val2017.json")
    all_ids = sorted(coco.getImgIds())
    rng = random.Random(42)
    rng.shuffle(all_ids)
    train_ids = all_ids[:4500]

    res = {}
    for img_sz in (448, 672):
        boxes_list = []
        for iid in train_ids:
            info = coco.loadImgs(iid)[0]
            W0, H0 = float(info["width"]), float(info["height"])
            sx, sy = img_sz / W0, img_sz / H0
            anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False))
            bx = []
            for a in anns:
                x, y, w, h = a["bbox"]
                if w * sx >= 1.5 and h * sy >= 1.5:
                    bx.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
            if bx:
                boxes_list.append(bx)
        res[f"coco4500_{img_sz}"] = _eval_fcos_assignment_batch(boxes_list, (img_sz, img_sz))
        print(f"[Part B coco_{img_sz}] {res[f'coco4500_{img_sz}']}", flush=True)

    for ds in ("dior", "aitod", "dota"):
        spec = get_dataset_spec(ds)
        boxes_list = []
        for seed in (42, 1234, 2023, 7, 99):
            coco_s = COCO(spec["sup_tmpl"].format(shot=5, seed=seed))
            for iid in sorted(coco_s.getImgIds()):
                info = coco_s.loadImgs(iid)[0]
                W0, H0 = float(info["width"]), float(info["height"])
                sx, sy = 896.0 / W0, 896.0 / H0
                anns = coco_s.loadAnns(coco_s.getAnnIds(imgIds=iid, iscrowd=False))
                bx = []
                for a in anns:
                    x, y, w, h = a["bbox"]
                    if w * sx >= 1.5 and h * sy >= 1.5:
                        bx.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
                if bx:
                    boxes_list.append(bx)
        res[f"{ds}_5shot_896"] = _eval_fcos_assignment_batch(boxes_list, (896, 896))
        print(f"[Part B {ds}_5shot] {res[f'{ds}_5shot_896']}", flush=True)

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=2)
    print(f"[Saved Part B] {out_json}", flush=True)


_FORK_CTX = {}


def _cocoeval_worker(item):
    hk, dets = item
    if _FORK_CTX["is_dota"]:
        dets = merge_dota_chip_dets_to_parents(
            dets, _FORK_CTX["chip_meta"], parent_max_dets=_FORK_CTX["max_dets"], nms_iou=0.45
        )
    m = run_cocoeval_detailed(
        _FORK_CTX["coco_gt"], dets, img_ids=_FORK_CTX["eval_img_ids"], max_dets=_FORK_CTX["max_dets"], compute_per_class=False
    )
    return hk, m


def _pool_eval(dets_by_key, coco_gt, eval_img_ids, max_dets, is_dota, chip_meta):
    _FORK_CTX["coco_gt"] = coco_gt
    _FORK_CTX["eval_img_ids"] = eval_img_ids
    _FORK_CTX["max_dets"] = max_dets
    _FORK_CTX["is_dota"] = is_dota
    _FORK_CTX["chip_meta"] = chip_meta
    tasks = list(dets_by_key.items())
    gc.collect()
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(4, max(1, len(tasks)))) as pool:
        return dict(pool.map(_cocoeval_worker, tasks))


def run_part_c(ds, variant, ckpt_path, out_json, eval_size=896, batch_size=6):
    device = "cuda:0"
    spec, coco_gt, cat_ids, eval_img_ids, is_dota, chip_meta, query_items = prepare_dataset_queries(ds)
    shots = [1, 5, 10]
    seeds = [42, 1234, 2023, 7, 99]

    dino = load_dino(device)
    sup_cache = {}
    for sh in shots:
        for seed in seeds:
            sup_cache[(sh, seed)], _ = load_coco_support(spec["sup_tmpl"].format(shot=sh, seed=seed), spec["sup_img_dir"])

    model, base_state, mcfg = load_specpro_ckpt(ckpt_path, device)
    tf_heads = []
    for sh in shots:
        for seed in seeds:
            p_dec, v_dec, _ = build_support_prototypes(
                model, dino, sup_cache[(sh, seed)], cat_ids, eval_size=eval_size, device=device, use_decontam=True
            )
            tf_heads.append((f"tf_{sh}s_s{seed}", p_dec, v_dec, {"dual_space_mode": "uniform_0.5"}))

    model_groups = [{"model": model, "use_decontam": True, "use_box_refine": True, "dual_space_mode": "uniform_0.5", "heads": tf_heads}]

    for seed in seeds:
        ft_m, ft_p, ft_v = sparse_safe_few_shot_adapt(
            base_state,
            dino,
            sup_cache[(5, seed)],
            cat_ids,
            eval_size=eval_size,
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
        model_groups.append(
            {
                "model": ft_m,
                "use_decontam": True,
                "use_box_refine": True,
                "dual_space_mode": "uniform_0.5",
                "heads": [(f"ft_5s_s{seed}", ft_p, ft_v)],
            }
        )

    dets_by_key, eff = evaluate_multi_models_streaming(
        dino,
        model_groups,
        query_items,
        cat_ids,
        eval_size=eval_size,
        batch_size=batch_size,
        per_level_top=300 if ds in ("aitod", "dota") else 220,
        max_dets=spec["max_dets"],
        device=device,
    )
    del model_groups, model
    gc.collect()
    torch.cuda.empty_cache()

    raw = _pool_eval(dets_by_key, coco_gt, eval_img_ids, spec["max_dets"], is_dota, chip_meta)
    del dets_by_key

    out = {
        "dataset": ds,
        "variant": variant,
        "ckpt": ckpt_path,
        "model_cfg": mcfg,
        "trainable_params": int(sum(p.numel() for p in SpecProNet(**mcfg).parameters() if p.requires_grad)),
        "efficiency": eff,
        "tf": {},
        "ft": {},
        "paired_vs_specpro_haar": {"tf": {}, "ft": {}},
    }
    for sh in shots:
        out["tf"][str(sh)] = summarize_runs_r3([{"seed": s, **raw[f"tf_{sh}s_s{s}"]} for s in seeds])
    out["ft"]["5"] = summarize_runs_r3([{"seed": s, **raw[f"ft_5s_s{s}"]} for s in seeds])

    # Load unified SpecPro-Haar reference if present for immediate paired deltas
    tf_ref_path = os.path.join(ROOT_DIR, "results", f"unified_tfabl_{ds}.json")
    ft_ref_path = os.path.join(ROOT_DIR, "results", f"unified_ft_{ds}.json")
    if os.path.exists(tf_ref_path):
        ref_tf = json.load(open(tf_ref_path))["raw"]
        for sh in shots:
            ref_runs = [{"seed": s, **ref_tf[f"tf_{sh}s_s{s}"]} for s in seeds if f"tf_{sh}s_s{s}" in ref_tf]
            if len(ref_runs) == len(seeds):
                out["paired_vs_specpro_haar"]["tf"][str(sh)] = paired_delta_r3(out["tf"][str(sh)]["runs"], ref_runs)
    if os.path.exists(ft_ref_path):
        ref_ft = json.load(open(ft_ref_path))["raw"]
        ref_runs = [{"seed": s, **ref_ft[f"ft_spa_5s_s{s}"]} for s in seeds if f"ft_spa_5s_s{s}" in ref_ft]
        if len(ref_runs) == len(seeds):
            out["paired_vs_specpro_haar"]["ft"]["5"] = paired_delta_r3(out["ft"]["5"]["runs"], ref_runs)

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved Part C {variant} {ds}] TF-5s={out['tf']['5']['mean']} FT-5s={out['ft']['5']['mean']}", flush=True)


def _build_fmap_support_protos(dino, anyup, sup_rec, cat_ids, fmap_kind, eval_size, device, use_decontam):
    """Build 5-shot support prototypes on Native L24 or AnyUp maps using identical LRD pooling."""
    cid2row = {cid: i for i, cid in enumerate(cat_ids)}
    C = len(cat_ids)
    per_c = [[] for _ in range(C)]
    per_r = [[] for _ in range(C)]
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)

    with torch.no_grad():
        for rgb, boxes, cids in sup_rec:
            if not boxes:
                continue
            H0, W0 = rgb.shape[:2]
            im_r = cv2.resize(rgb, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
            bx = torch.tensor(boxes, dtype=torch.float32, device=device)
            bx[:, [0, 2]] *= eval_size / float(W0)
            bx[:, [1, 3]] *= eval_size / float(H0)
            b_list = []
            c_rows = []
            for k, cid in enumerate(cids):
                if cid in cid2row:
                    b_list.append(bx[k])
                    c_rows.append(cid2row[cid])
            if not b_list:
                continue
            b_t = torch.stack(b_list, dim=0)
            img_t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            _, f24 = extract_dino_l12_l24(dino, img_t)
            if fmap_kind == "native":
                fmap = F.normalize(f24.float(), dim=1)
            else:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    au = anyup((img_t - mean) / std, f24, output_size=(eval_size // 4, eval_size // 4))
                fmap = F.normalize(au.float(), dim=1)
            vc, _, vr = extract_l24_routed_ring_batch(fmap, [b_t], (eval_size, eval_size), base_lam=0.45, ring_keep_ratio=0.60)
            for idx, r in enumerate(c_rows):
                per_c[r].append(vc[idx])
                per_r[r].append(vr[idx])

    p_mat = torch.zeros((C, 1024), device=device, dtype=torch.float32)
    valid = torch.zeros((C,), device=device, dtype=torch.bool)
    for r in range(C):
        if not per_r[r]:
            continue
        valid[r] = True
        mr = F.normalize(torch.stack(per_r[r], 0).mean(dim=0, keepdim=True), dim=1).squeeze(0)
        mc = F.normalize(torch.stack(per_c[r], 0).mean(dim=0, keepdim=True), dim=1).squeeze(0)
        if not use_decontam:
            p_mat[r] = mr
        elif len(per_c[r]) <= 2:
            p_mat[r] = F.normalize((0.60 * mc + 0.40 * mr).unsqueeze(0), dim=1).squeeze(0)
        else:
            p_mat[r] = mc
    return {"sem": p_mat, "l24": p_mat}, valid


def run_part_d(ds, out_json, eval_size=896, batch_size=6):
    device = "cuda:0"
    spec, coco_gt, cat_ids, eval_img_ids, is_dota, chip_meta, query_items = prepare_dataset_queries(ds)
    seeds = [42, 1234, 2023, 7, 99]

    dino = load_dino(device)
    sys.path.insert(0, os.path.join(ROOT_DIR, "third_party", "anyup"))
    from anyup.model import AnyUp

    anyup = AnyUp()
    anyup.load_state_dict(
        torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/anyup_paper.pth"), map_location="cpu", weights_only=True),
        strict=True,
    )
    anyup = anyup.to(device).eval()

    ckpt_path = os.path.join(ROOT_DIR, "checkpoints/specpro_haar_cxcywh_s2_best.pth")
    model, base_state, mcfg = load_specpro_ckpt(ckpt_path, device)

    sup_cache = {s: load_coco_support(spec["sup_tmpl"].format(shot=5, seed=s), spec["sup_img_dir"])[0] for s in seeds}

    # --- D1: 5-shot TF locked SpecPro-Haar proposals across Native / AnyUp / SpecPro (+/- LRD) ---
    tf_protos = {}
    for s in seeds:
        sup_rec = sup_cache[s]
        for fk in ("native", "anyup"):
            for use_lrd in (False, True):
                tag = f"{fk}_{'lrd' if use_lrd else 'nolrd'}_s{s}"
                tf_protos[tag] = _build_fmap_support_protos(dino, anyup, sup_rec, cat_ids, fk, eval_size, device, use_lrd)
        for use_lrd in (False, True):
            tag = f"specpro_{'lrd' if use_lrd else 'nolrd'}_s{s}"
            p_sp, v_sp, _ = build_support_prototypes(
                model, dino, sup_rec, cat_ids, eval_size=eval_size, device=device, use_decontam=use_lrd
            )
            tf_protos[tag] = (p_sp, v_sp)

    d1_dets = {k: [] for k in tf_protos}
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    per_lvl = 300 if ds in ("aitod", "dota") else 220
    pre_cap = 260 if ds in ("aitod", "dota") else 220

    with torch.no_grad():
        for i0 in range(0, len(query_items), batch_size):
            chunk = query_items[i0 : i0 + batch_size]
            imgs_t, meta = [], []
            for iid, fp, _ in chunk:
                im = cv2.imread(fp)
                im = np.zeros((eval_size, eval_size, 3), dtype=np.uint8) if im is None else im[:, :, ::-1]
                H0, W0 = im.shape[:2]
                im_r = cv2.resize(im, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
                imgs_t.append(torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float() / 255.0)
                meta.append((iid, H0, W0))
            b_img = torch.stack(imgs_t, 0).to(device, non_blocking=True)
            f12, f24 = extract_dino_l12_l24(dino, b_img)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                fpn_f, sem_maps, _, (objs, ctrs, regs) = model(b_img, f12, f24)
            p_boxes, p_scores = model.rpn_head.decode_proposals(
                objs, ctrs, regs, (eval_size, eval_size), per_level_top=per_lvl, min_size=3.0
            )
            cand_b, cand_s = [], []
            for b in range(len(meta)):
                pb, ps = p_boxes[b][:pre_cap], p_scores[b][:pre_cap]
                if len(pb) > 0:
                    k1 = nms(pb, ps, 0.65)
                    cand_b.append(pb[k1])
                    cand_s.append(ps[k1])
                else:
                    cand_b.append(pb)
                    cand_s.append(ps)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, _, _, all_fpn = model.extract_routed_roi_and_ring_batch(
                    fpn_f, sem_maps, cand_b, (eval_size, eval_size), base_lam=0.0
                )

            # Lock per-image refined proposals after NMS 0.62!
            locked_eval_b, locked_orig_b, locked_s = [], [], []
            off = 0
            for b, (iid, H0, W0) in enumerate(meta):
                n = len(cand_b[b])
                if n == 0:
                    locked_eval_b.append(torch.empty((0, 4), device=device))
                    locked_orig_b.append(torch.empty((0, 4), device=device))
                    locked_s.append(torch.empty((0,), device=device))
                    continue
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    rb = model.refine_boxes(cand_b[b], all_fpn[off : off + n], (eval_size, eval_size))
                rs = cand_s[b]
                off += n
                k2 = nms(rb, rs, 0.62)[:350]
                rb_k = rb[k2]
                rs_k = rs[k2]
                ro_k = rb_k.clone()
                ro_k[:, [0, 2]] *= W0 / float(eval_size)
                ro_k[:, [1, 3]] *= H0 / float(eval_size)
                locked_eval_b.append(rb_k)
                locked_orig_b.append(ro_k)
                locked_s.append(rs_k)

            # Extract features on the exact locked proposals for all 3 representations
            qc_sp, qb_sp, qr_sp, _ = model.extract_routed_roi_and_ring_batch(
                fpn_f, sem_maps, locked_eval_b, (eval_size, eval_size)
            )
            f24_n = F.normalize(f24.float(), dim=1)
            l24_c, l24_b, l24_r = extract_l24_routed_ring_batch(f24_n, locked_eval_b, (eval_size, eval_size))
            with torch.amp.autocast("cuda", dtype=torch.float16):
                fmap_any_list = []
                # Run AnyUp per-image and pool immediately to avoid multi-GiB attention softmax OOM
            im_norm = (b_img - mean) / std
            any_c_list, any_b_list, any_r_list = [], [], []
            for bi in range(len(meta)):
                if len(locked_eval_b[bi]) == 0:
                    continue
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    au_i = anyup(im_norm[bi : bi + 1], f24[bi : bi + 1], output_size=(eval_size // 4, eval_size // 4))
                fmap_any_i = F.normalize(au_i.float(), dim=1)
                ac_i, ab_i, ar_i = extract_l24_routed_ring_batch(
                    fmap_any_i, [locked_eval_b[bi]], (eval_size, eval_size)
                )
                any_c_list.append(ac_i)
                any_b_list.append(ab_i)
                any_r_list.append(ar_i)
                del au_i, fmap_any_i
            any_c = torch.cat(any_c_list, dim=0) if any_c_list else torch.empty((0, 1024), device=device)
            any_b = torch.cat(any_b_list, dim=0) if any_b_list else torch.empty((0, 1024), device=device)
            any_r = torch.cat(any_r_list, dim=0) if any_r_list else torch.empty((0, 1024), device=device)

            off = 0
            for b, (iid, _, _) in enumerate(meta):
                n = len(locked_eval_b[b])
                if n == 0:
                    continue
                s, e = off, off + n
                off = e
                be, bo, ps = locked_eval_b[b], locked_orig_b[b], locked_s[b]
                for seed in seeds:
                    for fk, c_f, r_f, b_f in (
                        ("native", l24_c, l24_r, l24_b),
                        ("anyup", any_c, any_r, any_b),
                    ):
                        for use_lrd in (False, True):
                            tag = f"{fk}_{'lrd' if use_lrd else 'nolrd'}_s{seed}"
                            pr, vm = tf_protos[tag]
                            arr = _score_single_image_proposals(
                                iid, bo, be, ps,
                                c_f[s:e], r_f[s:e], b_f[s:e],
                                c_f[s:e], r_f[s:e], b_f[s:e],
                                pr, vm, cat_ids,
                                logit_scale=18.0, ring_penalty=0.30 if use_lrd else 0.0,
                                max_dets=spec["max_dets"], use_decontam=use_lrd, dual_space_mode="l24_only",
                            )
                            if arr is not None:
                                d1_dets[tag].append(arr)
                    for use_lrd in (False, True):
                        tag = f"specpro_{'lrd' if use_lrd else 'nolrd'}_s{seed}"
                        pr, vm = tf_protos[tag]
                        arr = _score_single_image_proposals(
                            iid, bo, be, ps,
                            qc_sp[s:e], qr_sp[s:e], qb_sp[s:e],
                            l24_c[s:e], l24_r[s:e], l24_b[s:e],
                            pr, vm, cat_ids,
                            logit_scale=18.0, ring_penalty=0.30 if use_lrd else 0.0,
                            max_dets=spec["max_dets"], use_decontam=use_lrd, dual_space_mode="uniform_0.5",
                        )
                        if arr is not None:
                            d1_dets[tag].append(arr)

    d1_concat = {k: (np.concatenate(v, axis=0) if v else np.empty((0, 7), dtype=np.float32)) for k, v in d1_dets.items()}
    del d1_dets, anyup
    gc.collect()
    torch.cuda.empty_cache()
    d1_raw = _pool_eval(d1_concat, coco_gt, eval_img_ids, spec["max_dets"], is_dota, chip_meta)
    del d1_concat

    # --- D2: 5-shot FT locked adapted SpecPro-Haar proposals across sem_only / l24_only / uniform_0.5 ---
    ft_groups = []
    for s in seeds:
        ft_m, ft_p, ft_v = sparse_safe_few_shot_adapt(
            base_state,
            dino,
            sup_cache[s],
            cat_ids,
            eval_size=eval_size,
            steps=65,
            lr=6e-5,
            device=device,
            seed=s,
            use_sparse_safe=True,
            use_decontam=True,
            sparse_safe_mode="spa",
            model_cfg=mcfg,
            rpn_lr_mult_override=0.50,
            rpn_w_val_override=0.45,
        )
        ft_m.eval()
        ft_groups.append(
            {
                "model": ft_m,
                "use_decontam": True,
                "use_box_refine": True,
                "dual_space_mode": "uniform_0.5",
                "heads": [
                    (f"ft_sem_only_s{s}", ft_p, ft_v, {"dual_space_mode": "sem_only"}),
                    (f"ft_l24_only_s{s}", ft_p, ft_v, {"dual_space_mode": "l24_only"}),
                    (f"ft_uniform_s{s}", ft_p, ft_v, {"dual_space_mode": "uniform_0.5"}),
                ],
            }
        )
    d2_dets, _ = evaluate_multi_models_streaming(
        dino, ft_groups, query_items, cat_ids, eval_size=eval_size, batch_size=batch_size, per_level_top=per_lvl, max_dets=spec["max_dets"], device=device
    )
    del ft_groups, model
    gc.collect()
    torch.cuda.empty_cache()
    d2_raw = _pool_eval(d2_dets, coco_gt, eval_img_ids, spec["max_dets"], is_dota, chip_meta)
    del d2_dets

    out = {"dataset": ds, "d1_locked_tf_5s": {}, "d2_locked_ft_5s": {}, "paired_d1": {}, "paired_d2": {}}
    for k in ("native_nolrd", "native_lrd", "anyup_nolrd", "anyup_lrd", "specpro_nolrd", "specpro_lrd"):
        out["d1_locked_tf_5s"][k] = summarize_runs_r3([{"seed": s, **d1_raw[f"{k}_s{s}"]} for s in seeds])
    out["paired_d1"]["specpro_lrd_vs_anyup_lrd"] = paired_delta_r3(
        out["d1_locked_tf_5s"]["specpro_lrd"]["runs"], out["d1_locked_tf_5s"]["anyup_lrd"]["runs"]
    )
    out["paired_d1"]["specpro_nolrd_vs_anyup_nolrd"] = paired_delta_r3(
        out["d1_locked_tf_5s"]["specpro_nolrd"]["runs"], out["d1_locked_tf_5s"]["anyup_nolrd"]["runs"]
    )
    out["paired_d1"]["specpro_lrd_vs_native_lrd"] = paired_delta_r3(
        out["d1_locked_tf_5s"]["specpro_lrd"]["runs"], out["d1_locked_tf_5s"]["native_lrd"]["runs"]
    )

    for k in ("sem_only", "l24_only", "uniform"):
        out["d2_locked_ft_5s"][k] = summarize_runs_r3([{"seed": s, **d2_raw[f"ft_{k}_s{s}"]} for s in seeds])
    out["paired_d2"]["uniform_vs_l24_only"] = paired_delta_r3(
        out["d2_locked_ft_5s"]["uniform"]["runs"], out["d2_locked_ft_5s"]["l24_only"]["runs"]
    )
    out["paired_d2"]["uniform_vs_sem_only"] = paired_delta_r3(
        out["d2_locked_ft_5s"]["uniform"]["runs"], out["d2_locked_ft_5s"]["sem_only"]["runs"]
    )

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"[Saved Part D {ds}] D1: { {k: v['mean']['AP'] for k, v in out['d1_locked_tf_5s'].items()} } | "
        f"D2: { {k: v['mean']['AP'] for k, v in out['d2_locked_ft_5s'].items()} }",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, required=True, choices=["A", "B", "C", "D"])
    parser.add_argument("--dataset", type=str, default="dior", choices=["dior", "aitod", "dota"])
    parser.add_argument("--datasets", type=str, nargs="+", default=["dior", "aitod", "dota"])
    parser.add_argument("--variant", type=str, default="")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--eval-size", type=int, default=896)
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()

    if args.part == "A":
        run_part_a(args.datasets, args.out_json, eval_size=args.eval_size, batch_size=args.batch_size)
    elif args.part == "B":
        run_part_b(args.out_json)
    elif args.part == "C":
        run_part_c(args.dataset, args.variant, args.ckpt, args.out_json, eval_size=args.eval_size, batch_size=args.batch_size)
    elif args.part == "D":
        run_part_d(args.dataset, args.out_json, eval_size=args.eval_size, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
