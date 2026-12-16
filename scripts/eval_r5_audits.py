#!/usr/bin/env python3
"""
Round-5 verification audits on server 220 (zero model retraining):
  Part R5-A: Exact sorted source train_ids/val_ids SHA-256 & set overlaps across all 8 checkpoints,
             COCO non-crowd class counts on Haar's exact 4,500 train_ids,
             exact 3-event FCOS offline assignment coverage (including newly covered / lost / net gain)
             on Haar's exact 4,500 train_ids vs Set B 4,500, plus official DIOR split SHA-256 hashes.
  Part R5-B: Matched real-prototype single-head TF inference timing on DIOR 5,000 test images
             (eval_size=896, batch_size=6, sequential on cuda:0 with real DIOR seed-42 5-shot prototypes,
             identical GPU-to-CPU boundary returning (boxes, scores, labels) numpy arrays).
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools.coco import COCO
from torchvision.ops import batched_nms, nms

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(SCRIPT_DIR)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if os.path.join(ROOT_DIR, "src") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from eval_specpro_fsod import get_dataset_spec, load_coco_support, load_dino, run_cocoeval
from specpro_adapt import _score_single_image_proposals, build_support_prototypes, extract_l24_routed_ring_batch
from specpro_losses import extract_dino_l12_l24
from specpro_net import SpecProNet
from train_and_eval_modern_baselines import ViTSimpleFPNDetector


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_sorted_ids(ids):
    s = ",".join(str(int(x)) for x in sorted(ids))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def eval_3event_detailed(boxes_px_list, img_hw=(448, 448)):
    """Exact 3-event FCOS assignment audit tracking strict vs relaxed gain/loss."""
    H, W = img_hw
    strides = [4, 8, 16, 32]
    scale_ranges = [(0.0, 28.0), (20.0, 68.0), (52.0, 156.0), (120.0, 2000.0)]

    stats = defaultdict(int)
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
        gt_fb_cand = torch.zeros((M,), dtype=torch.bool)
        gt_fb_won = torch.zeros((M,), dtype=torch.bool)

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

            fb_mask_pts = torch.zeros_like(valid_sp)
            if lvl_i == 0:
                tiny_unmatched = (gt_sz <= hi) & (valid_sp.sum(dim=0) == 0)
                if tiny_unmatched.any():
                    d2 = (pts_x[:, None] - cx[None, :]) ** 2 + (pts_y[:, None] - cy[None, :]) ** 2
                    best_pt = d2[:, tiny_unmatched].argmin(dim=0)
                    cols = tiny_unmatched.nonzero(as_tuple=True)[0]
                    valid_sp[best_pt, cols] = True
                    fb_mask_pts[best_pt, cols] = True
                    gt_fb_cand[tiny_unmatched] = True

            cand_st = torch.where(valid_strict, areas[None, :], torch.full_like(valid_strict, 1e12, dtype=torch.float32))
            min_st, m_gt_st = cand_st.min(dim=1)
            pm_st = min_st < 1e11
            if pm_st.any():
                gt_cov_strict[m_gt_st[pm_st]] = True
                stats["strict_pos_pts"] += int(pm_st.sum().item())

            cand_sp = torch.where(valid_sp, areas[None, :], torch.full_like(valid_sp, 1e12, dtype=torch.float32))
            min_sp, m_gt_sp = cand_sp.min(dim=1)
            pm_sp = min_sp < 1e11
            if pm_sp.any():
                p_idx = pm_sp.nonzero(as_tuple=True)[0]
                g_idx = m_gt_sp[pm_sp]
                inside_flags = in_gt[p_idx, g_idx]
                fb_flags = fb_mask_pts[p_idx, g_idx]
                gt_cov_specpro[g_idx] = True
                gt_has_inbox[g_idx[inside_flags]] = True
                gt_has_oob[g_idx[~inside_flags]] = True
                gt_fb_won[g_idx[fb_flags]] = True
                stats["specpro_pos_pts"] += int(len(p_idx))
                stats["specpro_oob_pts"] += int((~inside_flags).sum().item())

        stats["total_gt"] += M
        stats["tiny_gt"] += int(is_tiny_lt16.sum().item())
        stats["gt_cov_strict"] += int(gt_cov_strict.sum().item())
        stats["gt_cov_specpro"] += int(gt_cov_specpro.sum().item())
        stats["gt_newly_cov"] += int((gt_cov_specpro & ~gt_cov_strict).sum().item())
        stats["gt_lost_comp"] += int((~gt_cov_specpro & gt_cov_strict).sum().item())

        stats["tiny_cov_strict"] += int((gt_cov_strict & is_tiny_lt16).sum().item())
        stats["tiny_cov_specpro"] += int((gt_cov_specpro & is_tiny_lt16).sum().item())
        stats["tiny_newly_cov"] += int((gt_cov_specpro & ~gt_cov_strict & is_tiny_lt16).sum().item())
        stats["tiny_lost_comp"] += int((~gt_cov_specpro & gt_cov_strict & is_tiny_lt16).sum().item())
        stats["tiny_any_oob"] += int((gt_has_oob & is_tiny_lt16).sum().item())
        stats["tiny_oob_only"] += int((gt_cov_specpro & ~gt_has_inbox & is_tiny_lt16).sum().item())
        stats["tiny_fb_trig"] += int((gt_fb_cand & is_tiny_lt16).sum().item())
        stats["tiny_fb_won"] += int((gt_fb_won & is_tiny_lt16).sum().item())

    t_gt = max(1, stats["total_gt"])
    t_ti = max(1, stats["tiny_gt"])
    return {
        **stats,
        "tiny_strict_pct": round(100.0 * stats["tiny_cov_strict"] / t_ti, 2),
        "tiny_specpro_pct": round(100.0 * stats["tiny_cov_specpro"] / t_ti, 2),
        "tiny_net_gain": stats["tiny_newly_cov"] - stats["tiny_lost_comp"],
        "tiny_any_oob_pct": round(100.0 * stats["tiny_any_oob"] / t_ti, 2),
        "tiny_oob_only_pct": round(100.0 * stats["tiny_oob_only"] / t_ti, 2),
        "all_strict_pct": round(100.0 * stats["gt_cov_strict"] / t_gt, 2),
        "all_specpro_pct": round(100.0 * stats["gt_cov_specpro"] / t_gt, 2),
    }


def build_img_boxes_for_ids(coco_val, img_ids, img_sz):
    bl = []
    for iid in img_ids:
        info = coco_val.loadImgs(iid)[0]
        sx, sy = img_sz / float(info["width"]), img_sz / float(info["height"])
        bx = []
        for a in coco_val.loadAnns(coco_val.getAnnIds(imgIds=iid, iscrowd=False)):
            x, y, w, h = a["bbox"]
            if w * sx >= 1.5 and h * sy >= 1.5:
                bx.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
        if bx:
            bl.append(bx)
    return bl


def run_part_a(out_path):
    data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "./data_root")
    coco_json = f"{data_prefix}/datasets/COCO2017_K/annotations/instances_val2017.json"
    coco_val = COCO(coco_json)

    all_5000 = sorted(coco_val.getImgIds())
    nonempty_4952 = [iid for iid in all_5000 if len(coco_val.getAnnIds(imgIds=iid, iscrowd=False)) > 0]

    # Reconstruct Set A (4,952 -> 4,500/452) and Set B (5,000 -> 4,500/500)
    ids_a = list(nonempty_4952)
    random.Random(42).shuffle(ids_a)
    set_a_train, set_a_val = ids_a[:4500], ids_a[4500:]

    ids_b = list(all_5000)
    random.Random(42).shuffle(ids_b)
    set_b_train, set_b_val = ids_b[:4500], ids_b[4500:]

    ckpt_names = [
        "specpro_haar_cxcywh_s2_best.pth",
        "specpro_rgbconv_cxcywh_s2_best.pth",
        "specpro_noanc_cxcywh_s2_best.pth",
        "specpro_unreganc_cxcywh_s2_best.pth",
        "specpro_s2_672_best.pth",
        "specpro_haar_static_cxcywh_s2_best.pth",
        "specpro_haar_nogram_cxcywh_s2_best.pth",
        "cdvito_coco4500.pth",
    ]
    ckpts = {}
    haar_tset = set(set_a_train)
    haar_vset = set(set_a_val)

    for name in ckpt_names:
        p = os.path.join(ROOT_DIR, "checkpoints", name)
        if not os.path.exists(p):
            ckpts[name] = {"exists": False}
            continue
        ck = torch.load(p, map_location="cpu", weights_only=False)
        tids = ck.get("train_ids")
        vids = ck.get("val_ids")
        rec = {
            "exists": True,
            "file_sha256_16": sha256_file(p)[:16],
            "epoch": ck.get("epoch"),
            "val_metrics": ck.get("val_metrics"),
            "model_cfg": ck.get("model_cfg"),
        }
        if tids is not None:
            tset = set(tids)
            vset = set(vids) if vids is not None else set()
            rec.update({
                "n_train": len(tids),
                "n_val": len(vids) if vids is not None else 0,
                "train_sha256": sha256_sorted_ids(tids),
                "train_sha256_16": sha256_sorted_ids(tids)[:16],
                "val_sha256_16": sha256_sorted_ids(vids)[:16] if vids else None,
                "internal_overlap": len(tset & vset),
                "matches_set_a_train_exact": sorted(tids) == sorted(set_a_train),
                "matches_set_b_train_exact": sorted(tids) == sorted(set_b_train),
                "inter_with_set_a_train": len(tset & haar_tset),
                "only_in_this_vs_set_a": len(tset - haar_tset),
                "only_in_set_a_vs_this": len(haar_tset - tset),
                "this_train_in_set_a_val": len(tset & haar_vset),
                "val_inter_with_set_a_val": len(vset & haar_vset),
            })
        ckpts[name] = rec

    # Non-crowd category counts in Haar's exact Set A 4,500 train_ids
    cat_map = {c["id"]: c["name"] for c in coco_val.loadCats(coco_val.getCatIds())}
    cat_counts_set_a = defaultdict(int)
    for iid in set_a_train:
        for a in coco_val.loadAnns(coco_val.getAnnIds(imgIds=iid, iscrowd=False)):
            cat_counts_set_a[cat_map[a["category_id"]]] += 1
    cat_counts_sorted = dict(sorted(cat_counts_set_a.items(), key=lambda kv: (-kv[1], kv[0])))

    # 3-event FCOS assignment on Set A vs Set B
    assign_audit = {}
    for set_label, id_list in [("set_a_haar", set_a_train), ("set_b_5000pool", set_b_train)]:
        for img_sz in (448, 672):
            bl = build_img_boxes_for_ids(coco_val, id_list, img_sz)
            assign_audit[f"{set_label}_{img_sz}"] = eval_3event_detailed(bl, (img_sz, img_sz))

    # Official DIOR & benchmark 5-shot seed-42 support file hashes
    support_hashes = {}
    for ds in ("dior", "aitod", "dota"):
        spec = get_dataset_spec(ds)
        p5 = spec["sup_tmpl"].format(shot=5, seed=42)
        if os.path.exists(p5):
            c = COCO(p5)
            support_hashes[f"{ds}_5shot_seed42"] = {
                "path": os.path.basename(p5),
                "sha256": sha256_file(p5),
                "n_images": len(c.getImgIds()),
                "n_anns": len(c.getAnnIds()),
            }
        if "official_5shot" in spec and os.path.exists(spec["official_5shot"]):
            po5 = spec["official_5shot"]
            co5 = COCO(po5)
            support_hashes[f"{ds}_official_5shot"] = {
                "path": po5,
                "sha256": sha256_file(po5),
                "n_images": len(co5.getImgIds()),
                "n_anns": len(co5.getAnnIds()),
            }
        if "official_10shot" in spec and os.path.exists(spec["official_10shot"]):
            po10 = spec["official_10shot"]
            co10 = COCO(po10)
            support_hashes[f"{ds}_official_10shot"] = {
                "path": po10,
                "sha256": sha256_file(po10),
                "n_images": len(co10.getImgIds()),
                "n_anns": len(co10.getAnnIds()),
            }

    out = {
        "coco_annotations_sha256_16": sha256_file(coco_json)[:16],
        "coco_total_imgs": len(all_5000),
        "coco_nonempty_noncrowd_imgs": len(nonempty_4952),
        "set_a_train_sha256": sha256_sorted_ids(set_a_train),
        "set_a_val_sha256": sha256_sorted_ids(set_a_val),
        "set_b_train_sha256": sha256_sorted_ids(set_b_train),
        "set_b_val_sha256": sha256_sorted_ids(set_b_val),
        "set_a_vs_set_b": {
            "train_inter": len(set(set_a_train) & set(set_b_train)),
            "only_set_a": len(set(set_a_train) - set(set_b_train)),
            "only_set_b": len(set(set_b_train) - set(set_a_train)),
            "set_b_train_in_set_a_val": len(set(set_b_train) & set(set_a_val)),
            "empty_in_only_set_b": len((set(set_b_train) - set(set_a_train)) - set(nonempty_4952)),
        },
        "checkpoints": ckpts,
        "set_a_coco_noncrowd_instances": {
            "total": sum(cat_counts_set_a.values()),
            "airplane": cat_counts_set_a.get("airplane", 0),
            "person": cat_counts_set_a.get("person", 0),
            "top20_and_all": cat_counts_sorted,
        },
        "assign_3event_audit": assign_audit,
        "support_file_hashes": support_hashes,
    }
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("[R5-A] Saved:", out_path)
    for k, v in ckpts.items():
        if v.get("exists") and "n_train" in v:
            print(
                f"  ckpt {k:36s} ep={v['epoch']} tr={v['n_train']} val={v['n_val']} "
                f"tr_sha={v['train_sha256_16']} inter_A={v['inter_with_set_a_train']}"
            )
    print("[R5-A] Set A tiny 448:", assign_audit["set_a_haar_448"])
    print("[R5-A] Set A tiny 672:", assign_audit["set_a_haar_672"])


def _load_dior_5000():
    spec = get_dataset_spec("dior")
    coco = COCO(spec["test_json"])
    cat_ids = sorted(coco.getCatIds())
    img_ids = sorted(coco.getImgIds())
    q_items = []
    for iid in img_ids:
        info = coco.loadImgs(iid)[0]
        q_items.append((iid, os.path.join(spec["test_img_dir"], info["file_name"]), (info["height"], info["width"])))
    sup_path = spec["sup_tmpl"].format(shot=5, seed=42)
    sup_rec, _ = load_coco_support(sup_path, spec["sup_img_dir"])
    return spec, coco, cat_ids, q_items, sup_rec, sha256_file(sup_path)


@torch.no_grad()
def _time_specpro_real(
    dino, spec, coco_gt, cat_ids, q_items, sup_rec, sup_sha,
    device="cuda:0", eval_size=896, batch_size=6, warmup_batches=30, dual_space_mode="uniform_0.5"
):
    ck = torch.load(os.path.join(ROOT_DIR, "checkpoints", "specpro_haar_cxcywh_s2_best.pth"), map_location="cpu", weights_only=False)
    mcfg = ck.get("model_cfg", {})
    model = SpecProNet(**mcfg).to(device).eval()
    model.load_state_dict(ck["model"], strict=True)
    protos, valid, _ = build_support_prototypes(
        model, dino, sup_rec, cat_ids, eval_size=eval_size, device=device, use_decontam=True
    )

    per_level_top = 220
    pre_cap = 220
    dets_count = 0
    cand_pre_nms_total = 0

    def _run_batch(chunk):
        imgs_t, meta = [], []
        t_io0 = time.time()
        for iid, fp, _ in chunk:
            im = cv2.imread(fp)
            im = np.zeros((eval_size, eval_size, 3), dtype=np.uint8) if im is None else im[:, :, ::-1]
            H0, W0 = im.shape[:2]
            im_r = cv2.resize(im, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
            imgs_t.append(torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float() / 255.0)
            meta.append((iid, H0, W0))
        cpu_batch = torch.stack(imgs_t, 0)
        t_io = time.time() - t_io0

        torch.cuda.synchronize(device)
        t0 = time.time()
        b_img = cpu_batch.to(device, non_blocking=False)
        f12, f24 = extract_dino_l12_l24(dino, b_img)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            fpn_feats, sem_maps, _, (objs, ctrs, regs) = model(b_img, f12, f24)
        prop_boxes, prop_scores = model.rpn_head.decode_proposals(
            objs, ctrs, regs, (eval_size, eval_size), per_level_top=per_level_top, min_size=3.0
        )
        prop_boxes_k, prop_scores_k = [], []
        for b in range(len(meta)):
            if len(prop_boxes[b]) == 0:
                prop_boxes_k.append(prop_boxes[b])
                prop_scores_k.append(prop_scores[b])
            else:
                kp = nms(prop_boxes[b], prop_scores[b], 0.65)[:pre_cap]
                prop_boxes_k.append(prop_boxes[b][kp])
                prop_scores_k.append(prop_scores[b][kp])
        prop_boxes, prop_scores = prop_boxes_k, prop_scores_k

        all_clean, all_bg, all_raw, all_fpn = model.extract_routed_roi_and_ring_batch(
            fpn_feats, sem_maps, prop_boxes, (eval_size, eval_size), base_lam=None, ring_keep_ratio=0.60, bg_mode="ring"
        )
        refined_list = []
        off = 0
        for b in range(len(meta)):
            n = len(prop_boxes[b])
            if n == 0:
                refined_list.append(prop_boxes[b])
                continue
            s, e = off, off + n
            off = e
            refined_list.append(model.refine_boxes(prop_boxes[b], all_fpn[s:e], (eval_size, eval_size)))
        l24_c_all, l24_b_all, l24_r_all = extract_l24_routed_ring_batch(
            f24, refined_list, (eval_size, eval_size), base_lam=0.45, ring_keep_ratio=0.60, bg_mode="ring"
        )
        torch.cuda.synchronize(device)
        t_pre = time.time() - t0

        out_arrays = []
        n_cand = 0
        off = 0
        for b, (iid, H0, W0) in enumerate(meta):
            n = len(prop_boxes[b])
            if n == 0:
                continue
            s, e = off, off + n
            off = e
            pb = refined_list[b]
            ps = prop_scores[b]
            keep = nms(pb, ps, 0.62)
            n_cand += int(len(keep))
            pb_eval = pb[keep]
            pb_orig = pb_eval.clone()
            pb_orig[:, [0, 2]] *= W0 / float(eval_size)
            pb_orig[:, [1, 3]] *= H0 / float(eval_size)
            arr = _score_single_image_proposals(
                iid, pb_orig, pb_eval, ps[keep],
                all_clean[s:e][keep], all_raw[s:e][keep], all_bg[s:e][keep],
                l24_c_all[s:e][keep], l24_r_all[s:e][keep], l24_b_all[s:e][keep],
                protos, valid, cat_ids,
                ring_penalty=0.30, max_dets=spec["max_dets"], use_decontam=True,
                dual_space_mode=dual_space_mode, device=device,
            )
            if len(arr) > 0:
                out_arrays.append(arr)
        torch.cuda.synchronize(device)
        t_gpu2cpu = time.time() - t0
        n_dets = sum(len(a) for a in out_arrays)
        return t_io, t_pre, t_gpu2cpu, n_cand, n_dets, out_arrays

    for wi in range(warmup_batches):
        _run_batch(q_items[wi * batch_size : (wi + 1) * batch_size])

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    sum_io = sum_pre = sum_gpu2cpu = 0.0
    dets_all = []
    for i0 in range(0, len(q_items), batch_size):
        t_io, t_pre, t_g2c, n_cand, n_dets, out_arrays = _run_batch(q_items[i0 : i0 + batch_size])
        sum_io += t_io
        sum_pre += t_pre
        sum_gpu2cpu += t_g2c
        cand_pre_nms_total += n_cand
        dets_count += n_dets
        dets_all.extend(out_arrays)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    n_img = len(q_items)
    wall_total = sum_io + sum_gpu2cpu
    det_arr = np.vstack(dets_all) if dets_all else np.empty((0, 7), dtype=np.float32)
    metrics = run_cocoeval(coco_gt, det_arr, max_dets=spec["max_dets"], compute_tiny=True)
    del model, protos, valid
    torch.cuda.empty_cache()
    return {
        "frames": n_img,
        "batch_size": batch_size,
        "eval_size": eval_size,
        "warmup_batches": warmup_batches,
        "real_prototypes": "dior_5shot_seed42",
        "support_sha256": sup_sha,
        "dual_space_mode": dual_space_mode,
        "score_thresh": 0.020,
        "metrics_seed42": metrics,
        "total_dets": int(len(det_arr)),
        "pre_score_sec": round(sum_pre, 2),
        "pre_score_fps": round(n_img / sum_pre, 2),
        "gpu_to_cpu_sec": round(sum_gpu2cpu, 2),
        "gpu_to_cpu_fps": round(n_img / sum_gpu2cpu, 2),
        "gpu_to_cpu_ms_per_img": round(1000.0 * sum_gpu2cpu / n_img, 2),
        "wall_with_io_sec": round(wall_total, 2),
        "wall_with_io_fps": round(n_img / wall_total, 2),
        "avg_post_rpn_nms_cands_per_img": round(cand_pre_nms_total / n_img, 2),
        "avg_kept_dets_per_img": round(dets_count / n_img, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "peak_vram_gib": round(peak_mb / 1024.0, 2),
    }


@torch.no_grad()
def _time_simplefpn_real(dino, spec, coco_gt, cat_ids, q_items, sup_rec, sup_sha, device="cuda:0", eval_size=896, batch_size=6, warmup_batches=30):
    base_sd = torch.load(os.path.join(ROOT_DIR, "checkpoints", "cdvito_coco4500.pth"), map_location="cpu", weights_only=False)["model"]
    model = ViTSimpleFPNDetector(dino_dim=1024, fpn_dim=256, proto_dim=256).to(device).eval()
    model.load_state_dict(base_sd, strict=True)

    cid2row = {c: i for i, c in enumerate(cat_ids)}
    C = len(cat_ids)
    per_s = [[] for _ in range(C)]
    per_l = [[] for _ in range(C)]
    for rgb, boxes, cids in sup_rec:
        if not boxes:
            continue
        H0, W0 = rgb.shape[:2]
        im_r = cv2.resize(rgb, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        f12, f24 = extract_dino_l12_l24(dino, t)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _, sm, _ = model((eval_size, eval_size), f12, f24)
        bt = torch.tensor(boxes, dtype=torch.float32, device=device)
        bt[:, [0, 2]] *= eval_size / float(W0)
        bt[:, [1, 3]] *= eval_size / float(H0)
        sv, lv = model.extract_roi_vecs(sm, f24, [bt], (eval_size, eval_size))
        for j, cid in enumerate(cids):
            r = cid2row[cid]
            per_s[r].append(sv[j])
            per_l[r].append(lv[j])
    P_s = torch.zeros((C, 256), device=device)
    P_l = torch.zeros((C, 1024), device=device)
    valid = torch.zeros((C,), dtype=torch.bool, device=device)
    for r in range(C):
        if per_s[r]:
            P_s[r] = F.normalize(torch.stack(per_s[r], 0).mean(0), dim=0)
            P_l[r] = F.normalize(torch.stack(per_l[r], 0).mean(0), dim=0)
            valid[r] = True

    per_lvl = 220
    dets_count = 0
    cand_pre_nms_total = 0

    def _run_batch(chunk):
        imgs_t, meta = [], []
        t_io0 = time.time()
        for iid, fp, _ in chunk:
            im = cv2.imread(fp)
            im = np.zeros((eval_size, eval_size, 3), dtype=np.uint8) if im is None else im[:, :, ::-1]
            H0, W0 = im.shape[:2]
            im_r = cv2.resize(im, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
            imgs_t.append(torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float() / 255.0)
            meta.append((iid, H0, W0))
        cpu_batch = torch.stack(imgs_t, 0)
        t_io = time.time() - t_io0

        torch.cuda.synchronize(device)
        t0 = time.time()
        b_img = cpu_batch.to(device, non_blocking=False)
        f12, f24 = extract_dino_l12_l24(dino, b_img)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            _, sm, (objs, ctrs, regs) = model((eval_size, eval_size), f12, f24)
        p_boxes, p_scores = model.rpn_head.decode_proposals(
            objs, ctrs, regs, (eval_size, eval_size), per_level_top=per_lvl, min_size=3.0
        )
        sv_all, lv_all = model.extract_roi_vecs(sm, f24, p_boxes, (eval_size, eval_size))
        torch.cuda.synchronize(device)
        t_pre = time.time() - t0

        out_arrays = []
        n_cand = 0
        off = 0
        for b, (iid, H0, W0) in enumerate(meta):
            n = len(p_boxes[b])
            if n == 0:
                continue
            s, e = off, off + n
            off = e
            n_cand += int(n)
            pb_o = p_boxes[b].clone()
            pb_o[:, [0, 2]] *= W0 / float(eval_size)
            pb_o[:, [1, 3]] *= H0 / float(eval_size)
            sim = 0.5 * torch.matmul(sv_all[s:e], P_s.t()) + 0.5 * torch.matmul(lv_all[s:e], P_l.t())
            if not valid.all():
                sim = sim.masked_fill(~valid[None, :], -1e4)
            probs = F.softmax(18.0 * sim, dim=1)
            fg_gate = 0.45 + 0.55 * torch.sigmoid(10.0 * (sim - 0.18))
            sc_mat = (p_scores[b][:, None] ** 0.5) * probs * fg_gate
            k_cls = min(3, C)
            ts, tr = torch.topk(sc_mat, k=k_cls, dim=1)
            cb = pb_o.unsqueeze(1).expand(-1, k_cls, 4).reshape(-1, 4)
            cs = ts.reshape(-1)
            cr = tr.reshape(-1)
            m_thr = cs > 0.015
            if m_thr.any():
                keep = batched_nms(cb[m_thr], cs[m_thr], cr[m_thr], 0.50)[: spec["max_dets"]]
                b_np = cb[m_thr][keep].cpu().numpy()
                s_np = cs[m_thr][keep].cpu().numpy()
                r_np = cr[m_thr][keep].cpu().numpy()
                c_np = np.array([cat_ids[int(r)] for r in r_np], dtype=np.float32)
                w_np = np.maximum(0.1, b_np[:, 2] - b_np[:, 0])
                h_np = np.maximum(0.1, b_np[:, 3] - b_np[:, 1])
                arr = np.column_stack(
                    [
                        np.full((len(keep),), float(iid), dtype=np.float32),
                        b_np[:, 0], b_np[:, 1], w_np, h_np, s_np, c_np,
                    ]
                ).astype(np.float32, copy=False)
                out_arrays.append(arr)
        torch.cuda.synchronize(device)
        t_gpu2cpu = time.time() - t0
        n_dets = sum(len(a) for a in out_arrays)
        return t_io, t_pre, t_gpu2cpu, n_cand, n_dets, out_arrays

    for wi in range(warmup_batches):
        _run_batch(q_items[wi * batch_size : (wi + 1) * batch_size])

    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    sum_io = sum_pre = sum_gpu2cpu = 0.0
    dets_all = []
    for i0 in range(0, len(q_items), batch_size):
        t_io, t_pre, t_g2c, n_cand, n_dets, out_arrays = _run_batch(q_items[i0 : i0 + batch_size])
        sum_io += t_io
        sum_pre += t_pre
        sum_gpu2cpu += t_g2c
        cand_pre_nms_total += n_cand
        dets_count += n_dets
        dets_all.extend(out_arrays)

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    n_img = len(q_items)
    wall_total = sum_io + sum_gpu2cpu
    det_arr = np.vstack(dets_all) if dets_all else np.empty((0, 7), dtype=np.float32)
    metrics = run_cocoeval(coco_gt, det_arr, max_dets=spec["max_dets"], compute_tiny=True)
    del model, P_s, P_l, valid
    torch.cuda.empty_cache()
    return {
        "frames": n_img,
        "batch_size": batch_size,
        "eval_size": eval_size,
        "warmup_batches": warmup_batches,
        "real_prototypes": "dior_5shot_seed42",
        "support_sha256": sup_sha,
        "dual_space_mode": "uniform_0.5_simplefpn",
        "score_thresh": 0.015,
        "metrics_seed42": metrics,
        "total_dets": int(len(det_arr)),
        "pre_score_sec": round(sum_pre, 2),
        "pre_score_fps": round(n_img / sum_pre, 2),
        "gpu_to_cpu_sec": round(sum_gpu2cpu, 2),
        "gpu_to_cpu_fps": round(n_img / sum_gpu2cpu, 2),
        "gpu_to_cpu_ms_per_img": round(1000.0 * sum_gpu2cpu / n_img, 2),
        "wall_with_io_sec": round(wall_total, 2),
        "wall_with_io_fps": round(n_img / wall_total, 2),
        "avg_rpn_cands_per_img": round(cand_pre_nms_total / n_img, 2),
        "avg_kept_dets_per_img": round(dets_count / n_img, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "peak_vram_gib": round(peak_mb / 1024.0, 2),
    }


def run_part_b(out_path, dual_space_mode="uniform_0.5"):
    device = "cuda:0"
    gpu_name = torch.cuda.get_device_name(device)
    spec, coco_gt, cat_ids, q_items, sup_rec, sup_sha = _load_dior_5000()
    dino = load_dino(device)

    sp_res = _time_specpro_real(
        dino, spec, coco_gt, cat_ids, q_items, sup_rec, sup_sha,
        device=device, dual_space_mode=dual_space_mode,
    )
    sf_res = _time_simplefpn_real(dino, spec, coco_gt, cat_ids, q_items, sup_rec, sup_sha, device=device)

    out = {
        "hardware": gpu_name,
        "protocol": f"Sequential cuda:0, DIOR val 5,000 images, eval_size=896, batch_size=6, single-head TF ({dual_space_mode}) with real seed-42 5-shot prototypes, identical GPU-to-CPU detection output boundary + simultaneous COCOeval",
        "specpro_tf_real_proto": sp_res,
        "simplefpn_tf_real_proto": sf_res,
    }
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[R6-B {dual_space_mode}] Saved:", out_path)
    print("[R6-B] SpecPro-TF:", sp_res)
    print("[R6-B] SimpleFPN-TF:", sf_res)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=["a", "b", "b_uniform", "both"], default="both")
    args = parser.parse_args()
    res_dir = os.path.join(ROOT_DIR, "results")
    if args.part in ("a", "both"):
        run_part_a(os.path.join(res_dir, "r5_source_id_audit.json"))
    if args.part in ("b", "both"):
        run_part_b(os.path.join(res_dir, "r5_real_proto_timing.json"), dual_space_mode="adaptive")
    if args.part == "b_uniform":
        run_part_b(os.path.join(res_dir, "r6_real_proto_uniform_timing.json"), dual_space_mode="uniform_0.5")


if __name__ == "__main__":
    main()
