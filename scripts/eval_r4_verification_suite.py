"""Round-4 Targeted Verification Suite for SpecPro-Net IEEE TPAMI Revision.

Parts:
  R4-A (protomask_dual): Locked-proposal 3-way dual-space evaluation (Sem-Only, L24-Only, Uniform-0.5)
       using the exact canonical Proto-Mask adaptation protocol (proto_only, adapt_rng_seed=42, K=5)
       so all three heads score the identical adapted proposals & features.
  R4-B (timing_audits):
       1. SimpleFPN-TF DIOR timing at both pre-scoring and unified post-scoring boundaries + peak VRAM.
       2. Exact 3-event FCOS out-of-box assignment audit (any_oob, oob_only, fallback_triggered).
       3. Checkpoint metadata verification (train_ids, val_ids, COCO total/annotated counts, train_loss=None/Static/NoGram).
       4. DOTA qualitative chip (and DIOR/AI-TOD scenes) exact filename and GT category distribution.
"""
import argparse
import copy
import gc
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools.coco import COCO
from torchvision.ops import batched_nms

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from specpro_losses import extract_dino_l12_l24
from specpro_adapt import evaluate_multi_models_streaming, sparse_safe_few_shot_adapt
from eval_specpro_fsod import get_dataset_spec, load_coco_support, load_dino
from eval_r3_discriminative_suite import (
    _pool_eval,
    load_specpro_ckpt,
    paired_delta_r3,
    prepare_dataset_queries,
    summarize_runs_r3,
)
from train_and_eval_modern_baselines import ViTSimpleFPNDetector


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_protomask_dualspace(ds, ckpt_path, out_json, eval_size=896, batch_size=6):
    device = "cuda:0"
    spec, coco_gt, cat_ids, eval_img_ids, is_dota, chip_meta, query_items = prepare_dataset_queries(ds)
    seeds = [42, 1234, 2023, 7, 99]

    dino = load_dino(device)
    _, base_state, mcfg = load_specpro_ckpt(ckpt_path, device)
    per_lvl = 300 if ds in ("aitod", "dota") else 220

    model_groups = []
    for seed in seeds:
        sup_rec, _ = load_coco_support(spec["sup_tmpl"].format(shot=5, seed=seed), spec["sup_img_dir"])
        # Exact canonical Proto-Mask protocol matching eval_final_unified.py (adapt_rng_seed=42)
        ft_m, ft_p, ft_v = sparse_safe_few_shot_adapt(
            copy.deepcopy(base_state),
            dino,
            sup_rec,
            cat_ids,
            eval_size=eval_size,
            steps=65,
            lr=6e-5,
            device=device,
            seed=42,
            use_sparse_safe=True,
            use_decontam=True,
            sparse_safe_mode="proto_only",
            model_cfg=mcfg,
            rpn_lr_mult_override=0.50,
            rpn_w_val_override=0.45,
        )
        ft_m.eval()
        model_groups.append(
            {
                "model": ft_m,
                "gate_mode": "learned",
                "use_decontam": True,
                "use_box_refine": True,
                "ring_keep_ratio": 0.60,
                "bg_mode": "ring",
                "dual_space_mode": "uniform_0.5",
                "heads": [
                    (f"pm_sem_s{seed}", ft_p, ft_v, {"dual_space_mode": "sem_only"}),
                    (f"pm_l24_s{seed}", ft_p, ft_v, {"dual_space_mode": "l24_only"}),
                    (f"pm_uni_s{seed}", ft_p, ft_v, {"dual_space_mode": "uniform_0.5"}),
                ],
            }
        )

    print(f"[R4-A Proto-Mask Dual {ds}] Streaming 5 adapted models (3 locked heads each)...", flush=True)
    dets_by_key, eff = evaluate_multi_models_streaming(
        dino,
        model_groups,
        query_items,
        cat_ids,
        eval_size=eval_size,
        batch_size=batch_size,
        per_level_top=per_lvl,
        max_dets=spec["max_dets"],
        device=device,
    )
    del model_groups
    gc.collect()
    torch.cuda.empty_cache()

    raw = _pool_eval(dets_by_key, coco_gt, eval_img_ids, spec["max_dets"], is_dota, chip_meta)
    del dets_by_key

    summary = {}
    for mode, pfx in (("sem_only", "pm_sem"), ("l24_only", "pm_l24"), ("uniform_0.5", "pm_uni")):
        runs = [{"seed": s, **raw[f"{pfx}_s{s}"]} for s in seeds]
        summary[mode] = summarize_runs_r3(runs)

    out = {
        "dataset": ds,
        "ckpt": os.path.abspath(ckpt_path),
        "ckpt_sha256": _sha256_file(ckpt_path),
        "protocol": {
            "sparse_safe_mode": "proto_only",
            "adapt_rng_seed": 42,
            "steps": 65,
            "lr": 6e-5,
            "rpn_lr_mult_override": 0.50,
            "rpn_w_val_override": 0.45,
        },
        "efficiency_multi": eff,
        "summary": summary,
        "paired": {
            "uniform_minus_sem": paired_delta_r3(summary["uniform_0.5"]["runs"], summary["sem_only"]["runs"]),
            "uniform_minus_l24": paired_delta_r3(summary["uniform_0.5"]["runs"], summary["l24_only"]["runs"]),
        },
    }
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"[Saved R4-A {ds}] Sem={summary['sem_only']['mean']['AP']:.2f}, "
        f"L24={summary['l24_only']['mean']['AP']:.2f}, Uni={summary['uniform_0.5']['mean']['AP']:.2f} "
        f"| Uni-Sem={out['paired']['uniform_minus_sem']['AP']['mean']:+.3f} "
        f"| Uni-L24={out['paired']['uniform_minus_l24']['AP']['mean']:+.3f}",
        flush=True,
    )


def _eval_3event_oob_batch(boxes_px_list, img_hw):
    """Exact 3-event FCOS assignment audit: any OOB positive, OOB-only, and P2 fallback triggered."""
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
        stats["gt_any_oob"] += int(gt_has_oob.sum().item())
        stats["gt_oob_only"] += int((gt_cov_specpro & ~gt_has_inbox).sum().item())
        stats["gt_fb_trig"] += int(gt_fb_cand.sum().item())
        stats["gt_fb_won"] += int(gt_fb_won.sum().item())

        stats["tiny_any_oob"] += int((gt_has_oob & is_tiny_lt16).sum().item())
        stats["tiny_oob_only"] += int((gt_cov_specpro & ~gt_has_inbox & is_tiny_lt16).sum().item())
        stats["tiny_fb_trig"] += int((gt_fb_cand & is_tiny_lt16).sum().item())
        stats["tiny_fb_won"] += int((gt_fb_won & is_tiny_lt16).sum().item())
        stats["tiny_strict_cov"] += int((gt_cov_strict & is_tiny_lt16).sum().item())
        stats["tiny_specpro_cov"] += int((gt_cov_specpro & is_tiny_lt16).sum().item())

    tot = max(stats["total_gt"], 1)
    tiny = max(stats["tiny_gt"], 1)
    pts = max(stats["specpro_pos_pts"], 1)
    return {
        "total_gt": stats["total_gt"],
        "tiny_gt_lt16": stats["tiny_gt"],
        "tiny_strict_cov_pct": round(100.0 * stats["tiny_strict_cov"] / tiny, 3),
        "tiny_specpro_cov_pct": round(100.0 * stats["tiny_specpro_cov"] / tiny, 3),
        "tiny_any_oob_cnt": stats["tiny_any_oob"],
        "tiny_any_oob_pct": round(100.0 * stats["tiny_any_oob"] / tiny, 3),
        "tiny_oob_only_cnt": stats["tiny_oob_only"],
        "tiny_oob_only_pct": round(100.0 * stats["tiny_oob_only"] / tiny, 3),
        "tiny_fallback_trig_cnt": stats["tiny_fb_trig"],
        "tiny_fallback_trig_pct": round(100.0 * stats["tiny_fb_trig"] / tiny, 3),
        "tiny_fallback_won_cnt": stats["tiny_fb_won"],
        "gt_oob_pts": stats["specpro_oob_pts"],
        "gt_specpro_pts": stats["specpro_pos_pts"],
        "oob_pts_pct": round(100.0 * stats["specpro_oob_pts"] / pts, 3),
    }


def run_timing_and_audits(out_json, eval_size=896, batch_size=6):
    device = "cuda:0"
    data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "./data_root")
    out = {}

    # 1. Unified-boundary timing of SimpleFPN-TF (DE-ViT-inspired) on DIOR 5,000 test images
    spec_dior = get_dataset_spec("dior")
    coco_dior = COCO(spec_dior["test_json"])
    cat_ids = sorted(coco_dior.getCatIds())
    C = len(cat_ids)
    img_ids = sorted(coco_dior.getImgIds())
    q_items = []
    for iid in img_ids:
        info = coco_dior.loadImgs(iid)[0]
        q_items.append((iid, os.path.join(spec_dior["test_img_dir"], info["file_name"]), (info["height"], info["width"])))

    dino = load_dino(device)
    cdv_ckpt = os.path.join(ROOT_DIR, "checkpoints", "cdvito_coco4500.pth")
    base_sd = torch.load(cdv_ckpt, map_location="cpu", weights_only=False)["model"]
    sfpn = ViTSimpleFPNDetector(dino_dim=1024, fpn_dim=256, proto_dim=256).to(device).eval()
    sfpn.load_state_dict(base_sd, strict=True)

    # Dummy normalized prototypes of exact shape (C, D) to time realistic matrix multiplication & NMS scoring
    P_s = F.normalize(torch.randn((C, 256), device=device), dim=1)
    P_l = F.normalize(torch.randn((C, 1024), device=device), dim=1)

    def _warmup_and_reset():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    # Warmup 3 batches
    with torch.no_grad():
        dummy = torch.rand((batch_size, 3, eval_size, eval_size), device=device)
        for _ in range(3):
            f12, f24 = extract_dino_l12_l24(dino, dummy)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, sm, (objs, ctrs, regs) = sfpn((eval_size, eval_size), f12, f24)
            pb, ps = sfpn.rpn_head.decode_proposals(objs, ctrs, regs, (eval_size, eval_size), per_level_top=220, min_size=3.0)
            sfpn.extract_roi_vecs(sm, f24, pb, (eval_size, eval_size))
        del dummy

    _warmup_and_reset()
    t_pre = 0.0
    t_full_gpu = 0.0
    per_lvl = 220

    with torch.no_grad():
        for i0 in range(0, len(q_items), batch_size):
            chunk = q_items[i0 : i0 + batch_size]
            imgs_t, meta = [], []
            for iid, fp, _ in chunk:
                im = cv2.imread(fp)
                im = np.zeros((eval_size, eval_size, 3), dtype=np.uint8) if im is None else im[:, :, ::-1]
                H0, W0 = im.shape[:2]
                im_r = cv2.resize(im, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
                imgs_t.append(torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float() / 255.0)
                meta.append((iid, H0, W0))
            b_img = torch.stack(imgs_t, 0).to(device)
            torch.cuda.synchronize(device)
            t0 = time.time()
            f12, f24 = extract_dino_l12_l24(dino, b_img)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _, sm, (objs, ctrs, regs) = sfpn((eval_size, eval_size), f12, f24)
            p_boxes, p_scores = sfpn.rpn_head.decode_proposals(
                objs, ctrs, regs, (eval_size, eval_size), per_level_top=per_lvl, min_size=3.0
            )
            sv_all, lv_all = sfpn.extract_roi_vecs(sm, f24, p_boxes, (eval_size, eval_size))
            torch.cuda.synchronize(device)
            t1 = time.time()
            t_pre += t1 - t0

            # Unified scoring boundary matching SpecPro-TF's single_model_sec (scoring + batched_nms to numpy)
            off = 0
            for b, (iid, H0, W0) in enumerate(meta):
                n = len(p_boxes[b])
                if n == 0:
                    continue
                s, e = off, off + n
                off = e
                pb_o = p_boxes[b].clone()
                pb_o[:, [0, 2]] *= W0 / float(eval_size)
                pb_o[:, [1, 3]] *= H0 / float(eval_size)
                sim = 0.5 * torch.matmul(sv_all[s:e], P_s.t()) + 0.5 * torch.matmul(lv_all[s:e], P_l.t())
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
                    keep = batched_nms(cb[m_thr], cs[m_thr], cr[m_thr], 0.50)[: spec_dior["max_dets"]]
                    _ = cb[m_thr][keep].cpu().numpy()
            torch.cuda.synchronize(device)
            t_full_gpu += time.time() - t0

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    out["simplefpn_tf_dior_timing"] = {
        "frames": len(q_items),
        "batch_size": batch_size,
        "pre_score_sec": round(t_pre, 2),
        "pre_score_fps": round(len(q_items) / max(t_pre, 1e-4), 2),
        "unified_boundary_sec": round(t_full_gpu, 2),
        "unified_boundary_fps": round(len(q_items) / max(t_full_gpu, 1e-4), 2),
        "unified_ms_per_frame": round(1000.0 * t_full_gpu / len(q_items), 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "peak_vram_gib": round(peak_vram_mb / 1024.0, 2),
    }
    del sfpn, dino
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Exact 3-event FCOS assignment coverage
    coco_val = COCO(f"{data_prefix}/datasets/COCO2017_K/annotations/instances_val2017.json")
    all_coco_ids = sorted(coco_val.getImgIds())
    rng = random.Random(42)
    rng.shuffle(all_coco_ids)
    train_ids_4500 = all_coco_ids[:4500]
    val_ids_500 = all_coco_ids[4500:]
    val_nonempty = [iid for iid in val_ids_500 if len(coco_val.loadAnns(coco_val.getAnnIds(imgIds=iid, iscrowd=False))) > 0]

    oob_3ev = {}
    for img_sz in (448, 672):
        bl = []
        for iid in train_ids_4500:
            info = coco_val.loadImgs(iid)[0]
            sx, sy = img_sz / float(info["width"]), img_sz / float(info["height"])
            bx = []
            for a in coco_val.loadAnns(coco_val.getAnnIds(imgIds=iid, iscrowd=False)):
                x, y, w, h = a["bbox"]
                if w * sx >= 1.5 and h * sy >= 1.5:
                    bx.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
            if bx:
                bl.append(bx)
        oob_3ev[f"coco4500_{img_sz}"] = _eval_3event_oob_batch(bl, (img_sz, img_sz))

    for ds in ("dior", "aitod", "dota"):
        spec = get_dataset_spec(ds)
        bl = []
        for seed in (42, 1234, 2023, 7, 99):
            csup = COCO(spec["sup_tmpl"].format(shot=5, seed=seed))
            for iid in sorted(csup.getImgIds()):
                info = csup.loadImgs(iid)[0]
                sx, sy = 896.0 / float(info["width"]), 896.0 / float(info["height"])
                bx = []
                for a in csup.loadAnns(csup.getAnnIds(imgIds=iid, iscrowd=False)):
                    x, y, w, h = a["bbox"]
                    if w * sx >= 1.5 and h * sy >= 1.5:
                        bx.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
                if bx:
                    bl.append(bx)
        oob_3ev[f"{ds}_5shot_896"] = _eval_3event_oob_batch(bl, (896, 896))
    out["assign_3event_audit"] = oob_3ev

    # 3. Checkpoint metadata verification
    ckpt_audits = {
        "coco_val2017_total_imgs": len(all_coco_ids),
        "coco_split_train_ids": len(train_ids_4500),
        "coco_split_val_ids_nominal": len(val_ids_500),
        "coco_split_val_ids_nonempty_gt": len(val_nonempty),
    }
    for ck_name in (
        "specpro_haar_cxcywh_s2_best.pth",
        "specpro_haar_static_cxcywh_s2_best.pth",
        "specpro_haar_nogram_cxcywh_s2_best.pth",
        "specpro_noanc_cxcywh_s2_best.pth",
        "specpro_rgbconv_cxcywh_s2_best.pth",
        "specpro_unreganc_cxcywh_s2_best.pth",
    ):
        p = os.path.join(ROOT_DIR, "checkpoints", ck_name)
        if os.path.exists(p):
            ck = torch.load(p, map_location="cpu", weights_only=False)
            tids = ck.get("train_ids", [])
            vids = ck.get("val_ids", [])
            ckpt_audits[ck_name] = {
                "sha256": _sha256_file(p),
                "epoch": ck.get("epoch"),
                "n_train_ids": len(tids),
                "n_val_ids": len(vids),
                "n_val_nonempty_gt": sum(1 for i in vids if len(coco_val.loadAnns(coco_val.getAnnIds(imgIds=i, iscrowd=False))) > 0),
                "overlap": len(set(tids) & set(vids)),
                "val_metrics": ck.get("val_metrics"),
                "model_cfg": ck.get("model_cfg"),
            }
    out["checkpoint_audits"] = ckpt_audits

    # 4. Exact Qualitative Scene Categories (Fig 7)
    qual_scenes = {}
    for ds in ("dior", "aitod", "dota"):
        spec = get_dataset_spec(ds)
        coco = COCO(spec["test_json"])
        cats = {c["id"]: c["name"] for c in coco.loadCats(coco.getCatIds())}
        if ds == "dota":
            chips = json.load(open(spec["chips_json"]))["chips"]
            best_c, best_cids, best_cnt = None, None, -1
            for c in chips[:400]:
                pid = c["parent_id"]
                ox, oy, cw, ch = c["x"], c["y"], c["width"], c["height"]
                anns = coco.loadAnns(coco.getAnnIds(imgIds=pid, iscrowd=False))
                c_boxes, c_ids = [], []
                small_c = 0
                for a in anns:
                    x, y, w, h = a["bbox"]
                    cx1, cy1 = max(0.0, x - ox), max(0.0, y - oy)
                    cx2, cy2 = min(float(cw), x + w - ox), min(float(ch), y + h - oy)
                    if (cx2 - cx1) >= 4.0 and (cy2 - cy1) >= 4.0:
                        c_boxes.append([cx1, cy1, cx2, cy2])
                        c_ids.append(a["category_id"])
                        if (cx2 - cx1) * (cy2 - cy1) <= 32 * 32:
                            small_c += 1
                if 15 <= len(c_boxes) <= 55 and small_c > best_cnt:
                    p = c["image_path"]
                    if not os.path.exists(p):
                        p = os.path.join(f"{data_prefix}/datasets/DOTA-v1.0/chips_1024_gap200/val", os.path.basename(p))
                    if os.path.exists(p):
                        best_cnt = small_c
                        best_c = (p, c)
                        best_cids = c_ids
            cnt = Counter(cats[cid] for cid in best_cids)
            qual_scenes["dota"] = {
                "chip_file": os.path.basename(best_c[0]),
                "parent_id": best_c[1]["parent_id"],
                "total_gt": len(best_cids),
                "category_counts": dict(cnt),
            }
        else:
            best_iid, best_cnt = None, -1
            for iid in sorted(coco.getImgIds())[:250]:
                anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False))
                small_c = sum(1 for a in anns if a["bbox"][2] * a["bbox"][3] <= 24 * 24)
                if 6 <= len(anns) <= 45 and small_c > best_cnt:
                    best_cnt = small_c
                    best_iid = iid
            anns = coco.loadAnns(coco.getAnnIds(imgIds=best_iid, iscrowd=False))
            cnt = Counter(cats[a["category_id"]] for a in anns)
            qual_scenes[ds] = {
                "file_name": coco.loadImgs(best_iid)[0]["file_name"],
                "image_id": best_iid,
                "total_gt": len(anns),
                "category_counts": dict(cnt),
            }
    out["qualitative_scenes"] = qual_scenes

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved R4-B Timing & Audits] {out_json}", flush=True)
    print(json.dumps(out, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["protomask_dual", "timing_audits"])
    parser.add_argument("--dataset", type=str, default="dior", choices=["dior", "aitod", "dota"])
    parser.add_argument("--ckpt", type=str, default=os.path.join(ROOT_DIR, "checkpoints", "specpro_haar_cxcywh_s2_best.pth"))
    parser.add_argument("--out-json", type=str, required=True)
    parser.add_argument("--eval-size", type=int, default=896)
    parser.add_argument("--batch-size", type=int, default=6)
    args = parser.parse_args()

    if args.mode == "protomask_dual":
        run_protomask_dualspace(args.dataset, args.ckpt, args.out_json, eval_size=args.eval_size, batch_size=args.batch_size)
    else:
        run_timing_and_audits(args.out_json, eval_size=args.eval_size, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
