"""Strictly controlled single-variable diagnostics:
1. Single-variable ring decontamination (fixed image split, fixed feature map, fixed Ellip core pooling;
   vary ONLY background estimator: none, global_mean, ring_q100, ring_q80, ring_q60, ring_q40),
   stratified by true GT neighbor ring occupancy epsilon_gt and object scale!
2. Empirical AnyUp sub-patch dispersion audit (foreground-to-ring cosine & inter-class margin on tiny vs large).
3. Target-domain cosine geometry preservation (Spearman & Pearson correlation vs native DINOv2-L24) across anchor variants.
"""
import argparse
import gc
import json
import os
import random
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pycocotools.coco import COCO
from torchvision.ops import roi_align

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from specpro_net import SpecProNet
from specpro_losses import extract_dino_l12_l24
from eval_specpro_fsod import get_dataset_spec, load_dino


def compute_auroc(pos_scores, neg_scores):
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Mann-Whitney U via ranks
    all_s = np.concatenate([pos, neg])
    order = np.argsort(all_s)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1, dtype=np.float64)
    # Tie handling
    _, inv, cnts = np.unique(all_s, return_inverse=True, return_counts=True)
    if (cnts > 1).any():
        sum_r = np.bincount(inv, weights=ranks)
        avg_r = sum_r / cnts
        ranks = avg_r[inv]
    n1, n2 = len(pos), len(neg)
    u = ranks[:n1].sum() - n1 * (n1 + 1) / 2.0
    return float(u / (n1 * n2))


def compute_spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float((rx @ ry) / denom) if denom > 1e-12 else 0.0


def compute_pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean()
    y = y - y.mean()
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    return float((x @ y) / denom) if denom > 1e-12 else 0.0


def compute_gt_ring_neighbor_occupancy(boxes_xyxy, img_hw):
    """Exact fraction of outer ring annulus (2.6x box minus 1.0x core, floor 20px) occupied by OTHER GT boxes."""
    H, W = img_hw
    N = len(boxes_xyxy)
    if N <= 1:
        return np.zeros((N,), dtype=np.float32)
    b = np.asarray(boxes_xyxy, dtype=np.float32)
    occ = np.zeros((N,), dtype=np.float32)
    for i in range(N):
        x1, y1, x2, y2 = b[i]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        rw, rh = max(2.6 * bw, 20.0), max(2.6 * bh, 20.0)
        rx1, ry1 = max(0.0, cx - 0.5 * rw), max(0.0, cy - 0.5 * rh)
        rx2, ry2 = min(float(W), cx + 0.5 * rw), min(float(H), cy + 0.5 * rh)
        # Sample 11x11 ring grid excluding central 5x5 core (exact match to LRD-Proto geometry)
        xs = np.linspace(rx1, rx2, 11)
        ys = np.linspace(ry1, ry2, 11)
        gx, gy = np.meshgrid(xs, ys)
        mask = np.ones((11, 11), dtype=bool)
        mask[3:8, 3:8] = False
        px = gx[mask]  # [96]
        py = gy[mask]  # [96]
        # Check if each ring point falls inside any OTHER GT box j != i
        others = np.delete(b, i, axis=0)  # [N-1, 4]
        in_other = (
            (px[:, None] >= others[None, :, 0])
            & (px[:, None] <= others[None, :, 2])
            & (py[:, None] >= others[None, :, 1])
            & (py[:, None] <= others[None, :, 3])
        ).any(axis=1)
        occ[i] = float(in_other.mean())
    return occ


def extract_ring_coords_and_tokens(fmap, boxes_xyxy, img_hw):
    """Extract aligned 7x7 core, 96 outer-ring tokens, and GT-occupancy mask in eval-image coordinates.

    Pixel alignment uses PyTorch torchvision.ops.roi_align(..., aligned=True) conventions:
    for box edges [x1, y1, x2, y2] in image coordinates, cell (iy, ix) of the 11x11 grid
    samples at x = x1 + (ix + 0.5) * (x2 - x1) / 11, y = y1 + (iy + 0.5) * (y2 - y1) / 11.
    """
    H, W = img_hw
    device = fmap.device
    _, D, Hf, Wf = fmap.shape
    N = len(boxes_xyxy)
    if N == 0:
        empty = torch.empty((0, D), device=device)
        empty_r = torch.empty((0, 96, D), device=device)
        empty_m = torch.empty((0, 96), dtype=torch.bool, device=device)
        return empty, empty_r, empty_m

    sx, sy = Wf / float(W), Hf / float(H)
    b_t = torch.tensor(boxes_xyxy, dtype=torch.float32, device=device)
    bf = b_t.clone()
    bf[:, [0, 2]] *= sx
    bf[:, [1, 3]] *= sy
    bf[:, 2] = torch.maximum(bf[:, 2], bf[:, 0] + 1e-3)
    bf[:, 3] = torch.maximum(bf[:, 3], bf[:, 1] + 1e-3)
    rois = torch.cat([torch.zeros((N, 1), device=device), bf], dim=1)

    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, 7, device=device),
        torch.linspace(-1, 1, 7, device=device),
        indexing="ij",
    )
    w_ell = torch.exp(-2.0 * (xx**2 + yy**2))
    w_ell = (w_ell / w_ell.sum()).view(1, 1, 7, 7)

    sp = roi_align(fmap, rois, output_size=(7, 7), spatial_scale=1.0, aligned=True)
    fg_raw = F.normalize((sp * w_ell).sum(dim=(2, 3)), dim=1)

    cx = 0.5 * (b_t[:, 0] + b_t[:, 2])
    cy = 0.5 * (b_t[:, 1] + b_t[:, 3])
    bw = (b_t[:, 2] - b_t[:, 0]).clamp(min=1.0)
    bh = (b_t[:, 3] - b_t[:, 1]).clamp(min=1.0)
    rw = torch.clamp(bw * 2.6, min=20.0)
    rh = torch.clamp(bh * 2.6, min=20.0)
    rb_img = torch.stack(
        [
            torch.clamp(cx - 0.5 * rw, min=0.0),
            torch.clamp(cy - 0.5 * rh, min=0.0),
            torch.clamp(cx + 0.5 * rw, max=float(W)),
            torch.clamp(cy + 0.5 * rh, max=float(H)),
        ],
        dim=1,
    )
    rb_img[:, 2] = torch.maximum(rb_img[:, 2], rb_img[:, 0] + 1e-2 / max(sx, 1e-6))
    rb_img[:, 3] = torch.maximum(rb_img[:, 3], rb_img[:, 1] + 1e-2 / max(sy, 1e-6))

    rb = rb_img.clone()
    rb[:, [0, 2]] *= sx
    rb[:, [1, 3]] *= sy
    r_rois = torch.cat([torch.zeros((N, 1), device=device), rb], dim=1)
    rp = roi_align(fmap, r_rois, output_size=(11, 11), spatial_scale=1.0, aligned=True)

    mask = torch.ones((11, 11), device=device, dtype=torch.bool)
    mask[3:8, 3:8] = False
    rtoks = F.normalize(rp[:, :, mask].permute(0, 2, 1), dim=2)  # [N, 96, D]

    # Exact eval-image center coordinates matching roi_align(..., aligned=True)
    grid_y, grid_x = torch.meshgrid(
        torch.arange(11, device=device, dtype=torch.float32) + 0.5,
        torch.arange(11, device=device, dtype=torch.float32) + 0.5,
        indexing="ij",
    )
    gx_flat = grid_x[mask].view(1, 96) / 11.0
    gy_flat = grid_y[mask].view(1, 96) / 11.0
    px = rb_img[:, 0:1] + gx_flat * (rb_img[:, 2:3] - rb_img[:, 0:1])  # [N, 96]
    py = rb_img[:, 1:2] + gy_flat * (rb_img[:, 3:4] - rb_img[:, 1:2])  # [N, 96]

    # Mark token as GT-occupied if its center lies inside any GT box expanded by 1px
    b_exp = b_t.clone()
    b_exp[:, 0] -= 1.0
    b_exp[:, 1] -= 1.0
    b_exp[:, 2] += 1.0
    b_exp[:, 3] += 1.0
    in_gt = (
        (px.unsqueeze(2) >= b_exp[:, 0].view(1, 1, N))
        & (px.unsqueeze(2) <= b_exp[:, 2].view(1, 1, N))
        & (py.unsqueeze(2) >= b_exp[:, 1].view(1, 1, N))
        & (py.unsqueeze(2) <= b_exp[:, 3].view(1, 1, N))
    ).any(dim=2)  # [N, 96] bool
    return fg_raw, rtoks, in_gt


def extract_ellip_and_bg(fmap, boxes_xyxy, img_hw, bg_estimator="none", lam=0.50):
    """Single-variable extractor: fixed Ellip 7x7 core pooling, vary ONLY background estimator."""
    H, W = img_hw
    device = fmap.device
    _, D, _, _ = fmap.shape
    N = len(boxes_xyxy)
    if N == 0:
        empty = torch.empty((0, D), device=device)
        return empty, empty, empty

    fg_raw, rtoks, in_gt = extract_ring_coords_and_tokens(fmap, boxes_xyxy, img_hw)

    if bg_estimator == "none":
        return fg_raw, torch.zeros_like(fg_raw), fg_raw
    elif bg_estimator == "global_mean":
        bg = F.normalize(fmap.mean(dim=(2, 3)), dim=1).expand(N, -1)
    elif bg_estimator == "gt_clean":
        clean_mask = (~in_gt).float().unsqueeze(2)  # [N, 96, 1]
        clean_sum = (rtoks * clean_mask).sum(dim=1)
        has_clean = clean_mask.sum(dim=1) > 0.5
        bg = torch.where(has_clean, F.normalize(clean_sum, dim=1), torch.zeros_like(fg_raw))
    else:
        q = float(bg_estimator.split("q")[1]) / 100.0
        if q >= 0.999:
            bg = F.normalize(rtoks.mean(dim=1), dim=1)
        else:
            sims = torch.bmm(rtoks, fg_raw.unsqueeze(2)).squeeze(2)
            k_keep = max(1, int(round(q * sims.shape[1])))
            _, idx = torch.topk(sims, k=k_keep, dim=1, largest=False)
            btoks = torch.gather(rtoks, 1, idx.unsqueeze(2).expand(-1, -1, D))
            bg = F.normalize(btoks.mean(dim=1), dim=1)

    sim_fb = (fg_raw * bg).sum(dim=1, keepdim=True)
    fg_clean = F.normalize(fg_raw - lam * sim_fb * bg, dim=1)
    return fg_clean, bg, fg_raw


def evaluate_5shot_roi_metrics(feats_np, bg_eval_np, labels_np, scales_np, occ_np, n_trials=10, shot=5):
    """Evaluate 5-shot prototype RoI accuracy, cosine margin, and FG-vs-BG AUROC across strata."""
    rng = np.random.RandomState(42)
    cats = np.unique(labels_np)
    # Build class prototypes over n_trials random K-shot draws
    acc_all = []
    auroc_all = []
    acc_by_scale = defaultdict(list)
    acc_by_occ = defaultdict(list)
    margin_by_scale = defaultdict(list)
    auroc_by_scale = defaultdict(list)
    auroc_by_occ = defaultdict(list)

    for tr in range(n_trials):
        sup_idx = []
        valid_cats = []
        for c in cats:
            c_idx = np.where(labels_np == c)[0]
            if len(c_idx) <= shot:
                continue
            pick = rng.choice(c_idx, size=shot, replace=False)
            sup_idx.extend(pick.tolist())
            valid_cats.append(c)
        if len(valid_cats) < 2:
            continue
        sup_set = set(sup_idx)
        q_idx = np.array([i for i in range(len(labels_np)) if i not in sup_set and labels_np[i] in valid_cats])
        if len(q_idx) == 0:
            continue

        c2r = {c: r for r, c in enumerate(valid_cats)}
        P = np.zeros((len(valid_cats), feats_np.shape[1]), dtype=np.float32)
        for c in valid_cats:
            c_picks = [i for i in sup_idx if labels_np[i] == c]
            v = feats_np[c_picks].mean(axis=0)
            P[c2r[c]] = v / max(np.linalg.norm(v), 1e-8)

        qf = feats_np[q_idx]
        qbg = bg_eval_np[q_idx]
        ql = np.array([c2r[labels_np[i]] for i in q_idx])
        qs = scales_np[q_idx]
        qo = occ_np[q_idx]

        sims = qf @ P.T  # [Q, C]
        preds = sims.argmax(axis=1)
        correct = (preds == ql).astype(np.float32)
        acc_all.append(float(correct.mean() * 100.0))

        # Cosine margin: true class sim minus best wrong class sim
        true_s = sims[np.arange(len(q_idx)), ql]
        sims_other = sims.copy()
        sims_other[np.arange(len(q_idx)), ql] = -1e9
        best_wrong = sims_other.max(axis=1)
        margins = true_s - best_wrong

        # FG vs BG prototype affinity AUROC (compare true-class similarity of FG vs clean outer background)
        bg_sims = (qbg @ P.T)[np.arange(len(q_idx)), ql]
        if len(q_idx) >= 10:
            auroc_all.append(compute_auroc(true_s, bg_sims))

        scale_bins = [
            ("tiny(<16)", qs < 16.0),
            ("small(16-32)", (qs >= 16.0) & (qs < 32.0)),
            ("med_large(>=32)", qs >= 32.0),
        ]
        for sname, m in scale_bins:
            if m.sum() >= 10:
                acc_by_scale[sname].append(float(correct[m].mean() * 100.0))
                margin_by_scale[sname].append(float(margins[m].mean()))
                auroc_by_scale[sname].append(compute_auroc(true_s[m], bg_sims[m]))

        occ_bins = [
            ("isolated(eps=0)", qo < 0.01),
            ("moderate(0<eps<=0.25)", (qo >= 0.01) & (qo <= 0.25)),
            ("dense(eps>0.25)", qo > 0.25),
        ]
        for oname, m in occ_bins:
            if m.sum() >= 10:
                acc_by_occ[oname].append(float(correct[m].mean() * 100.0))
                auroc_by_occ[oname].append(compute_auroc(true_s[m], bg_sims[m]))

    return {
        "acc5_all": round(float(np.mean(acc_all)), 2) if acc_all else 0.0,
        "auroc_all": round(float(np.mean(auroc_all)), 4) if auroc_all else 0.0,
        "by_scale": {
            k: {
                "acc5": round(float(np.mean(acc_by_scale[k])), 2),
                "margin": round(float(np.mean(margin_by_scale[k])), 4),
                "auroc": round(float(np.mean(auroc_by_scale[k])), 4),
            }
            for k in acc_by_scale
        },
        "by_occupancy": {
            k: {
                "acc5": round(float(np.mean(acc_by_occ[k])), 2),
                "auroc": round(float(np.mean(auroc_by_occ[k])), 4),
            }
            for k in acc_by_occ
        },
    }


def load_anyup(device):
    sys.path.insert(0, os.path.join(ROOT_DIR, "third_party", "anyup"))
    from anyup.model import AnyUp
    upsampler = AnyUp()
    p = os.path.expanduser("~/.cache/torch/hub/checkpoints/anyup_paper.pth")
    sd = torch.load(p, map_location="cpu", weights_only=True)
    upsampler.load_state_dict(sd, strict=True)
    return upsampler.to(device).eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-imgs", type=int, default=200)
    parser.add_argument("--eval-size", type=int, default=896)
    parser.add_argument("--specpro-ckpt", type=str, required=True)
    parser.add_argument("--anchor-ckpts", type=str, nargs="*", default=[])
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    device = "cuda:0"
    dino = load_dino(device)
    anyup = load_anyup(device)

    ck = torch.load(args.specpro_ckpt, map_location="cpu", weights_only=False)
    mcfg = ck.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
    spec_model = SpecProNet(**mcfg).to(device).eval()
    spec_model.load_state_dict(ck["model"], strict=True)

    estimators = ["none", "global_mean", "ring_q100", "ring_q80", "ring_q60", "ring_q40"]
    out = {
        "args": vars(args),
        "controlled_ring": {},
        "gt_clean": {
            "coord_note": "Pixel-center coordinates in eval_size matching roi_align(aligned=True): x = rb_x1 + (ix+0.5)*rb_w/11; occupied iff inside any GT box expanded by 1px."
        },
        "anyup_dispersion": {},
        "anchor_geometry": {},
    }

    for ds in ("dior", "aitod"):
        spec = get_dataset_spec(ds)
        coco = COCO(spec["test_json"])
        all_ids = sorted(coco.getImgIds())
        rng = random.Random(42)
        rng.shuffle(all_ids)
        sel_ids = all_ids[: args.max_imgs]

        # Fixed sample collection across all representations
        records = []
        for iid in sel_ids:
            info = coco.loadImgs(iid)[0]
            im = cv2.imread(os.path.join(spec["test_img_dir"], info["file_name"]))
            if im is None:
                continue
            im = im[:, :, ::-1]
            H0, W0 = im.shape[:2]
            anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False))
            boxes, cids = [], []
            for a in anns:
                x, y, w, h = a["bbox"]
                if w >= 2.0 and h >= 2.0:
                    boxes.append([x * args.eval_size / W0, y * args.eval_size / H0, (x + w) * args.eval_size / W0, (y + h) * args.eval_size / H0])
                    cids.append(a["category_id"])
            if not boxes:
                continue
            im_r = cv2.resize(im, (args.eval_size, args.eval_size), interpolation=cv2.INTER_LINEAR)
            occ = compute_gt_ring_neighbor_occupancy(boxes, (args.eval_size, args.eval_size))
            scales = np.array([np.sqrt(max(1.0, (b[2] - b[0]) * (b[3] - b[1]))) for b in boxes], dtype=np.float32)
            records.append((im_r, np.array(boxes, dtype=np.float32), np.array(cids, dtype=np.int64), scales, occ))

        # 1. Single-variable controlled ring test on BOTH Native DINOv2-L24 AND SpecPro-Net P2 SemMap
        out["controlled_ring"][ds] = {}
        anyup_fg_ring_cos = {"native_tiny": [], "anyup_tiny": [], "native_large": [], "anyup_large": []}
        anyup_feats_list, nat_feats_list, spec_feats_list = [], [], []
        all_labels, all_scales, all_occ = [], [], []

        rep_stores = {
            "native_l24": {est: ([], []) for est in estimators},
            "anyup_s4": {est: ([], []) for est in estimators},
            "specpro_p2": {est: ([], []) for est in estimators},
        }
        gtclean_bgs = {"native_l24": [], "anyup_s4": [], "specpro_p2": []}
        gtclean_valid_list = []
        sp_rtoks_list, sp_fgraw_list, sp_ingt_list = [], [], []

        with torch.no_grad():
            for im_r, boxes, cids, scales, occ in records:
                t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                f12, f24 = extract_dino_l12_l24(dino, t)
                f24_n = F.normalize(f24.float(), dim=1)

                # AnyUp upsampled stride-4 map
                mean = t.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
                std = t.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
                im_norm = (t - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    au_map = anyup(im_norm, f24, output_size=(args.eval_size // 4, args.eval_size // 4))
                    _, sem_maps, _, _ = spec_model.forward_features(t, f12, f24)
                au_n = F.normalize(au_map.float(), dim=1)
                sp2_n = F.normalize(sem_maps[0].float(), dim=1)

                # Extract consistent clean-outer-ring background for AUROC eval (using q=40% clean ring)
                _, bg_nat_eval, fg_nat_raw = extract_ellip_and_bg(f24_n, boxes, (args.eval_size, args.eval_size), "ring_q40", lam=0.0)
                _, bg_au_eval, fg_au_raw = extract_ellip_and_bg(au_n, boxes, (args.eval_size, args.eval_size), "ring_q40", lam=0.0)
                _, bg_sp_eval, fg_sp_raw = extract_ellip_and_bg(sp2_n, boxes, (args.eval_size, args.eval_size), "ring_q40", lam=0.0)

                # Independent GT-Clean outer-ring reference (unoccupied ring tokens only) & SpecPro token occupancy
                _, bg_nat_gtc, _ = extract_ellip_and_bg(f24_n, boxes, (args.eval_size, args.eval_size), "gt_clean", lam=0.0)
                _, bg_au_gtc, _ = extract_ellip_and_bg(au_n, boxes, (args.eval_size, args.eval_size), "gt_clean", lam=0.0)
                _, bg_sp_gtc, _ = extract_ellip_and_bg(sp2_n, boxes, (args.eval_size, args.eval_size), "gt_clean", lam=0.0)
                sp_fg_tok, sp_rtoks, sp_ingt = extract_ring_coords_and_tokens(sp2_n, boxes, (args.eval_size, args.eval_size))
                gtclean_bgs["native_l24"].append(bg_nat_gtc.cpu().numpy())
                gtclean_bgs["anyup_s4"].append(bg_au_gtc.cpu().numpy())
                gtclean_bgs["specpro_p2"].append(bg_sp_gtc.cpu().numpy())
                gtclean_valid_list.append(((~sp_ingt).sum(dim=1) > 0).cpu().numpy())
                sp_rtoks_list.append(sp_rtoks.cpu())
                sp_fgraw_list.append(sp_fg_tok.cpu())
                sp_ingt_list.append(sp_ingt.cpu())

                # AnyUp dispersion metric: similarity between box interior and surrounding ring
                c_nat = (fg_nat_raw * bg_nat_eval).sum(dim=1).cpu().numpy()
                c_au = (fg_au_raw * bg_au_eval).sum(dim=1).cpu().numpy()
                for sc_v, cn, ca in zip(scales, c_nat, c_au):
                    if sc_v < 16.0:
                        anyup_fg_ring_cos["native_tiny"].append(float(cn))
                        anyup_fg_ring_cos["anyup_tiny"].append(float(ca))
                    elif sc_v >= 32.0:
                        anyup_fg_ring_cos["native_large"].append(float(cn))
                        anyup_fg_ring_cos["anyup_large"].append(float(ca))

                nat_feats_list.append(fg_nat_raw.cpu().numpy())
                anyup_feats_list.append(fg_au_raw.cpu().numpy())
                spec_feats_list.append(fg_sp_raw.cpu().numpy())
                all_labels.append(cids)
                all_scales.append(scales)
                all_occ.append(occ)

                for rep_name, fmap_r, bg_eval_r in [
                    ("native_l24", f24_n, bg_nat_eval),
                    ("anyup_s4", au_n, bg_au_eval),
                    ("specpro_p2", sp2_n, bg_sp_eval),
                ]:
                    for est in estimators:
                        fc, _, _ = extract_ellip_and_bg(fmap_r, boxes, (args.eval_size, args.eval_size), est, lam=0.50)
                        rep_stores[rep_name][est][0].append(fc.cpu().numpy())
                        rep_stores[rep_name][est][1].append(bg_eval_r.cpu().numpy())

        labels_all = np.concatenate(all_labels)
        scales_all = np.concatenate(all_scales)
        occ_all = np.concatenate(all_occ)

        # Evaluate single-variable estimators
        for rep_name in rep_stores:
            out["controlled_ring"][ds][rep_name] = {}
            for est in estimators:
                f_cat = np.concatenate(rep_stores[rep_name][est][0], axis=0)
                b_cat = np.concatenate(rep_stores[rep_name][est][1], axis=0)
                out["controlled_ring"][ds][rep_name][est] = evaluate_5shot_roi_metrics(
                    f_cat, b_cat, labels_all, scales_all, occ_all, n_trials=10, shot=5
                )

        # Evaluate against independent GT-Clean outer-ring reference
        gtc_valid = np.concatenate(gtclean_valid_list, axis=0)
        ds_gtc = {
            "n_total": int(len(labels_all)),
            "n_instances_used": int(gtc_valid.sum()),
            "n_dropped": int((~gtc_valid).sum()),
            "auroc_gtclean": {},
            "ring_purity_specpro_p2": {},
        }
        if int(gtc_valid.sum()) >= 20:
            lbl_v = labels_all[gtc_valid]
            scl_v = scales_all[gtc_valid]
            occ_v = occ_all[gtc_valid]
            for rep_name in rep_stores:
                bg_gtc = np.concatenate(gtclean_bgs[rep_name], axis=0)[gtc_valid]
                ds_gtc["auroc_gtclean"][rep_name] = {}
                for est in estimators:
                    f_cat = np.concatenate(rep_stores[rep_name][est][0], axis=0)[gtc_valid]
                    ds_gtc["auroc_gtclean"][rep_name][est] = evaluate_5shot_roi_metrics(
                        f_cat, bg_gtc, lbl_v, scl_v, occ_v, n_trials=10, shot=5
                    )

        # Ring token purity & neighbor rejection recall on SpecPro-P2
        sp_rtoks_all = torch.cat(sp_rtoks_list, dim=0)
        sp_fg_all = torch.cat(sp_fgraw_list, dim=0)
        sp_ingt_all = torch.cat(sp_ingt_list, dim=0)  # [N_all, 96] True=occupied
        sims_sp = torch.bmm(sp_rtoks_all, sp_fg_all.unsqueeze(2)).squeeze(2)  # [N_all, 96]
        unocc_all = (~sp_ingt_all).numpy().astype(np.float32)  # [N_all, 96]
        occ_tok_all = sp_ingt_all.numpy()  # [N_all, 96]

        for q_val, q_name in [(1.0, "ring_q100"), (0.80, "ring_q80"), (0.60, "ring_q60"), (0.40, "ring_q40")]:
            k_keep = max(1, int(round(q_val * sims_sp.shape[1])))
            if q_val >= 0.999:
                sel_mask = np.ones_like(occ_tok_all, dtype=bool)
            else:
                _, idx = torch.topk(sims_sp, k=k_keep, dim=1, largest=False)
                sel_mask = np.zeros_like(occ_tok_all, dtype=bool)
                rows = np.arange(len(sel_mask))[:, None]
                sel_mask[rows, idx.numpy()] = True

            inst_purity = np.array([unocc_all[i, sel_mask[i]].mean() for i in range(len(sel_mask))], dtype=np.float32)
            inst_rand_purity = unocc_all.mean(axis=1)
            has_occ_tok = occ_tok_all.sum(axis=1) > 0
            inst_rej_recall = np.full(len(sel_mask), np.nan, dtype=np.float32)
            if has_occ_tok.any():
                for i in np.where(has_occ_tok)[0]:
                    occ_i = occ_tok_all[i]
                    inst_rej_recall[i] = float((~sel_mask[i, occ_i]).mean())

            valid_idx = gtc_valid
            contam_idx = gtc_valid & has_occ_tok
            strata_masks = {
                "all_used": valid_idx,
                "contaminated_gt0": contam_idx,
                "isolated(eps=0)": valid_idx & (occ_all < 0.01),
                "moderate(0<eps<=0.25)": valid_idx & (occ_all >= 0.01) & (occ_all <= 0.25),
                "dense(eps>0.25)": valid_idx & (occ_all > 0.25),
            }
            q_entry = {}
            for sname, smask in strata_masks.items():
                if smask.sum() == 0:
                    continue
                rr_mask = smask & has_occ_tok
                q_entry[sname] = {
                    "n": int(smask.sum()),
                    "purity": round(float(inst_purity[smask].mean()), 4),
                    "random_purity": round(float(inst_rand_purity[smask].mean()), 4),
                    "purity_gain": round(float((inst_purity[smask] - inst_rand_purity[smask]).mean()), 4),
                    "nbr_reject_recall": round(float(np.nanmean(inst_rej_recall[rr_mask])), 4) if rr_mask.any() else None,
                    "random_reject_recall": round(float(1.0 - (k_keep / 96.0)), 4),
                }
            ds_gtc["ring_purity_specpro_p2"][q_name] = q_entry

        out["gt_clean"][ds] = ds_gtc

        # AnyUp dispersion summary
        out["anyup_dispersion"][ds] = {
            "n_instances": int(len(labels_all)),
            "n_tiny": int((scales_all < 16.0).sum()),
            "n_dense_occ_gt_025": int((occ_all > 0.25).sum()),
            "fg_ring_cos_native_tiny": round(float(np.mean(anyup_fg_ring_cos["native_tiny"])), 4) if anyup_fg_ring_cos["native_tiny"] else 0.0,
            "fg_ring_cos_anyup_tiny": round(float(np.mean(anyup_fg_ring_cos["anyup_tiny"])), 4) if anyup_fg_ring_cos["anyup_tiny"] else 0.0,
            "fg_ring_cos_native_large": round(float(np.mean(anyup_fg_ring_cos["native_large"])), 4) if anyup_fg_ring_cos["native_large"] else 0.0,
            "fg_ring_cos_anyup_large": round(float(np.mean(anyup_fg_ring_cos["anyup_large"])), 4) if anyup_fg_ring_cos["anyup_large"] else 0.0,
        }

        # Cosine geometry correlation vs native DINOv2-L24 for SpecPro & any extra anchor checkpoints
        nat_cat = np.concatenate(nat_feats_list, axis=0)
        rng_np = np.random.RandomState(42)
        sub_n = min(600, len(nat_cat))
        sub_i = rng_np.choice(len(nat_cat), size=sub_n, replace=False)
        triu = np.triu_indices(sub_n, k=1)
        nat_sim = (nat_cat[sub_i] @ nat_cat[sub_i].T)[triu]

        out["anchor_geometry"][ds] = {}
        sp_cat = np.concatenate(spec_feats_list, axis=0)
        sp_sim = (sp_cat[sub_i] @ sp_cat[sub_i].T)[triu]
        out["anchor_geometry"][ds]["main_ckpt"] = {
            "spearman_vs_l24": round(compute_spearman(nat_sim, sp_sim), 4),
            "pearson_vs_l24": round(compute_pearson(nat_sim, sp_sim), 4),
        }

        for ac_path in args.anchor_ckpts:
            tag = os.path.splitext(os.path.basename(ac_path))[0]
            ck_a = torch.load(ac_path, map_location="cpu", weights_only=False)
            mcfg_a = ck_a.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
            ma = SpecProNet(**mcfg_a).to(device).eval()
            ma.load_state_dict(ck_a["model"], strict=True)
            f_list = []
            with torch.no_grad():
                for im_r, boxes, _, _, _ in records:
                    t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                    f12, f24 = extract_dino_l12_l24(dino, t)
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        _, sm, _, _ = ma.forward_features(t, f12, f24)
                    _, _, fg_r = extract_ellip_and_bg(F.normalize(sm[0].float(), dim=1), boxes, (args.eval_size, args.eval_size), "none", lam=0.0)
                    f_list.append(fg_r.cpu().numpy())
            fa_cat = np.concatenate(f_list, axis=0)
            fa_sim = (fa_cat[sub_i] @ fa_cat[sub_i].T)[triu]
            out["anchor_geometry"][ds][tag] = {
                "spearman_vs_l24": round(compute_spearman(nat_sim, fa_sim), 4),
                "pearson_vs_l24": round(compute_pearson(nat_sim, fa_sim), 4),
            }
            del ma
            torch.cuda.empty_cache()

        print(f"[Controlled Diag {ds}] Done. AnyUp dispersion: {out['anyup_dispersion'][ds]}", flush=True)
        print(f"  Anchor geometry: {out['anchor_geometry'][ds]}", flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
