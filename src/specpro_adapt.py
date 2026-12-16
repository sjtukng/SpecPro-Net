import copy
import math
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms, nms, roi_align

from specpro_losses import build_jittered_boxes, compute_fcos_loss, extract_dino_l12_l24
from specpro_net import giou_loss, nwd_loss


@torch.no_grad()
def extract_l24_routed_ring_batch(f24, boxes_list, img_hw, base_lam=0.45, ring_keep_ratio=0.60, bg_mode="ring"):
    """Extract 1024-D DINOv2-L24 Ellip ROI + density-filtered local-ring (or global NCM) decontaminated vectors."""
    H, W = img_hw
    fmap = F.normalize(f24.float(), dim=1)
    _, D, Hf, Wf = fmap.shape
    device = fmap.device

    b_idx_list, flat_boxes = [], []
    for b, bx in enumerate(boxes_list):
        if bx.numel() > 0:
            flat_boxes.append(bx.float())
            b_idx_list.append(torch.full((len(bx),), b, dtype=torch.float32, device=device))

    if not flat_boxes:
        ed = torch.empty((0, D), device=device, dtype=torch.float32)
        return ed, ed, ed

    boxes_xyxy = torch.cat(flat_boxes, dim=0)
    bids = torch.cat(b_idx_list, dim=0).unsqueeze(1)
    sx, sy = Wf / float(W), Hf / float(H)

    bf = boxes_xyxy.clone()
    bf[:, [0, 2]] *= sx
    bf[:, [1, 3]] *= sy
    bf[:, 2] = torch.maximum(bf[:, 2], bf[:, 0] + 1e-3)
    bf[:, 3] = torch.maximum(bf[:, 3], bf[:, 1] + 1e-3)
    rois = torch.cat([bids, bf], dim=1)

    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, 5, device=device, dtype=torch.float32),
        torch.linspace(-1, 1, 5, device=device, dtype=torch.float32),
        indexing="ij",
    )
    w_ell = torch.exp(-2.0 * (xx**2 + yy**2))
    w_ell = (w_ell / w_ell.sum()).view(1, 1, 5, 5)
    sp = roi_align(fmap, rois, output_size=(5, 5), spatial_scale=1.0, aligned=True)
    fg_raw = F.normalize((sp * w_ell).sum(dim=(2, 3)), dim=1)

    if bg_mode in ("global_mean", "global_ncm"):
        img_means = F.normalize(fmap.mean(dim=(2, 3)), dim=1)  # [B, 1024]
        bg_mean = img_means[bids.squeeze(1).long()]
    else:
        cx = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2])
        cy = 0.5 * (boxes_xyxy[:, 1] + boxes_xyxy[:, 3])
        bw = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
        bh = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]
        rw = torch.clamp(bw * 2.6, min=28.0)
        rh = torch.clamp(bh * 2.6, min=28.0)
        rb = torch.stack(
            [
                torch.clamp((cx - 0.5 * rw) * sx, min=0.0),
                torch.clamp((cy - 0.5 * rh) * sy, min=0.0),
                torch.clamp((cx + 0.5 * rw) * sx, max=float(Wf)),
                torch.clamp((cy + 0.5 * rh) * sy, max=float(Hf)),
            ],
            dim=1,
        )
        rb[:, 2] = torch.maximum(rb[:, 2], rb[:, 0] + 1e-2)
        rb[:, 3] = torch.maximum(rb[:, 3], rb[:, 1] + 1e-2)
        r_rois = torch.cat([bids, rb], dim=1)

        mask_ring = torch.ones((9, 9), device=device, dtype=torch.bool)
        mask_ring[3:6, 3:6] = False
        rp = roi_align(fmap, r_rois, output_size=(9, 9), spatial_scale=1.0, aligned=True)
        rtoks = F.normalize(rp[:, :, mask_ring].permute(0, 2, 1), dim=2)  # [N, 72, 1024]

        if ring_keep_ratio >= 0.999:
            bg_mean = F.normalize(rtoks.mean(dim=1), dim=1)
        else:
            sims = torch.bmm(rtoks, fg_raw.unsqueeze(2)).squeeze(2)
            k_keep = max(1, int(round(ring_keep_ratio * sims.shape[1])))
            _, idx_bg = torch.topk(sims, k=k_keep, dim=1, largest=False)
            bg_toks = torch.gather(rtoks, 1, idx_bg.unsqueeze(2).expand(-1, -1, D))
            bg_mean = F.normalize(bg_toks.mean(dim=1), dim=1)

    bw = boxes_xyxy[:, 2] - boxes_xyxy[:, 0]
    bh = boxes_xyxy[:, 3] - boxes_xyxy[:, 1]

    if base_lam <= 0.0:
        return fg_raw, bg_mean, fg_raw

    sz = torch.sqrt((bw * bh).clamp(min=1.0)).unsqueeze(1)
    scale_damp = torch.clamp((64.0 - sz) / 40.0, min=0.20, max=1.0)
    fg_bg_sim = (fg_raw * bg_mean).sum(dim=1, keepdim=True)
    lam = base_lam * scale_damp * torch.clamp(1.0 - 0.5 * torch.relu(fg_bg_sim - 0.75), min=0.25, max=1.0)
    fg_clean = F.normalize(fg_raw - lam * fg_bg_sim * bg_mean, dim=1)
    return fg_clean, bg_mean, fg_raw


@torch.no_grad()
def extract_image_features_single(model, dino, rgb_img, eval_size=896, device="cuda:0"):
    """Run single-pass DINOv2 + SpecProNet forward on one RGB image resized to eval_size."""
    H0, W0 = rgb_img.shape[:2]
    im_r = cv2.resize(rgb_img, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
    t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    f12, f24 = extract_dino_l12_l24(dino, t)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        fpn_feats, sem_maps, _, (objs, ctrs, regs) = model(t, f12, f24)
    return im_r, f12, f24, fpn_feats, sem_maps, objs, ctrs, regs, (H0, W0)


@torch.no_grad()
def build_support_prototypes(
    model,
    dino,
    support_records,
    cat_ids,
    eval_size=896,
    device="cuda:0",
    use_decontam=True,
    use_scale_routing=True,
    ring_keep_ratio=0.60,
    bg_mode="ring",
):
    """Build normalized class prototypes [C, D] from support records: [(rgb_img, boxes_xyxy, cat_id_list), ...]."""
    cid2row = {cid: i for i, cid in enumerate(cat_ids)}
    C = len(cat_ids)
    per_cls_clean = [[] for _ in range(C)]
    per_cls_raw = [[] for _ in range(C)]
    per_cls_l24_clean = [[] for _ in range(C)]
    per_cls_l24_raw = [[] for _ in range(C)]

    model.eval()
    for rgb_img, boxes_xyxy, cids in support_records:
        if len(boxes_xyxy) == 0:
            continue
        H0, W0 = rgb_img.shape[:2]
        _, _, f24, fpn_feats, sem_maps, _, _, _, _ = extract_image_features_single(
            model, dino, rgb_img, eval_size=eval_size, device=device
        )
        b_t = torch.tensor(boxes_xyxy, dtype=torch.float32, device=device)
        b_t[:, [0, 2]] *= eval_size / float(W0)
        b_t[:, [1, 3]] *= eval_size / float(H0)

        lam = None if use_decontam else 0.0
        fg_clean, _, fg_raw, _ = model.extract_routed_roi_and_ring(
            fpn_feats,
            sem_maps,
            b_t,
            (eval_size, eval_size),
            batch_idx=0,
            base_lam=lam,
            ring_keep_ratio=ring_keep_ratio,
            bg_mode=bg_mode,
        )
        l24_clean, _, l24_raw = extract_l24_routed_ring_batch(
            f24,
            [b_t],
            (eval_size, eval_size),
            base_lam=(0.45 if use_decontam else 0.0),
            ring_keep_ratio=ring_keep_ratio,
            bg_mode=bg_mode,
        )
        for j, cid in enumerate(cids):
            if cid not in cid2row:
                continue
            r = cid2row[cid]
            per_cls_clean[r].append(fg_clean[j])
            per_cls_raw[r].append(fg_raw[j])
            per_cls_l24_clean[r].append(l24_clean[j])
            per_cls_l24_raw[r].append(l24_raw[j])

    D = sem_maps[0].shape[1] if support_records else 256
    protos_sem = torch.zeros((C, D), device=device, dtype=torch.float32)
    protos_l24 = torch.zeros((C, 1024), device=device, dtype=torch.float32)
    valid = torch.zeros((C,), device=device, dtype=torch.bool)
    for r in range(C):
        if not per_cls_clean[r]:
            continue
        valid[r] = True
        mc = F.normalize(torch.stack(per_cls_clean[r], dim=0).mean(dim=0, keepdim=True), dim=1).squeeze(0)
        mr = F.normalize(torch.stack(per_cls_raw[r], dim=0).mean(dim=0, keepdim=True), dim=1).squeeze(0)
        lc = F.normalize(torch.stack(per_cls_l24_clean[r], dim=0).mean(dim=0, keepdim=True), dim=1).squeeze(0)
        lr_v = F.normalize(torch.stack(per_cls_l24_raw[r], dim=0).mean(dim=0, keepdim=True), dim=1).squeeze(0)
        if not use_decontam:
            protos_sem[r] = mr
            protos_l24[r] = lr_v
        elif len(per_cls_clean[r]) <= 2:
            protos_sem[r] = F.normalize((0.60 * mc + 0.40 * mr).unsqueeze(0), dim=1).squeeze(0)
            protos_l24[r] = F.normalize((0.60 * lc + 0.40 * lr_v).unsqueeze(0), dim=1).squeeze(0)
        else:
            protos_sem[r] = mc
            protos_l24[r] = lc
    return {"sem": protos_sem, "l24": protos_l24}, valid, cid2row


@torch.no_grad()
def extract_query_cache_batch(
    model,
    dino,
    query_items,
    eval_size=896,
    batch_size=8,
    per_level_top=250,
    device="cuda:0",
    use_decontam=True,
    use_box_refine=True,
):
    """Pre-extract proposals, refined boxes, objectness scores, clean RoI & local-ring bg vectors in RAM."""
    model.eval()
    cached = []
    lam = None if use_decontam else 0.0

    for i0 in range(0, len(query_items), batch_size):
        chunk = query_items[i0 : i0 + batch_size]
        imgs_t, meta = [], []
        for iid, path, orig_hw in chunk:
            im = cv2.imread(path)
            if im is None:
                im = np.zeros((eval_size, eval_size, 3), dtype=np.uint8)
            else:
                im = im[:, :, ::-1]
            H0, W0 = im.shape[:2]
            im_r = cv2.resize(im, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
            imgs_t.append(torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float() / 255.0)
            meta.append((iid, H0, W0))

        batch_img = torch.stack(imgs_t, dim=0).to(device, non_blocking=True)
        f12, f24 = extract_dino_l12_l24(dino, batch_img)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            fpn_feats, sem_maps, _, (objs, ctrs, regs) = model(batch_img, f12, f24)

        prop_boxes, prop_scores = model.rpn_head.decode_proposals(
            objs, ctrs, regs, (eval_size, eval_size), per_level_top=per_level_top, min_size=3.0
        )

        # Batched ROI + Ring + BoxRefine across chunk
        all_clean, all_bg, all_raw, all_fpn = model.extract_routed_roi_and_ring_batch(
            fpn_feats, sem_maps, prop_boxes, (eval_size, eval_size), base_lam=lam
        )

        off = 0
        for b, (iid, H0, W0) in enumerate(meta):
            n = len(prop_boxes[b])
            if n == 0:
                cached.append(
                    {
                        "image_id": iid,
                        "H0": H0,
                        "W0": W0,
                        "boxes": torch.empty((0, 4), dtype=torch.float32),
                        "scores": torch.empty((0,), dtype=torch.float32),
                        "clean": torch.empty((0, 256), dtype=torch.float16),
                        "raw": torch.empty((0, 256), dtype=torch.float16),
                        "bg": torch.empty((0, 256), dtype=torch.float16),
                    }
                )
                continue
            s, e = off, off + n
            off = e
            pb = prop_boxes[b]
            ps = prop_scores[b]
            qc = all_clean[s:e]
            qb = all_bg[s:e]
            qr = all_raw[s:e]
            qf = all_fpn[s:e]

            if use_box_refine:
                pb = model.refine_boxes(pb, qf, (eval_size, eval_size))

            # Post-refine NMS to cap memory at <=350 candidates per image
            keep = nms(pb, ps, 0.62)[:350]
            pb = pb[keep].clone()
            pb[:, [0, 2]] *= W0 / float(eval_size)
            pb[:, [1, 3]] *= H0 / float(eval_size)

            cached.append(
                {
                    "image_id": iid,
                    "H0": H0,
                    "W0": W0,
                    "boxes": pb.cpu(),
                    "scores": ps[keep].cpu(),
                    "clean": qc[keep].half().cpu(),
                    "raw": qr[keep].half().cpu(),
                    "bg": qb[keep].half().cpu(),
                }
            )
    return cached


@torch.no_grad()
def score_cached_queries(
    cached_queries,
    protos,
    valid_mask,
    cat_ids,
    logit_scale=18.0,
    ring_penalty=0.35,
    max_dets=100,
    nms_iou=0.50,
    use_decontam=True,
    device="cuda:0",
):
    """Fast GPU matrix scoring of cached query proposals against target class prototypes."""
    P = protos.to(device).float()  # [C, D]
    dets = []
    C = len(cat_ids)

    for rec in cached_queries:
        boxes = rec["boxes"]
        if len(boxes) == 0:
            continue
        ps = rec["scores"].to(device)
        qc = rec["clean"].to(device).float() if use_decontam else rec["raw"].to(device).float()
        qb = rec["bg"].to(device).float()

        sim_cls = torch.matmul(qc, P.t())  # [M, C]
        if use_decontam and ring_penalty > 0.0:
            sim_bg = torch.matmul(qb, P.t())
            eff_sim = sim_cls - ring_penalty * F.relu(sim_bg)
        else:
            eff_sim = sim_cls

        if not valid_mask.all():
            eff_sim = eff_sim.masked_fill(~valid_mask[None, :], -1e4)

        probs = F.softmax(logit_scale * eff_sim, dim=1)
        fg_gate = 0.45 + 0.55 * torch.sigmoid(10.0 * (sim_cls - 0.18))
        scores_mat = (ps[:, None] ** 0.55) * probs * fg_gate

        # Top-3 classes per proposal keeps batched_nms lean
        k_cls = min(3, C)
        top_sc, top_r = torch.topk(scores_mat, k=k_cls, dim=1)
        cand_boxes = boxes.to(device).unsqueeze(1).expand(-1, k_cls, 4).reshape(-1, 4)
        cand_scores = top_sc.reshape(-1)
        cand_rows = top_r.reshape(-1)

        keep_thr = cand_scores > 0.015
        if not keep_thr.any():
            continue
        cand_boxes = cand_boxes[keep_thr]
        cand_scores = cand_scores[keep_thr]
        cand_rows = cand_rows[keep_thr]

        keep = batched_nms(cand_boxes, cand_scores, cand_rows, nms_iou)[:max_dets]
        iid = rec["image_id"]
        b_np = cand_boxes[keep].cpu().numpy()
        s_np = cand_scores[keep].cpu().numpy()
        r_np = cand_rows[keep].cpu().numpy()

        for j in range(len(keep)):
            x1, y1, x2, y2 = b_np[j].tolist()
            dets.append(
                {
                    "image_id": iid,
                    "category_id": int(cat_ids[int(r_np[j])]),
                    "bbox": [round(x1, 2), round(y1, 2), round(max(0.1, x2 - x1), 2), round(max(0.1, y2 - y1), 2)],
                    "score": round(float(s_np[j]), 5),
                }
            )
    return dets


def sparse_safe_few_shot_adapt(
    base_state,
    dino,
    support_records,
    cat_ids,
    eval_size=896,
    steps=75,
    lr=7e-5,
    device="cuda:0",
    seed=42,
    use_sparse_safe=True,
    use_decontam=True,
    sparse_safe_mode="spa",
    model_cfg=None,
    rpn_lr_mult_override=None,
    rpn_w_val_override=None,
):
    """Prototype-Guided / Sparse-Safe Few-Shot Adaptation:
    sparse_safe_mode: 'proto_only' (Proto-Mask, default) | 'spa' | 'uniform' | 'none' (Naive FT).
    At K=1 (approx_shots <= 2.0) when sparse_safe_mode != 'none', returns frozen source model & initial prototypes (FT = TF).
    rpn_lr_mult_override / rpn_w_val_override allow strictly matched optimization across masking ablations.
    """
    from specpro_net import SpecProNet

    if not use_sparse_safe:
        sparse_safe_mode = "none"

    rng = random.Random(seed)
    torch.manual_seed(seed)

    cfg = dict(model_cfg) if model_cfg else {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256}
    model = SpecProNet(**cfg).to(device)
    model.load_state_dict(base_state, strict=True)
    model.eval()

    if not support_records or all(len(bx) == 0 for _, bx, _ in support_records):
        protos, valid, _ = build_support_prototypes(model, dino, support_records, cat_ids, eval_size=eval_size, device=device)
        return model, protos, valid

    init_protos, valid, _ = build_support_prototypes(
        model, dino, support_records, cat_ids, eval_size=eval_size, device=device, use_decontam=use_decontam
    )
    P_valid_sem = init_protos["sem"][valid].detach().float().to(device)

    # Compute observable support-set sub-patch/tiny density rho_tiny in [0, 1] at eval_size
    sup_scales = []
    for rgb_img, boxes_xyxy, _ in support_records:
        if not boxes_xyxy:
            continue
        H0, W0 = rgb_img.shape[:2]
        sx, sy = eval_size / float(W0), eval_size / float(H0)
        for x1, y1, x2, y2 in boxes_xyxy:
            w_s = max(1.0, (x2 - x1) * sx)
            h_s = max(1.0, (y2 - y1) * sy)
            sup_scales.append(math.sqrt(w_s * h_s))
    rho_tiny = float(sum(1 for s in sup_scales if s < 28.0)) / float(max(len(sup_scales), 1))
    rho_sq = rho_tiny * rho_tiny

    cid2row = {cid: i for i, cid in enumerate(cat_ids)}
    sup_samples = []
    for rgb_img, boxes_xyxy, cids in support_records:
        if len(boxes_xyxy) == 0:
            continue
        H0, W0 = rgb_img.shape[:2]
        im_r = cv2.resize(rgb_img, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
        for do_flip in (False, True):
            im_cur = im_r[:, ::-1] if do_flip else im_r
            b_np = np.array(boxes_xyxy, dtype=np.float32).copy()
            b_np[:, [0, 2]] *= eval_size / float(W0)
            b_np[:, [1, 3]] *= eval_size / float(H0)
            if do_flip:
                x1 = eval_size - b_np[:, 2]
                x2 = eval_size - b_np[:, 0]
                b_np[:, 0], b_np[:, 2] = x1, x2
            lbls = [cid2row[c] for c in cids if c in cid2row]
            t = torch.from_numpy(np.ascontiguousarray(im_cur)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            f12, f24 = extract_dino_l12_l24(dino, t)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                _, sem_maps_ref, _, (objs_ref, _, _) = model(t, f12, f24)

            if sparse_safe_mode == "spa":
                safe_bg_masks = []
                # Fine P2/P3 levels protect sub-patch tiny candidates proportional to rho_tiny^2;
                # Coarse P4/P5 levels only mask prototype-matched unlabeled target objects (suppressing background clutter).
                tau_levels = [
                    0.04 * rho_sq + 0.22 * (1.0 - rho_sq),  # P2 (stride 4, <28px)
                    0.08 * rho_sq + 0.45 * (1.0 - rho_sq),  # P3 (stride 8, 20-68px)
                    0.12 * rho_sq + 0.75 * (1.0 - rho_sq),  # P4 (stride 16, 52-156px)
                    0.12 * rho_sq + 0.75 * (1.0 - rho_sq),  # P5 (stride 32, >=120px)
                ]
                for lvl_i, o in enumerate(objs_ref):
                    p_obj = torch.sigmoid(o[0, 0]).detach().float()
                    if P_valid_sem.numel() > 0:
                        smap_l = sem_maps_ref[lvl_i][0].detach().float()
                        max_sim = torch.einsum("cd,dhw->chw", P_valid_sem, smap_l).max(dim=0).values
                        proto_ambig = (p_obj >= 0.08) & (max_sim >= 0.38)
                    else:
                        proto_ambig = torch.zeros_like(p_obj, dtype=torch.bool)
                    obj_ambig = p_obj >= tau_levels[lvl_i]
                    safe_bg_masks.append((~(proto_ambig | obj_ambig)).cpu())
            elif sparse_safe_mode == "proto_only":
                safe_bg_masks = []
                for lvl_i, o in enumerate(objs_ref):
                    p_obj = torch.sigmoid(o[0, 0]).detach().float()
                    if P_valid_sem.numel() > 0:
                        smap_l = sem_maps_ref[lvl_i][0].detach().float()
                        max_sim = torch.einsum("cd,dhw->chw", P_valid_sem, smap_l).max(dim=0).values
                        proto_ambig = (p_obj >= 0.08) & (max_sim >= 0.38)
                    else:
                        proto_ambig = torch.zeros_like(p_obj, dtype=torch.bool)
                    safe_bg_masks.append((~proto_ambig).cpu())
            elif sparse_safe_mode == "uniform":
                safe_bg_masks = [
                    (torch.sigmoid(o[0, 0]).detach() < (0.04 if lvl_i == 0 else 0.08)).cpu()
                    for lvl_i, o in enumerate(objs_ref)
                ]
            else:
                safe_bg_masks = None

            bt = torch.tensor(b_np, dtype=torch.float32, device=device)
            l24_c, l24_b, _ = extract_l24_routed_ring_batch(f24, [bt], (eval_size, eval_size), base_lam=0.45)
            sup_samples.append(
                {
                    "img": t.squeeze(0).cpu(),
                    "f12": f12.squeeze(0).cpu(),
                    "f24": f24.squeeze(0).cpu(),
                    "boxes": bt.cpu(),
                    "labels": torch.tensor(lbls, dtype=torch.long),
                    "safe_bg": safe_bg_masks,
                    "l24_c": l24_c.cpu(),
                    "l24_b": l24_b.cpu(),
                }
            )

    if not sup_samples:
        return model, init_protos, valid

    proto_sem = nn.Parameter(init_protos["sem"].clone())
    proto_l24 = nn.Parameter(init_protos["l24"].clone())
    init_l24_ref = init_protos["l24"].detach().clone()
    init_sem_ref = init_protos["sem"].detach().clone()

    approx_shots = len(sup_samples) / float(max(2 * len(cat_ids), 1))
    is_one_shot = approx_shots <= 2.0

    if is_one_shot and sparse_safe_mode != "none":
        # Strictly K=1 FT == TF: return frozen source weights and initial decontaminated prototypes
        # without support optimization (consistent with Algorithm 1).
        del sup_samples
        torch.cuda.empty_cache()
        return model.eval(), init_protos, valid

    for p in model.upsampler.stem.parameters():
        p.requires_grad = False
    eff_steps = steps
    eff_lr = lr

    if sparse_safe_mode == "spa":
        rpn_lr_mult = 0.85 - 0.55 * rho_sq
        rpn_w_val = 0.58 - 0.22 * rho_sq
    elif sparse_safe_mode == "uniform":
        rpn_lr_mult = 0.25
        rpn_w_val = 0.35
    else:
        rpn_lr_mult = 1.0
        rpn_w_val = 0.60
    if rpn_lr_mult_override is not None:
        rpn_lr_mult = float(rpn_lr_mult_override)
    if rpn_w_val_override is not None:
        rpn_w_val = float(rpn_w_val_override)

    ref_params = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    rpn_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("rpn_head.")]
    other_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("rpn_head.")]
    param_groups = [
        {"params": other_params + [proto_sem, proto_l24], "lr": eff_lr},
    ]
    if rpn_params:
        param_groups.append({"params": rpn_params, "lr": eff_lr * rpn_lr_mult})
    train_params = [p for p in model.parameters() if p.requires_grad] + [proto_sem, proto_l24]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    batch_sz = min(4, len(sup_samples))
    model.train()
    for step in range(eff_steps):
        batch = rng.sample(sup_samples, batch_sz)
        imgs = torch.stack([s["img"] for s in batch], dim=0).to(device)
        f12 = torch.stack([s["f12"] for s in batch], dim=0).to(device)
        f24 = torch.stack([s["f24"] for s in batch], dim=0).to(device)
        gt_b = [s["boxes"].to(device) for s in batch]
        gt_l = [s["labels"].to(device) for s in batch]
        safe_bgs = [s["safe_bg"] for s in batch] if sparse_safe_mode != "none" else None
        l24_c_cat = torch.cat([s["l24_c"].to(device) for s in batch if len(s["l24_c"]) > 0], dim=0)
        l24_b_cat = torch.cat([s["l24_b"].to(device) for s in batch if len(s["l24_b"]) > 0], dim=0)
        jit_b = build_jittered_boxes(gt_b, (eval_size, eval_size))

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            fpn_feats, sem_maps, _, (objs, ctrs, regs), aux = model(
                imgs, f12, f24, gt_boxes_list=gt_b, jitter_boxes_list=jit_b
            )

        roi_outs = aux["roi_outputs"]
        jit_refs = aux["jit_refined"]
        scale = aux["scale"].clamp(max=30.0)
        P_sem_n = F.normalize(proto_sem, dim=1)
        P_l24_n = F.normalize(proto_l24, dim=1)

        fg_all = torch.cat([ro[0] for ro in roi_outs if len(ro[0]) > 0], dim=0)
        bg_all = torch.cat([ro[1] for ro in roi_outs if len(ro[1]) > 0], dim=0)
        lbl_all = torch.cat([l for l in gt_l if len(l) > 0], dim=0)

        bank_sem = torch.cat([P_sem_n, bg_all], dim=0)
        loss_proto_sem = F.cross_entropy(scale * torch.matmul(fg_all, bank_sem.t()), lbl_all)

        bank_l24 = torch.cat([P_l24_n, l24_b_cat], dim=0)
        loss_proto_l24 = F.cross_entropy(18.0 * torch.matmul(l24_c_cat, bank_l24.t()), lbl_all)

        jit_cat = torch.cat([r for r in jit_refs if len(r) > 0], dim=0)
        gt_cat = torch.cat([b for b in gt_b if len(b) > 0], dim=0)
        loss_ref = 0.5 * nwd_loss(jit_cat, gt_cat, constant=12.8).mean() + 0.8 * giou_loss(jit_cat, gt_cat).mean()

        loss_reg = F.mse_loss(proto_l24, init_l24_ref) + F.mse_loss(proto_sem, init_sem_ref)
        for n, p in model.named_parameters():
            if p.requires_grad:
                loss_reg = loss_reg + F.mse_loss(p, ref_params[n])

        reg_w = 0.25 if is_one_shot else 0.05
        loss = loss_proto_sem + 0.7 * loss_proto_l24 + (0.0 if is_one_shot else 0.6 * loss_ref) + reg_w * loss_reg
        if not is_one_shot:
            l_obj, l_ctr, l_box, _ = compute_fcos_loss(
                [o.float() for o in objs],
                [c.float() for c in ctrs],
                [r.float() for r in regs],
                gt_b,
                model.rpn_head.strides,
                model.rpn_head.scale_ranges,
                (eval_size, eval_size),
                safe_bg_masks_list=safe_bgs,
                box_param=model.rpn_head.box_param,
            )
            loss = loss + rpn_w_val * (l_obj + 0.5 * l_ctr + 1.2 * l_box)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 3.0)
        optimizer.step()

    model.eval()
    del sup_samples, ref_params, optimizer
    torch.cuda.empty_cache()
    fresh_protos, valid, _ = build_support_prototypes(
        model, dino, support_records, cat_ids, eval_size=eval_size, device=device, use_decontam=use_decontam
    )
    final_protos = {
        "sem": F.normalize(0.55 * fresh_protos["sem"] + 0.45 * F.normalize(proto_sem.detach(), dim=1), dim=1),
        "l24": F.normalize(0.45 * fresh_protos["l24"] + 0.55 * F.normalize(proto_l24.detach(), dim=1), dim=1),
    }
    torch.cuda.empty_cache()
    return model, final_protos, valid


@torch.no_grad()
def _score_single_image_proposals(
    iid,
    boxes_orig,
    boxes_eval,
    ps,
    qc,
    qr,
    qb,
    l24_c,
    l24_r,
    l24_b,
    protos,
    valid_mask,
    cat_ids,
    logit_scale=18.0,
    ring_penalty=0.30,
    max_dets=100,
    nms_iou=0.50,
    use_decontam=True,
    dual_space_mode="adaptive",
    device="cuda:0",
):
    if len(boxes_orig) == 0:
        return []
    C = len(cat_ids)
    P_sem = protos["sem"].to(device).float() if isinstance(protos, dict) else protos.to(device).float()
    feat_sem = qc if use_decontam else qr
    sim_sem_raw = torch.matmul(feat_sem, P_sem.t())
    if use_decontam and ring_penalty > 0.0:
        sim_sem = sim_sem_raw - ring_penalty * F.relu(torch.matmul(qb, P_sem.t()))
    else:
        sim_sem = sim_sem_raw

    if isinstance(protos, dict) and l24_c is not None:
        P_l24 = protos["l24"].to(device).float()
        feat_l24 = l24_c if use_decontam else l24_r
        sim_l24_raw = torch.matmul(feat_l24, P_l24.t())
        if use_decontam and ring_penalty > 0.0:
            sim_l24 = sim_l24_raw - 0.25 * F.relu(torch.matmul(l24_b, P_l24.t()))
        else:
            sim_l24 = sim_l24_raw

        bw = (boxes_eval[:, 2] - boxes_eval[:, 0]).clamp(min=1.0)
        bh = (boxes_eval[:, 3] - boxes_eval[:, 1]).clamp(min=1.0)
        sz = torch.sqrt(bw * bh)
        if dual_space_mode == "sem_only":
            w_spec = torch.ones((len(sz), 1), device=device, dtype=sim_sem.dtype)
        elif dual_space_mode == "l24_only":
            w_spec = torch.zeros((len(sz), 1), device=device, dtype=sim_sem.dtype)
        elif dual_space_mode == "uniform_0.5":
            w_spec = torch.full((len(sz), 1), 0.5, device=device, dtype=sim_sem.dtype)
        else:
            w_spec = torch.clamp((52.0 - sz) / 32.0, min=0.25, max=0.90).unsqueeze(1)
        eff_sim = w_spec * sim_sem + (1.0 - w_spec) * sim_l24
        raw_sim = w_spec * sim_sem_raw + (1.0 - w_spec) * sim_l24_raw
    else:
        eff_sim = sim_sem
        raw_sim = sim_sem_raw

    if not valid_mask.all():
        eff_sim = eff_sim.masked_fill(~valid_mask[None, :], -1e4)

    probs = F.softmax(logit_scale * eff_sim, dim=1)
    fg_gate = 0.45 + 0.55 * torch.sigmoid(10.0 * (raw_sim - 0.18))
    scores_mat = (ps[:, None] ** 0.50) * probs * fg_gate

    k_cls = min(3, C)
    top_sc, top_r = torch.topk(scores_mat, k=k_cls, dim=1)
    cand_boxes = boxes_orig.unsqueeze(1).expand(-1, k_cls, 4).reshape(-1, 4)
    cand_scores = top_sc.reshape(-1)
    cand_rows = top_r.reshape(-1)

    keep_thr = cand_scores > 0.020
    if not keep_thr.any():
        return np.empty((0, 7), dtype=np.float32)
    cand_boxes = cand_boxes[keep_thr]
    cand_scores = cand_scores[keep_thr]
    cand_rows = cand_rows[keep_thr]

    keep = batched_nms(cand_boxes, cand_scores, cand_rows, nms_iou)[:max_dets]
    if len(keep) == 0:
        return np.empty((0, 7), dtype=np.float32)
    b_np = cand_boxes[keep].cpu().numpy()
    s_np = cand_scores[keep].cpu().numpy()
    r_np = cand_rows[keep].cpu().numpy()
    c_np = np.array([cat_ids[int(r)] for r in r_np], dtype=np.float32)
    w_np = np.maximum(0.1, b_np[:, 2] - b_np[:, 0])
    h_np = np.maximum(0.1, b_np[:, 3] - b_np[:, 1])
    arr = np.column_stack(
        [
            np.full((len(keep),), float(iid), dtype=np.float32),
            b_np[:, 0],
            b_np[:, 1],
            w_np,
            h_np,
            s_np,
            c_np,
        ]
    ).astype(np.float32, copy=False)
    return arr


@torch.no_grad()
def evaluate_multi_models_streaming(
    dino,
    model_groups,
    query_items,
    cat_ids,
    eval_size=896,
    batch_size=8,
    per_level_top=250,
    max_dets=100,
    device="cuda:0",
):
    """Run DINOv2 ONCE per batch and stream proposals + scoring across all model/prototype configs.

    Args:
        model_groups: list of dicts:
            {
                "model": SpecProNet (eval, on GPU),
                "use_decontam": bool,
                "use_box_refine": bool,
                "heads": [(head_key, protos, valid_mask), ...]
            }
    Returns:
        dets_by_key: dict[head_key -> list of COCO det dicts]
        efficiency: dict measuring single-model backbone+SpecProNet inference speed & VRAM.
    """
    dets_by_key = {}
    for mg in model_groups:
        mg["model"].eval()
        for h_entry in mg["heads"]:
            hk = h_entry[0]
            dets_by_key[hk] = []

    torch.cuda.reset_peak_memory_stats(device)
    t_dino = 0.0
    t_single_head = 0.0
    t_start = time.time()

    for i0 in range(0, len(query_items), batch_size):
        chunk = query_items[i0 : i0 + batch_size]
        imgs_t, meta = [], []
        for iid, path, _ in chunk:
            im = cv2.imread(path)
            if im is None:
                im = np.zeros((eval_size, eval_size, 3), dtype=np.uint8)
            else:
                im = im[:, :, ::-1]
            H0, W0 = im.shape[:2]
            im_r = cv2.resize(im, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
            imgs_t.append(torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float() / 255.0)
            meta.append((iid, H0, W0))

        batch_img = torch.stack(imgs_t, dim=0).to(device, non_blocking=True)
        td0 = time.time()
        f12, f24 = extract_dino_l12_l24(dino, batch_img)
        t_dino += time.time() - td0
        cached_key = None
        cached_val = None

        for mg_idx, mg in enumerate(model_groups):
            m = mg["model"]
            use_dec = mg.get("use_decontam", True)
            use_ref = mg.get("use_box_refine", True)
            ring_keep = mg.get("ring_keep_ratio", 0.60)
            bg_mode = mg.get("bg_mode", "ring")
            gate_mode = mg.get("gate_mode", "learned")
            if hasattr(m, "set_gate_mode"):
                m.set_gate_mode(gate_mode)
            lam = None if use_dec else 0.0

            th0 = time.time() if mg_idx == 0 else 0.0
            feat_key = (id(m), gate_mode)
            if feat_key == cached_key and cached_val is not None:
                fpn_feats, sem_maps, prop_boxes, prop_scores = cached_val
            else:
                cached_val = None
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    fpn_feats, sem_maps, _, (objs, ctrs, regs) = m(batch_img, f12, f24)
                prop_boxes, prop_scores = m.rpn_head.decode_proposals(
                    objs, ctrs, regs, (eval_size, eval_size), per_level_top=per_level_top, min_size=3.0
                )
                # Pre-filter overlapping/redundant proposals BEFORE expensive RoI+Ring extraction (~3x speedup)
                pre_cap = 260 if max_dets > 100 else 220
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
                cached_key = feat_key
                cached_val = (fpn_feats, sem_maps, prop_boxes, prop_scores)

            all_clean, all_bg, all_raw, all_fpn = m.extract_routed_roi_and_ring_batch(
                fpn_feats,
                sem_maps,
                prop_boxes,
                (eval_size, eval_size),
                base_lam=lam,
                ring_keep_ratio=ring_keep,
                bg_mode=bg_mode,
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
                pb_b = m.refine_boxes(prop_boxes[b], all_fpn[s:e], (eval_size, eval_size)) if use_ref else prop_boxes[b]
                refined_list.append(pb_b)

            l24_c_all, l24_b_all, l24_r_all = extract_l24_routed_ring_batch(
                f24,
                refined_list,
                (eval_size, eval_size),
                base_lam=(0.45 if use_dec else 0.0),
                ring_keep_ratio=ring_keep,
                bg_mode=bg_mode,
            )

            off = 0
            for b, (iid, H0, W0) in enumerate(meta):
                n = len(prop_boxes[b])
                if n == 0:
                    continue
                s, e = off, off + n
                off = e
                pb = refined_list[b]
                ps = prop_scores[b]
                qc = all_clean[s:e]
                qb = all_bg[s:e]
                qr = all_raw[s:e]
                lc = l24_c_all[s:e]
                lb = l24_b_all[s:e]
                lr_v = l24_r_all[s:e]

                keep = nms(pb, ps, 0.62)
                pb_eval = pb[keep]
                pb_orig = pb_eval.clone()
                pb_orig[:, [0, 2]] *= W0 / float(eval_size)
                pb_orig[:, [1, 3]] *= H0 / float(eval_size)
                ps_k = ps[keep]

                for h_entry in mg["heads"]:
                    hk, protos, valid_mask = h_entry[0], h_entry[1], h_entry[2]
                    h_opts = h_entry[3] if len(h_entry) > 3 else {}
                    arr = _score_single_image_proposals(
                        iid,
                        pb_orig,
                        pb_eval,
                        ps_k,
                        qc[keep],
                        qr[keep],
                        qb[keep],
                        lc[keep],
                        lr_v[keep],
                        lb[keep],
                        protos,
                        valid_mask,
                        cat_ids,
                        ring_penalty=h_opts.get("ring_penalty", 0.30),
                        max_dets=max_dets,
                        use_decontam=h_opts.get("use_decontam", use_dec),
                        dual_space_mode=h_opts.get("dual_space_mode", mg.get("dual_space_mode", "adaptive")),
                        device=device,
                    )
                    if len(arr) > 0:
                        dets_by_key[hk].append(arr)
            if mg_idx == 0:
                t_single_head += time.time() - th0
        cached_val = None

    for hk in list(dets_by_key.keys()):
        chunks = dets_by_key[hk]
        dets_by_key[hk] = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 7), dtype=np.float32)

    single_model_sec = t_dino + t_single_head
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    efficiency = {
        "frames": len(query_items),
        "single_model_sec": round(single_model_sec, 2),
        "total_wall_sec": round(time.time() - t_start, 2),
        "fps": round(len(query_items) / max(single_model_sec, 1e-4), 2),
        "ms_per_frame": round(1000.0 * single_model_sec / max(len(query_items), 1), 2),
        "peak_vram_mb": round(vram_mb, 1),
    }
    return dets_by_key, efficiency
