import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from specpro_net import nwd_loss, giou_loss

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def enable_dino_sdpa(dino):
    """Replace un-fused MemEffAttention forward with PyTorch native FlashAttention SDPA."""
    count = 0
    for mod in dino.modules():
        if hasattr(mod, "qkv") and hasattr(mod, "num_heads") and hasattr(mod, "proj"):
            def _make_fwd(m):
                def _fwd(x, attn_bias=None):
                    if attn_bias is not None:
                        raise NotImplementedError("attn_bias not supported in SDPA patch")
                    B, N, C = x.shape
                    qkv = m.qkv(x).reshape(B, N, 3, m.num_heads, C // m.num_heads).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv.unbind(0)
                    dp = m.attn_drop.p if m.training else 0.0
                    out = F.scaled_dot_product_attention(q, k, v, dropout_p=dp, is_causal=False)
                    out = out.transpose(1, 2).reshape(B, N, C)
                    return m.proj_drop(m.proj(out))
                return _fwd
            mod.forward = _make_fwd(mod)
            count += 1
    return count


@torch.no_grad()
def extract_dino_l12_l24(dino, img_01):
    """Extract reshaped DINOv2-L/14 intermediate features (Layer 12 and Layer 24).

    Args:
        dino: Frozen DINOv2 ViT model on GPU.
        img_01: Float tensor [B, 3, H, W] in [0, 1], H, W divisible by 14.
    Returns:
        (f12, f24): Float32 tensors of shape [B, 1024, H//14, W//14].
    """
    mean = img_01.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = img_01.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    x = (img_01 - mean) / std
    with torch.amp.autocast("cuda", dtype=torch.float16):
        feats = dino.get_intermediate_layers(x, n=[11, 23], reshape=True)
    return feats[0].float(), feats[1].float()


def sigmoid_focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    p = torch.sigmoid(logits)
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    alpha_factor = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    modulating = (1.0 - p_t) ** gamma
    return alpha_factor * modulating * ce


def compute_fcos_loss(
    objs, ctrs, regs, gt_boxes_list, strides, scale_ranges, img_hw, safe_bg_masks_list=None, box_param="ltrb"
):
    """Compute scale-balanced FCOS Focal + Centerness + (NWD + GIoU) proposal loss.
    When safe_bg_masks_list is provided ([B][lvl_i] bool mask of verified low-objectness pixels),
    negative focal loss is applied ONLY to verified background pixels, avoiding false negatives
    on unannotated objects in sparse few-shot images.
    """
    H, W = img_hw
    device = objs[0].device
    B = len(gt_boxes_list)

    all_obj_logits, all_obj_targets, all_obj_weights = [], [], []
    all_ctr_logits, all_ctr_targets = [], []
    all_pred_boxes, all_tgt_boxes, all_box_weights = [], [], []

    for lvl_i, stride in enumerate(strides):
        lo, hi = scale_ranges[lvl_i]
        hl, wl = objs[lvl_i].shape[-2:]
        ys = (torch.arange(hl, device=device, dtype=torch.float32) + 0.5) * stride
        xs = (torch.arange(wl, device=device, dtype=torch.float32) + 0.5) * stride
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        pts_x = gx.reshape(-1)  # [HW]
        pts_y = gy.reshape(-1)  # [HW]
        num_pts = pts_x.shape[0]

        for b in range(B):
            gt = gt_boxes_list[b].float()  # [M, 4]
            o_pred = objs[lvl_i][b, 0].reshape(-1)
            c_pred = ctrs[lvl_i][b, 0].reshape(-1)
            r_pred = regs[lvl_i][b].permute(1, 2, 0).reshape(-1, 4)

            if gt.numel() == 0:
                all_obj_logits.append(o_pred)
                all_obj_targets.append(torch.zeros_like(o_pred))
                if safe_bg_masks_list is not None:
                    all_obj_weights.append(safe_bg_masks_list[b][lvl_i].reshape(-1).float().to(device))
                else:
                    all_obj_weights.append(torch.ones_like(o_pred))
                continue

            # Size criterion using sqrt(area) so tiny square/elongated boxes align naturally with level routing
            bw = (gt[:, 2] - gt[:, 0]).clamp(min=1.0)
            bh = (gt[:, 3] - gt[:, 1]).clamp(min=1.0)
            gt_sz = torch.sqrt(bw * bh)
            areas = bw * bh  # [M]

            # Distances from each grid center to each GT edge: [num_pts, M]
            l = pts_x[:, None] - gt[None, :, 0]
            t = pts_y[:, None] - gt[None, :, 1]
            r = gt[None, :, 2] - pts_x[:, None]
            bt = gt[None, :, 3] - pts_y[:, None]
            ltrb = torch.stack([l, t, r, bt], dim=-1)  # [num_pts, M, 4]

            # Center sampling radius: expanded floor for tiny objects on fine levels so they always get >=1 positive
            cx = 0.5 * (gt[:, 0] + gt[:, 2])
            cy = 0.5 * (gt[:, 1] + gt[:, 3])
            radius = max(1.5 * stride, 0.75 * stride)
            in_center = (
                (torch.abs(pts_x[:, None] - cx[None, :]) <= radius)
                & (torch.abs(pts_y[:, None] - cy[None, :]) <= radius)
            )
            # For tiny boxes smaller than 2*stride, allow points in center radius even slightly outside edge,
            # otherwise require point strictly inside GT box as well.
            tiny_mask = (bw < 2.0 * stride) | (bh < 2.0 * stride)
            in_gt = ltrb.min(dim=-1).values > 0.0
            in_box = torch.where(tiny_mask[None, :], in_center, in_gt & in_center)

            in_scale = (gt_sz[None, :] >= lo) & (gt_sz[None, :] <= hi)
            valid = in_box & in_scale  # [num_pts, M]

            # Fallback for level 0: ensure very tiny objects (<6px) at least assign closest grid point
            if lvl_i == 0:
                tiny_unmatched = (gt_sz <= hi) & (valid.sum(dim=0) == 0)
                if tiny_unmatched.any():
                    d2 = (pts_x[:, None] - cx[None, :]) ** 2 + (pts_y[:, None] - cy[None, :]) ** 2
                    best_pt = d2[:, tiny_unmatched].argmin(dim=0)
                    valid[best_pt, tiny_unmatched] = True

            cand_area = torch.where(valid, areas[None, :], torch.full_like(valid, 1e12, dtype=torch.float32))
            min_area, matched_gt = cand_area.min(dim=1)
            pos_mask = min_area < 1e11

            o_tgt = pos_mask.float()
            all_obj_logits.append(o_pred)
            all_obj_targets.append(o_tgt)
            if safe_bg_masks_list is not None:
                sb = safe_bg_masks_list[b][lvl_i].reshape(-1).to(device)
                all_obj_weights.append((pos_mask | sb).float())
            else:
                all_obj_weights.append(torch.ones_like(o_pred))

            if pos_mask.any():
                m_idx = matched_gt[pos_mask]
                pos_x = pts_x[pos_mask]
                pos_y = pts_y[pos_mask]
                tgt_boxes = gt[m_idx]

                p0, p1, p2, p3 = r_pred[pos_mask].unbind(-1)
                if box_param == "cxcywh":
                    # Signed center offset + positive (w, h): unbiased even for out-of-box tiny fallback points
                    pcx = pos_x + p0
                    pcy = pos_y + p1
                    pred_boxes = torch.stack(
                        [pcx - 0.5 * p2, pcy - 0.5 * p3, pcx + 0.5 * p2, pcy + 0.5 * p3], dim=-1
                    )
                    # Smooth NWD-IoU localization quality target (never collapses to 0 outside tiny boxes)
                    with torch.no_grad():
                        pb_d = pred_boxes.detach()
                        nwd_q = (1.0 - nwd_loss(pb_d, tgt_boxes, constant=12.8)).clamp(0.0, 1.0)
                        lt_i = torch.maximum(pb_d[:, :2], tgt_boxes[:, :2])
                        rb_i = torch.minimum(pb_d[:, 2:], tgt_boxes[:, 2:])
                        wh_i = (rb_i - lt_i).clamp(min=0.0)
                        inter_i = wh_i[:, 0] * wh_i[:, 1]
                        ap_i = (pb_d[:, 2] - pb_d[:, 0]).clamp(min=0.0) * (pb_d[:, 3] - pb_d[:, 1]).clamp(min=0.0)
                        at_i = (tgt_boxes[:, 2] - tgt_boxes[:, 0]).clamp(min=0.0) * (tgt_boxes[:, 3] - tgt_boxes[:, 1]).clamp(min=0.0)
                        iou_q = (inter_i / (ap_i + at_i - inter_i).clamp(min=1e-6)).clamp(0.0, 1.0)
                        ctr_tgt = (0.5 * nwd_q + 0.5 * iou_q).clamp(0.05, 1.0)
                    box_w = ctr_tgt.detach().clamp(min=0.25)
                else:
                    pos_ltrb = ltrb[pos_mask, m_idx].clamp(min=0.0)
                    pred_boxes = torch.stack(
                        [pos_x - p0, pos_y - p1, pos_x + p2, pos_y + p3], dim=-1
                    )
                    lr_min = torch.minimum(pos_ltrb[:, 0], pos_ltrb[:, 2])
                    lr_max = torch.maximum(pos_ltrb[:, 0], pos_ltrb[:, 2]).clamp(min=1e-4)
                    tb_min = torch.minimum(pos_ltrb[:, 1], pos_ltrb[:, 3])
                    tb_max = torch.maximum(pos_ltrb[:, 1], pos_ltrb[:, 3]).clamp(min=1e-4)
                    ctr_tgt = torch.sqrt((lr_min / lr_max) * (tb_min / tb_max)).clamp(0.0, 1.0)
                    box_w = ctr_tgt.detach().clamp(min=0.1)

                all_ctr_logits.append(c_pred[pos_mask])
                all_ctr_targets.append(ctr_tgt)
                all_pred_boxes.append(pred_boxes)
                all_tgt_boxes.append(tgt_boxes)
                all_box_weights.append(box_w)

    obj_logits_cat = torch.cat(all_obj_logits, dim=0)
    obj_targets_cat = torch.cat(all_obj_targets, dim=0)
    obj_weights_cat = torch.cat(all_obj_weights, dim=0)

    if all_pred_boxes:
        num_pos = sum(x.shape[0] for x in all_pred_boxes)
        norm = max(float(num_pos), 1.0)
        loss_obj = (sigmoid_focal_loss(obj_logits_cat, obj_targets_cat) * obj_weights_cat).sum() / norm

        ctr_logits_cat = torch.cat(all_ctr_logits, dim=0)
        ctr_targets_cat = torch.cat(all_ctr_targets, dim=0)
        loss_ctr = F.binary_cross_entropy_with_logits(ctr_logits_cat, ctr_targets_cat, reduction="mean")

        pred_cat = torch.cat(all_pred_boxes, dim=0)
        tgt_cat = torch.cat(all_tgt_boxes, dim=0)
        w_cat = torch.cat(all_box_weights, dim=0)
        w_sum = w_cat.sum().clamp(min=1e-4)

        l_nwd = (nwd_loss(pred_cat, tgt_cat, constant=12.8) * w_cat).sum() / w_sum
        l_giou = (giou_loss(pred_cat, tgt_cat) * w_cat).sum() / w_sum
        loss_box = 0.6 * l_nwd + 0.8 * l_giou
    else:
        loss_obj = (sigmoid_focal_loss(obj_logits_cat, obj_targets_cat) * obj_weights_cat).mean()
        loss_ctr = objs[0].sum() * 0.0
        loss_box = objs[0].sum() * 0.0
        num_pos = 0

    return loss_obj, loss_ctr, loss_box, num_pos


def build_jittered_boxes(gt_boxes_list, img_hw):
    H, W = img_hw
    jit_list = []
    for gt_b in gt_boxes_list:
        if gt_b.numel() == 0:
            jit_list.append(gt_b.float())
            continue
        gb = gt_b.float()
        bw = (gb[:, 2] - gb[:, 0]).clamp(min=2.0)
        bh = (gb[:, 3] - gb[:, 1]).clamp(min=2.0)
        cx = 0.5 * (gb[:, 0] + gb[:, 2]) + (torch.rand_like(bw) * 0.24 - 0.12) * bw
        cy = 0.5 * (gb[:, 1] + gb[:, 3]) + (torch.rand_like(bh) * 0.24 - 0.12) * bh
        nw = bw * torch.exp(torch.rand_like(bw) * 0.30 - 0.15)
        nh = bh * torch.exp(torch.rand_like(bh) * 0.30 - 0.15)
        jit = torch.stack(
            [
                (cx - 0.5 * nw).clamp(0, W - 1),
                (cy - 0.5 * nh).clamp(0, H - 1),
                (cx + 0.5 * nw).clamp(1, W),
                (cy + 0.5 * nh).clamp(1, H),
            ],
            dim=1,
        )
        jit[:, 2] = torch.maximum(jit[:, 2], jit[:, 0] + 1.0)
        jit[:, 3] = torch.maximum(jit[:, 3], jit[:, 1] + 1.0)
        jit_list.append(jit)
    return jit_list


def compute_proto_and_refine_loss(
    aux_dict,
    sem_maps,
    gt_boxes_list,
    gt_labels_list,
    img_hw,
    anchor_mode="ortho_reg",
):
    """Open-set prototype contrastive + ring separation + L24 fidelity + box refinement losses."""
    H, W = img_hw
    device = sem_maps[0].device

    l24_anc_map = aux_dict["l24_anc_map"]
    roi_outputs = aux_dict["roi_outputs"]
    jit_refined_list = aux_dict["jit_refined"]
    scale = aux_dict["scale"]
    l24_weight = aux_dict["l24_weight"]
    _, _, Hf24, Wf24 = l24_anc_map.shape

    fg_clean_list, fg_raw_list, bg_list, l24_roi_list, label_list, sz_list = [], [], [], [], [], []
    refined_cat_list, jit_gt_list = [], []

    for b, (gt_b, lbl_b) in enumerate(zip(gt_boxes_list, gt_labels_list)):
        if gt_b.numel() == 0:
            continue
        gt_b = gt_b.float()
        fg_clean, bg_mean, fg_raw, _ = roi_outputs[b]

        bf24 = gt_b.clone()
        bf24[:, [0, 2]] *= Wf24 / float(W)
        bf24[:, [1, 3]] *= Hf24 / float(H)
        bf24[:, 2] = torch.maximum(bf24[:, 2], bf24[:, 0] + 1e-2)
        bf24[:, 3] = torch.maximum(bf24[:, 3], bf24[:, 1] + 1e-2)
        rois24 = torch.cat([torch.zeros((len(gt_b), 1), device=device), bf24], dim=1)
        l24_vec = F.normalize(
            roi_align(l24_anc_map[b : b + 1], rois24, output_size=(3, 3), spatial_scale=1.0, aligned=True).mean(dim=(2, 3)),
            dim=1,
        )

        sz = torch.sqrt(((gt_b[:, 2] - gt_b[:, 0]) * (gt_b[:, 3] - gt_b[:, 1])).clamp(min=1.0))
        fg_clean_list.append(fg_clean)
        fg_raw_list.append(fg_raw)
        bg_list.append(bg_mean)
        l24_roi_list.append(l24_vec)
        label_list.append(lbl_b.long().to(device))
        sz_list.append(sz)

        refined_cat_list.append(jit_refined_list[b])
        jit_gt_list.append(gt_b)

    if not fg_clean_list:
        z = scale * 0.0 + sum(r.sum() * 0.0 for r in jit_refined_list)
        return z, z, z, z

    fg_clean_all = torch.cat(fg_clean_list, dim=0)
    fg_raw_all = torch.cat(fg_raw_list, dim=0)
    bg_all = torch.cat(bg_list, dim=0)
    l24_all = torch.cat(l24_roi_list, dim=0)
    lbl_all = torch.cat(label_list, dim=0)
    sz_all = torch.cat(sz_list, dim=0)

    # 1. Local Ring Decontamination Margin Loss (sharpens object vs adjacent background)
    sim_raw_bg = (fg_raw_all * bg_all).sum(dim=1)
    sim_clean_bg = (fg_clean_all * bg_all).sum(dim=1)
    loss_ring = F.relu(sim_raw_bg - 0.35).mean() + 0.5 * F.relu(sim_clean_bg - 0.10).mean()

    # 2. Cross-scale L24 anchor fidelity on >= 32px objects + optional row-orthogonal anchor regularizer
    if anchor_mode in ("ortho_reg", "ortho_align_nogram"):
        is_ml = sz_all >= 32.0
        if is_ml.any():
            loss_l24 = (1.0 - (fg_raw_all[is_ml] * l24_all[is_ml]).sum(dim=1)).mean()
        else:
            loss_l24 = (1.0 - (fg_raw_all * l24_all).sum(dim=1)).mean() * 0.25

        if anchor_mode == "ortho_reg":
            W_anc = l24_weight.view(l24_anc_map.shape[1], -1).float()
            gram = torch.matmul(W_anc, W_anc.t())
            eye = torch.eye(gram.shape[0], device=device)
            loss_l24 = loss_l24 + 0.02 * F.mse_loss(gram, eye)
    else:
        loss_l24 = scale * 0.0

    # 3. Supervised Contrastive InfoNCE against cross-class GT objects AND all ring backgrounds
    N = fg_clean_all.shape[0]
    if N >= 2:
        bank = torch.cat([fg_clean_all, bg_all], dim=0)  # [2N, D]
        logits = scale * torch.matmul(fg_clean_all, bank.t())  # [N, 2N]

        self_mask = torch.zeros_like(logits, dtype=torch.bool)
        self_mask.scatter_(1, torch.arange(N, device=device)[:, None], True)
        logits = logits.masked_fill(self_mask, -1e4)

        same_cls = (lbl_all[:, None] == lbl_all[None, :])
        same_cls.fill_diagonal_(False)
        pos_mask = torch.cat([same_cls, torch.zeros((N, N), device=device, dtype=torch.bool)], dim=1)

        log_prob = F.log_softmax(logits, dim=1)
        pos_cnt = pos_mask.sum(dim=1)
        valid_anc = pos_cnt > 0
        if valid_anc.any():
            loss_nce = -((log_prob * pos_mask.float()).sum(dim=1)[valid_anc] / pos_cnt[valid_anc].float()).mean()
        else:
            loss_nce = scale * 0.0 + F.relu(0.30 + (fg_clean_all * bg_all).sum(dim=1)).mean()
    else:
        loss_nce = scale * 0.0

    # 4. Stage-2 Box Refinement loss
    refined = torch.cat(refined_cat_list, dim=0)
    jit_gt = torch.cat(jit_gt_list, dim=0)
    loss_refine = 0.5 * nwd_loss(refined, jit_gt, constant=12.8).mean() + 0.8 * giou_loss(refined, jit_gt).mean()

    return loss_nce, loss_ring, loss_l24, loss_refine
