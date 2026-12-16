import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align, nms


class HaarDWT2D(nn.Module):
    """Exact orthonormal 2D Haar Discrete Wavelet Transform (stride=2)."""

    def __init__(self):
        super().__init__()
        ll = torch.tensor([[0.5, 0.5], [0.5, 0.5]], dtype=torch.float32)
        lh = torch.tensor([[-0.5, -0.5], [0.5, 0.5]], dtype=torch.float32)
        hl = torch.tensor([[-0.5, 0.5], [-0.5, 0.5]], dtype=torch.float32)
        hh = torch.tensor([[0.5, -0.5], [-0.5, 0.5]], dtype=torch.float32)
        filters = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)  # [4, 1, 2, 2]
        self.register_buffer("filters", filters)

    def forward(self, x):
        # x: [B, C, H, W] -> returns ll: [B, C, H/2, W/2], hf: [B, 3*C, H/2, W/2]
        b, c, h, w = x.shape
        if h % 2 != 0 or w % 2 != 0:
            x = F.pad(x, (0, w % 2, 0, h % 2), mode="reflect")
        weight = self.filters.to(dtype=x.dtype, device=x.device).repeat(c, 1, 1, 1)  # [4*C, 1, 2, 2]
        out = F.conv2d(x, weight, stride=2, groups=c)  # [B, 4*C, H/2, W/2]
        out = out.view(b, c, 4, out.shape[2], out.shape[3])
        ll = out[:, :, 0]
        hf = out[:, :, 1:].reshape(b, 3 * c, out.shape[3], out.shape[4])
        return ll, hf


class ConvGNAct(nn.Module):
    def __init__(self, in_c, out_c, k=3, s=1, p=1, groups=1):
        super().__init__()
        g = min(32, out_c)
        while out_c % g != 0:
            g -= 1
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, k, stride=s, padding=p, groups=groups, bias=False),
            nn.GroupNorm(g, out_c),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SpecStem(nn.Module):
    """Lightweight Wavelet-Residual High-Frequency Stem producing strides 4, 8, 16."""

    def __init__(self, c2=128, c3=192, c4=256):
        super().__init__()
        self.dwt = HaarDWT2D()
        # Level 1 (stride 2): RGB(3) -> conv(48) + DWT_HF(9) -> 64
        self.s1_conv = ConvGNAct(3, 48, k=3, s=2, p=1)
        self.s1_hf = ConvGNAct(9, 16, k=3, s=1, p=1)
        self.s1_fuse = ConvGNAct(64, 64, k=3, s=1, p=1)

        # Level 2 (stride 4): DWT on 64ch -> LL(64) + HF(192) -> c2
        self.s2_ll = ConvGNAct(64, 64, k=3, s=1, p=1)
        self.s2_hf = ConvGNAct(192, 64, k=3, s=1, p=1)
        self.s2_fuse = nn.Sequential(
            ConvGNAct(128, c2, k=3, s=1, p=1),
            ConvGNAct(c2, c2, k=3, s=1, p=1),
        )

        # Level 3 (stride 8): DWT on c2 -> LL(c2) + HF(3*c2) -> c3
        self.s3_ll = ConvGNAct(c2, c3 // 2, k=3, s=1, p=1)
        self.s3_hf = ConvGNAct(3 * c2, c3 // 2, k=3, s=1, p=1)
        self.s3_fuse = ConvGNAct(c3, c3, k=3, s=1, p=1)

        # Level 4 (stride 16)
        self.s4_down = nn.Sequential(
            ConvGNAct(c3, c4, k=3, s=2, p=1),
            ConvGNAct(c4, c4, k=3, s=1, p=1),
        )

    def forward(self, img):
        _, hf1 = self.dwt(img)  # [B, 9, H/2, W/2]
        x1 = self.s1_fuse(torch.cat([self.s1_conv(img), self.s1_hf(hf1)], dim=1))  # stride 2

        ll2, hf2 = self.dwt(x1)  # stride 4
        p2_hf = self.s2_fuse(torch.cat([self.s2_ll(ll2), self.s2_hf(hf2)], dim=1))

        ll3, hf3 = self.dwt(p2_hf)  # stride 8
        p3_hf = self.s3_fuse(torch.cat([self.s3_ll(ll3), self.s3_hf(hf3)], dim=1))

        p4_hf = self.s4_down(p3_hf)  # stride 16
        return p2_hf, p3_hf, p4_hf


class RGBConvStem(nn.Module):
    """Parameter-matched (~2.32M vs SpecStem ~2.29M) standard strided-RGB CNN stem without Haar DWT."""

    def __init__(self, c2=128, c3=192, c4=256):
        super().__init__()
        self.s1 = nn.Sequential(
            ConvGNAct(3, 64, k=3, s=2, p=1),
            ConvGNAct(64, 64, k=3, s=1, p=1),
        )
        self.s2 = nn.Sequential(
            ConvGNAct(64, c2, k=3, s=2, p=1),
            ConvGNAct(c2, c2, k=3, s=1, p=1),
            ConvGNAct(c2, c2, k=3, s=1, p=1),
        )
        self.s3 = nn.Sequential(
            ConvGNAct(c2, c3, k=3, s=2, p=1),
            ConvGNAct(c3, c3, k=3, s=1, p=1),
            ConvGNAct(c3, c3, k=3, s=1, p=1),
        )
        self.s4 = nn.Sequential(
            ConvGNAct(c3, c4, k=3, s=2, p=1),
            ConvGNAct(c4, c4, k=3, s=1, p=1),
        )

    def forward(self, img):
        x1 = self.s1(img)
        p2 = self.s2(x1)
        p3 = self.s3(p2)
        p4 = self.s4(p3)
        return p2, p3, p4


class SemanticGatedFusion(nn.Module):
    """Fuses upsampled VFM semantics with high-frequency wavelet details via a spatial semantic gate."""

    def __init__(self, sem_c, hf_c, out_c, fusion_mode="gated"):
        super().__init__()
        self.fusion_mode = fusion_mode  # "gated" | "static"
        self.gate_mode = "learned"  # "learned" | "zero" (w/o wavelet HF) | "ones" (un-gated HF)
        self.hf_proj = ConvGNAct(hf_c, out_c, k=1, s=1, p=0)
        if fusion_mode == "static":
            self.static_logit = nn.Parameter(torch.zeros(1))
        else:
            self.gate = nn.Sequential(
                nn.Conv2d(sem_c + out_c, out_c // 2, 3, padding=1, bias=False),
                nn.GroupNorm(8, out_c // 2),
                nn.SiLU(inplace=True),
                nn.Conv2d(out_c // 2, 1, 1),
                nn.Sigmoid(),
            )
        self.refine = nn.Sequential(
            ConvGNAct(sem_c + out_c, out_c, k=3, s=1, p=1),
            ConvGNAct(out_c, out_c, k=3, s=1, p=1),
        )

    def forward(self, sem, hf):
        hf_p = self.hf_proj(hf)
        if self.fusion_mode == "static":
            g_scalar = torch.sigmoid(self.static_logit).to(dtype=sem.dtype)
            g = g_scalar.view(1, 1, 1, 1).expand(sem.shape[0], 1, sem.shape[2], sem.shape[3])
        else:
            g = self.gate(torch.cat([sem, hf_p], dim=1))
        if self.gate_mode == "zero":
            g = torch.zeros_like(g)
        elif self.gate_mode == "ones":
            g = torch.ones_like(g)
        hf_gated = hf_p * g
        return self.refine(torch.cat([sem, hf_gated], dim=1)), g


class FSCUpsampler(nn.Module):
    """Frequency-Spatial Collaborative VFM Upsampler -> P2(s=4), P3(s=8), P4(s=16), P5(s=32) + semantic embeddings."""

    def __init__(self, dino_dim=1024, fpn_dim=256, proto_dim=256, stem_type="haar", anchor_mode="ortho_reg", fusion_mode="gated"):
        super().__init__()
        self.stem_type = stem_type
        self.anchor_mode = anchor_mode
        self.fusion_mode = fusion_mode
        if stem_type == "haar":
            self.stem = SpecStem(c2=128, c3=192, c4=256)
        elif stem_type == "rgb_conv":
            self.stem = RGBConvStem(c2=128, c3=192, c4=256)
        else:
            raise ValueError(f"Unknown stem_type: {stem_type}")
        # Project multi-layer DINOv2 (L12 structural + L24 semantic)
        self.proj_l24 = ConvGNAct(dino_dim, fpn_dim, k=1, s=1, p=0)
        self.proj_l12 = ConvGNAct(dino_dim, fpn_dim, k=1, s=1, p=0)
        self.vfm_mix = ConvGNAct(fpn_dim * 2, fpn_dim, k=3, s=1, p=1)

        # Top-down semantic-gated pyramid
        self.p5_conv = ConvGNAct(fpn_dim, fpn_dim, k=3, s=2, p=1)
        self.fuse_p4 = SemanticGatedFusion(fpn_dim, 256, fpn_dim, fusion_mode=fusion_mode)
        self.fuse_p3 = SemanticGatedFusion(fpn_dim, 192, fpn_dim, fusion_mode=fusion_mode)
        self.fuse_p2 = SemanticGatedFusion(fpn_dim, 128, fpn_dim, fusion_mode=fusion_mode)

        # Semantic-preserving projection into unified 256-D cosine prototype space
        self.sem_head = nn.Sequential(
            ConvGNAct(fpn_dim, proto_dim, k=3, s=1, p=1),
            nn.Conv2d(proto_dim, proto_dim, 1),
        )
        self.l24_anchor = nn.Conv2d(dino_dim, proto_dim, 1, bias=False)
        if anchor_mode in ("ortho_reg", "ortho_align_nogram"):
            nn.init.orthogonal_(self.l24_anchor.weight.view(proto_dim, dino_dim))
        self.res_alpha = nn.Parameter(torch.tensor(0.25))
        if anchor_mode == "none":
            self.l24_anchor.weight.requires_grad_(False)
            self.res_alpha.requires_grad_(False)

    def forward(self, img, f12, f24):
        # img: [B, 3, H, W], H,W multiples of 224 (e.g., 672 or 896)
        H, W = img.shape[-2:]
        p2_hf, p3_hf, p4_hf = self.stem(img)  # strides 4, 8, 16

        s24 = self.proj_l24(f24)
        s12 = self.proj_l12(f12)
        s_vfm = self.vfm_mix(torch.cat([s24, s12], dim=1))  # [B, 256, H/14, W/14]

        # Align VFM grid to stride-16 (H/16, W/16)
        s_p4 = F.interpolate(s_vfm, size=p4_hf.shape[-2:], mode="bilinear", align_corners=False)
        p4, g4 = self.fuse_p4(s_p4, p4_hf)
        p5 = self.p5_conv(p4)

        p4_up = F.interpolate(p4, size=p3_hf.shape[-2:], mode="bilinear", align_corners=False)
        p3, g3 = self.fuse_p3(p4_up, p3_hf)

        p3_up = F.interpolate(p3, size=p2_hf.shape[-2:], mode="bilinear", align_corners=False)
        p2, g2 = self.fuse_p2(p3_up, p2_hf)

        # Prototype-space feature maps (anchored to L24 unless anchor_mode == 'none')
        if self.anchor_mode == "none":
            sem_maps = [F.normalize(self.sem_head(p), dim=1) for p in (p2, p3, p4, p5)]
        else:
            l24_proj = self.l24_anchor(f24)
            sem_maps = []
            for p in (p2, p3, p4, p5):
                anc = F.interpolate(l24_proj, size=p.shape[-2:], mode="bilinear", align_corners=False)
                sem = anc + self.res_alpha * self.sem_head(p)
                sem_maps.append(F.normalize(sem, dim=1))

        return (p2, p3, p4, p5), sem_maps, (g2, g3, g4)


class ScaleBalancedProposalHead(nn.Module):
    """FCOS-style Anchor-Free Objectness + Box Head across P2, P3, P4, P5.
    Supports:
      - box_param='ltrb': legacy non-negative LTRB parameterization
      - box_param='cxcywh': signed center offset (dx, dy) + positive (w, h) for unbiased out-of-box tiny fallback
    """

    def __init__(self, in_c=256, box_param="ltrb"):
        super().__init__()
        self.box_param = box_param
        self.strides = [4, 8, 16, 32]
        self.scale_ranges = [(0.0, 28.0), (20.0, 68.0), (52.0, 156.0), (120.0, 2000.0)]
        self.cls_tower = nn.Sequential(
            ConvGNAct(in_c, in_c, 3, 1, 1),
            ConvGNAct(in_c, in_c, 3, 1, 1),
        )
        self.reg_tower = nn.Sequential(
            ConvGNAct(in_c, in_c, 3, 1, 1),
            ConvGNAct(in_c, in_c, 3, 1, 1),
        )
        self.obj_logits = nn.Conv2d(in_c, 1, 3, padding=1)
        self.ctr_logits = nn.Conv2d(in_c, 1, 3, padding=1)
        self.bbox_reg = nn.Conv2d(in_c, 4, 3, padding=1)
        self.scales = nn.Parameter(torch.ones(4))
        nn.init.constant_(self.obj_logits.bias, -2.5)

    def forward(self, feats):
        objs, ctrs, regs = [], [], []
        for idx, p in enumerate(feats):
            c_f = self.cls_tower(p)
            r_f = self.reg_tower(p)
            objs.append(self.obj_logits(c_f))
            ctrs.append(self.ctr_logits(r_f))
            raw = self.bbox_reg(r_f)
            sc = self.strides[idx] * F.softplus(self.scales[idx])
            if self.box_param == "cxcywh":
                # Signed center offset (dx, dy) allows exact representation of tiny boxes outside grid center
                dxy = raw[:, :2] * sc
                wh = F.softplus(raw[:, 2:]) * sc
                regs.append(torch.cat([dxy, wh], dim=1))
            else:
                # Legacy non-negative LTRB distance
                regs.append(F.softplus(raw) * sc)
        return objs, ctrs, regs

    @torch.no_grad()
    def decode_proposals(self, objs, ctrs, regs, img_hw, per_level_top=200, min_size=3.0):
        H, W = img_hw
        B = objs[0].shape[0]
        batch_boxes, batch_scores = [], []
        for b in range(B):
            all_b, all_s = [], []
            for lvl_i, s in enumerate(self.strides):
                o = torch.sigmoid(objs[lvl_i][b, 0])
                c = torch.sigmoid(ctrs[lvl_i][b, 0])
                sc = torch.sqrt(o * c).reshape(-1)
                reg = regs[lvl_i][b]  # [4, hl, wl]
                hl, wl = o.shape
                ys = (torch.arange(hl, device=o.device, dtype=reg.dtype) + 0.5) * s
                xs = (torch.arange(wl, device=o.device, dtype=reg.dtype) + 0.5) * s
                gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                gx = gx.reshape(-1)
                gy = gy.reshape(-1)
                p0, p1, p2, p3 = reg[0].reshape(-1), reg[1].reshape(-1), reg[2].reshape(-1), reg[3].reshape(-1)
                if self.box_param == "cxcywh":
                    cx = gx + p0
                    cy = gy + p1
                    boxes = torch.stack(
                        [
                            (cx - 0.5 * p2).clamp(0, W),
                            (cy - 0.5 * p3).clamp(0, H),
                            (cx + 0.5 * p2).clamp(0, W),
                            (cy + 0.5 * p3).clamp(0, H),
                        ],
                        dim=1,
                    )
                else:
                    boxes = torch.stack(
                        [
                            (gx - p0).clamp(0, W),
                            (gy - p1).clamp(0, H),
                            (gx + p2).clamp(0, W),
                            (gy + p3).clamp(0, H),
                        ],
                        dim=1,
                    )
                valid = ((boxes[:, 2] - boxes[:, 0]) >= min_size) & ((boxes[:, 3] - boxes[:, 1]) >= min_size)
                boxes, sc = boxes[valid], sc[valid]
                if len(boxes) == 0:
                    continue
                pre_k = min(1500, len(sc))
                top_idx = torch.argsort(sc, descending=True)[:pre_k]
                boxes, sc = boxes[top_idx], sc[top_idx]
                keep = nms(boxes, sc, 0.70)[:per_level_top]
                all_b.append(boxes[keep])
                all_s.append(sc[keep])
            if all_b:
                b_cat = torch.cat(all_b, dim=0)
                s_cat = torch.cat(all_s, dim=0)
                k2 = nms(b_cat, s_cat, 0.72)
                batch_boxes.append(b_cat[k2])
                batch_scores.append(s_cat[k2])
            else:
                batch_boxes.append(torch.empty((0, 4), device=objs[0].device))
                batch_scores.append(torch.empty((0,), device=objs[0].device))
        return batch_boxes, batch_scores


def nwd_loss(pred_boxes, target_boxes, constant=12.8):
    """Normalized Gaussian Wasserstein Distance loss for small/tiny bounding boxes."""
    px1, py1, px2, py2 = pred_boxes.unbind(-1)
    tx1, ty1, tx2, ty2 = target_boxes.unbind(-1)
    pcx, pcy = 0.5 * (px1 + px2), 0.5 * (py1 + py2)
    pw, ph = (px2 - px1).clamp(min=1e-3), (py2 - py1).clamp(min=1e-3)
    tcx, tcy = 0.5 * (tx1 + tx2), 0.5 * (ty1 + ty2)
    tw, th = (tx2 - tx1).clamp(min=1e-3), (ty2 - ty1).clamp(min=1e-3)
    w2_sq = (pcx - tcx) ** 2 + (pcy - tcy) ** 2 + 0.25 * ((pw - tw) ** 2 + (ph - th) ** 2)
    nwd = torch.exp(-torch.sqrt(w2_sq + 1e-7) / constant)
    return 1.0 - nwd


def giou_loss(pred_boxes, target_boxes):
    lt = torch.maximum(pred_boxes[:, :2], target_boxes[:, :2])
    rb = torch.minimum(pred_boxes[:, 2:], target_boxes[:, 2:])
    wh = (rb - lt).clamp(min=0.0)
    inter = wh[:, 0] * wh[:, 1]
    area_p = (pred_boxes[:, 2] - pred_boxes[:, 0]).clamp(min=0.0) * (
        pred_boxes[:, 3] - pred_boxes[:, 1]
    ).clamp(min=0.0)
    area_t = (target_boxes[:, 2] - target_boxes[:, 0]).clamp(min=0.0) * (
        target_boxes[:, 3] - target_boxes[:, 1]
    ).clamp(min=0.0)
    union = (area_p + area_t - inter).clamp(min=1e-6)
    iou = inter / union
    c_lt = torch.minimum(pred_boxes[:, :2], target_boxes[:, :2])
    c_rb = torch.maximum(pred_boxes[:, 2:], target_boxes[:, 2:])
    c_wh = (c_rb - c_lt).clamp(min=0.0)
    c_area = (c_wh[:, 0] * c_wh[:, 1]).clamp(min=1e-6)
    giou = iou - (c_area - union) / c_area
    return 1.0 - giou


class SpecProNet(nn.Module):
    """Complete Single-Pass Spectral-Resolved Few-Shot Small Object Detector."""

    def __init__(self, dino_dim=1024, fpn_dim=256, proto_dim=256, stem_type="haar", anchor_mode="ortho_reg", box_param="ltrb", fusion_mode="gated"):
        super().__init__()
        self.model_cfg = {
            "dino_dim": dino_dim,
            "fpn_dim": fpn_dim,
            "proto_dim": proto_dim,
            "stem_type": stem_type,
            "anchor_mode": anchor_mode,
            "box_param": box_param,
            "fusion_mode": fusion_mode,
        }
        self.upsampler = FSCUpsampler(
            dino_dim=dino_dim,
            fpn_dim=fpn_dim,
            proto_dim=proto_dim,
            stem_type=stem_type,
            anchor_mode=anchor_mode,
            fusion_mode=fusion_mode,
        )
        self.rpn_head = ScaleBalancedProposalHead(in_c=fpn_dim, box_param=box_param)
        self.box_refine = nn.Sequential(
            nn.Linear(fpn_dim, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 4),
        )
        nn.init.zeros_(self.box_refine[-1].weight)
        nn.init.zeros_(self.box_refine[-1].bias)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.ring_beta = nn.Parameter(torch.tensor(0.25))

    def forward(self, img, f12, f24, gt_boxes_list=None, jitter_boxes_list=None):
        fpn_feats, sem_maps, gates = self.upsampler(img, f12, f24)
        objs, ctrs, regs = self.rpn_head(fpn_feats)
        if gt_boxes_list is None:
            return fpn_feats, sem_maps, gates, (objs, ctrs, regs)

        H, W = img.shape[-2:]
        l24_anc_map = F.normalize(self.upsampler.l24_anchor(f24).float(), dim=1)
        # Batch both GT boxes and Jittered boxes together for a single vectorized pass
        cat_boxes = [torch.cat([gt_b.float(), jb.float()], dim=0) for gt_b, jb in zip(gt_boxes_list, jitter_boxes_list)]
        all_clean, all_bg, all_raw, all_fpn = self.extract_routed_roi_and_ring_batch(
            fpn_feats, sem_maps, cat_boxes, (H, W), base_lam=None
        )
        roi_outputs = []
        jit_refined_list = []
        any_gt = False
        offset = 0
        for b, (gt_b, jb) in enumerate(zip(gt_boxes_list, jitter_boxes_list)):
            n_g = len(gt_b)
            n_j = len(jb)
            if n_g > 0:
                any_gt = True
            s1, e1 = offset, offset + n_g
            s2, e2 = e1, e1 + n_j
            offset = e2
            roi_outputs.append((all_clean[s1:e1], all_bg[s1:e1], all_raw[s1:e1], all_fpn[s1:e1]))
            jit_refined_list.append(self.refine_boxes(jb, all_fpn[s2:e2], (H, W)))

        if not any_gt:
            dummy = 0.0 * (self.ring_beta + sum(p.sum() for p in self.box_refine.parameters()))
        else:
            dummy = self.logit_scale * 0.0
        scale = self.logit_scale.exp().clamp(max=40.0) + dummy
        return fpn_feats, sem_maps, gates, (objs, ctrs, regs), {
            "roi_outputs": roi_outputs,
            "jit_refined": jit_refined_list,
            "l24_anc_map": l24_anc_map,
            "scale": scale,
            "l24_weight": self.upsampler.l24_anchor.weight,
        }

    def forward_features(self, img, f12, f24):
        fpn_feats, sem_maps, gates = self.upsampler(img, f12, f24)
        objs, ctrs, regs = self.rpn_head(fpn_feats)
        return fpn_feats, sem_maps, gates, (objs, ctrs, regs)

    def set_gate_mode(self, mode="learned"):
        for m in (self.upsampler.fuse_p2, self.upsampler.fuse_p3, self.upsampler.fuse_p4):
            m.gate_mode = mode

    def extract_routed_roi_and_ring_batch(
        self, fpn_feats, sem_maps, boxes_list, img_hw, base_lam=None, ring_keep_ratio=0.60, bg_mode="ring"
    ):
        """Batch-vectorized version of extract_routed_roi_and_ring (4 roi_align calls total)."""
        if base_lam is None:
            base_lam = 0.20 + 0.60 * torch.sigmoid(self.ring_beta).float()
        H, W = img_hw
        device = sem_maps[0].device
        D = sem_maps[0].shape[1]
        C_fpn = fpn_feats[0].shape[1]

        b_idx_list, flat_boxes = [], []
        for b, bx in enumerate(boxes_list):
            if bx.numel() > 0:
                flat_boxes.append(bx.float())
                b_idx_list.append(torch.full((len(bx),), b, dtype=torch.float32, device=device))

        if not flat_boxes:
            ed = torch.empty((0, D), device=device, dtype=torch.float32)
            ef = torch.empty((0, C_fpn), device=device, dtype=torch.float32)
            return ed, ed, ed, ef

        boxes_xyxy = torch.cat(flat_boxes, dim=0)
        batch_ids = torch.cat(b_idx_list, dim=0)
        N = boxes_xyxy.shape[0]

        sz = torch.sqrt(
            ((boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])).clamp(min=1.0)
        )
        lvl_ids = torch.zeros((N,), dtype=torch.long, device=device)
        lvl_ids[(sz >= 28.0) & (sz < 68.0)] = 1
        lvl_ids[(sz >= 68.0) & (sz < 156.0)] = 2
        lvl_ids[sz >= 156.0] = 3

        fg_clean_all = torch.zeros((N, D), device=device, dtype=torch.float32)
        fg_raw_all = torch.zeros((N, D), device=device, dtype=torch.float32)
        bg_mean_all = torch.zeros((N, D), device=device, dtype=torch.float32)
        fpn_roi_all = torch.zeros((N, C_fpn), device=device, dtype=torch.float32)

        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, 7, device=device, dtype=torch.float32),
            torch.linspace(-1, 1, 7, device=device, dtype=torch.float32),
            indexing="ij",
        )
        w_ell = torch.exp(-2.0 * (xx**2 + yy**2))
        w_ell = (w_ell / w_ell.sum()).view(1, 1, 7, 7)

        mask_ring = torch.ones((11, 11), device=device, dtype=torch.bool)
        mask_ring[3:8, 3:8] = False

        for l in range(4):
            idx = (lvl_ids == l).nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                continue
            b_sub = boxes_xyxy[idx]
            bids = batch_ids[idx].unsqueeze(1)
            smap = sem_maps[l].float()
            fmap = fpn_feats[l].float()
            _, _, Hf, Wf = smap.shape
            sx, sy = Wf / float(W), Hf / float(H)

            bf = b_sub.clone()
            bf[:, [0, 2]] *= sx
            bf[:, [1, 3]] *= sy
            bf[:, 2] = torch.maximum(bf[:, 2], bf[:, 0] + 1e-3)
            bf[:, 3] = torch.maximum(bf[:, 3], bf[:, 1] + 1e-3)
            rois = torch.cat([bids, bf], dim=1)

            sp = roi_align(smap, rois, output_size=(7, 7), spatial_scale=1.0, aligned=True)
            fp = roi_align(fmap, rois, output_size=(7, 7), spatial_scale=1.0, aligned=True)
            fg_raw = F.normalize((sp * w_ell).sum(dim=(2, 3)), dim=1)
            fpn_vec = fp.mean(dim=(2, 3))

            if bg_mode in ("global_mean", "global_ncm"):
                # Single image-wide global mean centering per box's batch index
                img_means = F.normalize(smap.mean(dim=(2, 3)), dim=1)  # [B, D]
                bg_mean = img_means[batch_ids[idx].long()]
            else:
                cx = 0.5 * (b_sub[:, 0] + b_sub[:, 2])
                cy = 0.5 * (b_sub[:, 1] + b_sub[:, 3])
                bw = b_sub[:, 2] - b_sub[:, 0]
                bh = b_sub[:, 3] - b_sub[:, 1]
                rw = torch.clamp(bw * 2.6, min=20.0)
                rh = torch.clamp(bh * 2.6, min=20.0)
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
                rp = roi_align(smap, r_rois, output_size=(11, 11), spatial_scale=1.0, aligned=True)
                rtoks = F.normalize(rp[:, :, mask_ring].permute(0, 2, 1), dim=2)

                if ring_keep_ratio >= 0.999:
                    bg_mean = F.normalize(rtoks.mean(dim=1), dim=1)
                else:
                    sims = torch.bmm(rtoks, fg_raw.unsqueeze(2)).squeeze(2)
                    k_keep = max(1, int(round(ring_keep_ratio * sims.shape[1])))
                    _, idx_bg = torch.topk(sims, k=k_keep, dim=1, largest=False)
                    bg_toks = torch.gather(rtoks, 1, idx_bg.unsqueeze(2).expand(-1, -1, D))
                    bg_mean = F.normalize(bg_toks.mean(dim=1), dim=1)

            fg_bg_sim = (fg_raw * bg_mean).sum(dim=1, keepdim=True)
            # Scale-adaptive LRD: strong decontamination on small/tiny objects (<32px) with severe bleed,
            # gentle on large scenes (>64px) where coarse context aids discrimination.
            sz_sub = sz[idx].unsqueeze(1)
            scale_damp = torch.clamp((64.0 - sz_sub) / 40.0, min=0.20, max=1.0)
            lam = base_lam * scale_damp * torch.clamp(1.0 - 0.5 * torch.relu(fg_bg_sim - 0.75), min=0.25, max=1.0)
            fg_clean = F.normalize(fg_raw - lam * fg_bg_sim * bg_mean, dim=1)

            fg_clean_all[idx] = fg_clean
            fg_raw_all[idx] = fg_raw
            bg_mean_all[idx] = bg_mean
            fpn_roi_all[idx] = fpn_vec

        return fg_clean_all, bg_mean_all, fg_raw_all, fpn_roi_all

    def extract_routed_roi_and_ring(
        self, fpn_feats, sem_maps, boxes_xyxy, img_hw, batch_idx=0, base_lam=None, ring_keep_ratio=0.60, bg_mode="ring"
    ):
        """Route each box by scale to [P2, P3, P4, P5], extract Ellip ROI + Density-Filtered Local Ring."""
        if base_lam is None:
            base_lam = 0.20 + 0.60 * torch.sigmoid(self.ring_beta).float()
        H, W = img_hw
        boxes_xyxy = boxes_xyxy.float()
        N = boxes_xyxy.shape[0]
        D = sem_maps[0].shape[1]
        C_fpn = fpn_feats[0].shape[1]
        if N == 0:
            empty_d = torch.empty((0, D), device=boxes_xyxy.device, dtype=torch.float32)
            empty_f = torch.empty((0, C_fpn), device=boxes_xyxy.device, dtype=torch.float32)
            return empty_d, empty_d, empty_d, empty_f

        sz = torch.sqrt(
            ((boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])).clamp(min=1.0)
        )
        # Level routing: <28 -> P2(0), 28-68 -> P3(1), 68-156 -> P4(2), >=156 -> P5(3)
        lvl_ids = torch.zeros((N,), dtype=torch.long, device=boxes_xyxy.device)
        lvl_ids[(sz >= 28.0) & (sz < 68.0)] = 1
        lvl_ids[(sz >= 68.0) & (sz < 156.0)] = 2
        lvl_ids[sz >= 156.0] = 3

        fg_clean_all = torch.zeros((N, D), device=boxes_xyxy.device, dtype=torch.float32)
        fg_raw_all = torch.zeros((N, D), device=boxes_xyxy.device, dtype=torch.float32)
        bg_mean_all = torch.zeros((N, D), device=boxes_xyxy.device, dtype=torch.float32)
        fpn_roi_all = torch.zeros((N, C_fpn), device=boxes_xyxy.device, dtype=torch.float32)

        yy, xx = torch.meshgrid(
            torch.linspace(-1, 1, 7, device=boxes_xyxy.device, dtype=torch.float32),
            torch.linspace(-1, 1, 7, device=boxes_xyxy.device, dtype=torch.float32),
            indexing="ij",
        )
        w_ell = torch.exp(-2.0 * (xx**2 + yy**2))
        w_ell = (w_ell / w_ell.sum()).view(1, 1, 7, 7)

        mask_ring = torch.ones((11, 11), device=boxes_xyxy.device, dtype=torch.bool)
        mask_ring[3:8, 3:8] = False

        for l in range(4):
            idx = (lvl_ids == l).nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                continue
            b_sub = boxes_xyxy[idx]
            smap = sem_maps[l][batch_idx : batch_idx + 1].float()
            fmap = fpn_feats[l][batch_idx : batch_idx + 1].float()
            _, _, Hf, Wf = smap.shape
            sx, sy = Wf / float(W), Hf / float(H)

            bf = b_sub.clone()
            bf[:, [0, 2]] *= sx
            bf[:, [1, 3]] *= sy
            bf[:, 2] = torch.maximum(bf[:, 2], bf[:, 0] + 1e-3)
            bf[:, 3] = torch.maximum(bf[:, 3], bf[:, 1] + 1e-3)
            rois = torch.cat([torch.zeros((len(idx), 1), device=b_sub.device), bf], dim=1)

            sp = roi_align(smap, rois, output_size=(7, 7), spatial_scale=1.0, aligned=True)
            fp = roi_align(fmap, rois, output_size=(7, 7), spatial_scale=1.0, aligned=True)
            fg_raw = F.normalize((sp * w_ell).sum(dim=(2, 3)), dim=1)
            fpn_vec = fp.mean(dim=(2, 3))

            if bg_mode in ("global_mean", "global_ncm"):
                bg_mean = F.normalize(smap.mean(dim=(2, 3)), dim=1).expand(len(idx), -1)
            else:
                # Local peripheral ring
                cx = 0.5 * (b_sub[:, 0] + b_sub[:, 2])
                cy = 0.5 * (b_sub[:, 1] + b_sub[:, 3])
                bw = b_sub[:, 2] - b_sub[:, 0]
                bh = b_sub[:, 3] - b_sub[:, 1]
                rw = torch.clamp(bw * 2.6, min=20.0)
                rh = torch.clamp(bh * 2.6, min=20.0)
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
                r_rois = torch.cat([torch.zeros((len(idx), 1), device=b_sub.device), rb], dim=1)
                rp = roi_align(smap, r_rois, output_size=(11, 11), spatial_scale=1.0, aligned=True)
                rtoks = F.normalize(rp[:, :, mask_ring].permute(0, 2, 1), dim=2)  # [n, 96, D]

                if ring_keep_ratio >= 0.999:
                    bg_mean = F.normalize(rtoks.mean(dim=1), dim=1)
                else:
                    sims = torch.bmm(rtoks, fg_raw.unsqueeze(2)).squeeze(2)
                    k_keep = max(1, int(round(ring_keep_ratio * sims.shape[1])))
                    _, idx_bg = torch.topk(sims, k=k_keep, dim=1, largest=False)
                    bg_toks = torch.gather(rtoks, 1, idx_bg.unsqueeze(2).expand(-1, -1, D))
                    bg_mean = F.normalize(bg_toks.mean(dim=1), dim=1)

            fg_bg_sim = (fg_raw * bg_mean).sum(dim=1, keepdim=True)
            # Scale-adaptive LRD: strong decontamination on small/tiny objects (<32px) with severe bleed,
            # gentle on large scenes (>64px) where coarse context aids discrimination.
            sz_sub = sz[idx].unsqueeze(1)
            scale_damp = torch.clamp((64.0 - sz_sub) / 40.0, min=0.20, max=1.0)
            lam = base_lam * scale_damp * torch.clamp(1.0 - 0.5 * torch.relu(fg_bg_sim - 0.75), min=0.25, max=1.0)
            fg_clean = F.normalize(fg_raw - lam * fg_bg_sim * bg_mean, dim=1)

            fg_clean_all[idx] = fg_clean
            fg_raw_all[idx] = fg_raw
            bg_mean_all[idx] = bg_mean
            fpn_roi_all[idx] = fpn_vec

        return fg_clean_all, bg_mean_all, fg_raw_all, fpn_roi_all

    def refine_boxes(self, boxes_xyxy, fpn_roi_feats, img_hw):
        if len(boxes_xyxy) == 0:
            return boxes_xyxy.float()
        H, W = img_hw
        deltas = torch.tanh(self.box_refine(fpn_roi_feats)) * 0.5  # bounded [-0.5, 0.5]
        bw = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]).clamp(min=1.0)
        bh = (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]).clamp(min=1.0)
        cx = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2]) + deltas[:, 0] * bw
        cy = 0.5 * (boxes_xyxy[:, 1] + boxes_xyxy[:, 3]) + deltas[:, 1] * bh
        nw = bw * torch.exp(deltas[:, 2])
        nh = bh * torch.exp(deltas[:, 3])
        out = torch.stack(
            [
                (cx - 0.5 * nw).clamp(0, W),
                (cy - 0.5 * nh).clamp(0, H),
                (cx + 0.5 * nw).clamp(0, W),
                (cy + 0.5 * nh).clamp(0, H),
            ],
            dim=1,
        )
        return out
