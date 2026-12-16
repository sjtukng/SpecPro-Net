"""Same-Protocol Modern Strong CD-FSOD Baselines trained on exact COCO-4,500 & evaluated on exact 5-seed splits on RTX 4090:
1. DeFRCN (Qiao et al., ICCV 2021): ImageNet ResNet-50 + FPN + Gradient Decoupled Layer (GDL) + Cosine Classifier +
   Prototypical Calibration Block (PCB), trained from ImageNet R50 on COCO-4,500 (same 2x2 mosaic, zero COCO-118K detector weights).
2. DE-ViT / CD-ViTO-style Frozen DINOv2-ViT-L/14 Detector (Zhang et al., 2023; Fu et al., ECCV 2024):
   Frozen DINOv2-ViT-L/14 + SimpleFPN over stride-14 VFM tokens ONLY (no Haar/high-res RGB stem) +
   FCOS proposal & prototype matching head trained on COCO-4,500; evaluated in BOTH:
     - DE-ViT-style Training-Free (TF) mode
     - CD-ViTO-style Fine-Tuned (FT) mode with Learnable Instance Features (LIF) + Domain Feature Alignment Prompter!
"""
import argparse
import copy
import gc
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from pycocotools.coco import COCO
from torch.utils.data import DataLoader
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import batched_nms, nms, roi_align

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from specpro_net import ConvGNAct, ScaleBalancedProposalHead, giou_loss, nwd_loss
from specpro_losses import compute_fcos_loss, enable_dino_sdpa, extract_dino_l12_l24
from train_coco_source import CocoSourceDataset, collate_fn
from eval_specpro_fsod import (
    get_dataset_spec,
    load_coco_support,
    load_dino,
    merge_dota_chip_dets_to_parents,
)
from eval_tpami_revision_suite import run_cocoeval_detailed, summarize_runs


# ==============================================================================
# 1. DeFRCN (GDL + Cosine Classifier + Prototypical Calibration Block)
# ==============================================================================
class _GradScaleFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output * ctx.scale, None


class AffineGDL(nn.Module):
    """Gradient Decoupled Layer (DeFRCN, ICCV 2021)."""
    def __init__(self, channels, scale=0.75):
        super().__init__()
        self.scale = scale
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))

    def forward(self, x):
        y = _GradScaleFn.apply(x, self.scale)
        return y * self.gamma + self.beta


class CosineFastRCNNPredictor(nn.Module):
    def __init__(self, in_channels, num_classes, scale=20.0):
        super().__init__()
        self.scale = scale
        self.cls_weight = nn.Parameter(torch.empty(num_classes, in_channels))
        nn.init.xavier_uniform_(self.cls_weight)
        self.bbox_pred = nn.Linear(in_channels, 4)  # class-agnostic box reg (DeFRCN/TFA)
        nn.init.normal_(self.bbox_pred.weight, std=0.001)
        nn.init.constant_(self.bbox_pred.bias, 0.0)

    def forward(self, x):
        if x.dim() == 4:
            x = torch.flatten(x, start_dim=1)
        scores = self.scale * F.linear(F.normalize(x, dim=1), F.normalize(self.cls_weight, dim=1))
        # Broadcast class-agnostic box delta to [N, num_classes * 4] for torchvision RoIHeads compatibility
        b = self.bbox_pred(x)
        num_cls = self.cls_weight.shape[0]
        b_all = b.unsqueeze(1).expand(-1, num_cls, 4).reshape(x.shape[0], num_cls * 4)
        return scores, b_all


def build_defrcn_r50(num_classes=81, gdl_scale=0.75):
    """Build Faster R-CNN R50-FPN initialized ONLY from ImageNet ResNet-50 (zero COCO-118K detector weights)."""
    r50 = torchvision.models.resnet50(weights=None)
    r50_path = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth")
    r50.load_state_dict(torch.load(r50_path, map_location="cpu", weights_only=True), strict=True)
    # Build FPN backbone using ImageNet R50 weights
    backbone = torchvision.models.detection.backbone_utils._resnet_fpn_extractor(
        r50, trainable_layers=3
    )
    model = FasterRCNN(
        backbone,
        num_classes=num_classes,
        min_size=672,
        max_size=896,
        box_detections_per_img=300,
        box_score_thresh=0.02,
    )
    in_feats = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = CosineFastRCNNPredictor(in_feats, num_classes, scale=20.0)
    # Attach GDL before RPN & RoI pooling via lightweight forward wrapper on backbone
    model.gdl_rpn = AffineGDL(256, scale=0.0)
    model.gdl_rcnn = AffineGDL(256, scale=gdl_scale)
    orig_rpn_fwd = model.rpn.forward
    orig_roi_fwd = model.roi_heads.forward

    def _rpn_fwd(images, features, targets=None):
        f_gdl = {k: model.gdl_rpn(v) for k, v in features.items()}
        return orig_rpn_fwd(images, f_gdl, targets)

    def _roi_fwd(features, proposals, image_shapes, targets=None):
        f_gdl = {k: model.gdl_rcnn(v) for k, v in features.items()}
        return orig_roi_fwd(f_gdl, proposals, image_shapes, targets)

    model.rpn.forward = _rpn_fwd
    model.roi_heads.forward = _roi_fwd
    return model


def build_imagenet_pcb_extractor(device):
    """Frozen ImageNet ResNet-50 layer4 feature extractor for DeFRCN Prototypical Calibration Block (PCB)."""
    r50 = torchvision.models.resnet50(weights=None)
    r50_path = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth")
    r50.load_state_dict(torch.load(r50_path, map_location="cpu", weights_only=True), strict=True)
    body = nn.Sequential(r50.conv1, r50.bn1, r50.relu, r50.maxpool, r50.layer1, r50.layer2, r50.layer3, r50.layer4)
    body = body.to(device).eval()
    for p in body.parameters():
        p.requires_grad = False
    return body


@torch.no_grad()
def extract_pcb_roi_feats(pcb_body, img_t, boxes_xyxy, img_hw):
    """Extract normalized 2048-D ImageNet R50 RoI features for PCB calibration."""
    if len(boxes_xyxy) == 0:
        return torch.empty((0, 2048), device=img_t.device)
    H, W = img_hw
    mean = img_t.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = img_t.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        fmap = pcb_body((img_t - mean) / std)
    fmap = fmap.float()
    _, _, Hf, Wf = fmap.shape
    bf = boxes_xyxy.clone().float()
    bf[:, [0, 2]] *= Wf / float(W)
    bf[:, [1, 3]] *= Hf / float(H)
    bf[:, 2] = torch.maximum(bf[:, 2], bf[:, 0] + 1e-2)
    bf[:, 3] = torch.maximum(bf[:, 3], bf[:, 1] + 1e-2)
    rois = torch.cat([torch.zeros((len(bf), 1), device=img_t.device), bf], dim=1)
    pooled = roi_align(fmap, rois, output_size=(7, 7), spatial_scale=1.0, aligned=True).mean(dim=(2, 3))
    return F.normalize(pooled, dim=1)


def train_defrcn_coco4500(save_path, epochs=13, batch_size=8, img_size=672, device="cuda:0"):
    data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "/mnt/ssd2/specpro_root")
    coco = COCO(f"{data_prefix}/datasets/COCO2017_K/annotations/instances_val2017.json")
    img_dir = f"{data_prefix}/datasets/COCO2017_K/val2017"
    all_ids = sorted(coco.getImgIds())
    rng = random.Random(42)
    rng.shuffle(all_ids)
    train_ids = all_ids[:4500]
    ram_cache = {iid: open(os.path.join(img_dir, coco.loadImgs(iid)[0]["file_name"]), "rb").read() for iid in train_ids}

    ds = CocoSourceDataset(img_dir, coco, train_ids, img_size=img_size, is_train=True, ram_cache=ram_cache)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn, drop_last=True)

    model = build_defrcn_r50(num_classes=81, gdl_scale=0.75).to(device)
    model.gdl_rpn.scale = 0.75  # Base training GDL
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * len(loader), eta_min=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    print(f"[Train DeFRCN COCO-4.5K] epochs={epochs}, bs={batch_size}, steps/ep={len(loader)}", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum, cnt = 0.0, 0
        for imgs, gt_b, gt_l, _ in loader:
            img_list = [im.to(device) for im in imgs]
            targets = []
            valid_imgs = []
            for im, b, l in zip(img_list, gt_b, gt_l):
                if len(b) == 0:
                    continue
                valid_imgs.append(im)
                targets.append({"boxes": b.to(device).float(), "labels": (l.to(device).long() + 1)})
            if not valid_imgs:
                continue
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                ld = model(valid_imgs, targets)
                loss = sum(ld.values())
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            old_sc = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_sc:
                scheduler.step()
            loss_sum += float(loss.item())
            cnt += 1
        print(f"  [DeFRCN Ep {ep:02d}/{epochs}] {time.time()-t0:.1f}s | loss={loss_sum/max(cnt,1):.3f}", flush=True)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({"model": model.state_dict(), "epochs": epochs}, save_path)
    print(f"[Saved DeFRCN Base] {save_path}", flush=True)


# ==============================================================================
# 2. DE-ViT / CD-ViTO-style Frozen DINOv2-L SimpleFPN Detector (No Haar/RGB Stem)
# ==============================================================================
class ViTSimpleFPNDetector(nn.Module):
    """Frozen DINOv2-ViT-L/14 + ViTDet SimpleFPN (stride-14 tokens ONLY, NO high-res RGB/Haar stem)
    + FCOS Proposal Head + Prototype Space + CD-ViTO-style Learnable Domain Feature Prompter.
    """
    def __init__(self, dino_dim=1024, fpn_dim=256, proto_dim=256):
        super().__init__()
        self.proj_l24 = ConvGNAct(dino_dim, fpn_dim, k=1, s=1, p=0)
        self.proj_l12 = ConvGNAct(dino_dim, fpn_dim, k=1, s=1, p=0)
        self.vfm_mix = ConvGNAct(fpn_dim * 2, fpn_dim, k=3, s=1, p=1)

        # Standard ViTDet SimpleFPN upsampling strictly from stride-14 VFM tokens (no external RGB/wavelet stem)
        self.up_p2 = nn.Sequential(
            nn.ConvTranspose2d(fpn_dim, fpn_dim, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(32, fpn_dim),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(fpn_dim, fpn_dim, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(32, fpn_dim),
            nn.SiLU(inplace=True),
            ConvGNAct(fpn_dim, fpn_dim, k=3, s=1, p=1),
        )
        self.up_p3 = nn.Sequential(
            nn.ConvTranspose2d(fpn_dim, fpn_dim, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(32, fpn_dim),
            nn.SiLU(inplace=True),
            ConvGNAct(fpn_dim, fpn_dim, k=3, s=1, p=1),
        )
        self.p4_conv = ConvGNAct(fpn_dim, fpn_dim, k=3, s=1, p=1)
        self.p5_conv = ConvGNAct(fpn_dim, fpn_dim, k=3, s=2, p=1)

        # CD-ViTO style learnable domain alignment prompter (identity-initialized channel affine)
        self.domain_gamma = nn.Parameter(torch.ones(1, fpn_dim, 1, 1))
        self.domain_beta = nn.Parameter(torch.zeros(1, fpn_dim, 1, 1))

        self.rpn_head = ScaleBalancedProposalHead(in_c=fpn_dim, box_param="cxcywh")
        self.sem_head = nn.Sequential(
            ConvGNAct(fpn_dim, proto_dim, k=3, s=1, p=1),
            nn.Conv2d(proto_dim, proto_dim, 1),
        )
        self.l24_anchor = nn.Conv2d(dino_dim, proto_dim, 1, bias=False)
        nn.init.orthogonal_(self.l24_anchor.weight.view(proto_dim, dino_dim))
        self.res_alpha = nn.Parameter(torch.tensor(0.25))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(16.0)))

    def forward(self, img_hw, f12, f24):
        H, W = img_hw
        s_vfm = self.vfm_mix(torch.cat([self.proj_l24(f24), self.proj_l12(f12)], dim=1))
        s_vfm = s_vfm * self.domain_gamma + self.domain_beta

        p4_in = F.interpolate(s_vfm, size=(H // 16, W // 16), mode="bilinear", align_corners=False)
        p4 = self.p4_conv(p4_in)
        p5 = self.p5_conv(p4)
        p3 = self.up_p3(p4)
        p2 = self.up_p2(p4)

        l24_proj = self.l24_anchor(f24)
        sem_maps = []
        for p in (p2, p3, p4, p5):
            anc = F.interpolate(l24_proj, size=p.shape[-2:], mode="bilinear", align_corners=False)
            sem_maps.append(F.normalize(anc + self.res_alpha * self.sem_head(p), dim=1))
        objs, ctrs, regs = self.rpn_head((p2, p3, p4, p5))
        return (p2, p3, p4, p5), sem_maps, (objs, ctrs, regs)

    def extract_roi_vecs(self, sem_maps, f24, boxes_list, img_hw):
        H, W = img_hw
        device = sem_maps[0].device
        b_idx, flat_b = [], []
        for b, bx in enumerate(boxes_list):
            if bx.numel() > 0:
                flat_b.append(bx.float())
                b_idx.append(torch.full((len(bx),), b, dtype=torch.float32, device=device))
        if not flat_b:
            return torch.empty((0, 256), device=device), torch.empty((0, 1024), device=device)
        boxes_xyxy = torch.cat(flat_b, dim=0)
        bids = torch.cat(b_idx, dim=0).unsqueeze(1)
        N = len(boxes_xyxy)
        sz = torch.sqrt(((boxes_xyxy[:, 2] - boxes_xyxy[:, 0]) * (boxes_xyxy[:, 3] - boxes_xyxy[:, 1])).clamp(min=1.0))
        lvl_ids = torch.zeros((N,), dtype=torch.long, device=device)
        lvl_ids[(sz >= 28.0) & (sz < 68.0)] = 1
        lvl_ids[(sz >= 68.0) & (sz < 156.0)] = 2
        lvl_ids[sz >= 156.0] = 3

        sem_out = torch.zeros((N, 256), device=device)
        for l in range(4):
            idx = (lvl_ids == l).nonzero(as_tuple=True)[0]
            if len(idx) == 0:
                continue
            smap = sem_maps[l].float()
            _, _, Hf, Wf = smap.shape
            bf = boxes_xyxy[idx].clone()
            bf[:, [0, 2]] *= Wf / float(W)
            bf[:, [1, 3]] *= Hf / float(H)
            bf[:, 2] = torch.maximum(bf[:, 2], bf[:, 0] + 1e-3)
            bf[:, 3] = torch.maximum(bf[:, 3], bf[:, 1] + 1e-3)
            rois = torch.cat([bids[idx], bf], dim=1)
            sem_out[idx] = F.normalize(roi_align(smap, rois, output_size=(7, 7), spatial_scale=1.0, aligned=True).mean(dim=(2, 3)), dim=1)

        f24_n = F.normalize(f24.float(), dim=1)
        _, _, H24, W24 = f24_n.shape
        bf24 = boxes_xyxy.clone()
        bf24[:, [0, 2]] *= W24 / float(W)
        bf24[:, [1, 3]] *= H24 / float(H)
        bf24[:, 2] = torch.maximum(bf24[:, 2], bf24[:, 0] + 1e-3)
        bf24[:, 3] = torch.maximum(bf24[:, 3], bf24[:, 1] + 1e-3)
        l24_out = F.normalize(
            roi_align(f24_n, torch.cat([bids, bf24], dim=1), output_size=(5, 5), spatial_scale=1.0, aligned=True).mean(dim=(2, 3)),
            dim=1,
        )
        return sem_out, l24_out


def train_cdvito_coco4500(save_path, epochs_s1=10, epochs_s2=3, device="cuda:0"):
    data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "/mnt/ssd2/specpro_root")
    coco = COCO(f"{data_prefix}/datasets/COCO2017_K/annotations/instances_val2017.json")
    img_dir = f"{data_prefix}/datasets/COCO2017_K/val2017"
    all_ids = sorted(coco.getImgIds())
    rng = random.Random(42)
    rng.shuffle(all_ids)
    train_ids = all_ids[:4500]
    ram_cache = {iid: open(os.path.join(img_dir, coco.loadImgs(iid)[0]["file_name"]), "rb").read() for iid in train_ids}

    dino = load_dino(device)
    model = ViTSimpleFPNDetector(dino_dim=1024, fpn_dim=256, proto_dim=256).to(device)

    for stage_name, img_sz, eps, bs, lr in [
        ("s1_448", 448, epochs_s1, 8, 2.5e-4),
        ("s2_672", 672, epochs_s2, 6, 1.0e-4),
    ]:
        ds = CocoSourceDataset(img_dir, coco, train_ids, img_size=img_sz, is_train=True, ram_cache=ram_cache)
        loader = DataLoader(ds, batch_size=bs, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn, drop_last=True)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=eps * len(loader), eta_min=lr * 0.05)
        scaler = torch.amp.GradScaler("cuda")
        print(f"[Train CD-ViTO/DE-ViT Base {stage_name}] eps={eps}, bs={bs}, img={img_sz}", flush=True)
        for ep in range(1, eps + 1):
            model.train()
            t0 = time.time()
            lsum, cnt = 0.0, 0
            for imgs, gt_b, gt_l, _ in loader:
                imgs = imgs.to(device, non_blocking=True)
                gt_b = [b.to(device) for b in gt_b]
                gt_l = [l.to(device) for l in gt_l]
                f12, f24 = extract_dino_l12_l24(dino, imgs)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _, sem_maps, (objs, ctrs, regs) = model((img_sz, img_sz), f12, f24)
                l_obj, l_ctr, l_box, _ = compute_fcos_loss(
                    [o.float() for o in objs],
                    [c.float() for c in ctrs],
                    [r.float() for r in regs],
                    gt_b,
                    model.rpn_head.strides,
                    model.rpn_head.scale_ranges,
                    (img_sz, img_sz),
                    box_param="cxcywh",
                )
                sem_v, _ = model.extract_roi_vecs(sem_maps, f24, gt_b, (img_sz, img_sz))
                lbl_all = torch.cat([l for l in gt_l if len(l) > 0], dim=0) if any(len(l) > 0 for l in gt_l) else torch.empty((0,), dtype=torch.long, device=device)
                if len(sem_v) >= 2:
                    sc = model.logit_scale.exp().clamp(max=40.0)
                    logits = sc * torch.matmul(sem_v, sem_v.t())
                    logits.fill_diagonal_(-1e4)
                    same = (lbl_all[:, None] == lbl_all[None, :])
                    same.fill_diagonal_(False)
                    lp = F.log_softmax(logits, dim=1)
                    pc = same.sum(dim=1)
                    va = pc > 0
                    l_nce = -((lp * same.float()).sum(dim=1)[va] / pc[va].float()).mean() if va.any() else sc * 0.0
                else:
                    l_nce = l_obj * 0.0
                W_anc = model.l24_anchor.weight.view(256, -1).float()
                l_reg = 0.02 * F.mse_loss(W_anc @ W_anc.t(), torch.eye(256, device=device))
                loss = l_obj + 0.5 * l_ctr + 1.5 * l_box + 0.6 * l_nce + l_reg
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                old_sc = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if scaler.get_scale() >= old_sc:
                    sched.step()
                lsum += float(loss.item())
                cnt += 1
            print(f"  [CD-ViTO {stage_name} Ep {ep:02d}/{eps}] {time.time()-t0:.1f}s | loss={lsum/max(cnt,1):.3f}", flush=True)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save({"model": model.state_dict()}, save_path)
    print(f"[Saved CD-ViTO/DE-ViT Base] {save_path}", flush=True)


# ==============================================================================
# 3. Unified 5-Seed Evaluation for DeFRCN & DE-ViT / CD-ViTO on Same RTX 4090
# ==============================================================================
_COCO_GT = None
_IMG_IDS = None
_MAX_DETS = 100
_IS_DOTA = False
_CHIP_META = None


def _eval_worker(task):
    hk, dets = task
    if _IS_DOTA:
        dets = merge_dota_chip_dets_to_parents(dets, _CHIP_META, parent_max_dets=_MAX_DETS, nms_iou=0.45)
    m = run_cocoeval_detailed(_COCO_GT, dets, img_ids=_IMG_IDS, max_dets=_MAX_DETS, compute_per_class=False)
    return hk, m


def eval_defrcn_dataset(base_ckpt, dataset, shots, seeds, eval_size=896, device="cuda:0"):
    spec = get_dataset_spec(dataset)
    coco_gt = COCO(spec["test_json"])
    cat_ids = sorted(coco_gt.getCatIds())
    C = len(cat_ids)
    cid2idx = {c: i + 1 for i, c in enumerate(cat_ids)}  # 1..C (0=bg)
    eval_img_ids = sorted(coco_gt.getImgIds())

    is_dota = dataset == "dota"
    chip_meta = None
    if is_dota:
        data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "/mnt/ssd2/specpro_root")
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
            query_items.append((iid, os.path.join(spec["test_img_dir"], info["file_name"]), (info["height"], info["width"])))

    base_sd = torch.load(base_ckpt, map_location="cpu", weights_only=False)["model"]
    pcb_body = build_imagenet_pcb_extractor(device)

    all_dets = {}
    eff_measured = None
    for shot in shots:
        for seed in seeds:
            sup_rec, _ = load_coco_support(spec["sup_tmpl"].format(shot=shot, seed=seed), spec["sup_img_dir"])
            model = build_defrcn_r50(num_classes=81, gdl_scale=0.01).to(device)
            model.load_state_dict(base_sd, strict=True)
            # Replace cosine box predictor for target C+1 classes (DeFRCN novel stage)
            in_feats = model.roi_heads.box_predictor.cls_weight.shape[1]
            model.roi_heads.box_predictor = CosineFastRCNNPredictor(in_feats, C + 1, scale=20.0).to(device)
            model.gdl_rpn.scale = 0.0
            model.gdl_rcnn.scale = 0.01

            # Prepare support samples + build PCB prototypes
            sup_tensors = []
            pcb_per_cls = [[] for _ in range(C)]
            for rgb, boxes, cids in sup_rec:
                if not boxes:
                    continue
                H0, W0 = rgb.shape[:2]
                im_r = cv2.resize(rgb, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
                t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float().to(device) / 255.0
                b_np = np.array(boxes, dtype=np.float32)
                b_np[:, [0, 2]] *= eval_size / float(W0)
                b_np[:, [1, 3]] *= eval_size / float(H0)
                bt = torch.tensor(b_np, dtype=torch.float32, device=device)
                lbls = torch.tensor([cid2idx[c] for c in cids], dtype=torch.long, device=device)
                sup_tensors.append((t, {"boxes": bt, "labels": lbls}))
                pf = extract_pcb_roi_feats(pcb_body, t.unsqueeze(0), bt, (eval_size, eval_size))
                for v_i, cid in zip(pf, cids):
                    pcb_per_cls[cid2idx[cid] - 1].append(v_i)

            pcb_protos = torch.zeros((C, 2048), device=device)
            pcb_valid = torch.zeros((C,), dtype=torch.bool, device=device)
            for ci in range(C):
                if pcb_per_cls[ci]:
                    pcb_protos[ci] = F.normalize(torch.stack(pcb_per_cls[ci], dim=0).mean(dim=0, keepdim=True), dim=1).squeeze(0)
                    pcb_valid[ci] = True

            # Freeze backbone & RPN (DeFRCN GDL novel stage), fine-tune RoI heads + cosine predictor
            for p in model.backbone.parameters():
                p.requires_grad = False
            for p in model.rpn.parameters():
                p.requires_grad = False
            opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.005, momentum=0.9, weight_decay=1e-4)
            rng_s = random.Random(seed)
            torch.manual_seed(seed)
            ft_steps = 80 if shot >= 5 else 40
            model.train()
            for _ in range(ft_steps):
                batch = rng_s.sample(sup_tensors, min(4, len(sup_tensors)))
                opt.zero_grad(set_to_none=True)
                ld = model([x[0] for x in batch], [x[1] for x in batch])
                loss = sum(ld.values())
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    opt.step()

            # Inference + PCB calibration
            model.eval()
            dets = []
            measure_this = eff_measured is None and shot == 5 and seed == seeds[0]
            if measure_this:
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                t_inf0 = time.time()
            with torch.no_grad():
                for i0 in range(0, len(query_items), 8):
                    chunk = query_items[i0 : i0 + 8]
                    im_ts, meta = [], []
                    for iid, fp, _ in chunk:
                        im = cv2.imread(fp)
                        im = np.zeros((eval_size, eval_size, 3), dtype=np.uint8) if im is None else im[:, :, ::-1]
                        H0, W0 = im.shape[:2]
                        im_r = cv2.resize(im, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
                        im_ts.append(torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float().to(device) / 255.0)
                        meta.append((iid, H0, W0))
                    with torch.amp.autocast("cuda", dtype=torch.float16):
                        preds = model(im_ts)
                    for b_i, (pr, (iid, H0, W0)) in enumerate(zip(preds, meta)):
                        bx = pr["boxes"].float()
                        sc = pr["scores"].float()
                        lb = pr["labels"].long()
                        if len(bx) == 0:
                            continue
                        # Apply PCB cosine calibration on top proposals
                        pf = extract_pcb_roi_feats(pcb_body, im_ts[b_i].unsqueeze(0), bx, (eval_size, eval_size))
                        cos_p = torch.matmul(pf, pcb_protos.t())  # [N, C]
                        cls_idx = (lb - 1).clamp(0, C - 1)
                        pcb_sc = torch.sigmoid(4.0 * cos_p[torch.arange(len(bx), device=device), cls_idx])
                        cal_sc = 0.90 * sc + 0.10 * pcb_sc
                        keep = torch.argsort(cal_sc, descending=True)[: spec["max_dets"]]
                        bx = bx[keep].cpu().numpy()
                        cal_sc = cal_sc[keep].cpu().numpy()
                        lb = lb[keep].cpu().numpy()
                        sx, sy = W0 / float(eval_size), H0 / float(eval_size)
                        for j in range(len(bx)):
                            x1, y1, x2, y2 = bx[j]
                            dets.append({
                                "image_id": iid,
                                "category_id": int(cat_ids[int(lb[j]) - 1]),
                                "bbox": [round(float(x1 * sx), 2), round(float(y1 * sy), 2), round(float(max(0.1, (x2 - x1) * sx)), 2), round(float(max(0.1, (y2 - y1) * sy)), 2)],
                                "score": round(float(cal_sc[j]), 5),
                            })
            if measure_this:
                torch.cuda.synchronize(device)
                dt = time.time() - t_inf0
                eff_measured = {
                    "frames": len(query_items),
                    "fps": round(len(query_items) / max(dt, 1e-4), 2),
                    "ms_per_frame": round(1000.0 * dt / max(len(query_items), 1), 2),
                    "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1),
                }
            all_dets[f"defrcn_{shot}s_s{seed}"] = dets
            del model, opt, sup_tensors
            torch.cuda.empty_cache()

    global _COCO_GT, _IMG_IDS, _MAX_DETS, _IS_DOTA, _CHIP_META
    _COCO_GT, _IMG_IDS, _MAX_DETS, _IS_DOTA, _CHIP_META = coco_gt, eval_img_ids, spec["max_dets"], is_dota, chip_meta
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(16, len(all_dets))) as pool:
        raw = dict(pool.map(_eval_worker, list(all_dets.items())))
    res = {"method": "defrcn_coco4500_pcb", "efficiency": eff_measured, "shots": {}}
    for shot in shots:
        runs = [{"seed": s, **raw[f"defrcn_{shot}s_s{s}"]} for s in seeds]
        res["shots"][str(shot)] = summarize_runs(runs)
    print(f"[DeFRCN {dataset}] 5s AP={res['shots']['5']['mean']['AP']:.2f} | 10s AP={res['shots']['10']['mean']['AP']:.2f} | eff={eff_measured}", flush=True)
    return res


def eval_cdvito_dataset(base_ckpt, dataset, shots, seeds, eval_size=896, device="cuda:0"):
    spec = get_dataset_spec(dataset)
    coco_gt = COCO(spec["test_json"])
    cat_ids = sorted(coco_gt.getCatIds())
    C = len(cat_ids)
    cid2row = {c: i for i, c in enumerate(cat_ids)}
    eval_img_ids = sorted(coco_gt.getImgIds())

    is_dota = dataset == "dota"
    chip_meta = None
    if is_dota:
        data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "/mnt/ssd2/specpro_root")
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
            query_items.append((iid, os.path.join(spec["test_img_dir"], info["file_name"]), (info["height"], info["width"])))

    dino = load_dino(device)
    base_sd = torch.load(base_ckpt, map_location="cpu", weights_only=False)["model"]
    base_model = ViTSimpleFPNDetector(dino_dim=1024, fpn_dim=256, proto_dim=256).to(device).eval()
    base_model.load_state_dict(base_sd, strict=True)

    def build_protos(m, sup_rec):
        per_s = [[] for _ in range(C)]
        per_l = [[] for _ in range(C)]
        with torch.no_grad():
            for rgb, boxes, cids in sup_rec:
                if not boxes:
                    continue
                H0, W0 = rgb.shape[:2]
                im_r = cv2.resize(rgb, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
                t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                f12, f24 = extract_dino_l12_l24(dino, t)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _, sm, _ = m((eval_size, eval_size), f12, f24)
                bt = torch.tensor(boxes, dtype=torch.float32, device=device)
                bt[:, [0, 2]] *= eval_size / float(W0)
                bt[:, [1, 3]] *= eval_size / float(H0)
                sv, lv = m.extract_roi_vecs(sm, f24, [bt], (eval_size, eval_size))
                for j, cid in enumerate(cids):
                    r = cid2row[cid]
                    per_s[r].append(sv[j])
                    per_l[r].append(lv[j])
        ps = torch.zeros((C, 256), device=device)
        pl = torch.zeros((C, 1024), device=device)
        val = torch.zeros((C,), dtype=torch.bool, device=device)
        for r in range(C):
            if per_s[r]:
                val[r] = True
                ps[r] = F.normalize(torch.stack(per_s[r], 0).mean(0, keepdim=True), dim=1).squeeze(0)
                pl[r] = F.normalize(torch.stack(per_l[r], 0).mean(0, keepdim=True), dim=1).squeeze(0)
        return ps, pl, val

    # 1. DE-ViT-style TF heads (all shots & seeds in 1 streaming pass!)
    tf_heads = []
    sup_map = {}
    for sh in shots:
        for seed in seeds:
            sr, _ = load_coco_support(spec["sup_tmpl"].format(shot=sh, seed=seed), spec["sup_img_dir"])
            sup_map[(sh, seed)] = sr
            ps, pl, val = build_protos(base_model, sr)
            tf_heads.append((f"devit_tf_{sh}s_s{seed}", ps, pl, val))

    # 2. CD-ViTO-style FT models (Learnable Instance Features + Domain Prompter + RPN/head adaptation)
    ft_models = []
    for sh in shots:
        for seed in seeds:
            m_ft = ViTSimpleFPNDetector(dino_dim=1024, fpn_dim=256, proto_dim=256).to(device)
            m_ft.load_state_dict(base_sd, strict=True)
            ps0, pl0, val0 = build_protos(m_ft, sup_map[(sh, seed)])
            p_sem = nn.Parameter(ps0.clone())
            p_l24 = nn.Parameter(pl0.clone())

            # Cache support tensors
            s_items = []
            for rgb, boxes, cids in sup_map[(sh, seed)]:
                if not boxes:
                    continue
                H0, W0 = rgb.shape[:2]
                im_r = cv2.resize(rgb, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
                for flip in (False, True):
                    ic = im_r[:, ::-1] if flip else im_r
                    b_np = np.array(boxes, dtype=np.float32).copy()
                    b_np[:, [0, 2]] *= eval_size / float(W0)
                    b_np[:, [1, 3]] *= eval_size / float(H0)
                    if flip:
                        x1, x2 = eval_size - b_np[:, 2], eval_size - b_np[:, 0]
                        b_np[:, 0], b_np[:, 2] = x1, x2
                    t = torch.from_numpy(np.ascontiguousarray(ic)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                    f12, f24 = extract_dino_l12_l24(dino, t)
                    s_items.append((f12.squeeze(0).cpu(), f24.squeeze(0).cpu(), torch.tensor(b_np, dtype=torch.float32), torch.tensor([cid2row[c] for c in cids], dtype=torch.long)))

            # CD-ViTO adaptation: adapt domain prompter + LIF prototypes (+ RPN/sem_head when shot >= 5)
            if sh == 1:
                for n, p in m_ft.named_parameters():
                    p.requires_grad = ("domain_" in n or "sem_head" in n)
                steps_ft, lr_ft = 30, 5e-5
            else:
                steps_ft, lr_ft = 65, 6e-5
            ref_p = {n: p.detach().clone() for n, p in m_ft.named_parameters() if p.requires_grad}
            opt = torch.optim.AdamW([p for p in m_ft.parameters() if p.requires_grad] + [p_sem, p_l24], lr=lr_ft, weight_decay=1e-4)
            rng_s = random.Random(seed)
            torch.manual_seed(seed)
            m_ft.train()
            for _ in range(steps_ft):
                batch = rng_s.sample(s_items, min(4, len(s_items)))
                f12_b = torch.stack([x[0] for x in batch], 0).to(device)
                f24_b = torch.stack([x[1] for x in batch], 0).to(device)
                gt_b = [x[2].to(device) for x in batch]
                gt_l = [x[3].to(device) for x in batch]
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _, sm, (objs, ctrs, regs) = m_ft((eval_size, eval_size), f12_b, f24_b)
                sv, lv = m_ft.extract_roi_vecs(sm, f24_b, gt_b, (eval_size, eval_size))
                lbl = torch.cat(gt_l, 0)
                l_ps = F.cross_entropy(18.0 * torch.matmul(sv, F.normalize(p_sem, dim=1).t()), lbl)
                l_pl = F.cross_entropy(18.0 * torch.matmul(lv, F.normalize(p_l24, dim=1).t()), lbl)
                l_reg = F.mse_loss(p_sem, ps0) + F.mse_loss(p_l24, pl0)
                for n, p in m_ft.named_parameters():
                    if p.requires_grad:
                        l_reg = l_reg + F.mse_loss(p, ref_p[n])
                loss = l_ps + 0.7 * l_pl + 0.05 * l_reg
                if sh > 1:
                    lo, lc, lb, _ = compute_fcos_loss(
                        [o.float() for o in objs], [c.float() for c in ctrs], [r.float() for r in regs],
                        gt_b, m_ft.rpn_head.strides, m_ft.rpn_head.scale_ranges, (eval_size, eval_size), box_param="cxcywh"
                    )
                    loss = loss + 0.45 * (lo + 0.5 * lc + 1.2 * lb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(m_ft.parameters()) + [p_sem, p_l24], 3.0)
                opt.step()
            m_ft.eval()
            pf_s, pf_l, vf = build_protos(m_ft, sup_map[(sh, seed)])
            ps_fin = F.normalize(0.5 * pf_s + 0.5 * F.normalize(p_sem.detach(), dim=1), dim=1)
            pl_fin = F.normalize(0.5 * pf_l + 0.5 * F.normalize(p_l24.detach(), dim=1), dim=1)
            ft_models.append((f"cdvito_ft_{sh}s_s{seed}", m_ft, ps_fin, pl_fin, vf))
            del s_items, ref_p, opt
            torch.cuda.empty_cache()

    # Stream all queries once (sharing DINOv2-L forward across TF + 15 FT heads!)
    all_dets = {hk: [] for hk, _, _, _ in tf_heads}
    for hk, _, _, _, _ in ft_models:
        all_dets[hk] = []

    torch.cuda.reset_peak_memory_stats(device)
    single_sec = 0.0
    per_lvl = 300 if dataset in ("aitod", "dota") else 220

    def _score_and_append(hk, boxes_orig, ps_rpn, sv, lv, P_s, P_l, val_m, iid):
        if len(boxes_orig) == 0:
            return
        sim = 0.5 * torch.matmul(sv, P_s.t()) + 0.5 * torch.matmul(lv, P_l.t())
        if not val_m.all():
            sim = sim.masked_fill(~val_m[None, :], -1e4)
        probs = F.softmax(18.0 * sim, dim=1)
        fg_gate = 0.45 + 0.55 * torch.sigmoid(10.0 * (sim - 0.18))
        sc_mat = (ps_rpn[:, None] ** 0.5) * probs * fg_gate
        k_cls = min(3, C)
        ts, tr = torch.topk(sc_mat, k=k_cls, dim=1)
        cb = boxes_orig.unsqueeze(1).expand(-1, k_cls, 4).reshape(-1, 4)
        cs = ts.reshape(-1)
        cr = tr.reshape(-1)
        m_thr = cs > 0.015
        if not m_thr.any():
            return
        cb, cs, cr = cb[m_thr], cs[m_thr], cr[m_thr]
        keep = batched_nms(cb, cs, cr, 0.50)[: spec["max_dets"]]
        b_np = cb[keep].cpu().numpy()
        s_np = cs[keep].cpu().numpy()
        r_np = cr[keep].cpu().numpy()
        for j in range(len(keep)):
            x1, y1, x2, y2 = b_np[j].tolist()
            all_dets[hk].append({
                "image_id": iid,
                "category_id": int(cat_ids[int(r_np[j])]),
                "bbox": [round(x1, 2), round(y1, 2), round(max(0.1, x2 - x1), 2), round(max(0.1, y2 - y1), 2)],
                "score": round(float(s_np[j]), 5),
            })

    with torch.no_grad():
        for i0 in range(0, len(query_items), 6):
            chunk = query_items[i0 : i0 + 6]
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
                _, sm, (objs, ctrs, regs) = base_model((eval_size, eval_size), f12, f24)
            p_boxes, p_scores = base_model.rpn_head.decode_proposals(objs, ctrs, regs, (eval_size, eval_size), per_level_top=per_lvl, min_size=3.0)
            sv_all, lv_all = base_model.extract_roi_vecs(sm, f24, p_boxes, (eval_size, eval_size))
            torch.cuda.synchronize(device)
            single_sec += time.time() - t0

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
                for hk, ps, pl, val in tf_heads:
                    _score_and_append(hk, pb_o, p_scores[b], sv_all[s:e], lv_all[s:e], ps, pl, val, iid)

            for hk, m_ft, ps, pl, val in ft_models:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    _, sm_f, (o_f, c_f, r_f) = m_ft((eval_size, eval_size), f12, f24)
                pb_f, ps_f = m_ft.rpn_head.decode_proposals(o_f, c_f, r_f, (eval_size, eval_size), per_level_top=per_lvl, min_size=3.0)
                sv_f, lv_f = m_ft.extract_roi_vecs(sm_f, f24, pb_f, (eval_size, eval_size))
                off = 0
                for b, (iid, H0, W0) in enumerate(meta):
                    n = len(pb_f[b])
                    if n == 0:
                        continue
                    s, e = off, off + n
                    off = e
                    pb_o = pb_f[b].clone()
                    pb_o[:, [0, 2]] *= W0 / float(eval_size)
                    pb_o[:, [1, 3]] *= H0 / float(eval_size)
                    _score_and_append(hk, pb_o, ps_f[b], sv_f[s:e], lv_f[s:e], ps, pl, val, iid)

    eff = {
        "frames": len(query_items),
        "fps": round(len(query_items) / max(single_sec, 1e-4), 2),
        "ms_per_frame": round(1000.0 * single_sec / max(len(query_items), 1), 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1),
    }
    del ft_models, base_model
    gc.collect()
    torch.cuda.empty_cache()

    global _COCO_GT, _IMG_IDS, _MAX_DETS, _IS_DOTA, _CHIP_META
    _COCO_GT, _IMG_IDS, _MAX_DETS, _IS_DOTA, _CHIP_META = coco_gt, eval_img_ids, spec["max_dets"], is_dota, chip_meta
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(24, len(all_dets))) as pool:
        raw = dict(pool.map(_eval_worker, list(all_dets.items())))

    out_devit = {"method": "devit_style_dinov2_simplefpn_tf", "efficiency": eff, "shots": {}}
    out_cdvito = {"method": "cdvito_style_dinov2_simplefpn_ft", "efficiency": eff, "shots": {}}
    for sh in shots:
        out_devit["shots"][str(sh)] = summarize_runs([{"seed": s, **raw[f"devit_tf_{sh}s_s{s}"]} for s in seeds])
        out_cdvito["shots"][str(sh)] = summarize_runs([{"seed": s, **raw[f"cdvito_ft_{sh}s_s{s}"]} for s in seeds])
    print(f"[DE-ViT/CD-ViTO {dataset}] TF 5s={out_devit['shots']['5']['mean']['AP']:.2f} | FT 5s={out_cdvito['shots']['5']['mean']['AP']:.2f} | FT 10s={out_cdvito['shots']['10']['mean']['AP']:.2f} | eff={eff}", flush=True)
    return {"devit_tf": out_devit, "cdvito_ft": out_cdvito}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["train_defrcn", "train_cdvito", "eval_defrcn", "eval_cdvito"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="dior", choices=["dior", "aitod", "dota"])
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1234, 2023, 7, 99])
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    if args.mode == "train_defrcn":
        if os.path.exists(args.ckpt):
            print(f"[Skip] Already trained: {args.ckpt}", flush=True)
        else:
            train_defrcn_coco4500(args.ckpt)
    elif args.mode == "train_cdvito":
        if os.path.exists(args.ckpt):
            print(f"[Skip] Already trained: {args.ckpt}", flush=True)
        else:
            train_cdvito_coco4500(args.ckpt)
    elif args.mode == "eval_defrcn":
        if args.out_json and os.path.exists(args.out_json):
            print(f"[Skip] Already evaluated: {args.out_json}", flush=True)
            return
        res = eval_defrcn_dataset(args.ckpt, args.dataset, args.shots, args.seeds)
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)
    elif args.mode == "eval_cdvito":
        if args.out_json and os.path.exists(args.out_json):
            print(f"[Skip] Already evaluated: {args.out_json}", flush=True)
            return
        res = eval_cdvito_dataset(args.ckpt, args.dataset, args.shots, args.seeds)
        os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
