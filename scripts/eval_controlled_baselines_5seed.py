import argparse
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
from pycocotools.coco import COCO
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.ops import batched_nms, box_iou, nms, roi_align

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from specpro_net import SpecProNet
from specpro_losses import enable_dino_sdpa, extract_dino_l12_l24
from eval_specpro_fsod import get_dataset_spec, load_coco_support, merge_dota_chip_dets_to_parents
from eval_tpami_revision_suite import run_cocoeval_detailed, summarize_runs


def load_all_models(ckpt_path, device, load_coco_rpn=True, load_anyup=True, load_specpro=True):
    repo = os.path.expanduser("~/.cache/torch/hub/facebookresearch_dinov2_main")
    dino = torch.hub.load(repo, "dinov2_vitl14", source="local", pretrained=False)
    sd = torch.load(
        os.path.expanduser("~/.cache/torch/hub/checkpoints/dinov2_vitl14_pretrain.pth"),
        map_location="cpu",
        weights_only=True,
    )
    dino.load_state_dict(sd, strict=True)
    dino = dino.to(device).eval()
    enable_dino_sdpa(dino)

    anyup = None
    if load_anyup:
        sys.path.insert(0, os.path.join(ROOT_DIR, "third_party", "anyup"))
        from anyup.model import AnyUp

        anyup = AnyUp()
        au_sd = torch.load(
            os.path.expanduser("~/.cache/torch/hub/checkpoints/anyup_paper.pth"),
            map_location="cpu",
            weights_only=True,
        )
        anyup.load_state_dict(au_sd, strict=True)
        anyup = anyup.to(device).eval()

    frcnn = None
    if load_coco_rpn:
        frcnn = fasterrcnn_resnet50_fpn(weights=None)
        fr_sd = torch.load(
            os.path.expanduser("~/.cache/torch/hub/checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"),
            map_location="cpu",
            weights_only=True,
        )
        frcnn.load_state_dict(fr_sd)
        frcnn = frcnn.to(device).eval()
        for p in frcnn.parameters():
            p.requires_grad = False

    specpro = None
    if load_specpro:
        sp_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        mcfg = sp_ckpt.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
        specpro = SpecProNet(**mcfg).to(device)
        specpro.load_state_dict(sp_ckpt["model"], strict=True)
        specpro.eval()
        for p in specpro.parameters():
            p.requires_grad = False

    return dino, anyup, frcnn, specpro


@torch.no_grad()
def extract_baseline_feats(dino, anyup, img_01, mode):
    _, f24 = extract_dino_l12_l24(dino, img_01)
    if mode == "native":
        return F.normalize(f24, dim=1)
    elif mode == "anyup":
        mean = img_01.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = img_01.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        im_n = (img_01 - mean) / std
        H, W = img_01.shape[-2:]
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = anyup(im_n, f24, output_size=(H // 4, W // 4))
        return F.normalize(out.float(), dim=1)
    raise ValueError(mode)


@torch.no_grad()
def build_vfm_protos(dino, anyup, support_records, cat_ids, feat_mode, eval_size=896, device="cuda:0"):
    cid2row = {cid: i for i, cid in enumerate(cat_ids)}
    C = len(cat_ids)
    feats = [[] for _ in range(C)]
    for rgb_img, boxes_xyxy, cids in support_records:
        if not boxes_xyxy:
            continue
        H0, W0 = rgb_img.shape[:2]
        im_r = cv2.resize(rgb_img, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        fmap = extract_baseline_feats(dino, anyup, t, feat_mode)
        _, _, Hf, Wf = fmap.shape
        bt = torch.tensor(boxes_xyxy, dtype=torch.float32, device=device)
        bt[:, [0, 2]] *= Wf / float(W0)
        bt[:, [1, 3]] *= Hf / float(H0)
        bt[:, 2] = torch.maximum(bt[:, 2], bt[:, 0] + 1e-3)
        bt[:, 3] = torch.maximum(bt[:, 3], bt[:, 1] + 1e-3)
        rois = torch.cat([torch.zeros((len(bt), 1), device=device), bt], dim=1)
        vecs = F.normalize(roi_align(fmap, rois, output_size=(5, 5), spatial_scale=1.0, aligned=True).mean(dim=(2, 3)), dim=1)
        for j, cid in enumerate(cids):
            if cid in cid2row:
                feats[cid2row[cid]].append(vecs[j])
    P = torch.zeros((C, 1024), device=device)
    valid = torch.zeros((C,), dtype=torch.bool, device=device)
    for r in range(C):
        if feats[r]:
            valid[r] = True
            P[r] = F.normalize(torch.stack(feats[r], dim=0).mean(dim=0, keepdim=True), dim=1).squeeze(0)
    return P, valid


def encode_boxes_rcnn(proposals, gt_boxes, weights=(10.0, 10.0, 5.0, 5.0)):
    px1, py1, px2, py2 = proposals.unbind(-1)
    gx1, gy1, gx2, gy2 = gt_boxes.unbind(-1)
    pw = (px2 - px1).clamp(min=1.0)
    ph = (py2 - py1).clamp(min=1.0)
    pcx, pcy = px1 + 0.5 * pw, py1 + 0.5 * ph
    gw = (gx2 - gx1).clamp(min=1.0)
    gh = (gy2 - gy1).clamp(min=1.0)
    gcx, gcy = gx1 + 0.5 * gw, gy1 + 0.5 * gh
    dx = weights[0] * (gcx - pcx) / pw
    dy = weights[1] * (gcy - pcy) / ph
    dw = weights[2] * torch.log(gw / pw)
    dh = weights[3] * torch.log(gh / ph)
    return torch.stack([dx, dy, dw, dh], dim=-1)


def decode_boxes_rcnn(proposals, deltas, img_hw, weights=(10.0, 10.0, 5.0, 5.0)):
    H, W = img_hw
    px1, py1, px2, py2 = proposals.unbind(-1)
    pw = (px2 - px1).clamp(min=1.0)
    ph = (py2 - py1).clamp(min=1.0)
    pcx, pcy = px1 + 0.5 * pw, py1 + 0.5 * ph
    dx = deltas[:, 0] / weights[0]
    dy = deltas[:, 1] / weights[1]
    dw = (deltas[:, 2] / weights[2]).clamp(max=math.log(1000.0 / 16.0))
    dh = (deltas[:, 3] / weights[3]).clamp(max=math.log(1000.0 / 16.0))
    gcx = pcx + dx * pw
    gcy = pcy + dy * ph
    gw = pw * torch.exp(dw)
    gh = ph * torch.exp(dh)
    return torch.stack(
        [
            (gcx - 0.5 * gw).clamp(0, W),
            (gcy - 0.5 * gh).clamp(0, H),
            (gcx + 0.5 * gw).clamp(0, W),
            (gcy + 0.5 * gh).clamp(0, H),
        ],
        dim=-1,
    )


class TFACosineHead(nn.Module):
    """Canonical TFA w/ Cosine Classifier + Class-Agnostic Box Regressor on Faster R-CNN 1024-D BoxHead."""

    def __init__(self, num_classes, feat_dim=1024, init_reg_w=None, init_reg_b=None):
        super().__init__()
        self.cls_weight = nn.Parameter(torch.randn(num_classes + 1, feat_dim) * 0.02)
        self.scale = nn.Parameter(torch.tensor(20.0))
        self.bbox_pred = nn.Linear(feat_dim, 4)
        if init_reg_w is not None and init_reg_b is not None:
            self.bbox_pred.weight.data.copy_(init_reg_w)
            self.bbox_pred.bias.data.copy_(init_reg_b)
        else:
            nn.init.zeros_(self.bbox_pred.weight)
            nn.init.zeros_(self.bbox_pred.bias)

    def forward(self, roi_feats):
        fn = F.normalize(roi_feats, dim=-1)
        wn = F.normalize(self.cls_weight, dim=-1)
        logits = self.scale.clamp(5.0, 40.0) * torch.matmul(fn, wn.t())
        deltas = self.bbox_pred(roi_feats)
        return logits, deltas


def train_tfa_cosine_head(frcnn, support_records, cat_ids, eval_size=896, steps=100, seed=42, device="cuda:0"):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    cid2cls = {cid: i + 1 for i, cid in enumerate(cat_ids)}  # 0 is background, 1..C novel
    C = len(cat_ids)

    # Extract class-agnostic regressor prior from COCO-pretrained Faster R-CNN (average of classes 1..90)
    coco_w = frcnn.roi_heads.box_predictor.bbox_pred.weight.detach().view(-1, 4, 1024)
    coco_b = frcnn.roi_heads.box_predictor.bbox_pred.bias.detach().view(-1, 4)
    init_reg_w = coco_w[1:].mean(dim=0).clone()
    init_reg_b = coco_b[1:].mean(dim=0).clone()

    pos_feats, pos_labels, pos_targets = [], [], []
    neg_feats = []
    per_cls_gt_feats = [[] for _ in range(C + 1)]

    with torch.no_grad():
        for rgb_img, boxes_xyxy, cids in support_records:
            if not boxes_xyxy:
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

                keep_idx = [j for j, c in enumerate(cids) if c in cid2cls]
                if not keep_idx:
                    continue
                gt_b = torch.tensor(b_np[keep_idx], dtype=torch.float32, device=device)
                gt_c = torch.tensor([cid2cls[cids[j]] for j in keep_idx], dtype=torch.long, device=device)

                t = torch.from_numpy(np.ascontiguousarray(im_cur)).permute(2, 0, 1).float().to(device) / 255.0
                imgs_fr, _ = frcnn.transform([t], None)
                th, tw = imgs_fr.image_sizes[0]
                sx, sy = float(tw) / eval_size, float(th) / eval_size
                gt_tr = gt_b.clone()
                gt_tr[:, [0, 2]] *= sx
                gt_tr[:, [1, 3]] *= sy

                feats_fr = frcnn.backbone(imgs_fr.tensors)
                props, _ = frcnn.rpn(imgs_fr, feats_fr, None)
                rpn_p = props[0][:300]

                # Add GT + jittered GT positives so tiny objects Missed by RPN still train classifier/regressor
                bw = (gt_tr[:, 2] - gt_tr[:, 0]).clamp(min=2.0)
                bh = (gt_tr[:, 3] - gt_tr[:, 1]).clamp(min=2.0)
                jit1 = gt_tr.clone()
                jit1[:, 0] = (jit1[:, 0] + (torch.randn_like(bw) * 0.08) * bw).clamp(0, tw - 1)
                jit1[:, 1] = (jit1[:, 1] + (torch.randn_like(bh) * 0.08) * bh).clamp(0, th - 1)
                jit1[:, 2] = torch.maximum(jit1[:, 0] + 1.0, (jit1[:, 2] + (torch.randn_like(bw) * 0.08) * bw).clamp(1, tw))
                jit1[:, 3] = torch.maximum(jit1[:, 1] + 1.0, (jit1[:, 3] + (torch.randn_like(bh) * 0.08) * bh).clamp(1, th))

                all_p = torch.cat([gt_tr, jit1, rpn_p], dim=0)
                bf_pool = frcnn.roi_heads.box_roi_pool(feats_fr, [all_p], [(th, tw)])
                box_f = frcnn.roi_heads.box_head(bf_pool)  # [M, 1024]

                n_gt = len(gt_tr)
                for j in range(n_gt):
                    per_cls_gt_feats[int(gt_c[j].item())].append(box_f[j].detach())

                ious = box_iou(all_p, gt_tr)
                max_iou, match_idx = ious.max(dim=1)
                pos_m = max_iou >= 0.50
                neg_m = max_iou < 0.30

                if pos_m.any():
                    pf = box_f[pos_m]
                    pl = gt_c[match_idx[pos_m]]
                    pt = encode_boxes_rcnn(all_p[pos_m], gt_tr[match_idx[pos_m]])
                    pos_feats.append(pf.cpu())
                    pos_labels.append(pl.cpu())
                    pos_targets.append(pt.cpu())
                if neg_m.any():
                    nf = box_f[neg_m][:96]
                    neg_feats.append(nf.cpu())

    head = TFACosineHead(C, feat_dim=1024, init_reg_w=init_reg_w, init_reg_b=init_reg_b).to(device)
    if not pos_feats:
        head.eval()
        return head

    P_f = torch.cat(pos_feats, dim=0).to(device)
    P_l = torch.cat(pos_labels, dim=0).to(device)
    P_t = torch.cat(pos_targets, dim=0).to(device)
    N_f = torch.cat(neg_feats, dim=0).to(device) if neg_feats else torch.randn((32, 1024), device=device)

    # Warm-start cosine weights with mean normalized class & background RoI vectors
    with torch.no_grad():
        head.cls_weight.data[0] = F.normalize(N_f.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
        for c_idx in range(1, C + 1):
            if per_cls_gt_feats[c_idx]:
                mc = torch.stack(per_cls_gt_feats[c_idx], dim=0).mean(dim=0, keepdim=True)
                head.cls_weight.data[c_idx] = F.normalize(mc, dim=-1).squeeze(0)

    opt = torch.optim.AdamW(head.parameters(), lr=5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-4)

    head.train()
    n_pos = len(P_f)
    n_neg = len(N_f)
    for _ in range(steps):
        kp = torch.randint(0, n_pos, (min(32, n_pos),), device=device)
        kn = torch.randint(0, n_neg, (min(96, n_neg),), device=device)
        batch_f = torch.cat([P_f[kp], N_f[kn]], dim=0)
        batch_l = torch.cat([P_l[kp], torch.zeros((len(kn),), dtype=torch.long, device=device)], dim=0)

        opt.zero_grad(set_to_none=True)
        logits, deltas = head(batch_f)
        loss_cls = F.cross_entropy(logits, batch_l)
        loss_reg = F.smooth_l1_loss(deltas[: len(kp)], P_t[kp], beta=1.0 / 9.0)
        loss = loss_cls + 0.5 * loss_reg
        loss.backward()
        opt.step()
        sched.step()

    head.eval()
    return head


@torch.no_grad()
def score_vfm_proposals(q_feats, prop_scores, prop_boxes_orig, P, valid, cat_ids, iid, max_dets, nms_iou=0.50):
    if len(prop_boxes_orig) == 0:
        return None
    sims = torch.matmul(q_feats, P.t())
    if not valid.all():
        sims = sims.masked_fill(~valid[None, :], -1e4)
    probs = F.softmax(16.0 * sims, dim=1)
    top_p, top_r = probs.max(dim=1)
    sc = (prop_scores ** 0.5) * top_p
    thr_mask = sc > 0.020
    if not thr_mask.any():
        return None
    pb_m, sc_m, tr_m = prop_boxes_orig[thr_mask], sc[thr_mask], top_r[thr_mask]
    keep = batched_nms(pb_m, sc_m, tr_m, nms_iou)[:max_dets]
    if len(keep) == 0:
        return None
    bk = pb_m[keep].cpu().numpy()
    sk = sc_m[keep].cpu().numpy()
    ck = np.array([cat_ids[int(r)] for r in tr_m[keep].cpu().numpy()], dtype=np.float32)
    return np.column_stack(
        [
            np.full((len(keep),), float(iid), dtype=np.float32),
            bk[:, 0],
            bk[:, 1],
            np.maximum(0.1, bk[:, 2] - bk[:, 0]),
            np.maximum(0.1, bk[:, 3] - bk[:, 1]),
            sk,
            ck,
        ]
    ).astype(np.float32, copy=False)


@torch.no_grad()
def score_tfa_proposals(tfa_head, box_feats, rpn_boxes_eval, H0, W0, eval_size, cat_ids, iid, max_dets):
    if len(rpn_boxes_eval) == 0:
        return None
    logits, deltas = tfa_head(box_feats)
    probs = F.softmax(logits, dim=-1)[:, 1:]  # [M, C] excluding background col 0
    dec_boxes = decode_boxes_rcnn(rpn_boxes_eval, deltas, (eval_size, eval_size))
    dec_orig = dec_boxes.clone()
    dec_orig[:, [0, 2]] *= W0 / float(eval_size)
    dec_orig[:, [1, 3]] *= H0 / float(eval_size)

    k_cls = min(2, len(cat_ids))
    top_sc, top_r = torch.topk(probs, k=k_cls, dim=1)
    cand_b = dec_orig.unsqueeze(1).expand(-1, k_cls, 4).reshape(-1, 4)
    cand_s = top_sc.reshape(-1)
    cand_r = top_r.reshape(-1)
    m = cand_s > 0.03
    if not m.any():
        return None
    cand_b, cand_s, cand_r = cand_b[m], cand_s[m], cand_r[m]
    keep = batched_nms(cand_b, cand_s, cand_r, 0.50)[:max_dets]
    if len(keep) == 0:
        return None
    bk = cand_b[keep].cpu().numpy()
    sk = cand_s[keep].cpu().numpy()
    ck = np.array([cat_ids[int(r)] for r in cand_r[keep].cpu().numpy()], dtype=np.float32)
    return np.column_stack(
        [
            np.full((len(keep),), float(iid), dtype=np.float32),
            bk[:, 0],
            bk[:, 1],
            np.maximum(0.1, bk[:, 2] - bk[:, 0]),
            np.maximum(0.1, bk[:, 3] - bk[:, 1]),
            sk,
            ck,
        ]
    ).astype(np.float32, copy=False)


_FORK_CTRL_CTX = {}


def _ctrl_cocoeval_worker(item):
    m_key, shot, seed, dets = item
    metrics = run_cocoeval_detailed(
        _FORK_CTRL_CTX["coco_gt"],
        dets,
        img_ids=_FORK_CTRL_CTX["eval_img_ids"],
        max_dets=_FORK_CTRL_CTX["max_dets"],
        compute_per_class=False,
    )
    return m_key, shot, seed, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["dior", "aitod", "dota"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--shots", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1234, 2023, 7, 99])
    parser.add_argument("--eval-size", type=int, default=896)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-test-imgs", type=int, default=0)
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=["tfa_cos_r50", "native_coco_rpn", "anyup_coco_rpn", "native_specpro_rpn", "anyup_specpro_rpn"],
    )
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    device = "cuda:0"
    data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "/mnt/ssd2/specpro_root")
    spec = get_dataset_spec(args.dataset)
    methods = list(args.methods)
    need_coco_rpn = any(m in methods for m in ("tfa_cos_r50", "native_coco_rpn", "anyup_coco_rpn"))
    need_anyup = any(m.startswith("anyup_") for m in methods)
    need_specpro = any(m.endswith("_specpro_rpn") for m in methods)
    dino, anyup, frcnn, specpro = load_all_models(
        args.ckpt, device, load_coco_rpn=need_coco_rpn, load_anyup=need_anyup, load_specpro=need_specpro
    )

    coco_gt = COCO(spec["test_json"])
    cat_ids = sorted(coco_gt.getCatIds())

    if args.dataset == "dota":
        chips = json.load(open(spec["chips_json"]))["chips"]
        if args.max_test_imgs > 0:
            keep_pids = set(sorted(coco_gt.getImgIds())[: args.max_test_imgs])
            chips = [c for c in chips if c["parent_id"] in keep_pids]
        chip_meta = {}
        query_items = []
        for idx, c in enumerate(chips, start=1):
            p = c["image_path"]
            if not os.path.exists(p):
                p = os.path.join(f"{data_prefix}/datasets/DOTA-v1.0/chips_1024_gap200/val", os.path.basename(p))
            chip_meta[idx] = c
            query_items.append((idx, p))
        eval_img_ids = sorted(list({c["parent_id"] for c in chips}))
    else:
        eval_img_ids = sorted(coco_gt.getImgIds())
        if args.max_test_imgs > 0:
            eval_img_ids = eval_img_ids[: args.max_test_imgs]
        query_items = [(iid, os.path.join(spec["test_img_dir"], coco_gt.loadImgs(iid)[0]["file_name"])) for iid in eval_img_ids]
        chip_meta = None

    print(
        f"[Controlled-5Seed] dataset={args.dataset}, eval_imgs={len(eval_img_ids)}, frames={len(query_items)}, seeds={args.seeds}",
        flush=True,
    )

    proto_bank = {"native": {}, "anyup": {}}
    tfa_heads = {}
    t0_sup = time.time()
    need_native = any(m.startswith("native_") for m in methods)
    feat_modes = ([m for m, need in (("native", need_native), ("anyup", need_anyup)) if need])
    for shot in args.shots:
        for seed in args.seeds:
            sup_json = spec["sup_tmpl"].format(shot=shot, seed=seed)
            sup_records, _ = load_coco_support(sup_json, spec["sup_img_dir"])
            for fm in feat_modes:
                proto_bank[fm][(shot, seed)] = build_vfm_protos(
                    dino, anyup, sup_records, cat_ids, fm, eval_size=args.eval_size, device=device
                )
            if "tfa_cos_r50" in methods:
                tfa_heads[(shot, seed)] = train_tfa_cosine_head(
                    frcnn, sup_records, cat_ids, eval_size=args.eval_size, steps=100, seed=seed, device=device
                )
    print(f"[Controlled-5Seed] Built prototypes/heads for {methods} in {time.time() - t0_sup:.1f}s", flush=True)

    dets_bank = {m: {(shot, seed): [] for shot in args.shots for seed in args.seeds} for m in methods}

    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    per_lvl_top = 300 if args.dataset in ("aitod", "dota") else 220

    t_start = time.time()
    with torch.no_grad():
        for i0 in range(0, len(query_items), args.batch_size):
            chunk = query_items[i0 : i0 + args.batch_size]
            imgs_t, meta = [], []
            for iid, path in chunk:
                im = cv2.imread(path)
                if im is None:
                    im = np.zeros((args.eval_size, args.eval_size, 3), dtype=np.uint8)
                else:
                    im = im[:, :, ::-1]
                H0, W0 = im.shape[:2]
                im_r = cv2.resize(im, (args.eval_size, args.eval_size), interpolation=cv2.INTER_LINEAR)
                imgs_t.append(torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float() / 255.0)
                meta.append((iid, H0, W0))

            batch_img = torch.stack(imgs_t, dim=0).to(device, non_blocking=True)
            f12, f24 = extract_dino_l12_l24(dino, batch_img)
            fmap_nat = F.normalize(f24, dim=1) if need_native else None
            if need_anyup:
                im_n = (batch_img - mean) / std
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    fmap_any = F.normalize(anyup(im_n, f24, output_size=(args.eval_size // 4, args.eval_size // 4)).float(), dim=1)
                del im_n
            else:
                fmap_any = None

            # 1. Faster R-CNN RPN proposals + 1024-D BoxHead features (for COCO-RPN baselines + TFA-Cosine FT)
            pb_coco_list, ps_coco_list = None, None
            if need_coco_rpn:
                imgs_fr, _ = frcnn.transform([x for x in batch_img], None)
                feats_fr = frcnn.backbone(imgs_fr.tensors)
                props_fr, _ = frcnn.rpn(imgs_fr, feats_fr, None)
                top_fr_tr = [p[:300] for p in props_fr]
                bf_pool = frcnn.roi_heads.box_roi_pool(feats_fr, top_fr_tr, imgs_fr.image_sizes)
                box_feats_all = frcnn.roi_heads.box_head(bf_pool)

                pb_coco_list, ps_coco_list, box_f_per_img = [], [], []
                off_fr = 0
                for b in range(len(meta)):
                    th, tw = imgs_fr.image_sizes[b]
                    pb = top_fr_tr[b].clone()
                    n_b = len(pb)
                    box_f_per_img.append(box_feats_all[off_fr : off_fr + n_b])
                    off_fr += n_b
                    pb[:, [0, 2]] *= args.eval_size / float(tw)
                    pb[:, [1, 3]] *= args.eval_size / float(th)
                    pb_coco_list.append(pb)
                    ps_coco_list.append(torch.linspace(0.95, 0.15, n_b, device=device))
                del imgs_fr, feats_fr, props_fr, bf_pool

                if "tfa_cos_r50" in methods:
                    for b, (iid, H0, W0) in enumerate(meta):
                        for (shot, seed), thead in tfa_heads.items():
                            arr = score_tfa_proposals(
                                thead, box_f_per_img[b], pb_coco_list[b], H0, W0, args.eval_size, cat_ids, iid, spec["max_dets"]
                            )
                            if arr is not None:
                                dets_bank["tfa_cos_r50"][(shot, seed)].append(arr)
                del box_feats_all, box_f_per_img

            # 2. SpecPro-RPN proposals (with BoxRefine)
            pb_sp_list, ps_sp_list = None, None
            if need_specpro:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    fpn_feats, sem_maps, _, (objs, ctrs, regs) = specpro(batch_img, f12, f24)
                prop_sp, score_sp = specpro.rpn_head.decode_proposals(
                    objs, ctrs, regs, (args.eval_size, args.eval_size), per_level_top=per_lvl_top, min_size=3.0
                )
                pre_cap = 260 if spec["max_dets"] > 100 else 220
                pb_sp_list, ps_sp_list = [], []
                for b in range(len(meta)):
                    if len(prop_sp[b]) == 0:
                        pb_sp_list.append(prop_sp[b])
                        ps_sp_list.append(score_sp[b])
                    else:
                        kp = nms(prop_sp[b], score_sp[b], 0.65)[:pre_cap]
                        pb_sp_list.append(prop_sp[b][kp])
                        ps_sp_list.append(score_sp[b][kp])
                _, _, _, all_fpn = specpro.extract_routed_roi_and_ring_batch(
                    fpn_feats, sem_maps, pb_sp_list, (args.eval_size, args.eval_size), base_lam=0.0
                )
                off_sp = 0
                for b in range(len(meta)):
                    n_b = len(pb_sp_list[b])
                    if n_b > 0:
                        pb_r = specpro.refine_boxes(pb_sp_list[b], all_fpn[off_sp : off_sp + n_b], (args.eval_size, args.eval_size))
                        off_sp += n_b
                        kp2 = nms(pb_r, ps_sp_list[b], 0.62)
                        pb_sp_list[b] = pb_r[kp2]
                        ps_sp_list[b] = ps_sp_list[b][kp2]
                del fpn_feats, sem_maps, objs, ctrs, regs, all_fpn
            del f12, f24

            # 3. Pool Native DINOv2 & AnyUp over requested proposal sources
            rpn_sources = []
            if need_coco_rpn and pb_coco_list is not None:
                rpn_sources.append(("coco_rpn", pb_coco_list, ps_coco_list))
            if need_specpro and pb_sp_list is not None:
                rpn_sources.append(("specpro_rpn", pb_sp_list, ps_sp_list))

            for rpn_tag, p_list, s_list in rpn_sources:
                for fm, fmap in (("native", fmap_nat), ("anyup", fmap_any)):
                    m_key = f"{fm}_{rpn_tag}"
                    if m_key not in methods or fmap is None:
                        continue
                    _, _, Hf, Wf = fmap.shape
                    rois_list = []
                    for b, pb in enumerate(p_list):
                        if len(pb) == 0:
                            continue
                        bf = pb.clone()
                        bf[:, [0, 2]] *= Wf / float(args.eval_size)
                        bf[:, [1, 3]] *= Hf / float(args.eval_size)
                        bf[:, 2] = torch.maximum(bf[:, 2], bf[:, 0] + 1e-3)
                        bf[:, 3] = torch.maximum(bf[:, 3], bf[:, 1] + 1e-3)
                        rois_list.append(torch.cat([torch.full((len(bf), 1), float(b), device=device), bf], dim=1))
                    if not rois_list:
                        continue
                    q_all = F.normalize(
                        roi_align(fmap, torch.cat(rois_list, dim=0), output_size=(5, 5), spatial_scale=1.0, aligned=True).mean(
                            dim=(2, 3)
                        ),
                        dim=1,
                    )
                    off_q = 0
                    for b, (iid, H0, W0) in enumerate(meta):
                        pb = p_list[b]
                        n_b = len(pb)
                        if n_b == 0:
                            continue
                        q = q_all[off_q : off_q + n_b]
                        off_q += n_b
                        ps = s_list[b]
                        pb_orig = pb.clone()
                        pb_orig[:, [0, 2]] *= W0 / float(args.eval_size)
                        pb_orig[:, [1, 3]] *= H0 / float(args.eval_size)
                        for (shot, seed), (P, valid) in proto_bank[fm].items():
                            arr = score_vfm_proposals(q, ps, pb_orig, P, valid, cat_ids, iid, spec["max_dets"])
                            if arr is not None:
                                dets_bank[m_key][(shot, seed)].append(arr)
            del fmap_nat, fmap_any, batch_img

    wall_sec = round(time.time() - t_start, 2)
    del dino, anyup, frcnn, specpro, tfa_heads
    torch.cuda.empty_cache()
    gc.collect()

    eval_tasks = []
    for m_key in methods:
        for shot in args.shots:
            for seed in args.seeds:
                chunks = dets_bank[m_key].pop((shot, seed))
                dets = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 7), dtype=np.float32)
                if args.dataset == "dota":
                    dets = merge_dota_chip_dets_to_parents(dets, chip_meta, parent_max_dets=300)
                eval_tasks.append((m_key, shot, seed, dets))

    _FORK_CTRL_CTX["coco_gt"] = coco_gt
    _FORK_CTRL_CTX["eval_img_ids"] = eval_img_ids
    _FORK_CTRL_CTX["max_dets"] = spec["max_dets"]
    n_workers = min(24, max(1, len(eval_tasks)), os.cpu_count() or 8)
    print(f"[COCOeval Ctrl {args.dataset}] Evaluating {len(eval_tasks)} heads across {n_workers} parallel CPU workers...", flush=True)
    eval_map = {}
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=n_workers) as pool:
        for m_key, shot, seed, metrics in pool.imap_unordered(_ctrl_cocoeval_worker, eval_tasks, chunksize=1):
            eval_map[(m_key, shot, seed)] = metrics
            print(f"[Baseline {m_key} {args.dataset} {shot}s seed={seed}] {metrics}", flush=True)
    del eval_tasks
    _FORK_CTRL_CTX.clear()
    gc.collect()

    results = {"args": vars(args), "wall_sec": wall_sec, "methods": {}}
    for m_key in methods:
        results["methods"][m_key] = {"shots": {}}
        for shot in args.shots:
            runs = [{"seed": seed, **eval_map[(m_key, shot, seed)]} for seed in args.seeds]
            results["methods"][m_key]["shots"][str(shot)] = summarize_runs(runs)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Saved Controlled 5-Seed] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
