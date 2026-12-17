import argparse
import hashlib
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from torchvision.ops import box_iou, nms

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from specpro_net import SpecProNet
from specpro_losses import (
    build_jittered_boxes,
    compute_fcos_loss,
    compute_proto_and_refine_loss,
    enable_dino_sdpa,
    extract_dino_l12_l24,
)


class CocoSourceDataset(Dataset):
    """COCO val2017 split dataset with scale-down / 2x2 mosaic small-object augmentation."""

    def __init__(self, img_dir, coco, img_ids, img_size=672, is_train=True, ram_cache=None):
        self.img_dir = img_dir
        self.coco = coco
        self.img_ids = list(img_ids)
        self.img_size = int(img_size)
        self.is_train = is_train
        self.ram_cache = ram_cache

        cat_ids = sorted(coco.getCatIds())
        self.cat2idx = {cid: i for i, cid in enumerate(cat_ids)}

    def __len__(self):
        return len(self.img_ids)

    def _load_raw(self, img_id):
        info = self.coco.loadImgs(img_id)[0]
        if self.ram_cache is not None and img_id in self.ram_cache:
            arr = np.frombuffer(self.ram_cache[img_id], dtype=np.uint8)
            im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        else:
            path = os.path.join(self.img_dir, info["file_name"])
            im = cv2.imread(path)
        if im is None:
            im = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        else:
            im = im[:, :, ::-1]
        H0, W0 = im.shape[:2]
        anns = self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id, iscrowd=False))
        boxes, labels = [], []
        for a in anns:
            x, y, w, h = a["bbox"]
            if w < 1.5 or h < 1.5:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat2idx[a["category_id"]])
        boxes = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4), dtype=np.float32)
        labels = np.array(labels, dtype=np.int64) if labels else np.zeros((0,), dtype=np.int64)
        return im, boxes, labels, (H0, W0)

    def _resize_sample(self, im, boxes, labels, out_h, out_w):
        H0, W0 = im.shape[:2]
        im_r = cv2.resize(im, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        if len(boxes) > 0:
            b = boxes.copy()
            b[:, [0, 2]] *= out_w / float(W0)
            b[:, [1, 3]] *= out_h / float(H0)
            bw = b[:, 2] - b[:, 0]
            bh = b[:, 3] - b[:, 1]
            keep = (bw >= 3.5) & (bh >= 3.5)
            b = b[keep]
            lbl = labels[keep]
        else:
            b = boxes
            lbl = labels
        return im_r, b, lbl

    def __getitem__(self, idx):
        S = self.img_size
        if not self.is_train:
            im, boxes, labels, _ = self._load_raw(self.img_ids[idx])
            im_r, b, lbl = self._resize_sample(im, boxes, labels, S, S)
            t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float() / 255.0
            return t, torch.from_numpy(b), torch.from_numpy(lbl), self.img_ids[idx]

        p = random.random()
        if p < 0.45:
            # 2x2 Mosaic shrinking all objects ~2x into tiny/small P2-P3 regimes
            half = S // 2
            canvas = np.full((S, S, 3), 114, dtype=np.uint8)
            all_b, all_l = [], []
            chosen = [self.img_ids[idx]] + random.choices(self.img_ids, k=3)
            offsets = [(0, 0), (half, 0), (0, half), (half, half)]
            for cid, (ox, oy) in zip(chosen, offsets):
                im, boxes, labels, _ = self._load_raw(cid)
                im_r, b, lbl = self._resize_sample(im, boxes, labels, half, half)
                if random.random() < 0.5:
                    im_r = im_r[:, ::-1]
                    if len(b) > 0:
                        x1 = half - b[:, 2]
                        x2 = half - b[:, 0]
                        b[:, 0], b[:, 2] = x1, x2
                canvas[oy : oy + half, ox : ox + half] = im_r
                if len(b) > 0:
                    b[:, [0, 2]] += ox
                    b[:, [1, 3]] += oy
                    all_b.append(b)
                    all_l.append(lbl)
            im_out = canvas
            b_out = np.concatenate(all_b, axis=0) if all_b else np.zeros((0, 4), dtype=np.float32)
            l_out = np.concatenate(all_l, axis=0) if all_l else np.zeros((0,), dtype=np.int64)
        elif p < 0.65:
            # Single-image zoom-out into S x S with scale in [0.30, 0.70]
            im, boxes, labels, _ = self._load_raw(self.img_ids[idx])
            sc = random.uniform(0.30, 0.70)
            nw = max(32, int(round(S * sc)))
            nh = max(32, int(round(S * sc)))
            im_r, b, lbl = self._resize_sample(im, boxes, labels, nh, nw)
            if random.random() < 0.5:
                im_r = im_r[:, ::-1]
                if len(b) > 0:
                    x1, x2 = nw - b[:, 2], nw - b[:, 0]
                    b[:, 0], b[:, 2] = x1, x2
            canvas = np.full((S, S, 3), 114, dtype=np.uint8)
            ox = random.randint(0, S - nw)
            oy = random.randint(0, S - nh)
            canvas[oy : oy + nh, ox : ox + nw] = im_r
            if len(b) > 0:
                b[:, [0, 2]] += ox
                b[:, [1, 3]] += oy
            im_out, b_out, l_out = canvas, b, lbl
        else:
            # Standard full-res resize + flip
            im, boxes, labels, _ = self._load_raw(self.img_ids[idx])
            im_out, b_out, l_out = self._resize_sample(im, boxes, labels, S, S)
            if random.random() < 0.5:
                im_out = im_out[:, ::-1]
                if len(b_out) > 0:
                    x1, x2 = S - b_out[:, 2], S - b_out[:, 0]
                    b_out[:, 0], b_out[:, 2] = x1, x2

        # Mild brightness/contrast jitter for sensor robustness
        if random.random() < 0.5:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-12.0, 12.0)
            im_out = np.clip(im_out.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

        # Cap max boxes per image to avoid OOM on extreme dense mosaic
        if len(b_out) > 80:
            sel = np.random.choice(len(b_out), size=80, replace=False)
            b_out, l_out = b_out[sel], l_out[sel]

        t = torch.from_numpy(np.ascontiguousarray(im_out)).permute(2, 0, 1).float() / 255.0
        return t, torch.from_numpy(b_out), torch.from_numpy(l_out), self.img_ids[idx]


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    boxes = [b[1] for b in batch]
    labels = [b[2] for b in batch]
    ids = [b[3] for b in batch]
    return imgs, boxes, labels, ids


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


@torch.no_grad()
def evaluate_val500(raw_model, dino, val_loader, val_coco, img_size, device):
    """Evaluate proposal recall (tiny/small/all) and prototype k-shot-style open-set AP on COCO val500."""
    raw_model.eval()
    rec_counts = {"tiny": [0, 0], "small": [0, 0], "all": [0, 0]}

    # Build prototype bank from first 120 images of val_loader? Better: use val_ids GT boxes on half or leave-one-image-out
    # To avoid any bias, collect all GT features & run leave-other-images class prototype classification + detection!
    img_records = []
    cls_feats = {}

    for imgs, gt_boxes_list, gt_labels_list, img_ids in val_loader:
        imgs = imgs.to(device, non_blocking=True)
        f12, f24 = extract_dino_l12_l24(dino, imgs)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            fpn_feats, sem_maps, _, (objs, ctrs, regs) = raw_model.forward_features(imgs, f12, f24)
        prop_boxes, prop_scores = raw_model.rpn_head.decode_proposals(
            objs, ctrs, regs, (img_size, img_size), per_level_top=150, min_size=3.0
        )

        for b in range(imgs.shape[0]):
            iid = int(img_ids[b])
            gt_b = gt_boxes_list[b].to(device)
            gt_l = gt_labels_list[b].to(device)
            pb = prop_boxes[b]
            ps = prop_scores[b]

            # Refine proposals using stage-2 box_refine
            if len(pb) > 0:
                q_clean, _, _, q_fpn = raw_model.extract_routed_roi_and_ring(
                    fpn_feats, sem_maps, pb, (img_size, img_size), batch_idx=b, base_lam=0.55
                )
                pb_ref = raw_model.refine_boxes(pb, q_fpn, (img_size, img_size))
                keep = nms(pb_ref, ps, 0.60)[:300]
                pb_ref = pb_ref[keep]
                ps = ps[keep]
                q_clean = q_clean[keep]
            else:
                pb_ref = pb
                q_clean = torch.empty((0, 256), device=device)

            # Proposal Recall@0.5 by size in 672x672 space
            if len(gt_b) > 0:
                areas = (gt_b[:, 2] - gt_b[:, 0]) * (gt_b[:, 3] - gt_b[:, 1])
                if len(pb_ref) > 0:
                    ious = box_iou(gt_b, pb_ref).max(dim=1).values
                else:
                    ious = torch.zeros(len(gt_b), device=device)
                for j in range(len(gt_b)):
                    hit = int(ious[j] >= 0.5)
                    rec_counts["all"][1] += 1
                    rec_counts["all"][0] += hit
                    if areas[j] < 16 * 16:
                        rec_counts["tiny"][1] += 1
                        rec_counts["tiny"][0] += hit
                    elif areas[j] < 32 * 32:
                        rec_counts["small"][1] += 1
                        rec_counts["small"][0] += hit

                gt_clean, _, _, _ = raw_model.extract_routed_roi_and_ring(
                    fpn_feats, sem_maps, gt_b, (img_size, img_size), batch_idx=b, base_lam=0.55
                )
                for c_idx, vec in zip(gt_l.tolist(), gt_clean):
                    cls_feats.setdefault(c_idx, []).append((iid, vec))

            img_records.append((iid, pb_ref.cpu(), ps.cpu(), q_clean.cpu()))

    # Leave-one-image-out open-set prototype AP on val500
    all_cids = sorted(cls_feats.keys())
    cid_to_row = {c: i for i, c in enumerate(all_cids)}
    C = len(all_cids)
    # Precompute global sum per class for O(1) LOO prototype
    sum_mat = torch.zeros((C, 256), dtype=torch.float32)
    cnt_vec = torch.zeros((C,), dtype=torch.float32)
    for c, items in cls_feats.items():
        r = cid_to_row[c]
        for _, v in items:
            sum_mat[r] += v.cpu()
            cnt_vec[r] += 1.0

    idx_to_coco_cat = sorted(val_coco.getCatIds())
    dets = []
    per_img_gt_sums = {}
    for c, items in cls_feats.items():
        r = cid_to_row[c]
        for iid, v in items:
            d = per_img_gt_sums.setdefault(iid, {})
            if r not in d:
                d[r] = [torch.zeros(256), 0]
            d[r][0] += v.cpu()
            d[r][1] += 1

    scale = float(raw_model.logit_scale.exp().clamp(max=40.0).item())
    for iid, pb_ref, ps, q_clean in img_records:
        if len(pb_ref) == 0 or C == 0:
            continue
        info = val_coco.loadImgs(iid)[0]
        sx = info["width"] / float(img_size)
        sy = info["height"] / float(img_size)

        cur_sum = sum_mat.clone()
        cur_cnt = cnt_vec.clone()
        for r, (vsum, n) in per_img_gt_sums.get(iid, {}).items():
            cur_sum[r] -= vsum
            cur_cnt[r] -= n
        valid_c = cur_cnt > 0
        protos = torch.zeros_like(cur_sum)
        protos[valid_c] = F.normalize(cur_sum[valid_c], dim=1)

        probs = F.softmax(scale * torch.matmul(q_clean, protos.t()), dim=1)  # [N, C]
        top_p, top_r = probs.max(dim=1)
        combined = torch.sqrt(ps.clamp(min=1e-5)) * top_p
        top_idx = torch.argsort(combined, descending=True)[:100]

        for j in top_idx.tolist():
            r = int(top_r[j])
            c_idx = all_cids[r]
            coco_cat = idx_to_coco_cat[c_idx]
            x1, y1, x2, y2 = pb_ref[j].tolist()
            dets.append(
                {
                    "image_id": iid,
                    "category_id": coco_cat,
                    "bbox": [x1 * sx, y1 * sy, (x2 - x1) * sx, (y2 - y1) * sy],
                    "score": float(combined[j]),
                }
            )

    if not dets:
        return {"AP": 0.0, "AP50": 0.0, "APs": 0.0, "rec_tiny": 0.0, "rec_small": 0.0, "rec_all": 0.0}

    # Silent COCOeval
    import io, contextlib

    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = val_coco.loadRes(dets)
        ev = COCOeval(val_coco, coco_dt, "bbox")
        ev.params.imgIds = [r[0] for r in img_records]
        ev.evaluate()
        ev.accumulate()
        ev.summarize()

    stats = ev.stats
    return {
        "AP": round(float(stats[0]) * 100, 3),
        "AP50": round(float(stats[1]) * 100, 3),
        "APs": round(float(stats[3]) * 100, 3),
        "APm": round(float(stats[4]) * 100, 3),
        "APl": round(float(stats[5]) * 100, 3),
        "rec_tiny": round(100.0 * rec_counts["tiny"][0] / max(rec_counts["tiny"][1], 1), 2),
        "rec_small": round(100.0 * rec_counts["small"][0] / max(rec_counts["small"][1], 1), 2),
        "rec_all": round(100.0 * rec_counts["all"][0] / max(rec_counts["all"][1], 1), 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=8, help="Per-GPU batch size")
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--img-size", type=int, default=672)
    parser.add_argument("--eval-every", type=int, default=3)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--tag", type=str, default="s1_448")
    parser.add_argument("--stem-type", type=str, default="haar", choices=["haar", "rgb_conv"])
    parser.add_argument("--anchor-mode", type=str, default="ortho_reg", choices=["ortho_reg", "ortho_align_nogram", "linear_unreg", "none"])
    parser.add_argument("--fusion-mode", type=str, default="gated", choices=["gated", "static"])
    parser.add_argument("--box-param", type=str, default="ltrb", choices=["ltrb", "cxcywh"])
    parser.add_argument(
        "--split-mode",
        type=str,
        default="set_b",
        choices=["set_b", "set_a"],
        help="COCO-4,500 split: set_b (default, 5000->4500/500, e539cc21) or set_a (non-crowd 4952->4500/452, 0203e655/5101b24a used by canonical checkpoints)",
    )
    parser.add_argument("--save-dir", type=str, default=os.path.join(ROOT_DIR, "checkpoints"))
    parser.add_argument("--log-json", type=str, default="")
    args = parser.parse_args()
    if not args.log_json:
        args.log_json = os.path.join(ROOT_DIR, "results", f"coco_train_{args.tag}.json")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))

    if world_size > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cuda:0")

    seed = 42 + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "./data_root")
    ann_path = f"{data_prefix}/datasets/COCO2017_K/annotations/instances_val2017.json"
    img_dir = f"{data_prefix}/datasets/COCO2017_K/val2017"
    coco = COCO(ann_path)
    all_ids = sorted(coco.getImgIds())
    if args.split_mode == "set_a":
        all_ids = [iid for iid in all_ids if len(coco.getAnnIds(imgIds=iid, iscrowd=False)) > 0]
    rng = random.Random(42)
    rng.shuffle(all_ids)
    train_ids = all_ids[:4500]
    val_ids = all_ids[4500:]
    if rank == 0:
        tr_sha = hashlib.sha256(",".join(str(x) for x in sorted(train_ids)).encode("utf-8")).hexdigest()[:8]
        va_sha = hashlib.sha256(",".join(str(x) for x in sorted(val_ids)).encode("utf-8")).hexdigest()[:8]
        print(f"[Split:{args.split_mode}] train={len(train_ids)} (sha={tr_sha}), val={len(val_ids)} (sha={va_sha})", flush=True)

    ram_cache = {}
    for iid in all_ids:
        fn = coco.loadImgs(iid)[0]["file_name"]
        p = os.path.join(img_dir, fn)
        with open(p, "rb") as f:
            ram_cache[iid] = f.read()

    train_ds = CocoSourceDataset(img_dir, coco, train_ids, img_size=args.img_size, is_train=True, ram_cache=ram_cache)
    val_ds = CocoSourceDataset(img_dir, coco, val_ids, img_size=args.img_size, is_train=False, ram_cache=ram_cache)

    train_sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    dino = load_dino(device)
    model = SpecProNet(
        dino_dim=1024,
        fpn_dim=256,
        proto_dim=256,
        stem_type=args.stem_type,
        anchor_mode=args.anchor_mode,
        box_param=args.box_param,
        fusion_mode=args.fusion_mode,
    ).to(device)
    if args.resume and os.path.isfile(args.resume):
        ckpt_r = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt_r["model"], strict=True)
        if rank == 0:
            print(f"[Train] Resumed weights from {args.resume} (prev epoch={ckpt_r.get('epoch')})", flush=True)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    raw_model = model.module if world_size > 1 else model

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    warmup_steps = min(len(train_loader), 150)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    if rank == 0:
        os.makedirs(args.save_dir, exist_ok=True)
        os.makedirs(os.path.dirname(args.log_json), exist_ok=True)
        print(
            f"[Train] world_size={world_size}, batch/gpu={args.batch_size}, steps/ep={len(train_loader)}, "
            f"train_imgs={len(train_ids)}, val_imgs={len(val_ids)}, epochs={args.epochs}",
            flush=True,
        )

    history = []
    best_score = -1.0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        ep_t0 = time.time()
        meters = {"loss": 0.0, "obj": 0.0, "box": 0.0, "nce": 0.0, "ring": 0.0, "l24": 0.0, "ref": 0.0}
        steps_done = 0

        for step_i, (imgs, gt_boxes_list, gt_labels_list, _) in enumerate(train_loader):
            imgs = imgs.to(device, non_blocking=True)
            gt_b = [b.to(device, non_blocking=True) for b in gt_boxes_list]
            gt_l = [l.to(device, non_blocking=True) for l in gt_labels_list]

            f12, f24 = extract_dino_l12_l24(dino, imgs)
            jit_b = build_jittered_boxes(gt_b, (args.img_size, args.img_size))
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                fpn_feats, sem_maps, _, (objs, ctrs, regs), aux = model(
                    imgs, f12, f24, gt_boxes_list=gt_b, jitter_boxes_list=jit_b
                )

            l_obj, l_ctr, l_box, _ = compute_fcos_loss(
                [o.float() for o in objs],
                [c.float() for c in ctrs],
                [r.float() for r in regs],
                gt_b,
                raw_model.rpn_head.strides,
                raw_model.rpn_head.scale_ranges,
                (args.img_size, args.img_size),
                box_param=args.box_param,
            )
            l_nce, l_ring, l_l24, l_ref = compute_proto_and_refine_loss(
                aux, sem_maps, gt_b, gt_l, (args.img_size, args.img_size), anchor_mode=args.anchor_mode
            )
            loss = l_obj + 0.5 * l_ctr + 1.5 * l_box + 0.6 * l_nce + 0.4 * l_ring + 0.4 * l_l24 + 1.0 * l_ref

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= old_scale:
                scheduler.step()

            meters["loss"] += float(loss.item())
            meters["obj"] += float(l_obj.item())
            meters["box"] += float(l_box.item())
            meters["nce"] += float(l_nce.item())
            meters["ring"] += float(l_ring.item())
            meters["l24"] += float(l_l24.item())
            meters["ref"] += float(l_ref.item())
            steps_done += 1

        for k in meters:
            meters[k] = round(meters[k] / max(steps_done, 1), 4)
        ep_sec = round(time.time() - ep_t0, 2)

        val_metrics = None
        if rank == 0 and (epoch % args.eval_every == 0 or epoch == args.epochs or epoch == 1):
            val_metrics = evaluate_val500(raw_model, dino, val_loader, coco, args.img_size, device)
            comp = val_metrics["AP"] + 1.2 * val_metrics["APs"] + 0.05 * val_metrics["rec_tiny"]
            if comp > best_score:
                best_score = comp
                ckpt = {
                    "epoch": epoch,
                    "model": raw_model.state_dict(),
                    "model_cfg": raw_model.model_cfg,
                    "val_metrics": val_metrics,
                    "train_ids": train_ids,
                    "val_ids": val_ids,
                    "img_size": args.img_size,
                }
                torch.save(ckpt, os.path.join(args.save_dir, f"specpro_{args.tag}_best.pth"))
            torch.save(
                {"epoch": epoch, "model": raw_model.state_dict(), "model_cfg": raw_model.model_cfg, "val_metrics": val_metrics},
                os.path.join(args.save_dir, f"specpro_{args.tag}_last.pth"),
            )

        if world_size > 1:
            dist.barrier()

        if rank == 0:
            rec = {"epoch": epoch, "sec": ep_sec, "lr": round(optimizer.param_groups[0]["lr"], 6), **meters}
            if val_metrics is not None:
                rec["val"] = val_metrics
            history.append(rec)
            elapsed = time.time() - t_start
            eta = (elapsed / epoch) * (args.epochs - epoch)
            print(
                f"[Ep {epoch:02d}/{args.epochs}] {ep_sec:.1f}s (ETA {eta/60:.1f}m) | "
                f"loss={meters['loss']:.3f} (obj={meters['obj']:.3f} box={meters['box']:.3f} "
                f"nce={meters['nce']:.3f} ring={meters['ring']:.3f} ref={meters['ref']:.3f})"
                + (f" | val500: {val_metrics}" if val_metrics else ""),
                flush=True,
            )
            with open(args.log_json, "w") as f:
                json.dump({"args": vars(args), "history": history}, f, indent=2)

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
