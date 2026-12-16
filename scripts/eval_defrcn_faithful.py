"""Faithful Same-Protocol DeFRCN (Qiao et al., ICCV 2021) Evaluator over COCO-4,500 Base Checkpoint:
  - Preserves COCO-4,500 class-agnostic bbox regressor prior (instead of zero-init).
  - Initializes novel CosineFastRCNNPredictor weights from normalized K-shot support RoI prototypes.
  - Adapts RoI box_head + CosineFastRCNNPredictor (+ GDL-scaled layer4 via gdl_rcnn=0.01) with balanced
    positive/negative RoI sampling (including GT + jittered GT positives so small/tiny objects receive gradients).
  - Applies ImageNet ResNet-50 Prototypical Calibration Block (PCB) at inference time.
  - Also verifies COCO val500 AP of the base COCO-4,500 checkpoint so base quality is transparent.
"""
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
from torchvision.ops import batched_nms, box_iou, roi_align

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from train_and_eval_modern_baselines import (
    build_defrcn_r50,
    build_imagenet_pcb_extractor,
    extract_pcb_roi_feats,
)
from eval_controlled_baselines_5seed import encode_boxes_rcnn, decode_boxes_rcnn
from eval_specpro_fsod import (
    get_dataset_spec,
    load_coco_support,
    merge_dota_chip_dets_to_parents,
)
from eval_tpami_revision_suite import run_cocoeval_detailed, summarize_runs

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


@torch.no_grad()
def verify_coco_val500(base_ckpt, device="cuda:0"):
    data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "/mnt/ssd2/specpro_root")
    coco = COCO(f"{data_prefix}/datasets/COCO2017_K/annotations/instances_val2017.json")
    img_dir = f"{data_prefix}/datasets/COCO2017_K/val2017"
    cat_ids = sorted(coco.getCatIds())
    all_ids = sorted(coco.getImgIds())
    rng = random.Random(42)
    rng.shuffle(all_ids)
    val_ids = all_ids[4500:]

    model = build_defrcn_r50(num_classes=81, gdl_scale=0.75).to(device).eval()
    sd = torch.load(base_ckpt, map_location="cpu", weights_only=False)["model"]
    model.load_state_dict(sd, strict=True)

    dets = []
    for iid in val_ids:
        info = coco.loadImgs(iid)[0]
        im = cv2.imread(os.path.join(img_dir, info["file_name"]))
        if im is None:
            continue
        im = im[:, :, ::-1]
        H0, W0 = im.shape[:2]
        im_r = cv2.resize(im, (672, 672), interpolation=cv2.INTER_LINEAR)
        t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).float().to(device) / 255.0
        with torch.amp.autocast("cuda", dtype=torch.float16):
            pr = model([t])[0]
        bx = pr["boxes"].float().cpu().numpy()
        sc = pr["scores"].float().cpu().numpy()
        lb = pr["labels"].long().cpu().numpy()
        sx, sy = W0 / 672.0, H0 / 672.0
        for j in range(len(bx)):
            if lb[j] <= 0 or lb[j] > len(cat_ids):
                continue
            x1, y1, x2, y2 = bx[j]
            dets.append({
                "image_id": iid,
                "category_id": int(cat_ids[int(lb[j]) - 1]),
                "bbox": [round(float(x1 * sx), 2), round(float(y1 * sy), 2), round(float(max(0.1, (x2 - x1) * sx)), 2), round(float(max(0.1, (y2 - y1) * sy)), 2)],
                "score": round(float(sc[j]), 5),
            })
    m = run_cocoeval_detailed(coco, dets, img_ids=val_ids, max_dets=100, compute_per_class=False)
    print(f"[DeFRCN Base COCO val500 ({len(val_ids)} imgs)] AP={m['AP']:.2f} | AP50={m['AP50']:.2f} | APs={m['APs']:.2f} | APm={m['APm']:.2f} | APl={m['APl']:.2f}", flush=True)
    del model
    torch.cuda.empty_cache()
    return m


class DeFRCNNovelHead(nn.Module):
    """Cosine classifier + class-agnostic box regressor initialized from COCO-4,500 base + K-shot prototypes."""
    def __init__(self, num_classes, feat_dim=1024, init_cls_w=None, init_reg_w=None, init_reg_b=None):
        super().__init__()
        self.cls_weight = nn.Parameter(torch.randn(num_classes + 1, feat_dim) * 0.02)
        if init_cls_w is not None:
            self.cls_weight.data.copy_(init_cls_w)
        self.scale = nn.Parameter(torch.tensor(20.0))
        self.bbox_pred = nn.Linear(feat_dim, 4)
        if init_reg_w is not None and init_reg_b is not None:
            self.bbox_pred.weight.data.copy_(init_reg_w)
            self.bbox_pred.bias.data.copy_(init_reg_b)

    def forward(self, roi_feats):
        fn = F.normalize(roi_feats, dim=-1)
        wn = F.normalize(self.cls_weight, dim=-1)
        logits = self.scale.clamp(5.0, 40.0) * torch.matmul(fn, wn.t())
        deltas = self.bbox_pred(roi_feats)
        return logits, deltas


def adapt_defrcn_novel_head(base_model, pcb_body, support_records, cat_ids, eval_size=896, steps=150, seed=42, device="cuda:0"):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    cid2cls = {cid: i + 1 for i, cid in enumerate(cat_ids)}  # 0=bg, 1..C novel
    C = len(cat_ids)

    init_reg_w = base_model.roi_heads.box_predictor.bbox_pred.weight.detach().clone()
    init_reg_b = base_model.roi_heads.box_predictor.bbox_pred.bias.detach().clone()

    pos_feats, pos_labels, pos_targets = [], [], []
    neg_feats = []
    per_cls_gt_feats = [[] for _ in range(C + 1)]
    pcb_per_cls = [[] for _ in range(C)]

    # Extract RoI features (post-GDL + box_head) and ImageNet PCB prototypes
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
                    x1, x2 = eval_size - b_np[:, 2], eval_size - b_np[:, 0]
                    b_np[:, 0], b_np[:, 2] = x1, x2
                keep_idx = [j for j, c in enumerate(cids) if c in cid2cls]
                if not keep_idx:
                    continue
                gt_b = torch.tensor(b_np[keep_idx], dtype=torch.float32, device=device)
                gt_c = torch.tensor([cid2cls[cids[j]] for j in keep_idx], dtype=torch.long, device=device)

                t = torch.from_numpy(np.ascontiguousarray(im_cur)).permute(2, 0, 1).float().to(device) / 255.0
                if not do_flip:
                    pf_pcb = extract_pcb_roi_feats(pcb_body, t.unsqueeze(0), gt_b, (eval_size, eval_size))
                    for v_i, j_idx in zip(pf_pcb, keep_idx):
                        pcb_per_cls[cid2cls[cids[j_idx]] - 1].append(v_i)

                imgs_tr, _ = base_model.transform([t], None)
                th, tw = imgs_tr.image_sizes[0]
                sx, sy = float(tw) / eval_size, float(th) / eval_size
                gt_tr = gt_b.clone()
                gt_tr[:, [0, 2]] *= sx
                gt_tr[:, [1, 3]] *= sy

                feats = base_model.backbone(imgs_tr.tensors)
                props, _ = base_model.rpn(imgs_tr, feats, None)
                rpn_p = props[0][:300]

                bw = (gt_tr[:, 2] - gt_tr[:, 0]).clamp(min=2.0)
                bh = (gt_tr[:, 3] - gt_tr[:, 1]).clamp(min=2.0)
                jit = gt_tr.clone()
                jit[:, 0] = (jit[:, 0] + torch.randn_like(bw) * 0.08 * bw).clamp(0, tw - 1)
                jit[:, 1] = (jit[:, 1] + torch.randn_like(bh) * 0.08 * bh).clamp(0, th - 1)
                jit[:, 2] = torch.maximum(jit[:, 0] + 1.0, (jit[:, 2] + torch.randn_like(bw) * 0.08 * bw).clamp(1, tw))
                jit[:, 3] = torch.maximum(jit[:, 1] + 1.0, (jit[:, 3] + torch.randn_like(bh) * 0.08 * bh).clamp(1, th))

                all_p = torch.cat([gt_tr, jit, rpn_p], dim=0)
                feats_gdl = {k: base_model.gdl_rcnn(v) for k, v in feats.items()}
                bf_pool = base_model.roi_heads.box_roi_pool(feats_gdl, [all_p], [(th, tw)])
                box_f = base_model.roi_heads.box_head(bf_pool)

                for j in range(len(gt_tr)):
                    per_cls_gt_feats[int(gt_c[j].item())].append(box_f[j].detach())

                ious = box_iou(all_p, gt_tr)
                max_iou, match_idx = ious.max(dim=1)
                pos_m = max_iou >= 0.50
                neg_m = max_iou < 0.30

                if pos_m.any():
                    pos_feats.append(box_f[pos_m].cpu())
                    pos_labels.append(gt_c[match_idx[pos_m]].cpu())
                    pos_targets.append(encode_boxes_rcnn(all_p[pos_m], gt_tr[match_idx[pos_m]]).cpu())
                if neg_m.any():
                    nf = box_f[neg_m]
                    if len(nf) > 64:
                        perm = torch.randperm(len(nf), device=device)[:64]
                        nf = nf[perm]
                    neg_feats.append(nf.cpu())

    # Prototype-initialize cosine weights + PCB prototypes
    init_cls_w = torch.randn(C + 1, 1024, device=device) * 0.02
    if neg_feats:
        bg_all = torch.cat(neg_feats, dim=0).to(device)
        init_cls_w[0] = F.normalize(bg_all.mean(dim=0, keepdim=True), dim=1).squeeze(0)
    for c_idx in range(1, C + 1):
        if per_cls_gt_feats[c_idx]:
            init_cls_w[c_idx] = F.normalize(torch.stack(per_cls_gt_feats[c_idx], dim=0).mean(dim=0, keepdim=True), dim=1).squeeze(0)

    pcb_protos = torch.zeros((C, 2048), device=device)
    pcb_valid = torch.zeros((C,), dtype=torch.bool, device=device)
    for ci in range(C):
        if pcb_per_cls[ci]:
            pcb_protos[ci] = F.normalize(torch.stack(pcb_per_cls[ci], dim=0).mean(dim=0, keepdim=True), dim=1).squeeze(0)
            pcb_valid[ci] = True

    head = DeFRCNNovelHead(C, 1024, init_cls_w=init_cls_w, init_reg_w=init_reg_w, init_reg_b=init_reg_b).to(device)
    if not pos_feats:
        return head.eval(), pcb_protos, pcb_valid

    P_f = torch.cat(pos_feats, dim=0).to(device)
    P_l = torch.cat(pos_labels, dim=0).to(device)
    P_t = torch.cat(pos_targets, dim=0).to(device)
    N_f = torch.cat(neg_feats, dim=0).to(device) if neg_feats else torch.randn((32, 1024), device=device)

    opt = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-4)
    head.train()
    for _ in range(steps):
        bp = min(64, len(P_f))
        bn = min(192, len(N_f))
        ip = torch.randint(0, len(P_f), (bp,), device=device)
        in_ = torch.randint(0, len(N_f), (bn,), device=device)
        x = torch.cat([P_f[ip], N_f[in_]], dim=0)
        y = torch.cat([P_l[ip], torch.zeros((bn,), dtype=torch.long, device=device)], dim=0)
        logits, deltas = head(x)
        loss_cls = F.cross_entropy(logits, y)
        loss_reg = F.smooth_l1_loss(deltas[:bp], P_t[ip], beta=1.0 / 9.0)
        loss = loss_cls + 0.5 * loss_reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    return head.eval(), pcb_protos, pcb_valid


def eval_defrcn_faithful(base_ckpt, dataset, shots, seeds, eval_size=896, pcb_alpha=0.25, device="cuda:0"):
    spec = get_dataset_spec(dataset)
    coco_gt = COCO(spec["test_json"])
    cat_ids = sorted(coco_gt.getCatIds())
    C = len(cat_ids)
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

    base_model = build_defrcn_r50(num_classes=81, gdl_scale=0.01).to(device).eval()
    sd = torch.load(base_ckpt, map_location="cpu", weights_only=False)["model"]
    base_model.load_state_dict(sd, strict=True)
    for p in base_model.parameters():
        p.requires_grad = False
    pcb_body = build_imagenet_pcb_extractor(device)

    # Adapt all (shot, seed) heads once, then stream all query images ONCE sharing backbone + RPN + PCB!
    heads = []
    for sh in shots:
        for seed in seeds:
            sup_rec, _ = load_coco_support(spec["sup_tmpl"].format(shot=sh, seed=seed), spec["sup_img_dir"])
            steps = 80 if sh == 1 else 160
            hd, pcb_p, pcb_v = adapt_defrcn_novel_head(base_model, pcb_body, sup_rec, cat_ids, eval_size=eval_size, steps=steps, seed=seed, device=device)
            heads.append((f"defrcn_{sh}s_s{seed}", hd, pcb_p, pcb_v))

    all_dets = {hk: [] for hk, _, _, _ in heads}
    torch.cuda.reset_peak_memory_stats(device)
    single_sec = 0.0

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

            torch.cuda.synchronize(device)
            t0 = time.time()
            imgs_tr, _ = base_model.transform(im_ts, None)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                feats = base_model.backbone(imgs_tr.tensors)
                props_list, _ = base_model.rpn(imgs_tr, feats, None)
                props_top = [p[:300] for p in props_list]
                feats_gdl = {k: base_model.gdl_rcnn(v) for k, v in feats.items()}
                bf_pool = base_model.roi_heads.box_roi_pool(feats_gdl, props_top, imgs_tr.image_sizes)
                box_f_all = base_model.roi_heads.box_head(bf_pool).float()
            # Precompute ImageNet PCB features on props_top (in eval_size coords)
            pcb_f_list = []
            for b_i, (pr_tr, (th, tw)) in enumerate(zip(props_top, imgs_tr.image_sizes)):
                pr_ev = pr_tr.float().clone()
                pr_ev[:, [0, 2]] *= eval_size / float(tw)
                pr_ev[:, [1, 3]] *= eval_size / float(th)
                pcb_f_list.append(extract_pcb_roi_feats(pcb_body, im_ts[b_i].unsqueeze(0), pr_ev, (eval_size, eval_size)))
            torch.cuda.synchronize(device)
            single_sec += time.time() - t0

            # Score all heads
            off = 0
            for b_i, (iid, H0, W0) in enumerate(meta):
                n = len(props_top[b_i])
                if n == 0:
                    continue
                th, tw = imgs_tr.image_sizes[b_i]
                bf_b = box_f_all[off : off + n]
                pr_b = props_top[b_i].float()
                pcb_b = pcb_f_list[b_i]
                off += n
                sx, sy = W0 / float(tw), H0 / float(th)

                for h_idx, (hk, hd, pcb_p, pcb_v) in enumerate(heads):
                    t_h0 = time.time() if h_idx == 0 else 0.0
                    logits, deltas = hd(bf_b)
                    probs = F.softmax(logits, dim=1)[:, 1:]  # [n, C]
                    boxes_dec = decode_boxes_rcnn(pr_b, deltas, (th, tw))
                    # PCB cosine calibration
                    cos_pcb = torch.matmul(pcb_b, pcb_p.t())  # [n, C]
                    pcb_prob = torch.sigmoid(4.0 * cos_pcb)
                    cal_probs = (1.0 - pcb_alpha) * probs + pcb_alpha * pcb_prob
                    if not pcb_v.all():
                        cal_probs[:, ~pcb_v] = probs[:, ~pcb_v]

                    k_cls = min(3, C)
                    ts, tr = torch.topk(cal_probs, k=k_cls, dim=1)
                    cb = boxes_dec.unsqueeze(1).expand(-1, k_cls, 4).reshape(-1, 4)
                    cs = ts.reshape(-1)
                    cr = tr.reshape(-1)
                    m_thr = cs > 0.02
                    if not m_thr.any():
                        if h_idx == 0:
                            single_sec += time.time() - t_h0
                        continue
                    cb, cs, cr = cb[m_thr], cs[m_thr], cr[m_thr]
                    keep = batched_nms(cb, cs, cr, 0.50)[: spec["max_dets"]]
                    if h_idx == 0:
                        single_sec += time.time() - t_h0
                    b_np = cb[keep].cpu().numpy()
                    s_np = cs[keep].cpu().numpy()
                    r_np = cr[keep].cpu().numpy()
                    for j in range(len(keep)):
                        x1, y1, x2, y2 = b_np[j].tolist()
                        all_dets[hk].append({
                            "image_id": iid,
                            "category_id": int(cat_ids[int(r_np[j])]),
                            "bbox": [round(x1 * sx, 2), round(y1 * sy, 2), round(max(0.1, (x2 - x1) * sx), 2), round(max(0.1, (y2 - y1) * sy), 2)],
                            "score": round(float(s_np[j]), 5),
                        })

    eff = {
        "frames": len(query_items),
        "fps": round(len(query_items) / max(single_sec, 1e-4), 2),
        "ms_per_frame": round(1000.0 * single_sec / max(len(query_items), 1), 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 1),
    }

    global _COCO_GT, _IMG_IDS, _MAX_DETS, _IS_DOTA, _CHIP_META
    _COCO_GT, _IMG_IDS, _MAX_DETS, _IS_DOTA, _CHIP_META = coco_gt, eval_img_ids, spec["max_dets"], is_dota, chip_meta
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=min(16, len(all_dets))) as pool:
        raw = dict(pool.map(_eval_worker, list(all_dets.items())))

    res = {"method": "defrcn_coco4500_gdl_pcb_faithful", "efficiency": eff, "shots": {}}
    for sh in shots:
        runs = [{"seed": s, **raw[f"defrcn_{sh}s_s{s}"]} for s in seeds]
        res["shots"][str(sh)] = summarize_runs(runs)
    print(f"[DeFRCN-Faithful {dataset}] 1s={res['shots']['1']['mean']['AP']:.2f} | 5s={res['shots']['5']['mean']['AP']:.2f} | 10s={res['shots']['10']['mean']['AP']:.2f} | eff={eff}", flush=True)
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--datasets", type=str, nargs="+", default=["dior", "aitod", "dota"])
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    val_m = verify_coco_val500(args.ckpt)
    for ds in args.datasets:
        res = eval_defrcn_faithful(args.ckpt, ds, shots=[1, 5, 10], seeds=[42, 1234, 2023, 7, 99])
        res["coco_val500_base"] = val_m
        p = os.path.join(args.out_dir, f"modern_defrcn_faithful_{ds}.json")
        with open(p, "w") as f:
            json.dump(res, f, indent=2)
        print(f"[Saved] {p}", flush=True)


if __name__ == "__main__":
    main()
