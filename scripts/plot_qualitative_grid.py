import json
import os
import sys
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.ops import batched_nms, box_iou, nms, roi_align

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from specpro_net import SpecProNet
from specpro_losses import enable_dino_sdpa, extract_dino_l12_l24
from specpro_adapt import (
    _score_single_image_proposals,
    extract_l24_routed_ring_batch,
    sparse_safe_few_shot_adapt,
)
from eval_specpro_fsod import get_dataset_spec, load_coco_support
from pycocotools.coco import COCO


def load_models(device):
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

    sys.path.insert(0, os.path.join(ROOT_DIR, "third_party", "anyup"))
    from anyup.model import AnyUp

    anyup = AnyUp()
    anyup.load_state_dict(
        torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/anyup_paper.pth"), map_location="cpu", weights_only=True),
        strict=True,
    )
    anyup = anyup.to(device).eval()

    frcnn = fasterrcnn_resnet50_fpn(weights=None)
    frcnn.load_state_dict(
        torch.load(
            os.path.expanduser("~/.cache/torch/hub/checkpoints/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"),
            map_location="cpu",
            weights_only=True,
        )
    )
    frcnn = frcnn.to(device).eval()
    return dino, anyup, frcnn


@torch.no_grad()
def predict_single_specpro(model, dino, protos, valid, cat_ids, img_rgb, eval_size=896, device="cuda:0"):
    H0, W0 = img_rgb.shape[:2]
    im_r = cv2.resize(img_rgb, (eval_size, eval_size), interpolation=cv2.INTER_LINEAR)
    t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    f12, f24 = extract_dino_l12_l24(dino, t)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        fpn_feats, sem_maps, gates, (objs, ctrs, regs) = model(t, f12, f24)
    pb_list, ps_list = model.rpn_head.decode_proposals(objs, ctrs, regs, (eval_size, eval_size), per_level_top=300)
    pb = pb_list[0]
    ps = ps_list[0]
    if len(pb) == 0:
        return [], gates[0][0, 0].float().cpu().numpy(), pb, ps
    kp0 = nms(pb, ps, 0.65)[:260]
    pb, ps = pb[kp0], ps[kp0]
    qc, qb, qr, qf = model.extract_routed_roi_and_ring(fpn_feats, sem_maps, pb, (eval_size, eval_size))
    pb = model.refine_boxes(pb, qf, (eval_size, eval_size))
    kp = nms(pb, ps, 0.62)
    pb, ps, qc, qb, qr = pb[kp], ps[kp], qc[kp], qb[kp], qr[kp]
    lc, lb, lr_v = extract_l24_routed_ring_batch(f24, [pb], (eval_size, eval_size), base_lam=0.45)
    pb_orig = pb.clone()
    pb_orig[:, [0, 2]] *= W0 / float(eval_size)
    pb_orig[:, [1, 3]] *= H0 / float(eval_size)
    arr = _score_single_image_proposals(
        0, pb_orig, pb, ps, qc, qr, qb, lc, lr_v, lb, protos, valid, cat_ids,
        max_dets=180, dual_space_mode="uniform_0.5", device=device,
    )
    dets = [
        {"bbox": [float(r[1]), float(r[2]), float(r[3]), float(r[4])], "score": float(r[5]), "category_id": int(r[6])}
        for r in arr
    ]
    return dets, gates[0][0, 0].float().cpu().numpy(), pb, ps


@torch.no_grad()
def predict_single_vfm_baseline(dino, anyup, frcnn, sup_records, cat_ids, img_rgb, feat_mode="native", ext_pb=None, ext_ps=None, eval_size=896, device="cuda:0"):
    cid2row = {c: i for i, c in enumerate(cat_ids)}
    C = len(cat_ids)
    feats = [[] for _ in range(C)]
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)

    def _fmap(t_img):
        _, f24 = extract_dino_l12_l24(dino, t_img)
        if feat_mode == "native":
            return F.normalize(f24, dim=1)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            out = anyup((t_img - mean) / std, f24, output_size=(eval_size // 4, eval_size // 4))
        return F.normalize(out.float(), dim=1)

    for s_im, boxes, cids in sup_records:
        if not boxes:
            continue
        Hs, Ws = s_im.shape[:2]
        im_r = cv2.resize(s_im, (eval_size, eval_size))
        t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        fmap = _fmap(t)
        _, _, Hf, Wf = fmap.shape
        bt = torch.tensor(boxes, dtype=torch.float32, device=device)
        bt[:, [0, 2]] *= Wf / float(Ws)
        bt[:, [1, 3]] *= Hf / float(Hs)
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
            P[r] = F.normalize(torch.stack(feats[r], 0).mean(0, keepdim=True), dim=1).squeeze(0)

    H0, W0 = img_rgb.shape[:2]
    im_r = cv2.resize(img_rgb, (eval_size, eval_size))
    t = torch.from_numpy(np.ascontiguousarray(im_r)).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    if ext_pb is not None and len(ext_pb) > 0:
        pb = ext_pb.clone()
        ps = ext_ps.clone()
    else:
        imgs_fr, _ = frcnn.transform([t.squeeze(0)], None)
        props, _ = frcnn.rpn(imgs_fr, frcnn.backbone(imgs_fr.tensors), None)
        th, tw = imgs_fr.image_sizes[0]
        pb = props[0][:250].clone()
        pb[:, [0, 2]] *= eval_size / float(tw)
        pb[:, [1, 3]] *= eval_size / float(th)
        ps = torch.linspace(0.95, 0.15, len(pb), device=device)

    fmap = _fmap(t)
    _, _, Hf, Wf = fmap.shape
    bf = pb.clone()
    bf[:, [0, 2]] *= Wf / float(eval_size)
    bf[:, [1, 3]] *= Hf / float(eval_size)
    bf[:, 2] = torch.maximum(bf[:, 2], bf[:, 0] + 1e-3)
    bf[:, 3] = torch.maximum(bf[:, 3], bf[:, 1] + 1e-3)
    q = F.normalize(roi_align(fmap, torch.cat([torch.zeros((len(bf), 1), device=device), bf], dim=1), output_size=(5, 5), aligned=True).mean(dim=(2, 3)), dim=1)
    pb_orig = pb.clone()
    pb_orig[:, [0, 2]] *= W0 / float(eval_size)
    pb_orig[:, [1, 3]] *= H0 / float(eval_size)
    sims = torch.matmul(q, P.t()).masked_fill(~valid[None, :], -1e4)
    probs = F.softmax(16.0 * sims, dim=1)
    top_p, top_r = probs.max(dim=1)
    sc = (ps ** 0.5) * top_p
    keep = batched_nms(pb_orig, sc, top_r, 0.50)[:180]
    out = []
    for j in keep.tolist():
        x1, y1, x2, y2 = pb_orig[j].tolist()
        out.append({"bbox": [x1, y1, x2 - x1, y2 - y1], "score": float(sc[j]), "category_id": int(cat_ids[int(top_r[j])])})
    return out


def draw_tp_fp(ax, img, gt_boxes, dets, gt_cids, title, thr=0.28, max_vis=65):
    ax.imshow(img)
    kept = [d for d in dets if d["score"] >= thr]
    if kept:
        kb = torch.tensor([[d["bbox"][0], d["bbox"][1], d["bbox"][0] + d["bbox"][2], d["bbox"][1] + d["bbox"][3]] for d in kept], dtype=torch.float32)
        ks = torch.tensor([d["score"] for d in kept], dtype=torch.float32)
        keep_idx = batched_nms(kb, ks, torch.zeros(len(kept), dtype=torch.long), 0.45)[:max_vis]
        kept = [kept[int(i)] for i in keep_idx.tolist()]
    kept.sort(key=lambda d: d["score"], reverse=True)
    gt_t = torch.tensor(gt_boxes, dtype=torch.float32) if gt_boxes else torch.empty((0, 4))
    tp, fp = 0, 0
    matched_gt = set()
    for d in kept:
        x, y, w, h = d["bbox"]
        b_t = torch.tensor([[x, y, x + w, y + h]], dtype=torch.float32)
        is_tp = False
        if len(gt_t) > 0:
            ious = box_iou(b_t, gt_t)[0]
            order = torch.argsort(ious, descending=True).tolist()
            for idx in order:
                if float(ious[idx].item()) < 0.40:
                    break
                if idx not in matched_gt and (gt_cids is None or d["category_id"] == gt_cids[idx]):
                    is_tp = True
                    matched_gt.add(idx)
                    break
        color = "#2ecc71" if is_tp else "#e74c3c"
        if is_tp:
            tp += 1
        else:
            fp += 1
        ax.add_patch(patches.Rectangle((x, y), w, h, lw=1.15, edgecolor=color, facecolor="none"))
    for idx, (gx1, gy1, gx2, gy2) in enumerate(gt_boxes):
        if idx not in matched_gt:
            ax.add_patch(patches.Rectangle((gx1, gy1), gx2 - gx1, gy2 - gy1, lw=0.85, ls="--", edgecolor="#f1c40f", facecolor="none"))
    ax.set_title(f"{title}\n(TP {tp})", fontsize=13.5, fontweight="bold", pad=5)
    ax.axis("off")
    return {"tp": tp, "missed": len(gt_boxes) - len(matched_gt), "fp": fp, "total_gt": len(gt_boxes)}


def pick_dota_chip(spec, coco_gt):
    chips = json.load(open(spec["chips_json"]))["chips"]
    best_chip, best_gt, best_cids, best_cnt = None, None, None, -1
    data_prefix = os.environ.get("SPECPRO_DATA_PREFIX", "/mnt/ssd2/specpro_root")
    for c in chips[:400]:
        pid = c["parent_id"]
        ox, oy, cw, ch = c["x"], c["y"], c["width"], c["height"]
        anns = coco_gt.loadAnns(coco_gt.getAnnIds(imgIds=pid, iscrowd=False))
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
                best_chip = p
                best_gt = c_boxes
                best_cids = c_ids
    return best_chip, best_gt, best_cids


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, default=os.path.join(ROOT_DIR, "checkpoints", "specpro_haar_cxcywh_s2_best.pth"))
    parser.add_argument("--out-json", type=str, default=os.path.join(ROOT_DIR, "results", "qualitative_counts_cxcywh.json"))
    args = parser.parse_args()

    device = "cuda:0"
    dino, anyup, frcnn = load_models(device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg = ckpt.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
    base_state = ckpt["model"]

    fig, axes = plt.subplots(3, 5, figsize=(18.0, 10.6), dpi=300)
    configs = [
        ("dior", "DIOR (Ships)"),
        ("aitod", "AI-TOD-v2 (Tiny)"),
        ("dota", "DOTA-v1.0 (Aerial)"),
    ]
    counts_report = {"ckpt": args.ckpt, "model_cfg": mcfg, "scenes": {}}

    for row_i, (dname, dlabel) in enumerate(configs):
        spec = get_dataset_spec(dname)
        coco = COCO(spec["test_json"])
        cat_ids = sorted(coco.getCatIds())
        sup_rec, _ = load_coco_support(spec["sup_tmpl"].format(shot=5, seed=42), spec["sup_img_dir"])
        ft_m, protos, valid = sparse_safe_few_shot_adapt(
            base_state,
            dino,
            sup_rec,
            cat_ids,
            eval_size=896,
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
        base_m = SpecProNet(**mcfg).to(device)
        base_m.load_state_dict(base_state, strict=True)
        base_m.eval()

        if dname == "dota":
            img_p, gt_boxes, gt_cids = pick_dota_chip(spec, coco)
            im = cv2.imread(img_p)[:, :, ::-1]
        else:
            best_iid, best_cnt = None, -1
            for iid in sorted(coco.getImgIds())[:250]:
                anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False))
                small_c = sum(1 for a in anns if a["bbox"][2] * a["bbox"][3] <= 24 * 24)
                if 6 <= len(anns) <= 45 and small_c > best_cnt:
                    best_cnt = small_c
                    best_iid = iid
            info = coco.loadImgs(best_iid)[0]
            im = cv2.imread(os.path.join(spec["test_img_dir"], info["file_name"]))[:, :, ::-1]
            anns = coco.loadAnns(coco.getAnnIds(imgIds=best_iid, iscrowd=False))
            gt_boxes = [[a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]] for a in anns]
            gt_cids = [a["category_id"] for a in anns]

        # Col 0: Ground Truth
        ax0 = axes[row_i, 0]
        ax0.imshow(im)
        for gx1, gy1, gx2, gy2 in gt_boxes:
            ax0.add_patch(patches.Rectangle((gx1, gy1), gx2 - gx1, gy2 - gy1, lw=1.15, edgecolor="#00ffff", facecolor="none"))
        ax0.set_title(f"{dlabel}\nGround Truth ({len(gt_boxes)})", fontsize=13.5, fontweight="bold", pad=5)
        ax0.axis("off")

        # Col 3: SpecPro-Net-FT (SPA, Ours) + extract base SpecPro-RPN proposals for fair AnyUp Col 2
        sp_dets, gate_p2, _, _ = predict_single_specpro(ft_m, dino, protos, valid, cat_ids, im, device=device)
        _, _, base_pb, base_ps = predict_single_specpro(base_m, dino, protos, valid, cat_ids, im, device=device)

        # Col 1: Native DINOv2 + COCO RPN
        nat_dets = predict_single_vfm_baseline(dino, anyup, frcnn, sup_rec, cat_ids, im, feat_mode="native", device=device)
        c_nat = draw_tp_fp(axes[row_i, 1], im, gt_boxes, nat_dets, gt_cids, "Native + COCO-RPN")

        # Col 2: AnyUp (ICLR'26) + SpecPro-RPN (same final cxcywh proposals!)
        any_dets = predict_single_vfm_baseline(
            dino, anyup, frcnn, sup_rec, cat_ids, im, feat_mode="anyup", ext_pb=base_pb, ext_ps=base_ps, device=device
        )
        c_any = draw_tp_fp(axes[row_i, 2], im, gt_boxes, any_dets, gt_cids, "AnyUp + SpecPro")

        # Col 3: SpecPro-Net-FT (Proto-Mask, Ours)
        c_sp = draw_tp_fp(axes[row_i, 3], im, gt_boxes, sp_dets, gt_cids, "SpecPro (Proto-Mask)")
        counts_report["scenes"][dname] = {
            "total_gt": len(gt_boxes),
            "native_coco_rpn": c_nat,
            "anyup_specpro_rpn": c_any,
            "specpro_ft_proto_mask": c_sp,
        }

        # Col 4: Learned P2 Semantic Gate
        ax4 = axes[row_i, 4]
        g_res = cv2.resize(gate_p2, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)
        ax4.imshow(im)
        ax4.imshow(g_res, cmap="inferno", alpha=0.58)
        ax4.set_title("P2 Spatial Gate\n(Detail Branch)", fontsize=13.5, fontweight="bold", pad=5)
        ax4.axis("off")

        del ft_m, base_m
        torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(counts_report, f, indent=2)
    print("Saved qualitative counts:", args.out_json)

    plt.tight_layout(pad=0.6)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(ROOT_DIR, "figures", f"fig5_qualitative_visualizations.{ext}"), dpi=250, bbox_inches="tight")
    plt.close(fig)
    print("Saved 3x5 fig5_qualitative_visualizations")


if __name__ == "__main__":
    main()
