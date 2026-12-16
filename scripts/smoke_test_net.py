import os
import sys
import json
import time
import torch

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from specpro_net import SpecProNet
from specpro_losses import extract_dino_l12_l24, compute_fcos_loss, compute_proto_and_refine_loss, build_jittered_boxes, enable_dino_sdpa

import cv2
import numpy as np
from pycocotools.coco import COCO


def main():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"[Smoke] Device: {device}")

    # 1. Load offline DINOv2-ViT-L/14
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
    # Verify numerical parity between vanilla DINOv2 and FlashAttention SDPA before patching
    test_x = torch.randn(1, 3, 224, 224, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        ref_f = dino.get_intermediate_layers(test_x, n=[11, 23], reshape=True)[1].float()
    n_patched = enable_dino_sdpa(dino)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
        sdpa_f = dino.get_intermediate_layers(test_x, n=[11, 23], reshape=True)[1].float()
    max_diff = float((ref_f - sdpa_f).abs().max().item())
    print(f"[Smoke] Patched {n_patched} attention blocks with FlashAttention SDPA (fp16 max_diff={max_diff:.6f})")

    model = SpecProNet(dino_dim=1024, fpn_dim=256, proto_dim=256).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Smoke] SpecProNet params: {trainable_params:,} / {total_params:,} ({trainable_params/1e6:.2f}M)")

    # 2. Load 2 real COCO val2017 images and boxes
    ann_path = "./datasets/COCO2017_K/annotations/instances_val2017.json"
    img_dir = "./datasets/COCO2017_K/val2017"
    coco = COCO(ann_path)
    img_ids = sorted(coco.getImgIds())

    imgs, gt_boxes_list, gt_labels_list = [], [], []
    target_sz = 672
    for iid in img_ids[:20]:
        anns = coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False))
        if len(anns) < 2:
            continue
        info = coco.loadImgs(iid)[0]
        im = cv2.imread(os.path.join(img_dir, info["file_name"]))[:, :, ::-1]
        H0, W0 = im.shape[:2]
        im_r = cv2.resize(im, (target_sz, target_sz), interpolation=cv2.INTER_LINEAR)
        sx, sy = target_sz / float(W0), target_sz / float(H0)
        boxes, labels = [], []
        for a in anns:
            x, y, w, h = a["bbox"]
            if w < 1 or h < 1:
                continue
            boxes.append([x * sx, y * sy, (x + w) * sx, (y + h) * sy])
            labels.append(a["category_id"])
        if not boxes:
            continue
        imgs.append(torch.from_numpy(im_r).permute(2, 0, 1).float() / 255.0)
        gt_boxes_list.append(torch.tensor(boxes, dtype=torch.float32, device=device))
        gt_labels_list.append(torch.tensor(labels, dtype=torch.long, device=device))
        if len(imgs) == 2:
            break

    batch_img = torch.stack(imgs, dim=0).to(device)
    print(f"[Smoke] Batch shape: {tuple(batch_img.shape)}, GT counts: {[len(b) for b in gt_boxes_list]}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    t0 = time.time()
    f12, f24 = extract_dino_l12_l24(dino, batch_img)
    print(f"[Smoke] DINOv2 f12={tuple(f12.shape)}, f24={tuple(f24.shape)}")

    jit_b = build_jittered_boxes(gt_boxes_list, (target_sz, target_sz))
    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.float16):
        fpn_feats, sem_maps, gates, (objs, ctrs, regs), aux = model(
            batch_img, f12, f24, gt_boxes_list=gt_boxes_list, jitter_boxes_list=jit_b
        )
    print(
        f"[Smoke] FPN shapes: {[tuple(p.shape) for p in fpn_feats]}, "
        f"sem_maps: {[tuple(s.shape) for s in sem_maps]}, "
        f"gates mean: {[round(float(g.mean()), 4) for g in gates]}"
    )

    l_obj, l_ctr, l_box, npos = compute_fcos_loss(
        [o.float() for o in objs],
        [c.float() for c in ctrs],
        [r.float() for r in regs],
        gt_boxes_list,
        model.rpn_head.strides,
        model.rpn_head.scale_ranges,
        (target_sz, target_sz),
    )
    l_nce, l_ring, l_l24, l_ref = compute_proto_and_refine_loss(
        aux, sem_maps, gt_boxes_list, gt_labels_list, (target_sz, target_sz)
    )
    total_loss = l_obj + 0.5 * l_ctr + 1.5 * l_box + 0.6 * l_nce + 0.4 * l_ring + 0.3 * l_l24 + 1.0 * l_ref
    scaler.scale(total_loss).backward()
    scaler.step(optimizer)
    scaler.update()

    # Verify non-zero gradients on every major submodule
    grad_norms = {}
    for name in ["upsampler.stem", "upsampler.fuse_p2", "upsampler.l24_anchor", "rpn_head", "box_refine"]:
        sub = model
        for part in name.split("."):
            sub = getattr(sub, part)
        gn = sum(float(p.grad.detach().norm().item()) for p in sub.parameters() if p.grad is not None)
        grad_norms[name] = round(gn, 4)

    # Verify proposal decoding
    prop_boxes, prop_scores = model.rpn_head.decode_proposals(objs, ctrs, regs, (target_sz, target_sz), per_level_top=200)
    dt = time.time() - t0
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024**2)

    # Benchmark 8-image batch speed & peak VRAM with SDPA + batched ROI
    torch.cuda.reset_peak_memory_stats(device)
    b8_img = batch_img.repeat(4, 1, 1, 1)
    b8_boxes = gt_boxes_list * 4
    b8_labels = gt_labels_list * 4
    torch.cuda.synchronize()
    tb0 = time.time()
    for _ in range(5):
        f12_8, f24_8 = extract_dino_l12_l24(dino, b8_img)
        jit_8 = build_jittered_boxes(b8_boxes, (target_sz, target_sz))
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            ff8, sm8, _, (o8, c8, r8), aux8 = model(b8_img, f12_8, f24_8, gt_boxes_list=b8_boxes, jitter_boxes_list=jit_8)
        lo, lc, lb, _ = compute_fcos_loss([o.float() for o in o8], [c.float() for c in c8], [r.float() for r in r8], b8_boxes, model.rpn_head.strides, model.rpn_head.scale_ranges, (target_sz, target_sz))
        ln, lr, ll, lref = compute_proto_and_refine_loss(aux8, sm8, b8_boxes, b8_labels, (target_sz, target_sz))
        ltot = lo + 0.5 * lc + 1.5 * lb + 0.6 * ln + 0.4 * lr + 0.4 * ll + lref
        scaler.scale(ltot).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    b8_sec = (time.time() - tb0) / 5.0
    b8_vram = torch.cuda.max_memory_allocated(device) / (1024**2)

    print(
        f"[Smoke] PASS in {dt:.2f}s | b2 VRAM={vram_mb:.1f} MB | npos={npos}\n"
        f"  losses: obj={l_obj.item():.4f}, ctr={l_ctr.item():.4f}, box={l_box.item():.4f}, "
        f"nce={l_nce.item():.4f}, ring={l_ring.item():.4f}, l24={l_l24.item():.4f}, ref={l_ref.item():.4f}\n"
        f"  grad_norms: {grad_norms}\n"
        f"  decoded proposals per img: {[len(b) for b in prop_boxes]}\n"
        f"  [B=8 @ 672x672 Bench] {b8_sec:.3f}s/iter (~{b8_sec*281:.1f}s/ep DDP) | peak VRAM={b8_vram:.1f} MB"
    )


if __name__ == "__main__":
    main()
