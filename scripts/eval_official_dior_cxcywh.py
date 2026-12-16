"""Evaluate retrained cxcywh SpecPro variants (Haar vs RGB-Conv) on Official DIOR split (1/5/10-shot, TF & FT)."""
import argparse
import gc
import json
import os
import sys

import torch
from pycocotools.coco import COCO

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from specpro_net import SpecProNet
from specpro_adapt import (
    build_support_prototypes,
    evaluate_multi_models_streaming,
    sparse_safe_few_shot_adapt,
)
from eval_specpro_fsod import get_dataset_spec, load_coco_support, load_dino
from eval_tpami_revision_suite import run_cocoeval_detailed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpts", type=str, nargs="+", required=True)
    parser.add_argument("--dual-mode", type=str, default="uniform_0.5")
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    device = "cuda:0"
    spec = get_dataset_spec("dior")
    coco_gt = COCO(spec["test_json"])
    cat_ids = sorted(coco_gt.getCatIds())
    eval_img_ids = sorted(coco_gt.getImgIds())
    query_items = []
    for iid in eval_img_ids:
        info = coco_gt.loadImgs(iid)[0]
        query_items.append((iid, os.path.join(spec["test_img_dir"], info["file_name"]), (info["height"], info["width"])))

    dino = load_dino(device)
    sup_by_shot = {}
    for sh in (1, 5, 10):
        sup_by_shot[sh], _ = load_coco_support(spec["sup_official"].format(shot=sh), spec["sup_img_dir"])

    out = {"dataset": "dior_official", "dual_mode": args.dual_mode, "models": {}}
    for item in args.ckpts:
        name, path = item.split("=", 1)
        ck = torch.load(path, map_location="cpu", weights_only=False)
        mcfg = ck.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
        base_state = ck["model"]
        model = SpecProNet(**mcfg).to(device).eval()
        model.load_state_dict(base_state, strict=True)

        tf_heads = []
        for sh in (1, 5, 10):
            p_dec, v_dec, _ = build_support_prototypes(model, dino, sup_by_shot[sh], cat_ids, eval_size=896, device=device, use_decontam=True)
            tf_heads.append((f"tf_{sh}s", p_dec, v_dec, {"dual_space_mode": args.dual_mode}))

        model_groups = [{"model": model, "use_decontam": True, "use_box_refine": True, "dual_space_mode": args.dual_mode, "heads": tf_heads}]
        for sh in (1, 5, 10):
            ft_m, ft_p, ft_v = sparse_safe_few_shot_adapt(
                base_state,
                dino,
                sup_by_shot[sh],
                cat_ids,
                eval_size=896,
                steps=30 if sh == 1 else 65,
                lr=3e-5 if sh == 1 else 6e-5,
                device=device,
                seed=42,
                use_sparse_safe=True,
                use_decontam=True,
                sparse_safe_mode="spa",
                model_cfg=mcfg,
                rpn_lr_mult_override=0.50,
                rpn_w_val_override=0.45,
            )
            ft_m.eval()
            model_groups.append({
                "model": ft_m,
                "use_decontam": True,
                "use_box_refine": True,
                "dual_space_mode": args.dual_mode,
                "heads": [(f"ft_{sh}s", ft_p, ft_v)],
            })

        dets_by_key, eff = evaluate_multi_models_streaming(
            dino, model_groups, query_items, cat_ids, eval_size=896, batch_size=6, per_level_top=220, max_dets=100, device=device
        )
        del model_groups, model
        gc.collect()
        torch.cuda.empty_cache()

        res = {"efficiency": eff, "metrics": {}}
        for hk, dets in dets_by_key.items():
            res["metrics"][hk] = run_cocoeval_detailed(coco_gt, dets, img_ids=eval_img_ids, max_dets=100, compute_per_class=False)
        out["models"][name] = res
        print(f"[Official DIOR {name}] TF 1/5/10={res['metrics']['tf_1s']['AP']:.2f}/{res['metrics']['tf_5s']['AP']:.2f}/{res['metrics']['tf_10s']['AP']:.2f} | "
              f"FT 1/5/10={res['metrics']['ft_1s']['AP']:.2f}/{res['metrics']['ft_5s']['AP']:.2f}/{res['metrics']['ft_10s']['AP']:.2f}", flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
