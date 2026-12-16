import argparse
import gc
import json
import multiprocessing as mp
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
)
from eval_specpro_fsod import get_dataset_spec, load_coco_support, load_dino
from eval_tpami_revision_suite import run_cocoeval_detailed, summarize_runs


_RS_COCO_GT = None
_RS_IMG_IDS = None
_RS_MAX_DETS = 100


def _rs_worker(task):
    seed, dets = task
    m = run_cocoeval_detailed(_RS_COCO_GT, dets, img_ids=_RS_IMG_IDS, max_dets=_RS_MAX_DETS)
    return {"seed": seed, **m}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", type=str, nargs="+", default=["dior", "aitod"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--resolutions", type=int, nargs="+", default=[448, 672, 896, 1120])
    parser.add_argument("--shot", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1234, 2023, 7, 99])
    parser.add_argument("--dual-mode", type=str, default="uniform_0.5")
    parser.add_argument("--max-test-imgs", type=int, default=0)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    device = "cuda:0"
    dino = load_dino(device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mcfg = ckpt.get("model_cfg", {"dino_dim": 1024, "fpn_dim": 256, "proto_dim": 256})
    model = SpecProNet(**mcfg).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    out = {"args": vars(args), "datasets": {}}
    for ds in args.datasets:
        spec = get_dataset_spec(ds)
        coco_gt = COCO(spec["test_json"])
        cat_ids = sorted(coco_gt.getCatIds())
        eval_img_ids = sorted(coco_gt.getImgIds())
        if args.max_test_imgs > 0:
            eval_img_ids = eval_img_ids[: args.max_test_imgs]
        query_items = []
        for iid in eval_img_ids:
            info = coco_gt.loadImgs(iid)[0]
            query_items.append((iid, os.path.join(spec["test_img_dir"], info["file_name"]), (info["height"], info["width"])))

        out["datasets"][ds] = {}
        for res in args.resolutions:
            bs = 6 if res >= 1120 else 8
            heads = []
            for seed in args.seeds:
                sup_json = spec["sup_tmpl"].format(shot=args.shot, seed=seed)
                sup_rec, _ = load_coco_support(sup_json, spec["sup_img_dir"])
                p_dec, v_dec, _ = build_support_prototypes(
                    model, dino, sup_rec, cat_ids, eval_size=res, device=device, use_decontam=True
                )
                heads.append((f"tf_{args.shot}s_seed{seed}", p_dec, v_dec))

            mg = [{"model": model, "use_decontam": True, "use_box_refine": True, "dual_space_mode": args.dual_mode, "heads": heads}]
            dets_by_key, eff = evaluate_multi_models_streaming(
                dino,
                mg,
                query_items,
                cat_ids,
                eval_size=res,
                batch_size=bs,
                per_level_top=300 if ds == "aitod" else 220,
                max_dets=spec["max_dets"],
                device=device,
            )
            global _RS_COCO_GT, _RS_IMG_IDS, _RS_MAX_DETS
            _RS_COCO_GT = coco_gt
            _RS_IMG_IDS = eval_img_ids
            _RS_MAX_DETS = spec["max_dets"]
            tasks = [(seed, dets_by_key.pop(f"tf_{args.shot}s_seed{seed}")) for seed in args.seeds]
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=min(len(tasks), 8)) as pool:
                runs = pool.map(_rs_worker, tasks)
            del tasks
            gc.collect()
            torch.cuda.empty_cache()
            summary = summarize_runs(runs)
            out["datasets"][ds][str(res)] = {"efficiency": eff, "metrics": summary}
            print(f"[ResScale {ds} {res}px] FPS={eff['fps']} VRAM={eff['peak_vram_mb']}MB AP={summary['mean']['AP']} APs={summary['mean']['APs']}", flush=True)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[Saved Resolution Scaling] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
