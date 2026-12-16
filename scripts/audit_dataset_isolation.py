import json
import os
from collections import Counter


def audit():
    p = os.environ.get("SPECPRO_DATA_PREFIX", "/mnt/ssd2/specpro_root")
    report = {}

    # 1. DIOR audit
    dior_test = json.load(open(f"{p}/projects/PF_RPN_SR/data/DIOR/annotations/test.json"))
    dior_test_fns = {im["file_name"] for im in dior_test["images"]}
    dior_test_ids = {im["id"] for im in dior_test["images"]}
    dior_splits = {}
    for shot in (1, 5, 10):
        for seed in (42, 1234, 2023, 7, 99):
            sp = json.load(open(f"{p}/projects/PF_RPN_SR/data/DIOR/annotations/{shot}_shot_seed{seed}.json"))
            sfns = {im["file_name"] for im in sp["images"]}
            cc = Counter(a["category_id"] for a in sp["annotations"])
            dior_splits[f"{shot}s_seed{seed}"] = {
                "num_imgs": len(sp["images"]),
                "num_anns": len(sp["annotations"]),
                "min_anns_per_cls": min(cc.values()) if cc else 0,
                "max_anns_per_cls": max(cc.values()) if cc else 0,
                "overlap_with_test_fn": len(sfns & dior_test_fns),
            }
        # Official split
        off = json.load(open(f"{p}/projects/PF_RPN_SR/data/DIOR/annotations/{shot}_shot.json"))
        ofns = {im["file_name"] for im in off["images"]}
        occ = Counter(a["category_id"] for a in off["annotations"])
        dior_splits[f"{shot}s_official"] = {
            "num_imgs": len(off["images"]),
            "num_anns": len(off["annotations"]),
            "min_anns_per_cls": min(occ.values()) if occ else 0,
            "max_anns_per_cls": max(occ.values()) if occ else 0,
            "overlap_with_test_fn": len(ofns & dior_test_fns),
        }
    report["dior"] = {
        "test_imgs": len(dior_test["images"]),
        "test_anns": len(dior_test["annotations"]),
        "num_cats": len(dior_test["categories"]),
        "max_overlap_with_test": max(v["overlap_with_test_fn"] for v in dior_splits.values()),
        "splits": dior_splits,
    }

    # 2. AI-TOD-v2 audit
    ai_val = json.load(open(f"{p}/datasets/AI-TOD/annotations/aitod_val_v2.json"))
    ai_val_fns = {im["file_name"] for im in ai_val["images"]}
    ai_splits = {}
    for shot in (1, 5, 10):
        for seed in (42, 1234, 2023, 7, 99):
            sp = json.load(open(f"{p}/projects/specpro_fsod_2026/configs/aitod_splits/{shot}_shot_seed{seed}.json"))
            sfns = {im["file_name"] for im in sp["images"]}
            cc = Counter(a["category_id"] for a in sp["annotations"])
            ai_splits[f"{shot}s_seed{seed}"] = {
                "num_imgs": len(sp["images"]),
                "num_anns": len(sp["annotations"]),
                "min_anns_per_cls": min(cc.values()) if cc else 0,
                "max_anns_per_cls": max(cc.values()) if cc else 0,
                "overlap_with_val_fn": len(sfns & ai_val_fns),
            }
    report["aitod"] = {
        "val_imgs": len(ai_val["images"]),
        "val_anns": len(ai_val["annotations"]),
        "num_cats": len(ai_val["categories"]),
        "max_overlap_with_val": max(v["overlap_with_val_fn"] for v in ai_splits.values()),
        "splits": ai_splits,
    }

    # 3. DOTA-v1.0 parent-scene isolation audit
    dota_parents = json.load(open(f"{p}/projects/PF_RPN_SR/runs/scqe_v1/splits/dota_v1_hbb/val_parents_hbb.json"))
    dota_chips = json.load(open(f"{p}/projects/PF_RPN_SR/runs/scqe_v1/splits/dota_v1_hbb/val_chips_1024_gap200.json"))
    val_parent_stems = {os.path.splitext(os.path.basename(im["file_name"]))[0] for im in dota_parents["images"]}
    dota_splits = {}
    for shot in (1, 5, 10):
        for seed in (42, 1234, 2023, 7, 99):
            sp = json.load(open(f"{p}/projects/PF_RPN_SR/c0_datasets/DOTA/annotations/{shot}_shot_seed{seed}.json"))
            sup_parent_stems = {os.path.basename(im["file_name"]).split("__")[0] for im in sp["images"]}
            cc = Counter(a["category_id"] for a in sp["annotations"])
            dota_splits[f"{shot}s_seed{seed}"] = {
                "num_chips": len(sp["images"]),
                "num_unique_parent_scenes": len(sup_parent_stems),
                "num_anns": len(sp["annotations"]),
                "min_anns_per_cls": min(cc.values()) if cc else 0,
                "max_anns_per_cls": max(cc.values()) if cc else 0,
                "overlap_with_val_parent_scenes": len(sup_parent_stems & val_parent_stems),
            }
    report["dota"] = {
        "val_parent_scenes": len(dota_parents["images"]),
        "val_chips": len(dota_chips["images"]) if isinstance(dota_chips, dict) and "images" in dota_chips else len(dota_chips),
        "val_anns": len(dota_parents["annotations"]),
        "num_cats": len(dota_parents["categories"]),
        "sample_val_parent_stems": sorted(list(val_parent_stems))[:5],
        "max_parent_scene_overlap": max(v["overlap_with_val_parent_scenes"] for v in dota_splits.values()),
        "splits": dota_splits,
    }

    out_p = f"{p}/projects/specpro_fsod_2026/results/dataset_isolation_audit.json"
    with open(out_p, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({
        "dior_max_overlap": report["dior"]["max_overlap_with_test"],
        "dior_5s_seed42": report["dior"]["splits"]["5s_seed42"],
        "aitod_max_overlap": report["aitod"]["max_overlap_with_val"],
        "aitod_5s_seed42": report["aitod"]["splits"]["5s_seed42"],
        "dota_max_parent_overlap": report["dota"]["max_parent_scene_overlap"],
        "dota_5s_seed42": report["dota"]["splits"]["5s_seed42"],
    }, indent=2))


if __name__ == "__main__":
    audit()
