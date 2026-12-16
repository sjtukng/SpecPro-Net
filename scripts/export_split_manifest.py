"""Export complete support/query IDs, K-shot counts, and DOTA scene isolation manifest.

Outputs: configs/support_and_dota_isolation_manifest.json
"""
import hashlib
import json
import os
import re
import sys
from collections import defaultdict

from pycocotools.coco import COCO

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT_DIR, "scripts"))

from eval_specpro_fsod import get_dataset_spec

SEEDS = [42, 1234, 2023, 7, 99]
SHOTS = [1, 5, 10]


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parent_stem(fname):
    b = os.path.splitext(os.path.basename(fname))[0]
    m = re.match(r"^(P\d{4})", b)
    return m.group(1) if m else b


def _dota_origin_stem(fname):
    b = os.path.splitext(os.path.basename(fname))[0]
    m = re.match(r"^(P\d{4})", b)
    return m.group(1) if m else None


def _find_full_train_json(ds, spec):
    candidates = []
    tdir = os.path.dirname(spec["test_json"])
    if ds == "dior":
        candidates += [
            os.path.join(tdir, "trainval.json"),
            os.path.join(tdir, "train.json"),
            os.path.join(tdir, "instances_trainval.json"),
        ]
    elif ds == "aitod":
        candidates += [
            os.path.join(tdir, "aitod_trainval_v2.json"),
            os.path.join(tdir, "aitod_train_v2.json"),
            os.path.join(tdir, "train.json"),
        ]
    elif ds == "dota":
        candidates += [
            os.path.join(tdir, "train_parents_hbb.json"),
            os.path.join(tdir, "train.json"),
        ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def _match_bbox_to_full_train(sup_bbox, cand_list, used_aids):
    """Greedy L-inf match between support bbox and full-train bboxes within same (file_name, cat_name)."""
    best_aid = None
    best_err = 1e9
    for orig_aid, orig_box in cand_list:
        if orig_aid in used_aids:
            continue
        err = max(abs(float(sup_bbox[k]) - float(orig_box[k])) for k in range(4))
        if err < best_err:
            best_err = err
            best_aid = orig_aid
    if best_aid is not None and best_err <= 0.1:
        used_aids.add(best_aid)
        return best_aid
    return None


def main():
    manifest = {
        "protocol_notes": {
            "seeds": SEEDS,
            "shots": SHOTS,
            "k_shot_counting_rule": (
                "Each K-shot split is constructed per target category via greedy/instance-level sampling "
                "up to K annotated bounding boxes per class (not unique images); support images with multiple "
                "annotated objects retain those annotations in the few-shot JSON, while exact selected ann_ids, "
                "file SHA-256 checksums, and reversible (file_name, category_name, bbox) matches to original "
                "training annotations are recorded below."
            ),
            "tuning_partition": (
                "All SpecPro-Net Stage-1/Stage-2 architecture and FT hyperparameters (lr=6e-5, steps=65, "
                "rpn_lr_mult=0.50, rpn_w=0.45, q=0.60, uniform_0.5 fusion) were fixed on COCO val500 / "
                "benchmark ablation before cross-domain evaluation."
            ),
        },
        "datasets": {},
    }

    for ds in ("dior", "aitod", "dota"):
        spec = get_dataset_spec(ds)
        coco_test = COCO(spec["test_json"])
        test_iids = sorted(coco_test.getImgIds())
        test_fnames = {os.path.basename(coco_test.loadImgs(i)[0]["file_name"]) for i in test_iids}
        test_stems = {_parent_stem(fn) for fn in test_fnames}
        test_dota_origin_stems = {s for fn in test_fnames for s in [_dota_origin_stem(fn)] if s is not None}

        full_train_path = _find_full_train_json(ds, spec)
        train_fname_cat_counts = None
        train_fn_cat_boxes = None
        par_ann_by_id = None
        par_anns_by_pid_cat = None
        chip_by_fname = None
        if full_train_path:
            coco_tr = COCO(full_train_path)
            cat_name_by_tid = {c["id"]: c["name"] for c in coco_tr.dataset.get("categories", [])}
            if ds == "dota":
                par_ann_by_id = {}
                par_anns_by_pid_cat = defaultdict(list)
                for a in coco_tr.dataset.get("annotations", []):
                    aid = int(a["id"])
                    cname = cat_name_by_tid.get(a["category_id"], str(a["category_id"]))
                    par_ann_by_id[aid] = (int(a["image_id"]), cname, a["bbox"])
                    par_anns_by_pid_cat[(int(a["image_id"]), cname)].append(a["bbox"])
                chips_tr_path = os.path.join(os.path.dirname(full_train_path), "train_chips_1024_gap200.json")
                if os.path.exists(chips_tr_path):
                    with open(chips_tr_path, "r") as f:
                        chip_by_fname = {
                            os.path.basename(c["image_path"]): c
                            for c in json.load(f).get("chips", [])
                        }
            else:
                train_fname_cat_counts = defaultdict(lambda: defaultdict(int))
                train_fn_cat_boxes = defaultdict(list)
                fname_by_tid = {
                    i: os.path.basename(coco_tr.loadImgs(i)[0]["file_name"])
                    for i in coco_tr.getImgIds()
                }
                for a in coco_tr.dataset.get("annotations", []):
                    fn = fname_by_tid.get(a["image_id"])
                    cname = cat_name_by_tid.get(a["category_id"], str(a["category_id"]))
                    if fn is not None:
                        train_fname_cat_counts[fn][cname] += 1
                        train_fn_cat_boxes[(fn, cname)].append((int(a["id"]), [round(float(v), 2) for v in a["bbox"]]))

        ds_entry = {
            "test_json": spec["test_json"],
            "test_sha256": _sha256_file(spec["test_json"]),
            "n_test_images": len(test_iids),
            "n_test_annotations": len(coco_test.getAnnIds()),
            "full_train_ann_path": full_train_path,
            "full_train_sha256": _sha256_file(full_train_path) if full_train_path else None,
            "splits": {},
        }

        all_sup_paths = []
        for shot in SHOTS:
            for seed in SEEDS:
                all_sup_paths.append((f"{shot}s_s{seed}", spec["sup_tmpl"].format(shot=shot, seed=seed)))
        if spec.get("sup_official"):
            for shot in SHOTS:
                all_sup_paths.append((f"official_{shot}s", spec["sup_official"].format(shot=shot)))

        for tag, spath in all_sup_paths:
            if not os.path.exists(spath):
                continue
            coco_sup = COCO(spath)
            s_iids = sorted(coco_sup.getImgIds())
            s_aids = sorted(coco_sup.getAnnIds())
            s_fnames = [os.path.basename(coco_sup.loadImgs(i)[0]["file_name"]) for i in s_iids]
            s_stems = {_parent_stem(fn) for fn in s_fnames}
            s_dota_origin_stems = {s for fn in s_fnames for s in [_dota_origin_stem(fn)] if s is not None}

            sup_cat_names = {c["id"]: c["name"] for c in coco_sup.dataset.get("categories", [])}
            sup_fname_by_id = {i: os.path.basename(coco_sup.loadImgs(i)[0]["file_name"]) for i in s_iids}

            cat_ann_counts = defaultdict(int)
            img_cat_counts = defaultdict(lambda: defaultdict(int))
            fn_cat_pairs = set()
            matched_fn_cat_pairs = set()
            unmatched_fn_cat_pairs = set()
            matched_orig_ann_ids = []
            used_orig_aids = set()
            n_matched_anns = 0

            for a in coco_sup.loadAnns(s_aids):
                cid = int(a["category_id"])
                cname = sup_cat_names.get(cid, str(cid))
                fn = sup_fname_by_id[a["image_id"]]
                cat_ann_counts[cid] += 1
                img_cat_counts[fn][cname] += 1
                pair = (fn, cname)
                fn_cat_pairs.add(pair)
                if par_ann_by_id is not None:
                    sid = a.get("source_instance_id")
                    par_rec = par_ann_by_id.get(int(sid)) if sid is not None else None
                    c_info = chip_by_fname.get(fn) if chip_by_fname is not None else None
                    if par_rec is not None and par_rec[1] == cname and (c_info is None or c_info["parent_id"] == par_rec[0]):
                        n_matched_anns += 1
                        matched_orig_ann_ids.append(int(sid))
                        matched_fn_cat_pairs.add(pair)
                    else:
                        unmatched_fn_cat_pairs.add(pair)
                elif train_fn_cat_boxes is not None:
                    cands = train_fn_cat_boxes.get(pair, [])
                    orig_aid = _match_bbox_to_full_train(a["bbox"], cands, used_orig_aids)
                    if orig_aid is not None:
                        n_matched_anns += 1
                        matched_orig_ann_ids.append(orig_aid)
                        matched_fn_cat_pairs.add(pair)
                    else:
                        unmatched_fn_cat_pairs.add(pair)

            unannot_same_cls = None
            has_match_ref = (par_ann_by_id is not None) or (train_fn_cat_boxes is not None)
            if par_anns_by_pid_cat is not None and chip_by_fname is not None:
                tot_extra = 0
                for fn, cmap in img_cat_counts.items():
                    c_info = chip_by_fname.get(fn)
                    if c_info is None:
                        continue
                    cx, cy = float(c_info["x"]), float(c_info["y"])
                    cw, ch = float(c_info.get("content_width", c_info["width"])), float(c_info.get("content_height", c_info["height"]))
                    pid = int(c_info["parent_id"])
                    for cname, cnt in cmap.items():
                        full_c = 0
                        for bx, by, bw, bh in par_anns_by_pid_cat.get((pid, cname), []):
                            ix1 = max(cx, float(bx))
                            iy1 = max(cy, float(by))
                            ix2 = min(cx + cw, float(bx) + float(bw))
                            iy2 = min(cy + ch, float(by) + float(bh))
                            iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
                            b_area = max(float(bw) * float(bh), 1e-6)
                            if iw >= 1.0 and ih >= 1.0 and (iw * ih) >= 0.25 * b_area:
                                full_c += 1
                        tot_extra += max(0, full_c - cnt)
                unannot_same_cls = int(tot_extra)
            elif train_fname_cat_counts is not None:
                tot_extra = 0
                for fn, cmap in img_cat_counts.items():
                    for cname, cnt in cmap.items():
                        full_c = train_fname_cat_counts.get(fn, {}).get(cname, cnt)
                        tot_extra += max(0, full_c - cnt)
                unannot_same_cls = int(tot_extra)

            shared_dota_origin = sorted(s_dota_origin_stems & test_dota_origin_stems)
            entry = {
                "path": spath,
                "split_sha256": _sha256_file(spath),
                "n_images": len(s_iids),
                "n_annotations": len(s_aids),
                "min_anns_per_class": int(min(cat_ann_counts.values())) if cat_ann_counts else 0,
                "max_anns_per_class": int(max(cat_ann_counts.values())) if cat_ann_counts else 0,
                "image_id_overlap_with_test": len(set(s_iids) & set(test_iids)),
                "file_name_overlap_with_test": len(set(s_fnames) & test_fnames),
                "dota_parent_stem_overlap": len(s_stems & test_stems) if ds == "dota" else 0,
                "aitod_dota_origin_stem_overlap": len(shared_dota_origin) if ds == "aitod" else 0,
                "shared_dota_origin_stems": shared_dota_origin,
                "unannotated_cooccurring_same_cls": unannot_same_cls,
                "total_fn_cat_pairs": len(fn_cat_pairs),
                "matched_fn_cat_pairs": len(matched_fn_cat_pairs) if has_match_ref else None,
                "unmatched_fn_cat_pairs": len(unmatched_fn_cat_pairs) if has_match_ref else None,
                "matched_annotations_to_full_train": int(n_matched_anns) if has_match_ref else None,
                "image_ids": s_iids,
                "ann_ids": s_aids,
                "matched_orig_ann_ids": matched_orig_ann_ids if has_match_ref else None,
            }
            ds_entry["splits"][tag] = entry

        if ds == "dota" and spec.get("chips_json") and os.path.exists(spec["chips_json"]):
            with open(spec["chips_json"], "r") as f:
                chips = json.load(f)["chips"]
            parent_by_pid = {
                i: os.path.basename(coco_test.loadImgs(i)[0]["file_name"])
                for i in test_iids
            }
            chip_parent_map = {}
            chip_parent_stems = set()
            for idx, c in enumerate(chips, start=1):
                cf = os.path.basename(c["image_path"])
                pid = int(c["parent_id"])
                pf = parent_by_pid.get(pid, "")
                chip_parent_map[cf] = {"chip_eval_id": idx, "parent_id": pid, "parent_file": pf}
                chip_parent_stems.add(_parent_stem(cf))
            ds_entry["dota_val_chip_to_parent_count"] = len(chip_parent_map)
            ds_entry["dota_val_chip_stems_count"] = len(chip_parent_stems)
            ds_entry["dota_chip_parent_map"] = chip_parent_map

        manifest["datasets"][ds] = ds_entry

    out_path = os.path.join(ROOT_DIR, "configs", "support_and_dota_isolation_manifest.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[Saved] {out_path}", flush=True)


if __name__ == "__main__":
    main()
