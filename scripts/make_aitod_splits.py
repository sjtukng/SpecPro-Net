import json
import os
import random
from collections import defaultdict


def make_aitod_splits(
    train_json="./datasets/AI-TOD/annotations/aitod_train_v2.json",
    out_dir="./data_root/projects/specpro_fsod_2026/configs/aitod_splits",
    shots=(1, 5, 10),
    seeds=(42, 1234, 2023, 7, 99),
):
    os.makedirs(out_dir, exist_ok=True)
    with open(train_json, "r") as f:
        data = json.load(f)

    img_by_id = {im["id"]: im for im in data["images"]}
    cat_ids = [c["id"] for c in data["categories"]]
    anns_by_cat = defaultdict(list)
    for a in data["annotations"]:
        if a.get("iscrowd", 0) == 0 and a["bbox"][2] >= 2.0 and a["bbox"][3] >= 2.0:
            anns_by_cat[a["category_id"]].append(a)

    for shot in shots:
        for seed in seeds:
            rng = random.Random(seed + shot * 1000)
            chosen_img_ids = set()
            chosen_anns = []
            ann_id_counter = 1
            img_new_map = {}

            for cid in cat_ids:
                pool = list(anns_by_cat[cid])
                rng.shuffle(pool)
                picked_for_cls = 0
                used_imgs_for_cls = set()
                # Prefer 1 instance per distinct image (matching CD-FSOD sparse protocol)
                for a in pool:
                    if a["image_id"] in used_imgs_for_cls:
                        continue
                    used_imgs_for_cls.add(a["image_id"])
                    chosen_img_ids.add(a["image_id"])
                    na = dict(a)
                    na["id"] = ann_id_counter
                    ann_id_counter += 1
                    chosen_anns.append(na)
                    picked_for_cls += 1
                    if picked_for_cls >= shot:
                        break
                if picked_for_cls < shot:
                    for a in pool:
                        if any(ca["image_id"] == a["image_id"] and ca["bbox"] == a["bbox"] for ca in chosen_anns):
                            continue
                        chosen_img_ids.add(a["image_id"])
                        na = dict(a)
                        na["id"] = ann_id_counter
                        ann_id_counter += 1
                        chosen_anns.append(na)
                        picked_for_cls += 1
                        if picked_for_cls >= shot:
                            break

            imgs_out = [img_by_id[iid] for iid in sorted(chosen_img_ids)]
            out_path = os.path.join(out_dir, f"{shot}_shot_seed{seed}.json")
            with open(out_path, "w") as f:
                json.dump(
                    {
                        "images": imgs_out,
                        "annotations": chosen_anns,
                        "categories": data["categories"],
                    },
                    f,
                )
    print(f"Generated {len(shots)*len(seeds)} AI-TOD-v2 few-shot split files in {out_dir}")


if __name__ == "__main__":
    make_aitod_splits()
