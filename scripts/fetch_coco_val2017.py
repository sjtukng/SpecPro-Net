"""Fast China-mirror (hf-mirror.com) fetcher for COCO val2017 (5,000 images + instances_val2017.json)."""
import json
import os
import subprocess
import sys
import time
import urllib.request


def ensure_pyarrow():
    try:
        import pyarrow.parquet  # noqa
        return
    except ImportError:
        print("[Setup] Installing pyarrow from Tsinghua mirror...", flush=True)
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "-q",
            "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", "pyarrow"
        ])


def fetch_json(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def download_file(url, dst, num_threads=32):
    if os.path.exists(dst) and os.path.getsize(dst) > 100_000_000:
        print(f"[Skip] {dst} ({os.path.getsize(dst)/1e6:.1f} MB)", flush=True)
        return
    import concurrent.futures

    print(f"[Download-32T] {url} -> {dst}", flush=True)
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        final_url = resp.geturl()
        total = int(resp.headers["Content-Length"])
    print(f"  resolved size={total/1e6:.1f} MB, launching {num_threads} parallel range streams...", flush=True)
    tmp = dst + ".part32"
    with open(tmp, "wb") as f:
        f.truncate(total)

    chunk_size = (total + num_threads - 1) // num_threads
    done = [0]
    t0 = time.time()

    def _worker(idx):
        s = idx * chunk_size
        e = min(total - 1, s + chunk_size - 1)
        if s > e:
            return
        for att in range(10):
            try:
                pos = s
                while pos <= e:
                    r = urllib.request.Request(final_url, headers={"Range": f"bytes={pos}-{e}"})
                    with urllib.request.urlopen(r, timeout=30) as resp:
                        with open(tmp, "r+b") as f:
                            f.seek(pos)
                            while True:
                                buf = resp.read(262144)
                                if not buf:
                                    break
                                f.write(buf)
                                pos += len(buf)
                                done[0] += len(buf)
                return
            except Exception as ex:
                if att == 9:
                    raise RuntimeError(f"Chunk {idx} failed: {ex}")
                time.sleep(1.0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as ex:
        futs = [ex.submit(_worker, i) for i in range(num_threads)]
        while any(not fu.done() for fu in futs):
            time.sleep(5.0)
            mb = done[0] / 1e6
            spd = mb / max(time.time() - t0, 1e-3)
            print(f"  {os.path.basename(dst)}: {mb:.1f}/{total/1e6:.1f} MB ({spd:.2f} MB/s)", flush=True)
        for fu in futs:
            fu.result()

    os.replace(tmp, dst)
    print(f"[Done] {dst} ({os.path.getsize(dst)/1e6:.1f} MB in {time.time()-t0:.1f}s)", flush=True)


def main():
    ensure_pyarrow()
    import pyarrow.parquet as pq

    base = "/mnt/ssd2/specpro_root/datasets/COCO2017_K"
    img_dir = os.path.join(base, "val2017")
    ann_dir = os.path.join(base, "annotations")
    pq_dir = os.path.join(base, "_parquet")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(ann_dir, exist_ok=True)
    os.makedirs(pq_dir, exist_ok=True)

    val_files = [
        "data/val-00000-of-00002-c4f2e391ee4aba11.parquet",
        "data/val-00001-of-00002-7af5414a3b178949.parquet",
    ]
    print(f"[HF-Mirror] Using 2 val parquet shards: {val_files}", flush=True)

    local_pqs = []
    for vf in val_files:
        url = f"https://hf-mirror.com/datasets/detection-datasets/coco/resolve/main/{vf}"
        dst = os.path.join(pq_dir, os.path.basename(vf))
        download_file(url, dst)
        local_pqs.append(dst)

    # Inspect schema and convert to exact COCO instances_val2017.json + val2017/*.jpg
    images_out = []
    anns_out = []
    seen_cats = set()
    ann_id = 1
    format_detected = None

    for pqp in local_pqs:
        table = pq.read_table(pqp)
        print(f"[Parquet] {os.path.basename(pqp)} rows={table.num_rows} cols={table.column_names}", flush=True)
        d = table.to_pydict()
        # Detect bbox format (xyxy vs xywh) on first shard using boundary check (x+w <= width for xywh; x1+x2 > width for xyxy)
        if format_detected is None:
            over_w, neg_dx, cnt = 0, 0, 0
            for objs, iw, ih in zip(d["objects"][:150], d["width"][:150], d["height"][:150]):
                for bb in objs["bbox"]:
                    if bb[0] + bb[2] > iw + 3.0 or bb[1] + bb[3] > ih + 3.0:
                        over_w += 1
                    if bb[2] <= bb[0] or bb[3] <= bb[1]:
                        neg_dx += 1
                    cnt += 1
            format_detected = "xyxy" if over_w > neg_dx else "xywh"
            print(f"[BBox Format Audit] detected={format_detected} (over_w={over_w}, neg_dx={neg_dx}, n={cnt})", flush=True)

        n = table.num_rows
        for i in range(n):
            iid = int(d["image_id"][i])
            w = int(d["width"][i])
            h = int(d["height"][i])
            fn = f"{iid:012d}.jpg"
            img_obj = d["image"][i]
            img_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else img_obj
            out_img_p = os.path.join(img_dir, fn)
            if not os.path.exists(out_img_p):
                with open(out_img_p, "wb") as f:
                    f.write(img_bytes)
            images_out.append({"id": iid, "file_name": fn, "width": w, "height": h})

            objs = d["objects"][i]
            for bb, cat, ar in zip(objs["bbox"], objs["category"], objs["area"]):
                cid = int(cat) + 1  # 1-indexed COCO category id (1..80)
                seen_cats.add(cid)
                if format_detected == "xyxy":
                    x, y = float(bb[0]), float(bb[1])
                    bw, bh = float(bb[2]) - x, float(bb[3]) - y
                else:
                    x, y, bw, bh = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
                if bw < 1.0 or bh < 1.0:
                    continue
                anns_out.append({
                    "id": ann_id,
                    "image_id": iid,
                    "category_id": cid,
                    "bbox": [round(x, 2), round(y, 2), round(bw, 2), round(bh, 2)],
                    "area": round(float(ar), 2),
                    "iscrowd": 0,
                })
                ann_id += 1

    cats_out = [{"id": cid, "name": f"cat_{cid}"} for cid in sorted(seen_cats)]
    ann_path = os.path.join(ann_dir, "instances_val2017.json")
    with open(ann_path, "w") as f:
        json.dump({"images": images_out, "annotations": anns_out, "categories": cats_out}, f)

    print(f"[COCO READY] imgs={len(images_out)}, anns={len(anns_out)}, cats={len(cats_out)} -> {ann_path}", flush=True)


if __name__ == "__main__":
    main()
