"""Convert iSAID once to uncompressed .npy arrays for memory-mapped crop reads.

Why: the PNG loader decodes a whole image (up to 60 Mpx, ~1.8 s) for every
training crop; under area-weighted sampling that makes training loader-bound
(~9 crops/s supplied vs ~53/s consumed).  A memory-mapped .npy lets a crop
read only its own 518x518 region, and the palette decode happens once, here.

For every image of each split this writes, next to nothing in the repo:
    <out>/<split>/<stem>.img.npy   (H, W, 3) uint8, RGB
    <out>/<split>/<stem>.lbl.npy   (H, W)    uint8, class index, 255 = ignore
using exactly the calls ISAID._load makes (cv2.imread, BGR->RGB,
rgb_to_index), plus <out>/manifest.json with each image's size, source files
(size + mtime, so a later change to a PNG is detectable) and class counts.

Safe to interrupt: each array is written to a temporary name and renamed when
complete, and finished images are skipped on the next run.  The original
dataset is only read.

Verification (always runs at the end):
  * a sample of images per split is decoded from PNG again and compared to
    the stored arrays -- must be identical
  * labelled-pixel and unknown-colour totals are printed per split; for val
    the labelled total must equal the protocol-2 count from check_dedup.py

    uv run python scripts/isaid_to_npy.py --root <isaid> --out <isaid>_npy
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from lora_dino.isaid import ISAID, CLASSES, NUM_CLASSES, IGNORE_INDEX, PALETTE, rgb_to_index

VAL_LABELLED = 3_221_995_162        # labelled val pixels, from check_dedup.py


def decode(img_p, msk_p):
    """Exactly ISAID._load's decode, minus caching."""
    img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
    msk = cv2.imread(str(msk_p), cv2.IMREAD_COLOR)
    if img is None or msk is None:
        raise RuntimeError(f"failed to read {img_p} / {msk_p}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    lbl = rgb_to_index(cv2.cvtColor(msk, cv2.COLOR_BGR2RGB))
    if img.shape[:2] != lbl.shape[:2]:
        raise RuntimeError(f"size mismatch {img_p.name}: {img.shape[:2]} vs {lbl.shape[:2]}")
    return img, lbl


def save_atomic(path, arr):
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)                       # complete file or nothing


def convert_one(job):
    img_p, msk_p, out_dir = job
    stem = img_p.stem
    ip, lp = out_dir / f"{stem}.img.npy", out_dir / f"{stem}.lbl.npy"
    if ip.exists() and lp.exists():             # finished on an earlier run
        lbl = np.load(lp, mmap_mode="r")
        h, w = lbl.shape
        counts = np.bincount(np.asarray(lbl).ravel(), minlength=256)
        skipped = True
    else:
        img, lbl = decode(img_p, msk_p)
        h, w = lbl.shape
        counts = np.bincount(lbl.ravel(), minlength=256)
        save_atomic(ip, img)
        save_atomic(lp, lbl)
        skipped = False
    s_img, s_msk = img_p.stat(), msk_p.stat()
    return {"stem": stem, "h": int(h), "w": int(w),
            "image_src": img_p.name, "image_bytes": s_img.st_size,
            "image_mtime": s_img.st_mtime,
            "mask_src": msk_p.name, "mask_bytes": s_msk.st_size,
            "mask_mtime": s_msk.st_mtime,
            "class_counts": counts[:NUM_CLASSES].tolist(),
            "ignore_pixels": int(counts[IGNORE_INDEX]),
            "skipped": skipped}


def verify_sample(items, out_dir, rows, n_largest, n_random, seed=0):
    """Decode a sample from PNG again and require identical arrays."""
    area = np.array([r["h"] * r["w"] for r in rows])
    order = np.argsort(-area)
    rest = order[n_largest:]
    rng = np.random.default_rng(seed)
    pick = list(order[:n_largest]) + list(
        rng.choice(rest, min(n_random, len(rest)), replace=False))
    for k in pick:
        img_p, msk_p = items[k]
        img, lbl = decode(img_p, msk_p)
        a = np.load(out_dir / f"{img_p.stem}.img.npy", mmap_mode="r")
        b = np.load(out_dir / f"{img_p.stem}.lbl.npy", mmap_mode="r")
        if not (a.shape == img.shape and b.shape == lbl.shape
                and a.dtype == np.uint8 and b.dtype == np.uint8
                and np.array_equal(a, img) and np.array_equal(b, lbl)):
            raise SystemExit(f"VERIFY FAILED: {img_p.name} differs from its PNG decode")
    return len(pick)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="iSAID root (read only)")
    ap.add_argument("--out", required=True, help="output root, outside the repo")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verify-largest", type=int, default=4)
    ap.add_argument("--verify-random", type=int, default=12)
    args = ap.parse_args()
    out_root = Path(args.out)
    assert Path(args.root).resolve() != out_root.resolve(), "--out must differ from --root"

    manifest = {"format": 1, "classes": CLASSES, "palette": [list(c) for c in PALETTE],
                "ignore_index": IGNORE_INDEX, "source_root": str(Path(args.root).resolve()),
                "splits": {}}
    mpath = out_root / "manifest.json"
    if mpath.exists():                          # keep splits converted on earlier runs
        old = json.loads(mpath.read_text())
        assert old["palette"] == manifest["palette"] and old["classes"] == CLASSES, \
            "existing manifest was written with a different palette or class list"
        manifest["splits"].update(old.get("splits", {}))
    for split in args.splits:
        items = ISAID(args.root, split, train=True).items      # same pairing as the loader
        out_dir = out_root / split
        out_dir.mkdir(parents=True, exist_ok=True)
        jobs = [(ip, mp, out_dir) for ip, mp in items]
        print(f"{split}: {len(items)} images -> {out_dir}")
        rows = []
        with Pool(args.workers) as pool:
            for k, r in enumerate(pool.imap(convert_one, jobs, chunksize=1), 1):
                rows.append(r)
                if k % 100 == 0 or k == len(jobs):
                    print(f"  {k}/{len(jobs)}  ({sum(x['skipped'] for x in rows)} already done)")

        n_ver = verify_sample(items, out_dir, rows, args.verify_largest, args.verify_random)
        counts = np.sum([r["class_counts"] for r in rows], axis=0)
        labelled = int(counts.sum())
        unknown = int(sum(r["ignore_pixels"] for r in rows))
        stored_gb = sum((out_dir / f"{r['stem']}.{t}.npy").stat().st_size
                        for r in rows for t in ("img", "lbl")) / 1e9
        print(f"  verified {n_ver} images against their PNG decode: identical")
        print(f"  labelled pixels {labelled:,}; unknown-colour pixels {unknown:,}; "
              f"stored {stored_gb:.1f} GB")
        if split == "val":
            ok = labelled == VAL_LABELLED and unknown == 0
            print(f"  val labelled total equals check_dedup's {VAL_LABELLED:,} and no "
                  f"unknown colours: {'YES' if ok else 'NO -- stop'}")
            if not ok:
                raise SystemExit(1)
        manifest["splits"][split] = {
            "images": [{k: v for k, v in r.items() if k != "skipped"} for r in rows],
            "class_counts": counts.tolist(), "labelled_pixels": labelled,
            "unknown_colour_pixels": unknown}

    mpath.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {mpath} (splits: {', '.join(sorted(manifest['splits']))})")


if __name__ == "__main__":
    main()