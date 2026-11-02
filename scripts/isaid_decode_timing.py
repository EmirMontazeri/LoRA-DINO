"""How expensive is it to feed area-weighted iSAID training crops from PNGs?

CPU only, no model, writes nothing into the dataset.  Three measurements:

  1. Size of the training set: image areas and the number of 518 px crops
     needed to cover it once ("one coverage") under area-weighted sampling.
  2. Decode time per image -- exactly the calls ISAID._load makes for a
     training crop (cv2.imread image + mask, colour conversion, palette
     decode) -- on the largest images and a random sample, fitted against
     image size and extrapolated to one coverage.
  3. Disk needed to store the dataset uncompressed for memory-mapped reads,
     against the free space on the dataset drive.

The current loader decodes the WHOLE image for every training crop, so under
area-weighted sampling a large image is decoded once per crop taken from it.

    uv run python scripts/isaid_decode_timing.py --root <isaid>
"""
import argparse
import json
import math
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from lora_dino.isaid import ISAID, rgb_to_index


def decode(img_p, msk_p):
    """The training-crop path of ISAID._load, timed in its three parts."""
    t0 = time.perf_counter()
    img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
    msk = cv2.imread(str(msk_p), cv2.IMREAD_COLOR)
    t1 = time.perf_counter()
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    t2 = time.perf_counter()
    idx = rgb_to_index(cv2.cvtColor(msk, cv2.COLOR_BGR2RGB))
    t3 = time.perf_counter()
    assert img.shape[:2] == idx.shape[:2]
    return t1 - t0, t2 - t1, t3 - t2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--crop", type=int, default=518)
    ap.add_argument("--largest", type=int, default=8)
    ap.add_argument("--random", type=int, default=24)
    ap.add_argument("--workers", type=int, default=4,
                    help="loader workers assumed when extrapolating")
    ap.add_argument("--gpu-crops-per-s", type=float, default=53.0,
                    help="crops/s the GPU consumes; LoRA r8 at batch 32 trains "
                         "78 steps in ~47 s on LoveDA")
    ap.add_argument("--out", default="runs/isaid_decode_timing.json")
    args = ap.parse_args()
    c2 = args.crop * args.crop

    # --- 1. training-set size ------------------------------------------------
    ds = ISAID(args.root, "train", crop=args.crop, train=True)
    sizes = []
    for ip, _ in ds.items:
        with Image.open(ip) as im:
            W, H = im.size                          # header only
        sizes.append((H, W))
    area = np.array([h * w for h, w in sizes], dtype=np.int64)
    crops = np.maximum(1, np.ceil(area / c2)).astype(np.int64)
    print(f"train: {len(ds.items)} images, {area.sum() / 1e9:.2f} Gpx; one "
          f"coverage = {crops.sum():,} crops of {args.crop} px "
          f"(currently {len(ds.items):,} crops per epoch, one per image)")
    big = int(np.argmax(area))
    print(f"largest image {sizes[big][0]}x{sizes[big][1]} -> {crops[big]} crops "
          f"per coverage; images under {args.crop} px on a side: "
          f"{sum(min(s) < args.crop for s in sizes)}")

    # --- 2. decode timing ----------------------------------------------------
    order = np.argsort(-area)
    rng = np.random.default_rng(0)
    rest = order[args.largest:]
    pick = list(order[:args.largest]) + list(rng.choice(rest, min(args.random, len(rest)),
                                                       replace=False))
    rows = []
    print(f"\ntiming {len(pick)} decodes ({args.largest} largest + "
          f"{len(pick) - args.largest} random)...")
    print(f"{'image':>32} {'size':>13} {'Mpx':>7} {'read s':>7} {'rgb s':>6} "
          f"{'palette s':>9} {'total s':>8}")
    for i in pick:
        ip, mp = ds.items[i]
        r, c, p = decode(ip, mp)
        tot = r + c + p
        rows.append({"image": ip.name, "h": sizes[i][0], "w": sizes[i][1],
                     "mpx": float(area[i] / 1e6), "read_s": r, "rgb_s": c,
                     "palette_s": p, "total_s": tot})
        print(f"{ip.name:>32} {sizes[i][0]:>6}x{sizes[i][1]:<6} {area[i] / 1e6:>7.1f} "
              f"{r:>7.2f} {c:>6.2f} {p:>9.2f} {tot:>8.2f}")

    x = np.array([r["mpx"] for r in rows])
    y = np.array([r["total_s"] for r in rows])
    slope, icept = np.polyfit(x, y, 1)               # seconds = icept + slope * Mpx
    t_img = np.maximum(icept + slope * area / 1e6, 0.0)   # predicted decode s per image
    per_cov = float((crops * t_img).sum())           # every crop decodes its image
    eff = per_cov / crops.sum()                      # mean decode s per crop
    supply = args.workers / eff                      # crops/s the loader can deliver
    print(f"\nfit: decode s = {icept:.3f} + {slope:.4f} x Mpx")
    print(f"decoding for one coverage: {per_cov / 3600:.1f} CPU-hours, "
          f"{per_cov / 3600 / args.workers:.1f} h wall-clock at {args.workers} workers")
    print(f"mean decode per crop {eff:.2f} s -> loader supplies ~{supply:.1f} "
          f"crops/s vs GPU demand ~{args.gpu_crops_per_s:.0f} crops/s "
          f"({'loader-bound' if supply < args.gpu_crops_per_s else 'GPU-bound'})")

    # --- 3. disk for an uncompressed copy ------------------------------------
    val = ISAID(args.root, "val", crop=args.crop, train=False)
    vpx = 0
    for ip, _ in val.items:
        with Image.open(ip) as im:
            vpx += im.size[0] * im.size[1]
    need = (int(area.sum()) + vpx) * (3 + 1) / 1e9   # RGB uint8 + class-index uint8
    free = shutil.disk_usage(args.root).free / 1e9
    print(f"\nuncompressed copy (RGB + class index, train + val): {need:.1f} GB; "
          f"free on the dataset drive: {free:.1f} GB")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "train_images": len(ds.items), "train_gpx": float(area.sum() / 1e9),
        "coverage_crops": int(crops.sum()), "fit_intercept_s": float(icept),
        "fit_s_per_mpx": float(slope), "coverage_decode_cpu_h": per_cov / 3600,
        "workers": args.workers, "loader_crops_per_s": supply,
        "gpu_crops_per_s": args.gpu_crops_per_s, "uncompressed_gb": need,
        "free_gb": free, "samples": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()