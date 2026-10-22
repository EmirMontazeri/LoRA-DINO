"""Class inventory for the iSAID val tiles that train_v2 actually scores.

Reads masks only -- no model, no GPU.  Answers three questions:

  1. How does ConfusionMatrix average a class whose union is 0 (no GT and
     no prediction)?  Tested directly on a 3-class toy case, using the very
     class train_v2 imports, so it doesn't matter which file defines it.
  2. Which classes have ground-truth pixels in the evaluated tiles -- both
     the --val-subset smoke-test tiles and the full val grid?
  3. Does every mask pixel decode to a known palette colour?  The loader
     maps unmatched colours to IGNORE, so a wrong or incomplete palette
     would hide here silently instead of raising.

Counting is per tile, exactly as evaluation sees it: the flush-edge tiles
overlap, and overlapping pixels are counted once per tile, as in eval.

    uv run python scripts/isaid_class_inventory.py --root <isaid> --val-subset 200
"""
import argparse
import inspect

import cv2
import numpy as np
import torch

from lora_dino.isaid import (ISAID, CLASSES, NUM_CLASSES, IGNORE_INDEX,
                             rgb_to_index)


def check_union_zero(ConfusionMatrix):
    """3 classes, class 2 absent from both GT and prediction (union = 0).

    Classes 0 and 1 are predicted perfectly, so:
      nanmean over classes with union > 0  ->  mIoU = 100% of a perfect class
      hard zero averaged over all 3        ->  mIoU = 2/3 of a perfect class
    """
    cm = ConfusionMatrix(3, device="cpu")
    target = torch.tensor([[[0, 0], [1, 1]]], dtype=torch.long)   # (B,H,W)
    cm.update(target.clone(), target)
    r = cm.compute()

    miou = float(r["miou"])
    per = [float(v) for v in r["per_class"]]
    perfect = per[0]                      # 100.0 or 1.0, whichever scale it uses

    print(f"  per-class IoU on toy case: {per}")
    print(f"  mIoU on toy case:          {miou:.4f}")
    if abs(miou - perfect) < 1e-3:
        verdict = "NANMEAN -- union-0 classes are skipped (matches mmsegmentation)"
    elif abs(miou - perfect * 2 / 3) < 1e-3:
        verdict = "ZERO-FILL -- union-0 classes count as 0 and depress mIoU"
    else:
        verdict = "UNRECOGNISED -- paste this block"
    print(f"  verdict: {verdict}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--crop", type=int, default=518)
    ap.add_argument("--val-subset", type=int, default=0,
                    help="also count the smoke-test subset train_v2 would pick")
    args = ap.parse_args()

    from lora_dino.train_v2 import ConfusionMatrix
    print("[1] ConfusionMatrix union-0 handling")
    print(f"  defined in: {inspect.getsourcefile(ConfusionMatrix)}")
    check_union_zero(ConfusionMatrix)

    ds = ISAID(args.root, args.split, crop=args.crop, train=False)
    n_tiles = len(ds.index)

    subset = set()
    if args.val_subset and args.val_subset < n_tiles:
        stride = n_tiles // args.val_subset      # same rule as build_loaders
        subset = set(range(n_tiles)[::stride][:args.val_subset])

    by_image = {}
    for t, (i, yx) in enumerate(ds.index):
        by_image.setdefault(i, []).append((t, yx))

    full_px = np.zeros(NUM_CLASSES, np.int64)
    full_tiles = np.zeros(NUM_CLASSES, np.int64)
    sub_px = np.zeros(NUM_CLASSES, np.int64)
    sub_tiles = np.zeros(NUM_CLASSES, np.int64)
    unknown = {}                                  # packed RGB -> pixel count
    n_unknown = n_total = 0

    print(f"\n[2] scanning {len(by_image)} {args.split} masks, {n_tiles} tiles"
          + (f" ({len(subset)} in subset)" if subset else ""))
    for k, i in enumerate(sorted(by_image)):
        _, mp = ds.items[i]
        bgr = cv2.imread(str(mp), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"could not read {mp}")
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        idx = rgb_to_index(rgb)

        bad = idx == IGNORE_INDEX                 # raw masks have no padding,
        if bad.any():                             # so every hit is a bad colour
            px = rgb[bad].astype(np.uint32)
            packed = (px[:, 0] << 16) | (px[:, 1] << 8) | px[:, 2]
            cols, cnt = np.unique(packed, return_counts=True)
            for c, n in zip(cols.tolist(), cnt.tolist()):
                unknown[c] = unknown.get(c, 0) + n
        n_unknown += int(bad.sum())
        n_total += idx.size

        for t, (y, x) in by_image[i]:
            tile = idx[y:y + args.crop, x:x + args.crop]
            h = np.bincount(tile.ravel(), minlength=256)[:NUM_CLASSES]
            full_px += h
            full_tiles += h > 0
            if t in subset:
                sub_px += h
                sub_tiles += h > 0

        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(by_image)} masks")

    share = 100 * full_px / max(full_px.sum(), 1)
    hdr = f"{'idx':>3} {'class':<19} {'full px':>13} {'tiles':>6} {'share%':>8}"
    if subset:
        hdr += f" {'subset px':>11} {'tiles':>6}"
    print("\n" + hdr)
    print("-" * len(hdr))
    for c in range(NUM_CLASSES):
        row = (f"{c:>3} {CLASSES[c]:<19} {full_px[c]:>13,} {full_tiles[c]:>6}"
               f" {share[c]:>8.4f}")
        if subset:
            row += f" {sub_px[c]:>11,} {sub_tiles[c]:>6}"
        print(row)

    absent_full = [CLASSES[c] for c in range(NUM_CLASSES) if full_px[c] == 0]
    print(f"\nabsent from full {args.split}: {absent_full or 'none'}")
    if subset:
        absent_sub = [CLASSES[c] for c in range(NUM_CLASSES) if sub_px[c] == 0]
        print(f"absent from {len(subset)}-tile subset ({len(absent_sub)}): "
              f"{absent_sub or 'none'}")

    print(f"\n[3] unknown-colour pixels: {n_unknown:,} of {n_total:,} "
          f"({100 * n_unknown / max(n_total, 1):.6f}%)")
    for c, n in sorted(unknown.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  RGB ({c >> 16}, {(c >> 8) & 255}, {c & 255}): {n:,} px")


if __name__ == "__main__":
    main()