"""Check the memory-mapped iSAID loader against the PNG loader.  No model.

  1. Same index: the PNG and npy datasets list the same training entries
     (area-weighted) and the same validation tiles.
  2. Same crops: for a sample of training entries (same random seed per
     entry) and validation tiles (overlap strip masked, protocol 2), the npy
     path returns images and masks identical to the PNG path.
  3. Protocol-2 total: summing labelled pixels over every validation tile
     read through the npy path gives check_dedup's 3,221,995,162.
  4. Speed: training crops per second through a DataLoader on the npy path,
     to compare with the ~53 crops/s the GPU consumes.

    uv run python scripts/check_isaid_npy.py --root <isaid> --npy-root <isaid>_npy
"""
import argparse
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from lora_dino.isaid import ISAID, IGNORE_INDEX

VAL_LABELLED = 3_221_995_162        # labelled val pixels, from check_dedup.py


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--npy-root", required=True)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--workers", nargs="+", type=int, default=[4, 8])
    ap.add_argument("--batches", type=int, default=40)
    args = ap.parse_args()

    # --- 1. same index -------------------------------------------------------
    tr_png = ISAID(args.root, "train", train=True)
    tr_npy = ISAID(args.root, "train", train=True, npy_root=args.npy_root)
    va_png = ISAID(args.root, "val", train=False, dedup_overlap=True)
    va_npy = ISAID(args.root, "val", train=False, dedup_overlap=True, npy_root=args.npy_root)
    ok1 = tr_png.index == tr_npy.index and va_png.index == va_npy.index
    print(f"[1] train entries {len(tr_npy):,}, val tiles {len(va_npy):,}; "
          f"identical index on both paths: {'YES' if ok1 else 'NO'}")

    # --- 2. same crops -------------------------------------------------------
    rng = np.random.default_rng(0)
    small_imgs = {i for i, (ip, _) in enumerate(va_npy.items)  # images needing padding
                  if min(np.load(va_npy.npy_dir / f"{ip.stem}.lbl.npy",
                                 mmap_mode="r").shape) < va_npy.crop}
    small = [k for k, (i, _) in enumerate(va_npy.index) if i in small_imgs][:5]
    vk = sorted(set(rng.choice(len(va_npy), args.samples, replace=False).tolist()) | set(small))
    tk = sorted(rng.choice(len(tr_npy), args.samples, replace=False).tolist())
    bad = []
    for k in vk:
        a, b = va_png[k], va_npy[k]
        if not (same(a[0], b[0]) and same(a[1], b[1])):
            bad.append(("val", k))
    for k in tk:
        np.random.seed(k); a = tr_png[k]        # same random crop and flips on both paths
        np.random.seed(k); b = tr_npy[k]
        if not (same(a[0], b[0]) and same(a[1], b[1])):
            bad.append(("train", k))
    print(f"[2] compared {len(vk)} val tiles ({len(small)} from padded small images) and "
          f"{len(tk)} train crops: {'all identical' if not bad else f'{len(bad)} DIFFER: {bad[:5]}'}")

    # --- 3. protocol-2 labelled total -----------------------------------------
    t0 = time.time()
    total = 0
    for _, m in DataLoader(va_npy, batch_size=32, shuffle=False, num_workers=max(args.workers)):
        total += int((m != IGNORE_INDEX).sum())
    ok3 = total == VAL_LABELLED
    print(f"[3] labelled pixels over all val tiles (npy path, protocol 2): {total:,} -- "
          f"equals {VAL_LABELLED:,}: {'YES' if ok3 else 'NO'}  ({time.time() - t0:.0f}s)")

    # --- 4. training throughput ----------------------------------------------
    for w in args.workers:
        ld = DataLoader(tr_npy, batch_size=32, shuffle=True, num_workers=w,
                        drop_last=True, persistent_workers=False)
        nb = min(args.batches, len(tr_npy) // 32 - 1)
        if nb < 1:
            print(f"[4] too few training entries for a throughput measurement")
            break
        it = iter(ld)
        next(it)                                     # worker start-up excluded
        t0 = time.time()
        for _ in range(nb):
            next(it)
        rate = nb * 32 / (time.time() - t0)
        print(f"[4] npy path, {w} workers: {rate:.0f} training crops/s "
              f"({'keeps up with' if rate >= 53 else 'BELOW'} the GPU's ~53/s)")
        del it, ld

    if not (ok1 and not bad and ok3):
        raise SystemExit("CHECK FAILED")
    print("\nall checks passed")


if __name__ == "__main__":
    main()