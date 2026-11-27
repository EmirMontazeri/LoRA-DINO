"""Check that the `once` protocol scores every labelled val pixel exactly once.

Masks only -- no model, no GPU.  Compares two counts:

    raw     labelled (non-ignore) pixels in the val masks, read straight
            from disk, no tiling
    scored  non-ignore pixels summed over every val tile the loader emits

With --eval-protocol once they must be equal.  scored < raw means pixels
are being lost (e.g. the overlap strip written into a shared cached mask);
scored > raw means overlaps are still being double-counted.  The legacy
`overlap` count is printed alongside, so the size of the double-counting
is visible too.

    uv run python scripts/check_dedup.py --dataset loveda --root <loveda> --out runs/p2_dedup_loveda.json
    uv run python scripts/check_dedup.py --dataset isaid  --root <isaid>  --out runs/p2_dedup_isaid.json

With --out the counts are also written to a JSON record (read by freeze.py tables for
Table 4), stamped with the commit like the training runs.
"""
import argparse
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader


def raw_count(ds, dataset):
    """Labelled pixels per mask file, decoded exactly as the loader decodes."""
    total = 0
    for _, mp in ds.items:
        if dataset == "isaid":
            from lora_dino.isaid import rgb_to_index, IGNORE_INDEX
            bgr = cv2.imread(str(mp), cv2.IMREAD_COLOR)
            idx = rgb_to_index(np.ascontiguousarray(bgr[..., ::-1]))
            total += int((idx != IGNORE_INDEX).sum())
        else:
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            total += int((m > 0).sum())          # LoveDA: raw 0 = no-data
    return total


def scored_count(ds, workers, ignore):
    ld = DataLoader(ds, batch_size=16, shuffle=False, num_workers=workers)
    total = 0
    for k, (_, msk) in enumerate(ld):
        total += int((msk != ignore).sum())
        if (k + 1) % 200 == 0:
            print(f"    {(k + 1) * 16}/{len(ds)} tiles")
    return total


def make(dataset, root, dedup):
    if dataset == "isaid":
        from lora_dino.isaid import ISAID
        return ISAID(root, "val", train=False, dedup_overlap=dedup)
    from lora_dino.data import LoveDA
    return LoveDA(root, "Val", ("Urban", "Rural"), train=False, dedup_overlap=dedup)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["loveda", "isaid"], required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", help="also write the counts to this JSON file")
    args = ap.parse_args()
    ignore = 255

    once = make(args.dataset, args.root, True)
    print(f"{args.dataset}: {len(once.items)} val images, {len(once)} tiles")

    print("counting raw labelled pixels...")
    raw = raw_count(once, args.dataset)
    print("counting pixels scored under `once`...")
    s_once = scored_count(once, args.workers, ignore)
    print("counting pixels scored under `overlap`...")
    s_over = scored_count(make(args.dataset, args.root, False), args.workers, ignore)

    print(f"\nraw labelled px    {raw:>16,}")
    print(f"scored, once       {s_once:>16,}   ({100 * (s_once / raw - 1):+.4f}%)")
    print(f"scored, overlap    {s_over:>16,}   ({100 * (s_over / raw - 1):+.4f}%)")
    if s_once == raw:
        print("\nPASS: every labelled pixel scored exactly once")
    elif s_once < raw:
        print(f"\nFAIL: {raw - s_once:,} labelled pixels never scored "
              f"(check the .copy() in isaid.py __getitem__)")
    else:
        print(f"\nFAIL: {s_once - raw:,} pixels still scored more than once")

    if args.out:
        here = Path(__file__).parent
        try:
            sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, cwd=here).strip()
            dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"],
                                            text=True, cwd=here).strip()
            sha += "-dirty" if dirty else ""
        except Exception:
            sha = "unknown"
        rec = {"dataset": args.dataset, "split": "val", "images": len(once.items), "tiles": len(once),
               "raw_labelled_px": raw, "scored_once": s_once, "scored_overlap": s_over,
               "once_excess_pct": 100 * (s_once / raw - 1), "overlap_excess_pct": 100 * (s_over / raw - 1),
               "pass": s_once == raw, "commit": sha}
        Path(args.out).write_text(json.dumps(rec, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
