"""Check --epoch-crop before the reduced-context runs.  No model, no training.

  1. Unchanged by default: with epoch_crop unset, the working-tree ISAID gives
     the same index and byte-identical crops as the committed (HEAD) isaid.py,
     at scale 1 and scale 2, on train (same seed per entry) and val.
  2. Same epoch length: crop 266 with epoch_crop 518 has exactly the training
     index of crop 518 (35,797 entries), and its crops are 266 px.
  3. Every val pixel once at crop 266: the labelled pixels over all 266-px
     validation tiles equal check_dedup's 3,221,995,162.

    uv run python scripts/check_epoch_crop.py --root <isaid> --npy-root <isaid>_npy
"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lora_dino.isaid import ISAID, IGNORE_INDEX

VAL_LABELLED = 3_221_995_162        # labelled val pixels, from check_dedup.py
TRAIN_ENTRIES = 35_797              # area-weighted entries per epoch at crop 518
CROP = 266


def head_isaid():
    """Import the committed isaid.py (and the data.py it uses) from git HEAD."""
    repo = Path(__file__).resolve().parents[1]
    pkg = Path(tempfile.mkdtemp()) / "lora_dino_head"
    pkg.mkdir()
    for f in ("__init__.py", "data.py", "isaid.py"):
        (pkg / f).write_bytes(subprocess.check_output(
            ["git", "show", f"HEAD:src/lora_dino/{f}"], cwd=repo))
    sys.path.insert(0, str(pkg.parent))
    import lora_dino_head.isaid as mod
    sys.path.pop(0)
    return mod


def eq(old, new, k):
    np.random.seed(k)
    a = old[k]
    np.random.seed(k)
    b = new[k]
    return all(x.shape == y.shape and x.dtype == y.dtype and torch.equal(x, y)
               for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--npy-root", required=True)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    fails = []
    kw = dict(npy_root=args.npy_root)

    # --- 1. unchanged by default ----------------------------------------------
    H = head_isaid()
    for scale in (1, 2):
        for split, train, dd in (("train", True, False), ("val", False, True)):
            old = H.ISAID(args.root, split, train=train, dedup_overlap=dd, scale=scale, **kw)
            new = ISAID(args.root, split, train=train, dedup_overlap=dd, scale=scale, **kw)
            ks = sorted(rng.choice(len(new), args.samples, replace=False).tolist())
            bad = [k for k in ks if not eq(old, new, k)]
            ok = old.index == new.index and not bad
            print(f"[1] scale {scale} {split}: index and {len(ks)} crops identical to HEAD: "
                  f"{'YES' if ok else f'NO {bad[:5]}'}")
            if not ok:
                fails.append(1)

    # --- 2. same epoch length ----------------------------------------------------
    t518 = ISAID(args.root, "train", train=True, **kw)
    tc = ISAID(args.root, "train", crop=CROP, train=True, epoch_crop=518, **kw)
    np.random.seed(0)
    img, m = tc[0]
    ok = (tc.index == t518.index and len(tc) == TRAIN_ENTRIES
          and tuple(img.shape) == (3, CROP, CROP) and tuple(m.shape) == (CROP, CROP))
    print(f"[2] crop {CROP} + epoch_crop 518: {len(tc):,} entries, same index as crop 518: "
          f"{'YES' if tc.index == t518.index else 'NO'}; crop shapes {tuple(img.shape)} "
          f"{tuple(m.shape)}")
    if not ok:
        fails.append(2)

    # --- 3. every val pixel once at crop 266 --------------------------------------
    v = ISAID(args.root, "val", crop=CROP, train=False, dedup_overlap=True, **kw)
    t0 = time.time()
    total, shapes = 0, set()
    for img, m in DataLoader(v, batch_size=32, num_workers=args.workers):
        shapes.add((tuple(img.shape[1:]), tuple(m.shape[1:])))
        total += int((m != IGNORE_INDEX).sum())
    ok = total == VAL_LABELLED and shapes == {((3, CROP, CROP), (CROP, CROP))}
    print(f"[3] val at crop {CROP}: {len(v):,} tiles, shapes {sorted(shapes)}, labelled "
          f"{total:,} -- equals {VAL_LABELLED:,}: {'YES' if ok else 'NO'}  "
          f"({time.time() - t0:.0f}s)")
    if not ok:
        fails.append(3)

    if fails:
        raise SystemExit(f"CHECK FAILED: {sorted(set(fails))}")
    print("\nall checks passed")


if __name__ == "__main__":
    main()