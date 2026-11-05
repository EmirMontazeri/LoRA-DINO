"""Check --input-scale before any 2x training run.  No model, no training.

  1. scale 1 is unchanged: the working-tree ISAID with scale=1 gives the same
     index and byte-identical crops as the committed (HEAD) isaid.py, on
     train (same seed per entry) and val (protocol 2).
  2. scale 2 validation: every tile returns a 518 px image and a 259 px
     NATIVE label; the labelled pixels over all tiles equal check_dedup's
     3,221,995,162, so every val pixel is still scored exactly once.
  3. scale 2 training: same number of entries per epoch as scale 1 (35,797),
     labels are the native crop repeated 2x2, and the image is aligned with
     them (the 2x2 mean of the upscaled crop matches the native crop better
     than any one-pixel shift).
  4. The logit resampling in train_v2.evaluate (bilinear, align_corners=False,
     518 -> 259) is the mean of each 2x2 block.
  5. Training-crop throughput at scale 2, against the ~53 crops/s the GPU uses.

    uv run python scripts/check_input_scale.py --root <isaid> --npy-root <isaid>_npy
"""
import argparse
import importlib.util
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lora_dino.isaid import ISAID, IGNORE_INDEX, MEAN, STD

VAL_LABELLED = 3_221_995_162        # labelled val pixels, from check_dedup.py
TRAIN_ENTRIES = 35_797              # area-weighted entries per epoch at scale 1


def head_isaid():
    """Import the committed isaid.py (and the data.py it uses) from git HEAD."""
    repo = Path(__file__).resolve().parents[1]
    pkg = Path(tempfile.mkdtemp()) / "lora_dino_head"
    pkg.mkdir()
    for f in ("__init__.py", "data.py", "isaid.py"):
        src = subprocess.check_output(["git", "show", f"HEAD:src/lora_dino/{f}"],
                                      cwd=repo)
        (pkg / f).write_bytes(src)
    sys.path.insert(0, str(pkg.parent))
    import lora_dino_head.isaid as mod
    sys.path.pop(0)
    return mod


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def unnorm(x):
    return (x.numpy().transpose(1, 2, 0) * STD + MEAN) * 255


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--npy-root", required=True)
    ap.add_argument("--samples", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batches", type=int, default=40)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    fails = []

    # --- 1. scale 1 unchanged -------------------------------------------------
    H = head_isaid()
    pairs = [("train", True, False), ("val", False, True)]
    for split, train, dd in pairs:
        old = H.ISAID(args.root, split, train=train, dedup_overlap=dd, npy_root=args.npy_root)
        new = ISAID(args.root, split, train=train, dedup_overlap=dd, npy_root=args.npy_root)
        ks = sorted(rng.choice(len(new), args.samples, replace=False).tolist())
        bad = [k for k in ks if not _eq(old, new, k)]
        ok = old.index == new.index and not bad
        print(f"[1] {split}: scale-1 index and {len(ks)} crops identical to HEAD: "
              f"{'YES' if ok else f'NO {bad[:5]}'}")
        if not ok:
            fails.append(1)

    # --- 2. scale 2 validation ------------------------------------------------
    v1 = ISAID(args.root, "val", train=False, dedup_overlap=True, npy_root=args.npy_root)
    v2 = ISAID(args.root, "val", train=False, dedup_overlap=True, npy_root=args.npy_root,
               scale=2)
    t0 = time.time()
    total, shapes = 0, set()
    for img, m in DataLoader(v2, batch_size=32, num_workers=args.workers):
        shapes.add((tuple(img.shape[1:]), tuple(m.shape[1:])))
        total += int((m != IGNORE_INDEX).sum())
    ok = total == VAL_LABELLED and shapes == {((3, 518, 518), (259, 259))}
    print(f"[2] val tiles: {len(v1):,} at scale 1, {len(v2):,} at scale 2 "
          f"({len(v2) / len(v1):.2f}x); shapes {sorted(shapes)}; labelled pixels "
          f"{total:,} -- equals {VAL_LABELLED:,}: {'YES' if ok else 'NO'}  "
          f"({time.time() - t0:.0f}s to read)")
    if not ok:
        fails.append(2)

    # --- 3. scale 2 training ----------------------------------------------------
    t2 = ISAID(args.root, "train", train=True, npy_root=args.npy_root, scale=2)
    ok = len(t2) == TRAIN_ENTRIES
    errs = {d: 0.0 for d in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]}
    lab_ok, n = True, 0
    for k in sorted(rng.choice(len(t2), args.samples, replace=False).tolist()):
        i, _ = t2.index[k]
        nat_img, nat_lbl = t2._load(i)
        Hh, Ww = nat_lbl.shape
        np.random.seed(k)
        img, m = t2[k]
        np.random.seed(k)                        # replay the crop and flip draws
        y = np.random.randint(0, Hh - 259 + 1) if Hh > 259 else 0
        x = np.random.randint(0, Ww - 259 + 1) if Ww > 259 else 0
        fv, fh = np.random.rand() < 0.5, np.random.rand() < 0.5
        u, m = unnorm(img), m.numpy()
        if fv:
            u, m = u[:, ::-1], m[:, ::-1]
        if fh:
            u, m = u[::-1], m[::-1]
        h, w = min(259, Hh - y), min(259, Ww - x)
        reg = np.asarray(nat_lbl[y:y + h, x:x + w])
        lab_ok &= (np.array_equal(m[:2 * h, :2 * w], reg.repeat(2, 0).repeat(2, 1))
                   and (m[2 * h:] == IGNORE_INDEX).all() and (m[:, 2 * w:] == IGNORE_INDEX).all())
        if h > 8 and w > 8:
            # 2x2 mean of the upscaled crop vs the native crop shifted by
            # (dy, dx); a 2-px margin keeps every shifted window inside the image
            a = u[:2 * h, :2 * w].reshape(h, 2, w, 2, 3).mean((1, 3))[2:h - 2, 2:w - 2]
            for dy, dx in errs:
                b = np.asarray(nat_img[y + 2 + dy: y + h - 2 + dy,
                                       x + 2 + dx: x + w - 2 + dx], float)
                errs[(dy, dx)] += np.abs(a - b).mean()
            n += 1
    best = min(errs, key=errs.get)
    ok = ok and lab_ok and best == (0, 0)
    print(f"[3] train entries at scale 2: {len(t2):,} (scale 1: {TRAIN_ENTRIES:,}); labels = "
          f"native crop repeated 2x2: {'YES' if lab_ok else 'NO'}; image-vs-native error by "
          f"shift {{{', '.join(f'{d}: {e / max(n, 1):.2f}' for d, e in errs.items())}}} -- "
          f"aligned: {'YES' if best == (0, 0) else 'NO'}")
    if not ok:
        fails.append(3)

    # --- 4. logit resampling ----------------------------------------------------
    z = torch.randn(4, 16, 518, 518)
    a = F.interpolate(z, size=(259, 259), mode="bilinear", align_corners=False)
    b = F.avg_pool2d(z, 2)
    d = (a - b).abs().max().item()
    print(f"[4] bilinear 518->259 vs 2x2 mean: max difference {d:.2e} -- "
          f"{'same' if d < 1e-5 else 'DIFFERENT'}")
    if d >= 1e-5:
        fails.append(4)

    # --- 5. training throughput -------------------------------------------------
    for w in (4, args.workers):
        ld = DataLoader(t2, batch_size=32, shuffle=True, num_workers=w, drop_last=True)
        it = iter(ld)
        next(it)
        t0 = time.time()
        for _ in range(args.batches):
            next(it)
        rate = args.batches * 32 / (time.time() - t0)
        print(f"[5] scale 2, {w} workers: {rate:.0f} training crops/s "
              f"({'keeps up with' if rate >= 53 else 'BELOW'} the GPU's ~53/s)")
        del it, ld

    if fails:
        raise SystemExit(f"CHECK FAILED: {fails}")
    print("\nall checks passed")


def _eq(old, new, k):
    np.random.seed(k)
    a = old[k]
    np.random.seed(k)
    b = new[k]
    return same(a[0], b[0]) and same(a[1], b[1])


if __name__ == "__main__":
    main()