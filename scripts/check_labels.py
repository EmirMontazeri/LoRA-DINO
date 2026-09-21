"""One-off LoveDA label sanity check.

Verifies, before the dataset class is trusted:
  1. every image has a matching mask
  2. image and mask have identical spatial size
  3. mask values are exactly {0..7}  (0 = no-data, 1..7 = the seven classes)
  4. class pixel frequencies (the imbalance numbers you will quote in the paper)

Run from the project root:
    uv run python scripts/check_labels.py --root "D:\\UserFiles\\Documents\\CVPR\\datasets\\LoveDA"

Exit code 0 = pass, 1 = something is wrong. Takes a few minutes.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# Raw label id -> meaning. 0 is LoveDA's no-data marker, NOT a class.
RAW_NAMES = {
    0: "no-data (ignore)",
    1: "background",
    2: "building",
    3: "road",
    4: "water",
    5: "barren",
    6: "forest",
    7: "agriculture",
}


def scan(root, split, domain):
    img_dir = Path(root) / split / domain / "images_png"
    msk_dir = Path(root) / split / domain / "masks_png"
    if not img_dir.is_dir():
        print(f"  [skip] not found: {img_dir}")
        return None

    files = sorted(img_dir.glob("*.png"))
    counts = np.zeros(256, dtype=np.int64)
    shapes = {}
    problems = []

    for i, f in enumerate(files, 1):
        m = msk_dir / f.name
        if not m.is_file():
            problems.append(f"missing mask for {f.name}")
            continue

        # PIL reads the header only, so this does not decode the full image.
        with Image.open(f) as im:
            img_wh = im.size  # (W, H)

        msk = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
        if msk is None:
            problems.append(f"unreadable mask {m.name}")
            continue

        msk_wh = (msk.shape[1], msk.shape[0])
        if msk_wh != img_wh:
            problems.append(f"size mismatch {f.name}: image {img_wh} vs mask {msk_wh}")
        shapes[msk_wh] = shapes.get(msk_wh, 0) + 1

        counts += np.bincount(msk.ravel().astype(np.int32), minlength=256)

        if i % 250 == 0:
            print(f"    {i}/{len(files)}", flush=True)

    return {"n": len(files), "counts": counts, "shapes": shapes, "problems": problems}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--splits", nargs="+", default=["Train", "Val"])
    ap.add_argument("--domains", nargs="+", default=["Urban", "Rural"])
    args = ap.parse_args()

    total = np.zeros(256, dtype=np.int64)
    all_shapes, all_problems, n_images = {}, [], 0

    for split in args.splits:
        for dom in args.domains:
            print(f"[{split}/{dom}]")
            r = scan(args.root, split, dom)
            if r is None:
                continue
            print(f"  {r['n']} images")
            total += r["counts"]
            n_images += r["n"]
            all_problems += [f"{split}/{dom}: {p}" for p in r["problems"]]
            for k, v in r["shapes"].items():
                all_shapes[k] = all_shapes.get(k, 0) + v

    print("\n" + "=" * 62)
    print(f"images scanned : {n_images}")
    print(f"mask sizes     : {all_shapes}")

    present = np.nonzero(total)[0].tolist()
    print(f"label values   : {present}")

    px = int(total.sum())
    print("\nraw id  meaning                pixels           share")
    for v in present:
        name = RAW_NAMES.get(v, "!! UNEXPECTED !!")
        print(f"  {v:<5d} {name:<22s} {int(total[v]):>14,d}  {100 * total[v] / px:6.2f}%")

    print("\n" + "=" * 62)
    ok = True

    unexpected = [v for v in present if v not in RAW_NAMES]
    if unexpected:
        ok = False
        print(f"FAIL: unexpected label values {unexpected}")
        print("      data.py's remap assumes 0..7 only -- do not train until this is resolved.")

    if len(all_shapes) > 1:
        print(f"WARN: masks are not all the same size: {all_shapes}")
        print("      data.py builds the val tile grid from the FIRST image only.")

    if all_problems:
        ok = False
        print(f"FAIL: {len(all_problems)} file problem(s):")
        for p in all_problems[:20]:
            print("   ", p)
        if len(all_problems) > 20:
            print(f"    ... and {len(all_problems) - 20} more")

    if ok:
        print("PASS: labels are within 0..7 and every image has a same-size mask.")
        print("      data.py's remap (0 -> 255 ignore, 1..7 -> 0..6) is safe to use.")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()