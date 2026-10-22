"""Inventory the iSAID data before writing a loader.

Answers three questions from the data rather than from assumption:
  1. What mask filename pairs with each image?
  2. What RGB colours actually appear in the semantic masks, and how often?
  3. What is the distribution of image sizes (decides tiling strategy)?

Nothing here trains anything; it only reads.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None          # iSAID images exceed PIL's decompression guard


def build_pairs(img_dir, mask_dir):
    """Pair images to masks by filename stem, tolerant of suffix conventions."""
    masks = {}
    for p in sorted(mask_dir.glob("*.png")):
        stem = p.stem
        for suffix in ("_instance_color_RGB", "_instance_id_RGB", "_color_RGB"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        masks.setdefault(stem, p)

    pairs, missing = [], []
    for p in sorted(img_dir.glob("*.png")):
        if p.stem in masks:
            pairs.append((p, masks[p.stem]))
        else:
            missing.append(p.name)
    unused = sorted(set(masks) - {p.stem for p, _ in pairs})
    return pairs, missing, unused


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--split", type=str, default="train")
    ap.add_argument("--max-masks", type=int, default=250,
                    help="masks to scan for colours (all sizes are measured regardless)")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    root = Path(args.root) / args.split
    img_dir, mask_dir = root / "images", root / "Semantic_masks"
    for d in (img_dir, mask_dir):
        if not d.is_dir():
            raise SystemExit(f"missing directory: {d}")

    pairs, missing, unused = build_pairs(img_dir, mask_dir)
    print(f"{args.split}: {len(pairs)} paired, "
          f"{len(missing)} images without a mask, {len(unused)} masks without an image")
    if pairs:
        print(f"  example pair: {pairs[0][0].name}  <->  {pairs[0][1].name}")
    if missing:
        print(f"  first unmatched images: {missing[:5]}")
    if unused:
        print(f"  first unmatched masks:  {unused[:5]}")

    # ---- image sizes (cheap: PIL reads the header only) ----------------
    sizes = []
    for ip, _ in pairs:
        with Image.open(ip) as im:
            sizes.append(im.size)              # (W, H)
    if sizes:
        w = np.array([s[0] for s in sizes])
        h = np.array([s[1] for s in sizes])
        print("\nimage sizes (W x H)")
        for name, a in (("width", w), ("height", h)):
            print(f"  {name:>6}: min {a.min():5d}  p25 {int(np.percentile(a,25)):5d}  "
                  f"median {int(np.median(a)):5d}  p75 {int(np.percentile(a,75)):5d}  "
                  f"max {a.max():5d}")
        small = int(((w < 518) | (h < 518)).sum())
        print(f"  images smaller than 518 on a side: {small}")
        print(f"  total megapixels: {(w.astype(np.int64)*h).sum()/1e6:.0f}")

    # ---- mask colours --------------------------------------------------
    scan = pairs[: args.max_masks]
    print(f"\nscanning {len(scan)} masks for colours...")
    counts = Counter()
    modes = Counter()
    for _, mp in scan:
        with Image.open(mp) as im:
            modes[im.mode] += 1
            arr = np.asarray(im.convert("RGB"))
        flat = arr.reshape(-1, 3)
        packed = (flat[:, 0].astype(np.uint32) << 16
                  | flat[:, 1].astype(np.uint32) << 8
                  | flat[:, 2].astype(np.uint32))
        vals, cnts = np.unique(packed, return_counts=True)
        for v, c in zip(vals.tolist(), cnts.tolist()):
            counts[v] += c

    print(f"  PNG modes seen: {dict(modes)}")
    total = sum(counts.values())
    print(f"  {len(counts)} distinct colours over {total/1e6:.0f} MPix\n")
    hdr = f"{'R':>4} {'G':>4} {'B':>4} {'pixels':>14} {'share %':>9}"
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for v, c in counts.most_common():
        r, g, b = (v >> 16) & 255, (v >> 8) & 255, v & 255
        print(f"{r:>4} {g:>4} {b:>4} {c:>14,} {c/total*100:>9.4f}")
        rows.append({"rgb": [r, g, b], "pixels": int(c), "share": c / total * 100})

    out = Path(args.out) if args.out else Path(f"runs/isaid_inventory_{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "split": args.split,
        "paired": len(pairs),
        "unmatched_images": missing[:20],
        "unmatched_masks": unused[:20],
        "example_pair": [pairs[0][0].name, pairs[0][1].name] if pairs else None,
        "masks_scanned": len(scan),
        "png_modes": dict(modes),
        "colours": rows,
        "sizes": {"width": w.tolist(), "height": h.tolist()} if sizes else None,
    }, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()