
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import json

from pathlib import Path
from torch.utils.data import DataLoader
from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX, CLASSES


def confusion(pred, gt, n=NUM_CLASSES):
    m = gt != IGNORE_INDEX
    p, g = pred[m].astype(np.int64), gt[m].astype(np.int64)
    return np.bincount(g * n + p, minlength=n * n).reshape(n, n)


def iou_from_cm(cm):
    inter = np.diag(cm).astype(np.float64)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan) * 100


def quantize(label, grid, mode):
    """label: (B,H,W) long tensor. Returns oracle prediction at full res."""
    B, H, W = label.shape
    valid = label != IGNORE_INDEX
    lab = label.clone()
    lab[~valid] = 0
    oh = F.one_hot(lab, NUM_CLASSES).permute(0, 3, 1, 2).float()
    oh = oh * valid.unsqueeze(1).float()        # ignored pixels vote for nothing
    frac = F.adaptive_avg_pool2d(oh, grid)      # (B,C,grid,grid) class fractions
    frac = frac / frac.sum(1, keepdim=True).clamp_min(1e-6)   # per-token distribution
    if mode == "nearest":
        tok = frac.argmax(1, keepdim=True).float()
        return F.interpolate(tok, size=(H, W), mode="nearest").squeeze(1).long()
    # bilinear on class maps then argmax — mimics upsampling logits
    return F.interpolate(frac, size=(H, W), mode="bilinear",
                         align_corners=False).argmax(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--val-domains", nargs="+", default=["Urban", "Rural"])
    ap.add_argument("--crop", type=int, default=518)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--val-subset", type=int, default=0)
    ap.add_argument("--out", type=str, default="runs/resolution_ceiling.json")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    ds = LoveDA(args.root, "Val", args.val_domains,
                crop=args.crop, train=False, dedup_overlap=True)  # protocol 2

    if args.val_subset and args.val_subset < len(ds.index):
        stride = len(ds.index) // args.val_subset
        ds.index = ds.index[::stride][:args.val_subset]
        print(f"val subsampled to {len(ds)} tiles -- SMOKE TEST ONLY")

    ld = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)
    print(len(ds), "validation tiles")
    y0 = ds[0][1]
    H0, W0 = y0.shape[-2:]
    assert H0 == W0, f"non-square val tiles: {H0}x{W0}"
    print(f"val tile size {H0}x{W0}")

    configs = [(H0, "nearest")]          # identity check: must print 100.00
    for g in (37, 74, 148):
        configs += [(g, "nearest"), (g, "bilinear")]
    cms = {c: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
           for c in configs}

    for _, y in ld:
        y = y.to(dev).long()
        assert y.shape[-2:] == (H0, W0), f"ragged tile {tuple(y.shape[-2:])}"
        gt = y.cpu().numpy()
        for c in configs:
            pred = quantize(y, c[0], c[1]).cpu().numpy()
            cms[c] += confusion(pred, gt)
    
    hdr = f"{'grid':>6} {'mode':>9} {'mIoU':>7}  " + \
          "  ".join(f"{c[:5]:>5}" for c in CLASSES)
    print(hdr)
    print("-" * len(hdr))
    for c in configs:
        iou = iou_from_cm(cms[c])
        print(f"{c[0]:>6} {c[1]:>9} {np.nanmean(iou):>7.2f}  " +
              "  ".join(f"{v:>5.1f}" for v in iou))

    rows = [{"grid": c[0], "mode": c[1],
             "miou": float(np.nanmean(iou_from_cm(cms[c]))),
             "per_class": {k: (None if np.isnan(v) else float(v))
                           for k, v in zip(CLASSES, iou_from_cm(cms[c]))}}
            for c in configs]
    
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"val_domains": list(args.val_domains), "tile": H0, "rows": rows}, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()