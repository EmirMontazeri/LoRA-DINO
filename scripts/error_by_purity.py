"""Where do the errors live?

Stratifies validation pixel accuracy by the *purity* of the 14x14 token block
containing each pixel.  A low-purity token straddles a class boundary; a
high-purity token sits in the interior of a region.

If errors concentrate in low-purity tokens, the model is failing at boundaries
and spatial context (a decoder) is the fix.  If they are spread evenly through
pure interior tokens, the model is failing at classifying unambiguous content
and a decoder will not help.

The "error share" column is the one that decides it: what fraction of ALL
mistakes each purity band contributes, against the fraction of pixels it holds.

Protocol-2 version:
  * pixels are scored once (the flush-edge overlap strip is excluded), but
    token purity is computed from the FULL tile labels -- excluding the strip
    before computing purity would describe a token by its few remaining
    pixel columns and put those pixels in the wrong band
  * no "parking": purity is computed over a token's labelled pixels, so it is
    well defined whenever a scored pixel exists; the legacy version forced
    mostly-unlabelled tokens to purity 1.0, inflating the top band
  * bands are half-open [lo, hi), matching their labels
  * last.pt (final epoch) rebuilt with train_v2.build_model; overall accuracy
    must reproduce the run's own final OA, or the script stops
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX, CLASSES, owned_from
from lora_dino.train_v2 import build_model

EDGES = [0.0, 0.5, 0.7, 0.9, 0.99, 1.001]
LABELS = ["<0.50", "0.50-0.70", "0.70-0.90", "0.90-0.99", "0.99-1.00"]


def token_purity(msk, grid):
    """msk: (B,H,W) long.  Returns (purity, coverage), each (B,grid,grid).

    purity   = share of the token's labelled pixels held by its majority class
    coverage = fraction of the token's pixels that are labelled
    """
    valid = msk != IGNORE_INDEX
    lab = msk.clone()
    lab[~valid] = 0
    oh = F.one_hot(lab, NUM_CLASSES).permute(0, 3, 1, 2).float()
    oh = oh * valid.unsqueeze(1).float()
    frac = F.adaptive_avg_pool2d(oh, grid)
    cover = frac.sum(1)
    frac = frac / cover.clamp_min(1e-6).unsqueeze(1)
    return frac.max(1).values, cover


def owned_masks(index, starts_y, starts_x, crop):
    """(B,crop,crop) bool: the pixels each tile scores under protocol 2.

    Same rule as LoveDA(dedup_overlap=True): a tile does not score the strip
    the previous tile already covered.  Applied here only at counting time,
    so purity can still be computed from the full tile.
    """
    out = np.ones((len(index), crop, crop), dtype=bool)
    for b, (_, (y, x)) in enumerate(index):
        out[b, :owned_from(y, starts_y, crop)] = False
        out[b, :, :owned_from(x, starts_x, crop)] = False
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True)
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    dev = "cuda"
    run = Path(args.run)
    res_json = json.loads((run / "results.json").read_text())
    cfg = res_json["args"]
    crop = cfg.get("crop", 518)
    val_domains = tuple(cfg.get("val_domains", ["Urban", "Rural"]))

    model = build_model(argparse.Namespace(**cfg), NUM_CLASSES)
    ckpt = torch.load(run / f"{args.ckpt}.pt", weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    lost = trainable & set(missing)
    assert not lost, f"trainable params missing from checkpoint: {sorted(lost)[:5]}"
    model = model.to(dev).eval()
    print(f"loaded {run.name}/{args.ckpt}.pt: rank {cfg.get('lora_rank', 0)}, "
          f"epoch {ckpt['epoch']+1}, stored mIoU {ckpt['miou']:.2f}")

    # Full labels (no dedup) so purity sees the whole token; the protocol-2
    # "score once" rule is applied below with owned_masks.
    ds = LoveDA(args.root, "Val", val_domains, crop=crop, train=False)
    ld = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)
    # LoveDA tiles every image with one grid, so the start offsets in the index
    # are exactly the grid used by dedup_overlap.
    starts_y = sorted({y for _, (y, _x) in ds.index})
    starts_x = sorted({x for _, (_y, x) in ds.index})
    print(f"{len(ds)} validation tiles, tile starts y={starts_y} x={starts_x}")

    grid = crop // 14
    nb = len(LABELS)
    edges = torch.tensor(EDGES[1:-1], device=dev)      # internal boundaries
    total = torch.zeros(nb * NUM_CLASSES, dtype=torch.long, device=dev)
    correct = torch.zeros(nb * NUM_CLASSES, dtype=torch.long, device=dev)
    low_cover = 0                                      # scored px in <50%-labelled tokens
    k = 0                                              # position in ds.index

    with torch.no_grad():
        for img, msk in ld:
            B = img.shape[0]
            own = torch.from_numpy(owned_masks(ds.index[k:k + B], starts_y,
                                               starts_x, crop)).to(dev)
            k += B
            img = img.to(dev, non_blocking=True)
            msk = msk.to(dev, non_blocking=True).long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(img).argmax(1)

            pur, cov = token_purity(msk, grid)          # from the full tile
            pur_pix = F.interpolate(pur.unsqueeze(1), size=msk.shape[-2:],
                                    mode="nearest").squeeze(1)
            cov_pix = F.interpolate(cov.unsqueeze(1), size=msk.shape[-2:],
                                    mode="nearest").squeeze(1)

            m = (msk != IGNORE_INDEX) & own             # scored once
            g = msk[m]
            p = pred[m]
            b = torch.bucketize(pur_pix[m], edges, right=True)   # [lo, hi)
            key = b * NUM_CLASSES + g
            total += torch.bincount(key, minlength=nb * NUM_CLASSES)
            correct += torch.bincount(key[p == g], minlength=nb * NUM_CLASSES)
            low_cover += int((cov_pix[m] < 0.5).sum())

    total = total.reshape(nb, NUM_CLASSES).cpu().numpy()
    correct = correct.reshape(nb, NUM_CLASSES).cpu().numpy()
    n_all = total.sum()
    err = total - correct
    e_all = err.sum()

    oa = correct.sum() / n_all * 100
    stored_oa = res_json["final_oa"] if args.ckpt == "last" else None
    print(f"\nscored pixels {n_all:,}; overall accuracy {oa:.2f}")
    if stored_oa is not None:
        ok = abs(oa - stored_oa) < 0.05
        print(f"reproduces the run's final OA {stored_oa:.2f}: "
              f"{'YES' if ok else 'NO -- this eval path differs from training; stop'}")
        if not ok:
            raise SystemExit(1)
    print(f"scored pixels in tokens under 50% labelled: {low_cover:,} "
          f"({low_cover / n_all * 100:.3f}%)")

    hdr = (f"{'purity':>11} {'pixels%':>8} {'acc%':>7} {'err share%':>11} "
           f"{'err/pixel ratio':>16}")
    print("\noverall, by purity of the containing token")
    print(hdr)
    print("-" * len(hdr))
    rows = []
    for i, lab in enumerate(LABELS):
        n = total[i].sum()
        if n == 0:
            continue
        acc = correct[i].sum() / n * 100
        pshare = n / n_all * 100
        eshare = err[i].sum() / max(e_all, 1) * 100
        ratio = eshare / max(pshare, 1e-9)
        print(f"{lab:>11} {pshare:>8.2f} {acc:>7.2f} {eshare:>11.2f} "
              f"{ratio:>16.2f}")
        rows.append({"bin": lab, "pixel_share": float(pshare),
                     "accuracy": float(acc), "error_share": float(eshare),
                     "ratio": float(ratio)})

    print("\nrecall (%) by class and purity band")
    hdr2 = f"{'class':>13}  " + "  ".join(f"{l:>9}" for l in LABELS)
    print(hdr2)
    print("-" * len(hdr2))
    per_class = {}
    for c, name in enumerate(CLASSES):
        vals = []
        for i in range(nb):
            n = total[i, c]
            vals.append(float(correct[i, c] / n * 100) if n else float("nan"))
        per_class[name] = vals
        print(f"{name:>13}  " + "  ".join(
            f"{v:>9.1f}" if not np.isnan(v) else f"{'-':>9}" for v in vals))

    print("\nerror share (%) by class and purity band  (rows sum to 100)")
    print(hdr2)
    print("-" * len(hdr2))
    class_err_share = {}
    for c, name in enumerate(CLASSES):
        tot = max(err[:, c].sum(), 1)
        vals = [float(err[i, c] / tot * 100) for i in range(nb)]
        class_err_share[name] = vals
        print(f"{name:>13}  " + "  ".join(f"{v:>9.1f}" for v in vals))

    out = Path(args.out) if args.out else run / "error_by_purity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"run": run.name, "ckpt": args.ckpt, "bins": LABELS, "overall": rows,
         "overall_accuracy": float(oa),
         "recall_by_class": per_class,
         "error_share_by_class": class_err_share,
         "total_pixels": int(n_all), "total_errors": int(e_all),
         "low_coverage_pixels": int(low_cover)}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()