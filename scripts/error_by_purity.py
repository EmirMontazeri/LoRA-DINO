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
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX, CLASSES
from lora_dino.model import DINOv2Seg, attach_lora

EDGES = [0.0, 0.5, 0.7, 0.9, 0.99, 1.001]
LABELS = ["<0.50", "0.50-0.70", "0.70-0.90", "0.90-0.99", "0.99-1.00"]


def token_purity(msk, grid):
    """msk: (B,H,W) long.  Returns (purity, coverage), each (B,grid,grid)."""
    valid = msk != IGNORE_INDEX
    lab = msk.clone()
    lab[~valid] = 0
    oh = F.one_hot(lab, NUM_CLASSES).permute(0, 3, 1, 2).float()
    oh = oh * valid.unsqueeze(1).float()
    frac = F.adaptive_avg_pool2d(oh, grid)
    cover = frac.sum(1)
    frac = frac / cover.clamp_min(1e-6).unsqueeze(1)
    return frac.max(1).values, cover


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True)
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    dev = "cuda"
    run = Path(args.run)
    cfg = json.loads((run / "results.json").read_text())["args"]
    crop = cfg.get("crop", 518)
    val_domains = tuple(cfg.get("val_domains", ["Urban", "Rural"]))

    model = DINOv2Seg()
    if cfg.get("lora_rank", 0) > 0:
        attach_lora(model, rank=cfg["lora_rank"],
                    alpha=cfg.get("lora_alpha", 8.0),
                    targets=tuple(cfg.get("lora_targets", ["query", "value"])))
    ckpt = torch.load(run / "best.pt", weights_only=True)
    _missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    model = model.to(dev).eval()
    print(f"loaded {run.name}: rank {cfg.get('lora_rank', 0)}, "
          f"epoch {ckpt['epoch']+1}, mIoU {ckpt['miou']:.2f}")

    ds = LoveDA(args.root, "Val", val_domains, crop=crop, train=False)
    ld = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)
    print(f"{len(ds)} validation tiles")

    grid = crop // 14
    nb = len(LABELS)
    edges = torch.tensor(EDGES[1:-1], device=dev)      # internal boundaries
    total = torch.zeros(nb * NUM_CLASSES, dtype=torch.long, device=dev)
    correct = torch.zeros(nb * NUM_CLASSES, dtype=torch.long, device=dev)

    with torch.no_grad():
        for img, msk in ld:
            img = img.to(dev, non_blocking=True)
            msk = msk.to(dev, non_blocking=True).long()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(img).argmax(1)

            pur, cov = token_purity(msk, grid)
            pur = pur.masked_fill(cov < 0.5, 1.0)      # all-ignore tokens: parked
            pur_pix = F.interpolate(pur.unsqueeze(1), size=msk.shape[-2:],
                                    mode="nearest").squeeze(1)

            m = msk != IGNORE_INDEX
            g = msk[m]
            p = pred[m]
            b = torch.bucketize(pur_pix[m], edges)     # 0..nb-1
            key = b * NUM_CLASSES + g
            total += torch.bincount(key, minlength=nb * NUM_CLASSES)
            correct += torch.bincount(key[p == g], minlength=nb * NUM_CLASSES)

    total = total.reshape(nb, NUM_CLASSES).cpu().numpy()
    correct = correct.reshape(nb, NUM_CLASSES).cpu().numpy()
    n_all = total.sum()
    err = total - correct
    e_all = err.sum()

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
    for k, name in enumerate(CLASSES):
        vals = []
        for i in range(nb):
            n = total[i, k]
            vals.append(float(correct[i, k] / n * 100) if n else float("nan"))
        per_class[name] = vals
        print(f"{name:>13}  " + "  ".join(
            f"{v:>9.1f}" if not np.isnan(v) else f"{'-':>9}" for v in vals))

    print("\nerror share (%) by class and purity band  (rows sum to 100)")
    print(hdr2)
    print("-" * len(hdr2))
    class_err_share = {}
    for k, name in enumerate(CLASSES):
        tot = max(err[:, k].sum(), 1)
        vals = [float(err[i, k] / tot * 100) for i in range(nb)]
        class_err_share[name] = vals
        print(f"{name:>13}  " + "  ".join(f"{v:>9.1f}" for v in vals))

    out = Path(args.out) if args.out else run / "error_by_purity.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"run": run.name, "bins": LABELS, "overall": rows,
         "recall_by_class": per_class,
         "error_share_by_class": class_err_share,
         "total_pixels": int(n_all), "total_errors": int(e_all)}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()