import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX, CLASSES
from lora_dino.model import DINOv2Seg, attach_lora


def iou_from_cm(cm):
    inter = np.diag(cm).astype(np.float64)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan) * 100


def class_priors(root, domains, crop, batch, workers, cache):
    cache = Path(cache)
    if cache.exists():
        d = json.loads(cache.read_text())
        if d["domains"] == list(domains) and d["crop"] == crop:
            print(f"train priors loaded from {cache}")
            return np.array(d["priors"], dtype=np.float64)

    print("computing train-set class priors (label-only pass)...")
    ds = LoveDA(root, "Train", domains, crop=crop, train=False)
    ld = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for _, y in ld:
        y = y.numpy()
        counts += np.bincount(y[y != IGNORE_INDEX].astype(np.int64),
                              minlength=NUM_CLASSES)
    priors = counts / counts.sum()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"domains": list(domains), "crop": crop,
                                 "counts": counts.tolist(),
                                 "priors": priors.tolist()}, indent=2))
    print(f"wrote {cache}")
    return priors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True)
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--taus", nargs="+", type=float,
                    default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    ap.add_argument("--priors-cache", type=str, default="runs/train_priors.json")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "results.json").read_text())["args"]
    dev = "cuda"

    domains = tuple(cfg.get("val_domains", ["Urban", "Rural"]))
    train_domains = tuple(cfg.get("train_domains", ["Urban", "Rural"]))
    crop = cfg.get("crop", 518)

    priors = class_priors(args.root, train_domains, crop,
                          args.batch, args.workers, args.priors_cache)
    print("train priors: " +
          "  ".join(f"{c[:5]}={p*100:.1f}" for c, p in zip(CLASSES, priors)))

    model = DINOv2Seg()
    if cfg.get("lora_rank", 0) > 0:
        attach_lora(model, rank=cfg["lora_rank"],
                    alpha=cfg.get("lora_alpha", 8.0),
                    targets=tuple(cfg.get("lora_targets", ["query", "value"])))
    ckpt = torch.load(run / "best.pt", weights_only=True)
    _missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    model = model.to(dev).eval()
    print(f"loaded {run.name}: epoch {ckpt['epoch']+1}, mIoU {ckpt['miou']:.2f}")
 
    ds = LoveDA(args.root, "Val", domains, crop=crop, train=False)
    ld = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)

    logprior = torch.tensor(np.log(np.maximum(priors, 1e-12)),
                            dtype=torch.float32, device=dev).view(1, -1, 1, 1)
    taus = list(args.taus)
    cms = {t: np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64) for t in taus}

    with torch.no_grad():
        for img, msk in ld:
            img = img.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(img)
            logits = logits.float()
            gt = msk.numpy()
            m = gt != IGNORE_INDEX
            g = gt[m].astype(np.int64)
            for t in taus:
                pred = (logits - t * logprior).argmax(1).cpu().numpy()
                cms[t] += np.bincount(g * NUM_CLASSES + pred[m].astype(np.int64),
                                      minlength=NUM_CLASSES ** 2
                                      ).reshape(NUM_CLASSES, NUM_CLASSES)

    hdr = (f"{'tau':>6} {'mIoU':>7} {'OA':>7}  " +
           "  ".join(f"{c[:5]:>5}" for c in CLASSES))
    print("\n" + hdr)
    print("-" * len(hdr))
    rows = []
    for t in taus:
        cm = cms[t]
        iou = iou_from_cm(cm)
        oa = np.diag(cm).sum() / max(cm.sum(), 1) * 100
        print(f"{t:>6.2f} {np.nanmean(iou):>7.2f} {oa:>7.2f}  " +
              "  ".join(f"{v:>5.1f}" for v in iou))
        rows.append({"tau": t, "miou": float(np.nanmean(iou)), "oa": float(oa),
                     "per_class": {k: (None if np.isnan(v) else float(v))
                                   for k, v in zip(CLASSES, iou)}})

    out = run / "logit_adjust.json"
    out.write_text(json.dumps({"priors": priors.tolist(), "rows": rows}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()