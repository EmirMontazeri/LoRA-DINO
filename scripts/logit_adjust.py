"""Post-hoc logit adjustment: does correcting for class frequency help?

Subtracts tau * log(train class prior) from every pixel's logits before the
argmax (Menon et al., 2021).  tau = 0 is the model as trained; tau = 1 is the
balanced-error setting.  If under-prediction of rare classes were a pure
prior effect, some tau > 0 would raise mIoU consistently.

Protocol-2 version:
  * train priors count every labelled training pixel exactly once (the
    dedup rule applied to the Train tiles); the cache records this and is
    only reused when domains, crop AND counting rule match -- the legacy
    cache (tiles double-counting the overlap strip) is never picked up
  * Val scored once per pixel (dedup_overlap)
  * last.pt (final epoch) rebuilt with train_v2.build_model
  * tau = 0 must reproduce the run's own final mIoU, or the script stops
  * the best tau is chosen on Val, so its gain is optimistic: a real effect
    must appear at the same tau in every seed, above seed noise
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX, CLASSES
from lora_dino.train_v2 import build_model


def iou_from_cm(cm):
    inter = np.diag(cm).astype(np.float64)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan) * 100


def class_priors(root, domains, crop, batch, workers, cache):
    """Pixel frequency of each class over the training images, each pixel once."""
    cache = Path(cache)
    if cache.exists():
        d = json.loads(cache.read_text())
        if (d.get("domains") == list(domains) and d.get("crop") == crop
                and d.get("each_pixel_once") is True):
            print(f"train priors loaded from {cache}")
            return np.array(d["priors"], dtype=np.float64)
        print(f"{cache} was computed differently -- recomputing")

    print("computing train-set class priors (label-only pass, each pixel once)...")
    ds = LoveDA(root, "Train", domains, crop=crop, train=False,
                dedup_overlap=True)
    ld = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for _, y in ld:
        y = y.numpy()
        counts += np.bincount(y[y != IGNORE_INDEX].astype(np.int64),
                              minlength=NUM_CLASSES)
    priors = counts / counts.sum()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"domains": list(domains), "crop": crop,
                                 "each_pixel_once": True,
                                 "counts": counts.tolist(),
                                 "priors": priors.tolist()}, indent=2))
    print(f"wrote {cache} ({counts.sum():,} labelled training pixels)")
    return priors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True)
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--taus", nargs="+", type=float,
                    default=[0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5])
    ap.add_argument("--priors-cache", type=str, default="runs/p2_train_priors.json")
    args = ap.parse_args()
    assert 0.0 in args.taus, "tau = 0 is the reproduction check; keep it in --taus"

    run = Path(args.run)
    cfg = json.loads((run / "results.json").read_text())["args"]
    dev = "cuda"

    domains = tuple(cfg.get("val_domains", ["Urban", "Rural"]))
    train_domains = tuple(cfg.get("train_domains", ["Urban", "Rural"]))
    crop = cfg.get("crop", 518)

    priors = class_priors(args.root, train_domains, crop,
                          args.batch, args.workers, args.priors_cache)
    print("train priors: " +
          "  ".join(f"{c[:5]}={p*100:.2f}" for c, p in zip(CLASSES, priors)))

    model = build_model(argparse.Namespace(**cfg), NUM_CLASSES)
    ckpt = torch.load(run / f"{args.ckpt}.pt", weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    lost = trainable & set(missing)
    assert not lost, f"trainable params missing from checkpoint: {sorted(lost)[:5]}"
    model = model.to(dev).eval()
    print(f"loaded {run.name}/{args.ckpt}.pt: epoch {ckpt['epoch']+1}, "
          f"stored mIoU {ckpt['miou']:.2f}")

    ds = LoveDA(args.root, "Val", domains, crop=crop, train=False,
                dedup_overlap=True)                           # protocol 2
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

    base = float(np.nanmean(iou_from_cm(cms[0.0])))
    stored = float(ckpt["miou"])
    ok = abs(base - stored) < 0.05
    print(f"\ntau = 0 mIoU {base:.2f}; reproduces the checkpoint's stored "
          f"mIoU {stored:.2f}: {'YES' if ok else 'NO -- this eval path differs from training; stop'}")
    if not ok:
        raise SystemExit(1)

    hdr = (f"{'tau':>6} {'mIoU':>7} {'vs tau0':>8} {'OA':>7}  " +
           "  ".join(f"{c[:5]:>5}" for c in CLASSES))
    print("\n" + hdr)
    print("-" * len(hdr))
    rows = []
    for t in taus:
        cm = cms[t]
        iou = iou_from_cm(cm)
        miou = float(np.nanmean(iou))
        oa = np.diag(cm).sum() / max(cm.sum(), 1) * 100
        print(f"{t:>6.2f} {miou:>7.2f} {miou - base:>+8.2f} {oa:>7.2f}  " +
              "  ".join(f"{v:>5.1f}" for v in iou))
        rows.append({"tau": t, "miou": miou, "delta_vs_tau0": miou - base,
                     "oa": float(oa),
                     "per_class": {k: (None if np.isnan(v) else float(v))
                                   for k, v in zip(CLASSES, iou)}})

    out = run / f"logit_adjust_{args.ckpt}.json"
    out.write_text(json.dumps({"run": run.name, "ckpt": args.ckpt,
                               "priors": priors.tolist(), "rows": rows}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()