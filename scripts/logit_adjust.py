"""Post-hoc logit adjustment: does correcting for class frequency help?

Subtracts tau * log(train class prior) from every pixel's logits before the
argmax (Menon et al., 2021).  tau = 0 is the model as trained; tau = 1 is the
balanced-error setting.  If under-prediction of rare classes were a pure
prior effect, some tau > 0 would raise mIoU consistently.

Works for LoveDA and iSAID (the run's recorded --dataset).

Protocol-2 version:
  * train priors count every labelled training pixel exactly once (the
    dedup rule applied to the Train tiles); the cache records the dataset and
    this rule and is only reused when they, the domains and the crop match --
    the legacy LoveDA cache (tiles double-counting the overlap strip) is never
    picked up.  For iSAID the tile count must also equal the class counts in
    the memory-mapped copy's manifest, pixel for pixel.  (iSAID training draws
    area-weighted random crops, whose expected class frequency is this
    whole-image frequency up to edge effects.)
  * Val scored once per pixel (dedup_overlap)
  * last.pt (final epoch) rebuilt with train_v2.build_model
  * tau = 0 must reproduce the run's own final mIoU, or the script stops
  * the best tau is chosen on Val, so its gain is optimistic: a real effect
    must appear at the same tau in every seed, above seed noise
  * the default tau grid depends on the dataset.  tau scales log-prior
    differences, which span ~1.9 nats on LoveDA (background 35.8% vs barren
    5.2%) but ~9.4 on iSAID (background 97.1% vs Helicopter 0.008%), so a
    given tau shifts iSAID logits about five times as far; the iSAID grid
    is therefore finer near 0 (and keeps 0.25 / 0.5 / 1.0 for comparison)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lora_dino.data import LoveDA, IGNORE_INDEX, CLASSES as LOVEDA_CLASSES
from lora_dino.isaid import ISAID, CLASSES as ISAID_CLASSES
from lora_dino.train_v2 import build_model

DEFAULT_CACHE = {"loveda": "runs/p2_train_priors.json",
                 "isaid": "runs/p2_train_priors_isaid.json"}
DEFAULT_TAUS = {"loveda": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
                "isaid": [0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0]}


def iou_from_cm(cm):
    inter = np.diag(cm).astype(np.float64)
    union = cm.sum(0) + cm.sum(1) - np.diag(cm)
    return np.where(union > 0, inter / np.maximum(union, 1), np.nan) * 100


def class_priors(dataset, root, npy_root, domains, crop, n, batch, workers, cache):
    """Pixel frequency of each class over the training images, each pixel once."""
    cache = Path(cache)
    if cache.exists():
        d = json.loads(cache.read_text())
        same = (d.get("dataset", "loveda") == dataset and d.get("crop") == crop
                and d.get("each_pixel_once") is True
                and (dataset == "isaid" or d.get("domains") == list(domains)))
        if same:
            print(f"train priors loaded from {cache}")
            return np.array(d["priors"], dtype=np.float64)
        print(f"{cache} was computed differently -- recomputing")

    print("computing train-set class priors (label-only pass, each pixel once)...")
    if dataset == "isaid":
        ds = ISAID(root, "train", crop=crop, train=False, dedup_overlap=True,
                   npy_root=npy_root)                     # tile grid over train images
    else:
        ds = LoveDA(root, "Train", domains, crop=crop, train=False,
                    dedup_overlap=True)
    ld = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers)
    counts = np.zeros(n, dtype=np.int64)
    for _, y in ld:
        y = y.numpy()
        counts += np.bincount(y[y != IGNORE_INDEX].astype(np.int64), minlength=n)

    if dataset == "isaid":                                # cross-check with the manifest
        man = json.loads((Path(npy_root) / "manifest.json").read_text())["splits"]["train"]
        ref = np.array(man["class_counts"], dtype=np.int64)
        ok = np.array_equal(ref, counts) and int(ref.sum()) == man["labelled_pixels"]
        print(f"tile counts equal the manifest's whole-image class counts "
              f"({int(ref.sum()):,} labelled pixels): {'YES' if ok else 'NO -- stop'}")
        if not ok:
            raise SystemExit(1)

    priors = counts / counts.sum()
    cache.parent.mkdir(parents=True, exist_ok=True)
    rec = {"dataset": dataset, "crop": crop, "each_pixel_once": True,
           "counts": counts.tolist(), "priors": priors.tolist()}
    if dataset == "loveda":
        rec["domains"] = list(domains)
    cache.write_text(json.dumps(rec, indent=2))
    print(f"wrote {cache} ({counts.sum():,} labelled training pixels)")
    return priors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True)
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--npy-root", type=str, default=None,
                    help="iSAID only; default: the run's recorded --npy-root")
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--taus", nargs="+", type=float, default=None,
                    help="default: per dataset, see DEFAULT_TAUS")
    ap.add_argument("--priors-cache", type=str, default=None,
                    help="default: runs/p2_train_priors.json (LoveDA), "
                         "runs/p2_train_priors_isaid.json (iSAID)")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "results.json").read_text())["args"]
    dataset = cfg.get("dataset", "loveda")
    if args.taus is None:
        args.taus = DEFAULT_TAUS[dataset]
    assert 0.0 in args.taus, "tau = 0 is the reproduction check; keep it in --taus"
    classes = ISAID_CLASSES if dataset == "isaid" else LOVEDA_CLASSES
    n = len(classes)
    npy_root = args.npy_root or cfg.get("npy_root")
    dev = "cuda"

    domains = tuple(cfg.get("val_domains", ["Urban", "Rural"]))
    train_domains = tuple(cfg.get("train_domains", ["Urban", "Rural"]))
    crop = cfg.get("crop", 518)
    if dataset == "isaid" and cfg.get("input_scale", 1) != 1:
        raise SystemExit("input-scale runs are not supported here: their training "
                         "crops cover crop/scale native pixels")

    priors = class_priors(dataset, args.root, npy_root, train_domains, crop, n,
                          args.batch, args.workers,
                          args.priors_cache or DEFAULT_CACHE[dataset])
    print("train priors: " +
          "  ".join(f"{c[:5]}={p*100:.3g}" for c, p in zip(classes, priors)))

    model = build_model(argparse.Namespace(**cfg), n)
    ckpt = torch.load(run / f"{args.ckpt}.pt", weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    trainable = {k for k, p in model.named_parameters() if p.requires_grad}
    lost = trainable & set(missing)
    assert not lost, f"trainable params missing from checkpoint: {sorted(lost)[:5]}"
    model = model.to(dev).eval()
    print(f"loaded {run.name}/{args.ckpt}.pt: {dataset}, epoch {ckpt['epoch']+1}, "
          f"stored mIoU {ckpt['miou']:.2f}")

    if dataset == "isaid":
        ds = ISAID(args.root, "val", crop=crop, train=False, dedup_overlap=True,
                   npy_root=npy_root)                    # protocol 2
    else:
        ds = LoveDA(args.root, "Val", domains, crop=crop, train=False,
                    dedup_overlap=True)                  # protocol 2
    ld = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)

    logprior = torch.tensor(np.log(np.maximum(priors, 1e-12)),
                            dtype=torch.float32, device=dev).view(1, -1, 1, 1)
    taus = list(args.taus)
    cms = {t: np.zeros((n, n), dtype=np.int64) for t in taus}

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
                cms[t] += np.bincount(g * n + pred[m].astype(np.int64),
                                      minlength=n ** 2).reshape(n, n)

    base = float(np.nanmean(iou_from_cm(cms[0.0])))
    stored = float(ckpt["miou"])
    ok = abs(base - stored) < 0.05
    print(f"\ntau = 0 mIoU {base:.2f}; reproduces the checkpoint's stored "
          f"mIoU {stored:.2f}: {'YES' if ok else 'NO -- this eval path differs from training; stop'}")
    if not ok:
        raise SystemExit(1)

    fg = dataset == "isaid"
    hdr = (f"{'tau':>6} {'mIoU':>7} {'vs tau0':>8} " + (f"{'fgmIoU':>7} " if fg else "") +
           f"{'OA':>7}  " + "  ".join(f"{c[:5]:>5}" for c in classes))
    print("\n" + hdr)
    print("-" * len(hdr))
    rows = []
    for t in taus:
        cm = cms[t]
        iou = iou_from_cm(cm)
        miou = float(np.nanmean(iou))
        fg_miou = float(np.nanmean(iou[1:])) if fg else None
        oa = np.diag(cm).sum() / max(cm.sum(), 1) * 100
        print(f"{t:>6.3f} {miou:>7.2f} {miou - base:>+8.2f} " +
              (f"{fg_miou:>7.2f} " if fg else "") + f"{oa:>7.2f}  " +
              "  ".join(f"{v:>5.1f}" for v in iou))
        rows.append({"tau": t, "miou": miou, "delta_vs_tau0": miou - base,
                     "fg_miou": fg_miou, "oa": float(oa),
                     "per_class": {k: (None if np.isnan(v) else float(v))
                                   for k, v in zip(classes, iou)}})

    out = run / f"logit_adjust_{args.ckpt}.json"
    if out.exists():                          # output of an earlier script version
        prev = {r["tau"]: r["miou"] for r in json.loads(out.read_text())["rows"]}
        common = [t for t in taus if t in prev]
        d = max(abs(prev[t] - r["miou"]) for t, r in zip(taus, rows) if t in prev) \
            if common else None
        print(f"\nexisting {out.name}: " + (f"max mIoU difference over {len(common)} "
              f"shared taus {d:.4f}" if d is not None else "no shared taus"))
    out.write_text(json.dumps({"run": run.name, "ckpt": args.ckpt, "dataset": dataset,
                               "priors": priors.tolist(), "rows": rows}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()