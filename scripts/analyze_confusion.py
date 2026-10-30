"""Which classes are mistaken for which?

Accumulates the full-Val confusion matrix of one run and prints it two ways:
  * row-normalised    -- of each TRUE class, where did its pixels go
                         (diagonal = recall)
  * column-normalised -- of each PREDICTED class, what was really there
                         (diagonal = precision)
plus each class's true vs predicted pixel share.  Under-prediction of a rare
class shows up as high precision, low recall, and a predicted share below
its true share.

Protocol-2 version: Val scored once per pixel (dedup_overlap); last.pt (final
epoch) rebuilt with train_v2.build_model; the matrix must reproduce the run's
own final mIoU and OA, or the script stops.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX, CLASSES
from lora_dino.train_v2 import build_model


def metrics_from_cm(cm):
    """mIoU / per-class IoU / OA exactly as lora_dino.metrics.ConfusionMatrix."""
    m = cm.astype(np.float64)
    inter = np.diag(m)
    union = m.sum(0) + m.sum(1) - inter
    iou = inter / np.maximum(union, 1)
    valid = union > 0
    return {"miou": float(iou[valid].mean() * 100),
            "per_class": (iou * 100).tolist(),
            "oa": float(inter.sum() / max(m.sum(), 1) * 100)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True,
                    help="run dir containing last.pt / best.pt and results.json")
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    run = Path(args.run)
    res_json = json.loads((run / "results.json").read_text())
    cfg = res_json["args"]
    dev = "cuda"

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
    domains = tuple(cfg.get("val_domains", ["Urban", "Rural"]))
    crop = cfg.get("crop", 518)
    print(f"val: domains {domains}, crop {crop}")
    ds = LoveDA(args.root, "Val", domains, crop=crop, train=False,
                dedup_overlap=True)                           # protocol 2
    ld = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    with torch.no_grad():
        for img, msk in ld:
            img = img.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(img).argmax(1).cpu().numpy()
            gt = msk.numpy()
            m = gt != IGNORE_INDEX
            cm += np.bincount(gt[m].astype(np.int64) * NUM_CLASSES
                              + pred[m].astype(np.int64),
                              minlength=NUM_CLASSES ** 2
                              ).reshape(NUM_CLASSES, NUM_CLASSES)

    # --- reproduction check ------------------------------------------------
    met = metrics_from_cm(cm)
    stored = float(ckpt["miou"])
    ok = abs(met["miou"] - stored) < 0.05
    print(f"\nscored pixels {cm.sum():,}; mIoU {met['miou']:.2f}, OA {met['oa']:.2f}")
    print(f"reproduces the checkpoint's stored mIoU {stored:.2f}: "
          f"{'YES' if ok else 'NO -- this eval path differs from training; stop'}")
    if not ok:
        raise SystemExit(1)

    hdr = f"{'true/pred':>13}  " + "  ".join(f"{c[:5]:>5}" for c in CLASSES)
    print("\nrow-normalised (% of each TRUE class; diagonal = recall)")
    print(hdr)
    for i, name in enumerate(CLASSES):
        row = cm[i] / max(cm[i].sum(), 1) * 100
        print(f"{name:>13}  " + "  ".join(f"{v:>5.1f}" for v in row))

    print("\ncolumn-normalised (% of each PREDICTED class; diagonal = precision)")
    print(hdr)
    col = cm / np.maximum(cm.sum(0, keepdims=True), 1) * 100
    for i, name in enumerate(CLASSES):
        print(f"{name:>13}  " + "  ".join(f"{v:>5.1f}" for v in col[i]))

    true_share = cm.sum(1) / cm.sum() * 100
    pred_share = cm.sum(0) / cm.sum() * 100
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1) * 100
    precision = np.diag(cm) / np.maximum(cm.sum(0), 1) * 100
    print(f"\n{'class':>13}  {'true%':>6}  {'pred%':>6}  {'pred/true':>9}  "
          f"{'recall':>6}  {'precision':>9}  {'IoU':>6}")
    for i, name in enumerate(CLASSES):
        print(f"{name:>13}  {true_share[i]:>6.2f}  {pred_share[i]:>6.2f}  "
              f"{pred_share[i] / max(true_share[i], 1e-9):>9.2f}  "
              f"{recall[i]:>6.1f}  {precision[i]:>9.1f}  {met['per_class'][i]:>6.1f}")

    tag = f"confusion_{args.ckpt}"
    np.save(run / f"{tag}.npy", cm)
    (run / f"{tag}.json").write_text(json.dumps({
        "run": run.name, "ckpt": args.ckpt, "classes": CLASSES,
        "matrix": cm.tolist(), **met,
        "true_share": true_share.tolist(), "pred_share": pred_share.tolist(),
        "recall": recall.tolist(), "precision": precision.tolist()}, indent=2))
    print(f"\nwrote {run / (tag + '.npy')} and {run / (tag + '.json')}")


if __name__ == "__main__":
    main()