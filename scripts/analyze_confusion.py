"""Which classes are mistaken for which?

Accumulates the full-Val confusion matrix of one run and prints it two ways:
  * row-normalised    -- of each TRUE class, where did its pixels go
                         (diagonal = recall)
  * column-normalised -- of each PREDICTED class, what was really there
                         (diagonal = precision)
plus each class's true vs predicted pixel share, and where each class's
MISSED pixels went (share of its off-diagonal pixels, top destinations).
Under-prediction of a rare class shows up as high precision, low recall, and
a predicted share below its true share.

Works for LoveDA and iSAID (the run's recorded --dataset).  For iSAID it also
reports mIoU over the 15 foreground classes.

Protocol-2 version: Val scored once per pixel (dedup_overlap); last.pt (final
epoch) rebuilt with train_v2.build_model; the matrix must reproduce the run's
own final mIoU and OA, or the script stops.  If the run already has an output
from an earlier version of this script, the new matrix is compared with it
before it is overwritten.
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


def val_dataset(cfg, root, npy_root):
    """The run's own validation set, protocol 2."""
    crop = cfg.get("crop", 518)
    if cfg.get("dataset", "loveda") == "isaid":
        print(f"val: iSAID, crop {crop}, input scale {cfg.get('input_scale', 1)}, "
              f"npy {npy_root}")
        return ISAID(root, "val", crop=crop, train=False, dedup_overlap=True,
                     npy_root=npy_root, scale=cfg.get("input_scale", 1))
    domains = tuple(cfg.get("val_domains", ["Urban", "Rural"]))
    print(f"val: domains {domains}, crop {crop}")
    return LoveDA(root, "Val", domains, crop=crop, train=False, dedup_overlap=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True,
                    help="run dir containing last.pt / best.pt and results.json")
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--npy-root", type=str, default=None,
                    help="iSAID only; default: the run's recorded --npy-root")
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    run = Path(args.run)
    res_json = json.loads((run / "results.json").read_text())
    cfg = res_json["args"]
    dataset = cfg.get("dataset", "loveda")
    classes = ISAID_CLASSES if dataset == "isaid" else LOVEDA_CLASSES
    n = len(classes)
    dev = "cuda"

    model = build_model(argparse.Namespace(**cfg), n)
    ckpt = torch.load(run / f"{args.ckpt}.pt", weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    trainable = {k for k, p in model.named_parameters() if p.requires_grad}
    lost = trainable & set(missing)
    assert not lost, f"trainable params missing from checkpoint: {sorted(lost)[:5]}"
    model = model.to(dev).eval()
    print(f"loaded {run.name}/{args.ckpt}.pt: {dataset}, rank {cfg.get('lora_rank', 0)}, "
          f"head {cfg.get('head_type', 'linear')}, full_ft {cfg.get('full_ft', False)}, "
          f"epoch {ckpt['epoch']+1}, stored mIoU {ckpt['miou']:.2f}")
    ds = val_dataset(cfg, args.root, args.npy_root or cfg.get("npy_root"))
    ld = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)

    cm = np.zeros((n, n), dtype=np.int64)
    with torch.no_grad():
        for img, msk in ld:
            img = img.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(img)
            if logits.shape[-2:] != msk.shape[-2:]:
                # --input-scale runs: same resampling as train_v2.evaluate
                logits = F.interpolate(logits, size=msk.shape[-2:], mode="bilinear",
                                       align_corners=False)
            pred = logits.argmax(1).cpu().numpy()
            gt = msk.numpy()
            m = gt != IGNORE_INDEX
            cm += np.bincount(gt[m].astype(np.int64) * n + pred[m].astype(np.int64),
                              minlength=n ** 2).reshape(n, n)

    # --- reproduction check ------------------------------------------------
    met = metrics_from_cm(cm)
    stored = float(ckpt["miou"])
    ok = abs(met["miou"] - stored) < 0.05
    print(f"\nscored pixels {cm.sum():,}; mIoU {met['miou']:.2f}, OA {met['oa']:.2f}")
    print(f"reproduces the checkpoint's stored mIoU {stored:.2f}: "
          f"{'YES' if ok else 'NO -- this eval path differs from training; stop'}")
    if not ok:
        raise SystemExit(1)
    if dataset == "isaid":
        met["fg_miou"] = float(np.mean(met["per_class"][1:]))
        print(f"foreground mIoU (15 classes): {met['fg_miou']:.2f}")

    w = max(len(c) for c in classes)
    short = [c[:5] for c in classes]
    hdr = f"{'true/pred':>{w}}  " + "  ".join(f"{s:>5}" for s in short)
    print("\nrow-normalised (% of each TRUE class; diagonal = recall)")
    print(hdr)
    for i, name in enumerate(classes):
        row = cm[i] / max(cm[i].sum(), 1) * 100
        print(f"{name:>{w}}  " + "  ".join(f"{v:>5.1f}" for v in row))

    print("\ncolumn-normalised (% of each PREDICTED class; diagonal = precision)")
    print(hdr)
    col = cm / np.maximum(cm.sum(0, keepdims=True), 1) * 100
    for i, name in enumerate(classes):
        print(f"{name:>{w}}  " + "  ".join(f"{v:>5.1f}" for v in col[i]))

    true_share = cm.sum(1) / cm.sum() * 100
    pred_share = cm.sum(0) / cm.sum() * 100
    recall = np.diag(cm) / np.maximum(cm.sum(1), 1) * 100
    precision = np.diag(cm) / np.maximum(cm.sum(0), 1) * 100
    print(f"\n{'class':>{w}}  {'true%':>6}  {'pred%':>6}  {'pred/true':>9}  "
          f"{'recall':>6}  {'precision':>9}  {'IoU':>6}")
    for i, name in enumerate(classes):
        print(f"{name:>{w}}  {true_share[i]:>6.2f}  {pred_share[i]:>6.2f}  "
              f"{pred_share[i] / max(true_share[i], 1e-9):>9.2f}  "
              f"{recall[i]:>6.1f}  {precision[i]:>9.1f}  {met['per_class'][i]:>6.1f}")

    # where each class's missed pixels went (share of its off-diagonal row)
    miss = cm.astype(np.float64).copy()
    np.fill_diagonal(miss, 0)
    miss_share = miss / np.maximum(miss.sum(1, keepdims=True), 1) * 100
    print(f"\nwhere missed pixels went (% of each true class's misses, top 3)")
    for i, name in enumerate(classes):
        top = np.argsort(-miss_share[i])[:3]
        print(f"{name:>{w}}  missed {100 - recall[i]:5.1f}% of its pixels -> " +
              ", ".join(f"{classes[j]} {miss_share[i, j]:.0f}%" for j in top))

    tag = f"confusion_{args.ckpt}"
    old = run / f"{tag}.npy"
    if old.exists():                          # output of an earlier script version
        prev = np.load(old)
        d = int(np.abs(prev.astype(np.int64) - cm).max()) if prev.shape == cm.shape else None
        print(f"\nexisting {old.name}: " +
              ("identical to this matrix" if d == 0 else
               f"max cell difference {d:,} pixels" if d is not None else
               f"different shape {prev.shape}"))
    np.save(run / f"{tag}.npy", cm)
    (run / f"{tag}.json").write_text(json.dumps({
        "run": run.name, "ckpt": args.ckpt, "dataset": dataset, "classes": classes,
        "matrix": cm.tolist(), **met,
        "true_share": true_share.tolist(), "pred_share": pred_share.tolist(),
        "recall": recall.tolist(), "precision": precision.tolist(),
        "miss_share": miss_share.tolist()}, indent=2))
    print(f"\nwrote {run / (tag + '.npy')} and {run / (tag + '.json')}")


if __name__ == "__main__":
    main()