import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX, CLASSES
from lora_dino.model import DINOv2Seg, attach_lora


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True,
                    help="run dir containing best.pt and results.json")
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "results.json").read_text())["args"]
    dev = "cuda"

    model = DINOv2Seg()
    if cfg["lora_rank"] > 0:
        attach_lora(model, rank=cfg["lora_rank"], alpha=cfg["lora_alpha"],
                    targets=tuple(cfg["lora_targets"]))
    ckpt = torch.load(run / "best.pt", weights_only=True)
    _missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    model = model.to(dev).eval()
    print(f"loaded {run.name}: rank {cfg['lora_rank']}, "
          f"epoch {ckpt['epoch']+1}, mIoU {ckpt['miou']:.2f}")
    domains = tuple(cfg.get("val_domains", ["Urban", "Rural"]))
    crop = cfg.get("crop", 518)
    print(f"val: domains {domains}, crop {crop}")
    ds = LoveDA(args.root, "Val", domains, crop=crop, train=False)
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

    hdr = f"{'true/pred':>13}  " + "  ".join(f"{c[:5]:>5}" for c in CLASSES)
    print("\nrow-normalised (% of each true class, i.e. recall on the diagonal)")
    print(hdr)
    for i, name in enumerate(CLASSES):
        row = cm[i] / max(cm[i].sum(), 1) * 100
        print(f"{name:>13}  " + "  ".join(f"{v:>5.1f}" for v in row))

    print("\npixel share of each class (%)")
    share = cm.sum(1) / cm.sum() * 100
    print("  ".join(f"{c[:5]}={v:.1f}" for c, v in zip(CLASSES, share)))

    np.save(run / "confusion.npy", cm)
    print(f"\nwrote {run / 'confusion.npy'}")


if __name__ == "__main__":
    main()