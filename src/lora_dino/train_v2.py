"""Train and evaluate one configuration: DINOv2 backbone + segmentation head.

Every run in the paper was trained with this script; each run's results.json
stores its arguments and code commit, and the PowerShell queues in scripts/ are
the commands as they were run on our machine (dataset paths are ours).

    frozen probe       --lora-rank 0 (default)
    LoRA               --lora-rank r [--lora-alpha] [--lora-targets] [--lora-layers]
    full fine-tuning   --full-ft [--backbone-lr]
    heads              --head-type linear|mlp|mlp_ctx, --head-layers
    loss               --lovasz w   (cross-entropy + w * Lovasz-Softmax)
    label fractions    --train-frac f [--subset-seed]   (nested subsets)
    datasets           --dataset loveda|isaid   (iSAID: --npy-root, --input-scale, --epoch-crop)

Validation mIoU is computed every --eval-every epochs from one confusion matrix
over the whole split (--eval-protocol once: every pixel scored once).  Writes to
--out: last.pt (trainable weights after the final epoch, the reported ones),
best.pt (the best validation epoch, used only for the best-epoch fields) and
results.json (final and best-epoch scores, per-class IoU, peak memory,
arguments, commit).
"""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import LoveDA, NUM_CLASSES, IGNORE_INDEX, CLASSES
from .isaid import ISAID, CLASSES as ISAID_CLASSES
from .metrics import ConfusionMatrix
from .model import DINOv2Seg, count_params, attach_lora, trainable_state
from .losses import CEPlusLovasz


def _seed_worker(worker_id):
    """Give each DataLoader worker its own numpy/random seed, derived from torch's."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)

def parse_layers(spec, n_layers):
    if spec == "all":
        return list(range(n_layers))
    out = set()
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    bad = [i for i in out if not 0 <= i < n_layers]
    if bad:
        raise SystemExit(f"layer index out of range: {bad}")
    return sorted(out)

def build_loaders(root, crop, batch, workers, train_domains, val_domains,
                  val_subset=0, train_frac=1.0, dataset="loveda", dedup=False,
                  subset_seed=12345, npy_root=None, input_scale=1, epoch_crop=None):
    if (input_scale != 1 or epoch_crop) and dataset != "isaid":
        raise SystemExit("--input-scale and --epoch-crop are only implemented for iSAID")
    if dataset == "isaid":
        if train_frac < 1.0:
            # area-weighted training repeats each image's entry once per crop-sized
            # area, so subsetting the index would subset crops, not images
            raise SystemExit("--train-frac is not supported for iSAID")
        if npy_root is None:
            print("warning: iSAID from PNGs is loader-bound (~9 crops/s); "
                  "pass --npy-root")
        train_ds = ISAID(root, "train", crop=crop, train=True, npy_root=npy_root,
                         scale=input_scale, epoch_crop=epoch_crop)
    else:
        train_ds = LoveDA(root, "Train", train_domains, crop=crop, train=True)

    if train_frac < 1.0:
        # Nested subsets: shuffle the training list once per subset seed and
        # keep the first k.  For a fixed seed every smaller fraction is
        # contained in every larger one (5% < 10% < 25% < 50%), so changing
        # the fraction only adds images, never swaps them.
        rng = np.random.default_rng(subset_seed)
        k = max(1, int(len(train_ds.index) * train_frac))
        keep = sorted(rng.permutation(len(train_ds.index))[:k])
        train_ds.index = [train_ds.index[i] for i in keep]
        print(f"train subset: {len(train_ds.index)} crops ({train_frac:.0%})", f"subset seed {subset_seed}")

    if dataset == "isaid":
        val_ds = ISAID(root, "val", crop=crop, train=False, dedup_overlap=dedup,
                       npy_root=npy_root, scale=input_scale)
    else:
        val_ds = LoveDA(root, "Val", val_domains, crop=crop, train=False,
                        dedup_overlap=dedup)

    if val_subset and val_subset < len(val_ds.index):
        stride = len(val_ds.index) // val_subset
        val_ds.index = val_ds.index[::stride][:val_subset]
        print(f"val subsampled to {len(val_ds)} tiles -- SMOKE TEST ONLY, not a real number")

    train_ld = DataLoader(train_ds, batch_size=batch, shuffle=True,
                          num_workers=workers, pin_memory=True,
                          drop_last=True, persistent_workers=workers > 0,
                          worker_init_fn=_seed_worker)
    val_ld = DataLoader(val_ds, batch_size=batch, shuffle=False,
                        num_workers=workers, pin_memory=True,
                        persistent_workers=workers > 0)
    print(len(train_ds), "train crops /", len(val_ds), "validation tiles")
    return train_ds, val_ds, train_ld, val_ld


@torch.no_grad()
def evaluate(model, loader, device, n_cls):
    model.eval()
    cm = ConfusionMatrix(n_cls, device=device)
    for img, msk in loader:
        img, msk = img.to(device, non_blocking=True), msk.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img)
        if logits.shape[-2:] != msk.shape[-2:]:
            # --input-scale > 1: the model saw an upscaled tile; score on the
            # native label grid.  For an exact factor of 2, bilinear with
            # align_corners=False is the mean of each 2x2 block.
            logits = F.interpolate(logits, size=msk.shape[-2:], mode="bilinear",
                                   align_corners=False)
        cm.update(logits.argmax(1), msk)
    return cm.compute()


def build_model(args, n_cls):
    """Backbone + head + LoRA / full-FT setup, exactly as a run was trained.

    Shared with scripts/rescore.py so a checkpoint is always reloaded into an
    identically-constructed model, never a reconstruction of it.
    """
    # getattr: runs recorded before --head-type existed used the linear head
    head_type = getattr(args, "head_type", "linear")
    model = DINOv2Seg(backbone=args.backbone, num_classes=n_cls,
                      layers=tuple(args.head_layers) if args.head_layers else None,
                      head_type=head_type,
                      head_hidden=getattr(args, "head_hidden", 256))
    if head_type != "linear":
        n_head = sum(p.numel() for p in model.head.parameters())
        print(f"head: {head_type}, hidden {model.head.fc1.out_features}, "
              f"{n_head:,} parameters")
    if args.lora_rank > 0:
        n_layers = model.backbone.config.num_hidden_layers
        layers = parse_layers(args.lora_layers, n_layers)
        rpl = {i: (args.lora_rank if i in layers else 0) for i in range(n_layers)}
        attached = attach_lora(model, rank=args.lora_rank, alpha=args.lora_alpha,
                               targets=tuple(args.lora_targets),
                               ranks_per_layer=rpl)
        if not attached:
            raise SystemExit("no LoRA modules attached -- check --lora-layers/--lora-targets")
        print(f"LoRA: {len(attached)} modules on layers {layers}, "
              f"targets {args.lora_targets}, rank {args.lora_rank}, "
              f"alpha {args.lora_alpha}, scaling alpha/sqrt(r) = "
              f"{args.lora_alpha / args.lora_rank ** 0.5:.3f}")
    if args.full_ft:
        if args.lora_rank > 0:
            raise SystemExit("--full-ft and --lora-rank are mutually exclusive")
        for p in model.backbone.parameters():
            p.requires_grad = True
        model.lora_attached = True   # forward() uses this flag to allow grad flow
        print(f"full fine-tune: backbone lr {args.backbone_lr:g}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("LOVEDA_ROOT"))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=int, default=518)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="runs/linear_probe")
    ap.add_argument("--eval-every", type=int, default=1)
    ap.add_argument("--val-subset", type=int, default=0,
                help="cap val tiles (0 = full set). Smoke tests only.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lora-rank", type=int, default=0, 
                    help="0 = plain linear probe (reproduces the baseline exactly)")
    ap.add_argument("--lora-alpha", type=float, default=8.0)
    ap.add_argument("--lora-lr", type=float, default=None,
                    help="LoRA learning rate; defaults to --lr / 10")
    ap.add_argument("--lora-targets", nargs="+", default=["query", "value"])
    ap.add_argument("--train-domains", nargs="+", default=["Urban", "Rural"])
    ap.add_argument("--val-domains", nargs="+", default=["Urban", "Rural"])
    ap.add_argument("--lora-layers", default="all",
                    help="'all', a range like '6-11', or a list like '0,3,6'")
    ap.add_argument("--train-frac", type=float, default=1.0,
                    help="fraction of training crops to use")
    ap.add_argument("--lovasz", type=float, default=0.0,
                    help="weight on the Lovasz-Softmax term; 0 = plain cross-entropy")
    ap.add_argument("--full-ft", action="store_true",
                    help="unfreeze the whole backbone (upper-bound run)")
    ap.add_argument("--backbone", default="facebook/dinov2-with-registers-base")
    ap.add_argument("--backbone-lr", type=float, default=1e-5)
    ap.add_argument("--head-layers", nargs="+", type=int, default=None,
                    help="backbone layers to concatenate; default = last layer only")
    ap.add_argument("--head-type", choices=["linear", "mlp", "mlp_ctx"], default="linear",
                    help="segmentation head on the tokens; see model.py")
    ap.add_argument("--head-hidden", type=int, default=256,
                    help="hidden width of the mlp / mlp_ctx heads")
    ap.add_argument("--dataset", choices = ["loveda", "isaid"], default = "loveda")
    ap.add_argument("--npy-root", default=None,
                    help="iSAID only: memory-mapped copy made by scripts/isaid_to_npy.py")
    ap.add_argument("--eval-protocol", choices=["once", "overlap"], default="once",
                    help="once = every val pixel scored exactly once (default); "
                         "overlap = legacy, flush-edge overlaps scored twice")
    ap.add_argument("--input-scale", type=int, default=1,
                    help="iSAID only: upscale each native (crop/scale)-px region by this "
                         "factor before the model; val is scored at native resolution")
    ap.add_argument("--epoch-crop", type=int, default=None,
                    help="iSAID only: crop size used to count training crops per epoch "
                         "(default --crop); 518 keeps the native epoch length at a smaller --crop")
    ap.add_argument("--subset-seed", type=int, default=None,
                    help="seed the nested training-subset shuffle (only used with --train-frac <1); default 12345 + --seed")
    args = ap.parse_args()

    if args.train_frac < 1.0 and args.subset_seed is None:
        args.subset_seed = 12345 + args.seed

    classes = ISAID_CLASSES if args.dataset == "isaid" else CLASSES
    n_cls = len(classes)

    if not args.root:
        raise SystemExit("set --root or the LOVEDA_ROOT env var")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    _, _, train_ld, val_ld = build_loaders(
        args.root, args.crop, args.batch, args.workers,
        tuple(args.train_domains), tuple(args.val_domains),
        val_subset=args.val_subset, train_frac=args.train_frac,
        dataset=args.dataset, dedup=(args.eval_protocol == "once"),
        subset_seed=args.subset_seed, npy_root=args.npy_root,
        input_scale=args.input_scale, epoch_crop=args.epoch_crop)
    print(f"eval protocol: {args.eval_protocol}")
    if args.input_scale != 1:
        print(f"input scale {args.input_scale}: {args.crop // args.input_scale} px native "
              f"regions upscaled to {args.crop}; val scored at native resolution")

    model = build_model(args, n_cls)
    model = model.to(device)
    torch.cuda.reset_peak_memory_stats()
    total, trainable, pct = count_params(model)
    print(f"params: {total:,} total, {trainable:,} trainable ({pct:.4f}%)")

    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    lora_p = [p for n, p in named if "lora_" in n]
    bb_p = [p for n, p in named if n.startswith("backbone.") and "lora_" not in n]
    head_p = [p for n, p in named if not n.startswith("backbone.")]
    if args.lora_rank > 0 and not lora_p:
        raise SystemExit("--lora-rank set but no LoRA parameters are trainable")

    groups = [{"params": head_p, "lr": args.lr, "weight_decay": 1e-4}]
    if bb_p:
        groups.append({"params": bb_p, "lr": args.backbone_lr, "weight_decay": 0.05})
    if lora_p:
        groups.append({"params": lora_p,
                       "lr": args.lora_lr or args.lr / 10,
                       "weight_decay": 0.0})
    print("optimizer: " + " / ".join(
        f"{n} lr {g['lr']:g}" for n, g in
        zip(["head"] + (["backbone"] if bb_p else []) + (["lora"] if lora_p else []), groups)))
    opt = torch.optim.AdamW(groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=args.epochs * len(train_ld))
    crit = CEPlusLovasz(ignore_index=IGNORE_INDEX, weight=args.lovasz)
    if args.lovasz:
        print(f"loss: CE + {args.lovasz:g} * Lovasz-Softmax")
    best = 0.0

    for ep in range(args.epochs):
        model.train()
        t0, running = time.time(), 0.0
        for step, (img, msk) in enumerate(train_ld):
            img = img.to(device, non_blocking=True)
            msk = msk.to(device, non_blocking=True)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(img), msk)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()

        last = (ep + 1) == args.epochs
        if (ep + 1) % args.eval_every == 0 or last:
            res = evaluate(model, val_ld, device, n_cls)
            final_res = res
            print(f"ep {ep+1:02d}/{args.epochs}  "
                  f"loss {running/len(train_ld):.4f}  "
                  f"mIoU {res['miou']:.2f}  OA {res['oa']:.2f}  "
                  f"({time.time()-t0:.0f}s)")
            if res["miou"] > best:
                best = res["miou"]
                torch.save({"state": trainable_state(model),
                            "miou": best, "epoch": ep}, out / "best.pt")
        else:
            print(f"ep {ep+1:02d}/{args.epochs}  "
                  f"loss {running/len(train_ld):.4f}  "
                  f"({time.time()-t0:.0f}s)")

    # Final-epoch weights: the reported number is final mIoU, so these are the
    # weights any later rescoring must use.  Saved before best.pt is loaded.
    torch.save({"state": trainable_state(model),
                "miou": final_res["miou"], "epoch": args.epochs - 1}, out / "last.pt")

    print(f"\nbest mIoU {best:.2f}")
    ckpt = torch.load(out / "best.pt", weights_only=True)
    _missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"

    res = evaluate(model, val_ld, device, n_cls)
    print(f"per-class IoU (epoch {ckpt['epoch']+1}):")
    for name, iou in zip(classes, res["per_class"]):
        print(f"  {name:12s} {iou:5.2f}")

    import subprocess
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                      text=True, cwd=Path(__file__).parent).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"],
                                        text=True, cwd=Path(__file__).parent).strip()
        sha = sha + ("-dirty" if dirty else "")
    except Exception:
        sha = "unknown"

    (out / "results.json").write_text(json.dumps({
        "commit": sha,
        "peak_vram_gb": torch.cuda.max_memory_allocated() / 1e9,
        "best_miou": best,
        "best_epoch": ckpt["epoch"] + 1,
        "oa": res["oa"],
        "per_class": dict(zip(classes, res["per_class"])),
        "final_miou": final_res["miou"],
        "final_oa": final_res["oa"],
        "final_per_class": dict(zip(classes, final_res["per_class"])),
        "lora": {"rank": args.lora_rank, "alpha": args.lora_alpha,
                 "targets": args.lora_targets,
                 "lr": args.lora_lr or args.lr / 10} if args.lora_rank else None,
        "args": vars(args),
    }, indent=2))
    print(f"wrote {out / 'results.json'}")


if __name__ == "__main__":
    main()