"""Rescore a saved checkpoint under both evaluation protocols.

    overlap  legacy: flush-edge tile overlaps are scored twice
    once     every val pixel is scored exactly once (overlap strip -> ignore)

The model is rebuilt with train_v2.build_model from the run's own
results.json args, so it is the same construction the run trained with.

Two things to read off the output:
  * the row for the run's own protocol (overlap for every run made before
    --eval-protocol existed) must reproduce the score stored in the
    checkpoint; if it doesn't, this eval path differs from training and
    nothing else here is comparable
  * once - overlap is the size of the protocol effect on these weights

    uv run python scripts/rescore.py --run runs/verify_dataset_arg
    uv run python scripts/rescore.py --run runs/<new run> --ckpt last
"""
import argparse
import json
from pathlib import Path

import torch

from lora_dino.data import CLASSES as LOVEDA_CLASSES
from lora_dino.isaid import CLASSES as ISAID_CLASSES
from lora_dino.train_v2 import build_loaders, build_model, evaluate

# Introduced together with the last-layer-by-default head (6e0fc32).  A run
# without them used an older head default, so its model can't be rebuilt
# from its args alone -- refuse instead of guessing.
REQUIRED = ("backbone", "head_layers", "lora_layers", "lora_targets",
            "lora_alpha", "lora_rank", "full_ft")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--root", default=None, help="override the run's --root")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    run = Path(args.run)
    res_json = json.loads((run / "results.json").read_text())
    a = argparse.Namespace(**res_json["args"])

    missing = [k for k in REQUIRED if not hasattr(a, k)]
    if missing:
        raise SystemExit(f"{run} predates {missing}; its model can't be rebuilt reliably")
    if not hasattr(a, "dataset"):
        a.dataset = "loveda"              # every run before --dataset was LoveDA
    # The protocol the stored score was computed under: runs from before
    # --eval-protocol existed all used the legacy overlap scoring.
    stored_proto = getattr(a, "eval_protocol", "overlap")
    root = args.root or a.root

    classes = ISAID_CLASSES if a.dataset == "isaid" else LOVEDA_CLASSES
    n_cls = len(classes)
    device = "cuda"
    torch.backends.cudnn.benchmark = True        # same backend flags as training
    torch.backends.cuda.matmul.allow_tf32 = True

    model = build_model(a, n_cls)
    ckpt = torch.load(run / f"{args.ckpt}.pt", weights_only=True)
    missing_k, unexpected = model.load_state_dict(ckpt["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    lost = trainable & set(missing_k)
    assert not lost, f"trainable params missing from checkpoint: {sorted(lost)[:5]}"
    model = model.to(device)

    stored = float(ckpt["miou"])
    print(f"\n{run.name}/{args.ckpt}.pt  epoch {ckpt['epoch'] + 1}  "
          f"stored mIoU {stored:.2f}  (results.json: best {res_json['best_miou']:.2f} "
          f"@ ep {res_json['best_epoch']}, final {res_json['final_miou']:.2f})")

    rows = {}
    for proto in ("overlap", "once"):
        _, val_ds, _, val_ld = build_loaders(
            root, a.crop, a.batch, args.workers,
            tuple(a.train_domains), tuple(a.val_domains),
            val_subset=a.val_subset, dataset=a.dataset, dedup=(proto == "once"))
        r = evaluate(model, val_ld, device, n_cls)
        rows[proto] = {"miou": float(r["miou"]), "oa": float(r["oa"]),
                       "per_class": dict(zip(classes, map(float, r["per_class"])))}
        print(f"  {proto:8s} mIoU {r['miou']:.2f}  OA {r['oa']:.2f}")

    ok = abs(rows[stored_proto]["miou"] - stored) < 0.05
    print(f"\n{stored_proto} (the run's own protocol) reproduces stored score: "
          f"{'YES' if ok else 'NO -- stop here'} "
          f"({rows[stored_proto]['miou']:.3f} vs {stored:.3f})")
    d = rows["once"]["miou"] - rows["overlap"]["miou"]
    print(f"protocol effect (once - overlap): mIoU {d:+.3f}  "
          f"OA {rows['once']['oa'] - rows['overlap']['oa']:+.3f}")

    print(f"\n{'class':<20} {'overlap':>8} {'once':>8} {'diff':>7}")
    for c in classes:
        o, n = rows["overlap"]["per_class"][c], rows["once"]["per_class"][c]
        print(f"{c:<20} {o:>8.2f} {n:>8.2f} {n - o:>+7.2f}")

    outp = run / f"rescore_{args.ckpt}.json"
    outp.write_text(json.dumps({"ckpt": args.ckpt, "epoch": ckpt["epoch"] + 1,
                                "stored_miou": stored, **rows}, indent=2))
    print(f"\nwrote {outp}")


if __name__ == "__main__":
    main()