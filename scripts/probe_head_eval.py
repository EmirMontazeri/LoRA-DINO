"""Transplant probe-fitted linear heads into DINOv2Seg and evaluate mIoU.

Asks whether the trained linear head already extracts what is linearly
available in the features.  Heads are fitted convexly (logistic regression)
on Train-split tokens and evaluated densely on Val, dropping the separability
probe's simplifications one at a time:

  A  balanced classes, pure tokens      <- the separability probe's setting
  B  natural priors,  pure tokens       <- drops class balancing
  C  natural priors,  all tokens        <- drops purity filtering too

Head C is the closest possible linear readout to the trained head, fitted
convexly to convergence.  If C lands near the trained head's mIoU, the linear
readout is already at its optimum and the ceiling is structural.

Protocol-2 version: last.pt (final epoch) rebuilt with train_v2.build_model;
Val scored once per pixel (dedup_overlap); tokens sampled from every Train
tile; the reference row must reproduce the run's own final mIoU.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX, CLASSES
from lora_dino.metrics import ConfusionMatrix
from lora_dino.train_v2 import build_model


def token_stats(msk, grid):
    """msk: (B,H,W) long.  Returns (label, purity, coverage), each (B,grid,grid).

    label    = majority non-ignore class in the token's pixel block
    purity   = that class's share of the token's non-ignore pixels
    coverage = fraction of the token's pixels that are not ignore
    """
    valid = msk != IGNORE_INDEX
    lab = msk.clone()
    lab[~valid] = 0
    oh = F.one_hot(lab, NUM_CLASSES).permute(0, 3, 1, 2).float()
    oh = oh * valid.unsqueeze(1).float()
    frac = F.adaptive_avg_pool2d(oh, grid)
    cover = frac.sum(1)
    frac = frac / cover.clamp_min(1e-6).unsqueeze(1)
    purity, label = frac.max(1)
    return label, purity, cover


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    cm = ConfusionMatrix(NUM_CLASSES, device=device)
    for img, msk in loader:
        img = img.to(device, non_blocking=True)
        msk = msk.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(img)
        cm.update(logits.argmax(1), msk)
    return cm.compute()


def set_head(model, W, b):
    """Install a (C, D) weight matrix and (C,) bias into model.head."""
    with torch.no_grad():
        model.head.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
        model.head.bias.copy_(torch.as_tensor(b, dtype=torch.float32))


def fold_scaler(clf, sc):
    """Fold a StandardScaler into the logistic-regression weights.

    z = (x - mean) / scale  and  logit = coef @ z + intercept
    so  logit = (coef / scale) @ x + (intercept - (coef / scale) @ mean)
    """
    W = clf.coef_ / sc.scale_
    b = clf.intercept_ - W @ sc.mean_
    if W.shape[0] == 1:                       # sklearn binary fallback guard
        raise RuntimeError("binary fit -- expected one row per class")
    return W, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=str, required=True,
                    help="run dir with last.pt / best.pt and results.json")
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=120000,
                    help="total training tokens to sample")
    ap.add_argument("--purity", type=float, default=0.9)
    ap.add_argument("--max-tiles", type=int, default=0,
                    help="0 = every Train tile")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    dev = "cuda"
    run = Path(args.run)
    cfg = json.loads((run / "results.json").read_text())["args"]
    crop = cfg.get("crop", 518)
    train_domains = tuple(cfg.get("train_domains", ["Urban", "Rural"]))
    val_domains = tuple(cfg.get("val_domains", ["Urban", "Rural"]))

    model = build_model(argparse.Namespace(**cfg), NUM_CLASSES)
    ckpt = torch.load(run / f"{args.ckpt}.pt", weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    lost = trainable & set(missing)
    assert not lost, f"trainable params missing from checkpoint: {sorted(lost)[:5]}"
    # The fitted heads are trained on last_hidden_state (= layernorm of the
    # final layer); that is only the head's input for a last-layer-only head.
    n_layers = model.backbone.config.num_hidden_layers
    assert model.layers == (n_layers,), \
        f"head reads layers {model.layers}; this script supports last-layer heads only"
    model = model.to(dev).eval()
    print(f"loaded {run.name}/{args.ckpt}.pt: rank {cfg.get('lora_rank', 0)}, "
          f"epoch {ckpt['epoch']+1}, stored mIoU {ckpt['miou']:.2f}")

    val_ds = LoveDA(args.root, "Val", val_domains, crop=crop, train=False,
                    dedup_overlap=True)                       # protocol 2
    val_ld = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                        num_workers=args.workers, pin_memory=True)

    # --- reference: the trained head, must reproduce the reported number ----
    W0 = model.head.weight.detach().clone()
    b0 = model.head.bias.detach().clone()
    print("\nevaluating trained head (reference)...")
    ref = evaluate(model, val_ld, dev)
    print(f"  mIoU {ref['miou']:.2f}  OA {ref['oa']:.2f}")
    stored = float(ckpt["miou"])
    ok = abs(ref["miou"] - stored) < 0.05
    print(f"  reproduces the checkpoint's stored mIoU {stored:.2f}: "
          f"{'YES' if ok else 'NO -- this eval path differs from training; stop'}")
    if not ok:
        raise SystemExit(1)

    # --- collect training tokens -------------------------------------------
    grid = crop // 14
    tr_ds = LoveDA(args.root, "Train", train_domains, crop=crop, train=False,
                   dedup_overlap=True)       # no token taken twice from one image
    if 0 < args.max_tiles < len(tr_ds.index):
        stride = len(tr_ds.index) // args.max_tiles
        tr_ds.index = tr_ds.index[::stride][:args.max_tiles]
    tr_ld = DataLoader(tr_ds, batch_size=args.batch, shuffle=False,
                       num_workers=args.workers, pin_memory=True)

    keep_p = min(1.0, args.tokens / max(len(tr_ds) * grid * grid, 1))
    print(f"\nsampling ~{args.tokens} tokens from {len(tr_ds)} tiles "
          f"(keep {keep_p*100:.1f}% per tile)")

    rng = np.random.default_rng(0)
    Xs, ys, ps = [], [], []
    with torch.no_grad():
        for img, msk in tr_ld:
            img = img.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.backbone(pixel_values=img).last_hidden_state
            h = h[:, model.n_skip:, :].float()
            B, N, D = h.shape
            assert N == grid * grid, f"token count {N} != {grid}^2"
            lab, pur, cov = token_stats(msk.to(dev).long(), grid)
            lab = lab.reshape(B, -1)
            pur = pur.reshape(B, -1)
            cov = cov.reshape(B, -1)
            ok = (cov >= 0.5).reshape(-1)
            sel = torch.from_numpy(
                rng.random(B * N) < keep_p).to(dev) & ok
            if not sel.any():
                continue
            Xs.append(h.reshape(-1, D)[sel].half().cpu().numpy())
            ys.append(lab.reshape(-1)[sel].cpu().numpy().astype(np.int64))
            ps.append(pur.reshape(-1)[sel].float().cpu().numpy())

    X = np.concatenate(Xs).astype(np.float32)
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    del Xs, ys, ps
    print(f"collected {len(X)} tokens, {X.nbytes/1e6:.0f} MB")
    share = np.bincount(y, minlength=NUM_CLASSES) / len(y) * 100
    print("natural token priors: " +
          "  ".join(f"{c[:5]}={v:.1f}" for c, v in zip(CLASSES, share)))
    pure = p >= args.purity
    print(f"pure tokens (purity >= {args.purity}): "
          f"{pure.sum()} ({pure.mean()*100:.1f}%)")

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def fit(mask, balance, name):
        Xi, yi = X[mask], y[mask]
        if balance:
            n = np.bincount(yi, minlength=NUM_CLASSES).min()
            idx = np.concatenate([rng.choice(np.where(yi == c)[0], n,
                                             replace=False)
                                  for c in range(NUM_CLASSES)])
            Xi, yi = Xi[idx], yi[idx]
        sc = StandardScaler().fit(Xi)
        clf = LogisticRegression(max_iter=2000, n_jobs=-1).fit(
            sc.transform(Xi), yi)
        print(f"  {name}: fitted on {len(Xi)} tokens, "
              f"train acc {clf.score(sc.transform(Xi), yi)*100:.2f}%")
        return fold_scaler(clf, sc)

    all_mask = np.ones(len(X), bool)
    print("\nfitting heads...")
    heads = {
        "A balanced + pure": fit(pure, True, "A"),
        "B natural + pure": fit(pure, False, "B"),
        "C natural + all": fit(all_mask, False, "C"),
    }

    # --- evaluate each transplanted head -----------------------------------
    rows = [{"head": "trained (reference)", "miou": ref["miou"], "oa": ref["oa"],
             "per_class": dict(zip(CLASSES, list(ref["per_class"])))}]
    for name, (W, b) in heads.items():
        set_head(model, W, b)
        print(f"\nevaluating head {name}...")
        r = evaluate(model, val_ld, dev)
        print(f"  mIoU {r['miou']:.2f}  OA {r['oa']:.2f}")
        rows.append({"head": name, "miou": r["miou"], "oa": r["oa"],
                     "per_class": dict(zip(CLASSES, list(r["per_class"])))})
    set_head(model, W0.cpu().numpy(), b0.cpu().numpy())

    hdr = (f"{'head':>21} {'mIoU':>7} {'OA':>7}  " +
           "  ".join(f"{c[:5]:>5}" for c in CLASSES))
    print("\n" + hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['head']:>21} {r['miou']:>7.2f} {r['oa']:>7.2f}  " +
              "  ".join(f"{r['per_class'][c]:>5.1f}" for c in CLASSES))

    out = Path(args.out) if args.out else run / "probe_head_eval.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"run": run.name, "ckpt": args.ckpt,
                               "train_tiles": len(tr_ds), "purity": args.purity,
                               "n_tokens": int(len(X)), "rows": rows},
                              indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()