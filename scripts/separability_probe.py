import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX, CLASSES
from lora_dino.model import DINOv2Seg, attach_lora


def token_labels(msk, grid, purity):
    """msk: (B,H,W) long. Returns (B,grid,grid) token labels, 255 where impure."""
    valid = msk != IGNORE_INDEX
    lab = msk.clone()
    lab[~valid] = 0
    oh = F.one_hot(lab, NUM_CLASSES).permute(0, 3, 1, 2).float()
    oh = oh * valid.unsqueeze(1).float()
    frac = F.adaptive_avg_pool2d(oh, grid)
    total = frac.sum(1)
    frac = frac / total.clamp_min(1e-6).unsqueeze(1)
    conf, arg = frac.max(1)
    arg[(conf < purity) | (total < 0.5)] = IGNORE_INDEX
    return arg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--run", type=str, default=None,
                    help="run dir with best.pt; omit to probe the frozen backbone")
    ap.add_argument("--domains", nargs="+", default=["Urban", "Rural"])
    ap.add_argument("--crop", type=int, default=518)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-class", type=int, default=12000,
                    help="tokens sampled per class")
    ap.add_argument("--purity", type=float, default=0.9,
                    help="min dominant-class fraction for a token to count")
    ap.add_argument("--max-tiles", type=int, default=1200)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    dev = "cuda"
    model = DINOv2Seg()
    tag = "frozen"
    if args.run:
        run = Path(args.run)
        cfg = json.loads((run / "results.json").read_text())["args"]
        if cfg.get("lora_rank", 0) > 0:
            attach_lora(model, rank=cfg["lora_rank"],
                        alpha=cfg.get("lora_alpha", 8.0),
                        targets=tuple(cfg.get("lora_targets", ["query", "value"])))
        ckpt = torch.load(run / "best.pt", weights_only=True)
        _missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
        assert not unexpected, f"unexpected keys: {unexpected[:5]}"
        tag = f"{run.name} (rank {cfg.get('lora_rank', 0)})"
    model = model.to(dev).eval()
    bb, n_skip = model.backbone, model.n_skip
    print(f"probing {tag} features, n_skip={n_skip}")

    ds = LoveDA(args.root, "Train", tuple(args.domains),
                crop=args.crop, train=False)
    if args.max_tiles < len(ds.index):
        stride = len(ds.index) // args.max_tiles
        ds.index = ds.index[::stride][:args.max_tiles]
    ld = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)
    print(f"{len(ds)} tiles, target {args.per_class} tokens/class, "
          f"purity >= {args.purity}")

    grid = args.crop // 14
    buf = {c: [] for c in range(NUM_CLASSES)}
    need = args.per_class

    with torch.no_grad():
        for img, msk in ld:
            if all(sum(len(x) for x in buf[c]) >= need for c in range(NUM_CLASSES)):
                break
            img = img.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = bb(pixel_values=img).last_hidden_state
            h = h[:, n_skip:, :].float()             # drop CLS + register tokens
            B, N, D = h.shape
            assert N == grid * grid, f"token count {N} != {grid}^2"
            tl = token_labels(msk.to(dev).long(), grid, args.purity).reshape(B, -1)
            for c in range(NUM_CLASSES):
                have = sum(len(x) for x in buf[c])
                if have >= need:
                    continue
                sel = h[tl == c]
                if sel.numel():
                    buf[c].append(sel[: need - have].cpu().numpy())

    X, y = [], []
    for c in range(NUM_CLASSES):
        f = np.concatenate(buf[c]) if buf[c] else np.zeros((0, 768), np.float32)
        print(f"  {CLASSES[c]:12s} {len(f):6d} tokens")
        X.append(f)
        y.append(np.full(len(f), c, np.int64))
    n = min(len(f) for f in X)
    assert n >= 500, f"only {n} tokens for the rarest class -- raise --max-tiles"
    print(f"balancing all classes to {n} tokens")

    rng = np.random.default_rng(0)
    X = np.concatenate([f[rng.choice(len(f), n, replace=False)] for f in X])
    y = np.concatenate([np.full(n, c, np.int64) for c in range(NUM_CLASSES)])

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import confusion_matrix, balanced_accuracy_score

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                          stratify=y, random_state=0)
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)

    clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    cm = confusion_matrix(yte, pred, labels=list(range(NUM_CLASSES)))
    print(f"\n7-way balanced accuracy on {tag} features: "
          f"{balanced_accuracy_score(yte, pred)*100:.2f}%  (chance 14.3%)")
    hdr = f"{'true/pred':>13}  " + "  ".join(f"{c[:5]:>5}" for c in CLASSES)
    print(hdr)
    for i, name in enumerate(CLASSES):
        row = cm[i] / max(cm[i].sum(), 1) * 100
        print(f"{name:>13}  " + "  ".join(f"{v:>5.1f}" for v in row))

    pairs = {}
    print("\npairwise binary accuracy (balanced, 50% = inseparable)")
    for a in range(NUM_CLASSES):
        for b in range(a + 1, NUM_CLASSES):
            m_tr, m_te = np.isin(ytr, [a, b]), np.isin(yte, [a, b])
            c2 = LogisticRegression(max_iter=2000, n_jobs=-1).fit(
                Xtr[m_tr], ytr[m_tr])
            acc = c2.score(Xte[m_te], yte[m_te]) * 100
            pairs[f"{CLASSES[a]}|{CLASSES[b]}"] = float(acc)
    for k, v in sorted(pairs.items(), key=lambda kv: kv[1])[:8]:
        print(f"  {k:28s} {v:6.2f}")

    out = Path(args.out) if args.out else Path(
        f"runs/separability_{'frozen' if not args.run else Path(args.run).name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"tag": tag, "n_per_class": int(n), "purity": args.purity,
         "balanced_acc": float(balanced_accuracy_score(yte, pred)),
         "confusion": cm.tolist(), "pairwise": pairs}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()