"""Linear separability of backbone token features (protocol 2).

Fits a logistic-regression probe on single-class ("pure") tokens and reports
7-way balanced accuracy plus the hardest class pairs.  High accuracy means the
class information is already present in the features, so a low mIoU is not a
feature problem.

Changes from the legacy version, each for a stated reason:
  * tokens come from the Val split by default -- the adapters were trained on
    the Train images, so probing Train features measures fit, not
    generalisation (a frozen-vs-LoRA comparison on Train would favour LoRA)
  * the probe's own train/test split is by IMAGE, not by token -- neighbouring
    tokens of one image are near-duplicates, and splitting them across
    train/test inflates accuracy
  * val overlap strips are set to ignore (dedup_overlap), so the two tiles of
    one image never contribute the same pixels twice
  * every tile of the split is visited and at most --per-tile tokens per class
    are taken from each one, so each class is drawn from hundreds of images
    (the legacy fill-the-quota-then-stop sampling drew each class from the
    first few dozen images); the choice depends only on the labels, so every
    model is probed on exactly the same tokens
  * the checkpoint is last.pt (final epoch, the reported number), and the
    model is rebuilt with train_v2.build_model from the run's recorded args

    uv run python scripts/separability_probe.py --root <loveda>                       # frozen
    uv run python scripts/separability_probe.py --root <loveda> --run runs/p2_lora_r8_s0
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX, CLASSES
from lora_dino.model import DINOv2Seg
from lora_dino.train_v2 import build_model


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


def load_run(run_dir, ckpt_name):
    """Rebuild a run's model exactly as it was trained, then load its weights."""
    run = Path(run_dir)
    cfg = json.loads((run / "results.json").read_text())["args"]
    model = build_model(argparse.Namespace(**cfg), NUM_CLASSES)
    ckpt = torch.load(run / f"{ckpt_name}.pt", weights_only=True)
    missing, unexpected = model.load_state_dict(ckpt["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    lost = trainable & set(missing)
    assert not lost, f"trainable params missing from checkpoint: {sorted(lost)[:5]}"
    tag = (f"{run.name}/{ckpt_name}.pt (rank {cfg.get('lora_rank', 0)}, "
           f"epoch {ckpt['epoch'] + 1})")
    return model, tag


def fit_probe(X, y, groups, test_frac, seed=0):
    """Logistic-regression probe with an image-level train/test split.

    X: (n, D) features, y: (n,) labels, groups: (n,) image id of each token.
    No image contributes tokens to both sides of the split.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.preprocessing import StandardScaler

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_frac,
                                    random_state=seed).split(X, y, groups))
    assert not set(groups[tr]) & set(groups[te]), "image leaked across split"
    te_counts = np.bincount(y[te], minlength=NUM_CLASSES)
    assert te_counts.min() > 0, f"a class has no test tokens: {te_counts}"

    sc = StandardScaler().fit(X[tr])
    Xtr, Xte, ytr, yte = sc.transform(X[tr]), sc.transform(X[te]), y[tr], y[te]
    clf = LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1).fit(Xtr, ytr)
    pred = clf.predict(Xte)

    pairs = {}
    for a in range(NUM_CLASSES):
        for b in range(a + 1, NUM_CLASSES):
            m_tr, m_te = np.isin(ytr, [a, b]), np.isin(yte, [a, b])
            c2 = LogisticRegression(max_iter=2000, n_jobs=-1).fit(Xtr[m_tr], ytr[m_tr])
            # balanced: the image-level split leaves the two classes unequal in test
            pairs[f"{CLASSES[a]}|{CLASSES[b]}"] = float(
                balanced_accuracy_score(yte[m_te], c2.predict(Xte[m_te])) * 100)

    return {"balanced_acc": float(balanced_accuracy_score(yte, pred)),
            "confusion": confusion_matrix(yte, pred, labels=list(range(NUM_CLASSES))).tolist(),
            "pairwise": pairs,
            "n_train_images": int(len(np.unique(groups[tr]))),
            "n_test_images": int(len(np.unique(groups[te]))),
            "n_train_tokens": int(len(tr)),
            "test_tokens_per_class": te_counts.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True)
    ap.add_argument("--run", type=str, default=None,
                    help="run dir; omit to probe the frozen backbone")
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--split", default="Val", choices=["Val", "Train"],
                    help="LoveDA split the tokens come from (Val is held out "
                         "from adapter training)")
    ap.add_argument("--domains", nargs="+", default=["Urban", "Rural"])
    ap.add_argument("--crop", type=int, default=518)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-class", type=int, default=12000,
                    help="max tokens per class after balancing")
    ap.add_argument("--per-tile", type=int, default=8,
                    help="max tokens per class taken from any one tile, so "
                         "every class draws from as many images as possible")
    ap.add_argument("--purity", type=float, default=0.9,
                    help="min dominant-class fraction for a token to count")
    ap.add_argument("--max-tiles", type=int, default=0,
                    help="0 = every tile of the split")
    ap.add_argument("--test-frac", type=float, default=0.3,
                    help="fraction of IMAGES held out to test the probe")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    dev = "cuda"
    if args.run:
        model, tag = load_run(args.run, args.ckpt)
    else:
        model, tag = DINOv2Seg(), "frozen backbone"
    model = model.to(dev).eval()
    bb, n_skip = model.backbone, model.n_skip
    print(f"probing {tag} features, n_skip={n_skip}")

    ds = LoveDA(args.root, args.split, tuple(args.domains),
                crop=args.crop, train=False, dedup_overlap=True)
    if 0 < args.max_tiles < len(ds.index):
        stride = len(ds.index) // args.max_tiles
        ds.index = ds.index[::stride][:args.max_tiles]
    ld = DataLoader(ds, batch_size=args.batch, shuffle=False,
                    num_workers=args.workers, pin_memory=True)
    print(f"{args.split}: {len(ds)} tiles from {len({i for i, _ in ds.index})} images, "
          f"<= {args.per_tile} tokens/class/tile, purity >= {args.purity}")

    grid = args.crop // 14
    buf = {c: [] for c in range(NUM_CLASSES)}       # token features per class
    gbuf = {c: [] for c in range(NUM_CLASSES)}      # image id of each token
    k = 0                                           # position in ds.index

    # Every tile is visited.  Within a tile, tokens are taken in a random order
    # seeded by the tile's position, so the choice depends only on the labels:
    # every model (frozen or LoRA) is probed on exactly the same tokens.
    with torch.no_grad():
        for img, msk in ld:
            B = img.shape[0]
            tiles = range(k, k + B)
            k += B
            img = img.to(dev, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = bb(pixel_values=img).last_hidden_state
            h = h[:, n_skip:, :].float().cpu()      # drop CLS + register tokens
            _, N, D = h.shape
            assert N == grid * grid, f"token count {N} != {grid}^2"
            tl = token_labels(msk.long(), grid, args.purity).reshape(B, -1)
            for b, t in enumerate(tiles):
                order = torch.randperm(N, generator=torch.Generator().manual_seed(t))
                lab = tl[b, order]
                for c in range(NUM_CLASSES):
                    pos = order[lab == c][: args.per_tile]
                    if len(pos):
                        buf[c].append(h[b, pos].half().numpy())
                        gbuf[c].append(np.full(len(pos), ds.index[t][0], np.int64))

    X, y, g = [], [], []
    for c in range(NUM_CLASSES):
        f = np.concatenate(buf[c]) if buf[c] else np.zeros((0, bb.config.hidden_size), np.float32)
        gg = np.concatenate(gbuf[c]) if gbuf[c] else np.zeros(0, np.int64)
        print(f"  {CLASSES[c]:12s} {len(f):7d} tokens available from {len(np.unique(gg)):4d} images")
        X.append(f)
        g.append(gg)
    n = min(min(len(f) for f in X), args.per_class)
    assert n >= 500, f"only {n} tokens for the rarest class -- raise --per-tile"
    print(f"balancing all classes to {n} tokens")

    rng = np.random.default_rng(0)
    pick = [rng.choice(len(f), n, replace=False) for f in X]
    X = np.concatenate([f[p] for f, p in zip(X, pick)]).astype(np.float32)
    g = np.concatenate([gg[p] for gg, p in zip(g, pick)])
    y = np.concatenate([np.full(n, c, np.int64) for c in range(NUM_CLASSES)])

    res = fit_probe(X, y, g, args.test_frac)
    print(f"\nprobe split by image: {res['n_train_images']} train / "
          f"{res['n_test_images']} test images; test tokens per class "
          f"{res['test_tokens_per_class']}")
    print(f"7-way balanced accuracy on {tag} features: "
          f"{res['balanced_acc'] * 100:.2f}%  (chance 14.3%)")
    cm = np.array(res["confusion"])
    print(f"{'true/pred':>13}  " + "  ".join(f"{c[:5]:>5}" for c in CLASSES))
    for i, name in enumerate(CLASSES):
        row = cm[i] / max(cm[i].sum(), 1) * 100
        print(f"{name:>13}  " + "  ".join(f"{v:>5.1f}" for v in row))
    print("\nhardest pairs (balanced binary accuracy, 50% = inseparable)")
    for kk, v in sorted(res["pairwise"].items(), key=lambda kv: kv[1])[:8]:
        print(f"  {kk:28s} {v:6.2f}")

    if args.out:
        out = Path(args.out)
    elif args.run:
        out = Path(args.run) / f"separability_{args.split}_{args.ckpt}.json"
    else:
        out = Path(f"runs/p2_separability_frozen_{args.split}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"tag": tag, "split": args.split, "ckpt": args.ckpt,
                               "n_per_class": int(n), "purity": args.purity,
                               "per_tile": args.per_tile, "max_tiles": args.max_tiles,
                               "images_per_class": [int(len(np.unique(gg))) for gg in
                                                    [g[y == c] for c in range(NUM_CLASSES)]],
                               **res}, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()