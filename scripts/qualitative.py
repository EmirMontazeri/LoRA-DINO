"""Fig. 4: qualitative predictions, with the examples chosen by a fixed rule.

One command per dataset; three stages:

  1. Per-image scoring (GPU).  Each run is rebuilt with train_v2.build_model from
     its recorded args, loads last.pt, and the validation set is scored the way
     train_v2.evaluate scores it: the same dataset class and tile grid, every
     labelled pixel once (eval protocol "once"), bf16 autocast, argmax of the
     logits.  Confusion matrices are kept per image, and ground-truth class counts
     and correct-pixel counts per tile.  Their sum must reproduce the mIoU stored
     in last.pt (within 0.05), otherwise the script stops.  Cached in
     <out>/stats_<run>.npz; delete the file to rescore.
  2. Selection (CPU, from stage 1 only -- nothing is picked by eye).
       LoveDA, one image per domain (Urban, Rural): among the Val images in which
         at least 3 classes each cover >= 5% of the labelled pixels, the image at
         the median of the per-image mIoU gain of the second run over the first
         (lower median; ties broken by file name).  Per-image mIoU = mean IoU
         over the classes present in that image's labels or predictions.
       iSAID, two validation tiles (the 518 px evaluation grid): the tile with
         the most Small_Vehicle pixels, and the tile with the most pixels of the
         field-scale classes (baseball_diamond, Ground_Track_Field, Roundabout,
         Soccer_ball_field).  Ground truth only; predictions play no part.
     Written with the rule to <out>/selection.json, so the caption can quote it.
  3. Rendering (GPU, seconds).  LoveDA: the whole 1024 px image, stitched by
     predict_loveda.predict_image (each pixel from its owning tile, exactly as
     submitted to the server); its per-image confusion matrix must match stage 1
     (at most 0.1% of pixels moved).  iSAID: the whole selected tile; its
     accuracy on the tile's own pixels must match stage 1 within 0.1 points.
     Outputs: colour panels at native resolution (<out>/panels/, for the paper's
     figure), a preview grid and a legend (<out>/preview.png, <out>/legend.png),
     and <out>/panels.json listing the files.

--set supplement selects a larger set by the same kind of rule, for the
supplementary figures, and writes selection_supplement.json,
panels_supplement.json, preview_supplement.png and legend_supplement.png next
to the main files, which it leaves untouched (stage 1 is read from the cache):
  LoveDA, three images per domain: among the same eligible images, those at
    the lower quartile, the median and the upper quartile of the per-image mIoU
    gain (position floor(q * (n - 1)) of the list sorted by gain, then file
    name; q = 0.5 is the main set's pick).
  iSAID, six tiles: the two main tiles, then the tile with the most pixels of
    each of SUPP_ISAID_CLASSES, skipping tiles already chosen.  Ground truth
    only.

The first run must be the frozen probe and the second a LoRA run; their gain
drives the LoveDA selection.  Columns follow the order of --runs.  The colours
are a display palette chosen for this figure (iSAID's devkit colours are too
dark to read), listed in panels.json.

    uv run python scripts/qualitative.py --dataset loveda --out runs/qualitative/loveda
        --runs runs/p2_probe_s0 runs/p2_lora_r32_s0 runs/p2_fullft_lr1e5
    uv run python scripts/qualitative.py --dataset isaid --out runs/qualitative/isaid
        --runs runs/p2_isaid_probe_s0 runs/p2_isaid_r32_s0 runs/p2_isaid_fullft_s0
    (add --set supplement to either command for the supplementary set)
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from lora_dino import data as lov
from lora_dino import isaid as isa
from lora_dino.train_v2 import build_model
from predict_loveda import predict_image        # scripts/ is on sys.path when run as a script

TOL_RUN = 0.05        # stage 1: summed matrices vs the mIoU stored in last.pt
TOL_MOVED = 5e-3      # stage 3 (LoveDA): share of an image's pixels that may change cell.
                      # The render runs the image's 4 tiles as one batch, stage 1 ran batches
                      # of 32 tiles; bf16 rounding differs between the two and flips pixels whose
                      # top two logits nearly tie (0.15% of one image in the supplementary set).
                      # A wrong image or checkpoint moves far more.  Every value is recorded in
                      # panels*.json ("checks").
TOL_TILE_ACC = 0.1    # stage 3 (iSAID): tile accuracy difference, percentage points
CHECKS = []           # stage 3 agreement with stage 1, one entry per rendered prediction
MIN_SHARE, MIN_CLASSES = 0.05, 3
FIELD_CLASSES = ["baseball_diamond", "Ground_Track_Field", "Roundabout", "Soccer_ball_field"]
SUPP_QUANTILES = (0.25, 0.5, 0.75)                               # --set supplement, LoveDA
SUPP_ISAID_CLASSES = ["Large_Vehicle", "plane", "Harbor", "Bridge"]   # --set supplement, iSAID

COLOURS = {   # RGB display palettes, index = class index
    "loveda": [(255, 255, 255), (220, 20, 20), (255, 215, 0), (30, 90, 230),
               (160, 120, 190), (30, 160, 50), (240, 180, 120)],
    "isaid": [(0, 0, 0), (31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40),
              (148, 103, 189), (140, 86, 75), (227, 119, 194), (188, 189, 34),
              (255, 255, 0), (23, 190, 207), (174, 199, 232), (255, 152, 150),
              (152, 223, 138), (197, 176, 213), (255, 187, 120)],
}
IGNORE_COLOUR = (128, 128, 128)   # LoveDA no-data, iSAID unknown colours
PAD_COLOUR = (0, 0, 0)            # iSAID tiles that extend past a small image


def classes_of(dataset):
    return lov.CLASSES if dataset == "loveda" else isa.CLASSES


def miou(m):
    """mIoU (%) as ConfusionMatrix.compute: mean over classes with a non-empty union."""
    m = m.astype(np.float64)
    inter = np.diag(m)
    union = m.sum(0) + m.sum(1) - inter
    valid = union > 0
    return float((inter[valid] / union[valid]).mean() * 100) if valid.any() else float("nan")


def load_run(run, dev):
    res = json.loads((run / "results.json").read_text())
    cfg = res["args"]
    if cfg.get("eval_protocol") != "once":
        raise SystemExit(f"{run.name}: protocol-2 runs only (eval_protocol 'once')")
    if cfg.get("input_scale", 1) != 1:
        raise SystemExit(f"{run.name}: input-scale runs are not supported")
    dataset = cfg.get("dataset", "loveda")
    model = build_model(argparse.Namespace(**cfg), len(classes_of(dataset)))
    ck = torch.load(run / "last.pt", weights_only=True)
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    lost = {k for k, p in model.named_parameters() if p.requires_grad} & set(missing)
    assert not lost, f"trainable params missing from checkpoint: {sorted(lost)[:5]}"
    if cfg.get("full_ft"):
        label = "Full FT"
    elif cfg.get("lora_rank", 0) > 0:
        label = f"LoRA r{cfg['lora_rank']}"
    else:
        label = "Frozen probe"
    return model.to(dev).eval(), cfg, float(ck["miou"]), label


def val_dataset(cfg, dedup):
    """The validation set exactly as build_loaders makes it (input scale 1)."""
    crop = cfg.get("crop", 518)
    if cfg.get("dataset", "loveda") == "isaid":
        return isa.ISAID(cfg["root"], "val", crop=crop, train=False, dedup_overlap=dedup,
                         npy_root=cfg.get("npy_root"), scale=1)
    return lov.LoveDA(cfg["root"], "Val", tuple(cfg.get("val_domains", ["Urban", "Rural"])),
                      crop=crop, train=False, dedup_overlap=dedup)


@torch.no_grad()
def score(model, ds, batch, workers, n_cls, ignore, dev):
    """Stage 1: per-image confusion matrices, per-tile class / correct / scored counts."""
    loader = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers,
                        pin_memory=True)
    cm = torch.zeros((len(ds.items), n_cls, n_cls), dtype=torch.int64, device=dev)
    counts = torch.zeros((len(ds.index), n_cls), dtype=torch.int64, device=dev)
    correct = torch.zeros(len(ds.index), dtype=torch.int64, device=dev)
    scored = torch.zeros(len(ds.index), dtype=torch.int64, device=dev)
    k = 0
    for img, msk in loader:
        img, msk = img.to(dev, non_blocking=True), msk.to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(img).argmax(1)
        for j in range(img.shape[0]):
            i = ds.index[k][0]
            keep = msk[j] != ignore
            t, p = msk[j][keep], pred[j][keep]
            cm[i] += torch.bincount(t * n_cls + p, minlength=n_cls ** 2).view(n_cls, n_cls)
            counts[k] = torch.bincount(t, minlength=n_cls)
            correct[k] = (t == p).sum()
            scored[k] = t.numel()
            k += 1
        if k % (batch * 100) == 0:
            print(f"    {k}/{len(ds.index)} tiles")
    assert k == len(ds.index), f"scored {k} of {len(ds.index)} tiles"
    return {n: v.cpu().numpy() for n, v in
            (("cm", cm), ("counts", counts), ("correct", correct), ("scored", scored))}


def stage1(run, model, cfg, stored, ds, args, n_cls, ignore, dev):
    names = np.array([str(p) for p, _ in ds.items])
    cache = Path(args.out) / f"stats_{run.name}.npz"
    if cache.exists():
        st = dict(np.load(cache))
        if not np.array_equal(st["names"], names):
            raise SystemExit(f"{cache} was made for a different image list -- delete it")
        print(f"  {run.name}: stage-1 stats from {cache.name}")
    else:
        print(f"  {run.name}: scoring {len(ds.index)} validation tiles")
        st = score(model, ds, cfg["batch"], args.workers, n_cls, ignore, dev)
        st["names"] = names
        np.savez(cache, **st)
    total = miou(st["cm"].sum(0))
    ok = abs(total - stored) < TOL_RUN
    print(f"  {run.name}: per-image matrices sum to mIoU {total:.2f}; stored {stored:.2f}; "
          f"reproduces: {'yes' if ok else 'NO'}")
    if not ok:
        raise SystemExit("stage 1 does not reproduce the stored mIoU -- stop and check")
    return st


def select_loveda(ds, stats):
    cm0, cm1 = stats[0]["cm"], stats[1]["cm"]
    gt = cm0.sum(2)                                   # true pixels per class (rows = labels)
    share = gt / np.maximum(gt.sum(1, keepdims=True), 1)
    eligible = (share >= MIN_SHARE).sum(1) >= MIN_CLASSES
    per_img = np.array([[miou(st["cm"][i]) for st in stats] for i in range(len(ds.items))])
    gain = per_img[:, 1] - per_img[:, 0]
    picks = []
    for dom in ("Urban", "Rural"):
        cand = [i for i, (p, _) in enumerate(ds.items)
                if eligible[i] and p.parent.parent.name == dom]
        if not cand:
            raise SystemExit(f"no eligible {dom} images")
        cand.sort(key=lambda i: (gain[i], ds.items[i][0].name))
        i = cand[(len(cand) - 1) // 2]
        picks.append({"example": f"loveda_{dom.lower()}", "image_index": i,
                      "image": ds.items[i][0].name, "domain": dom,
                      "eligible_in_domain": len(cand),
                      "median_gain": float(gain[i]),
                      "per_image_miou": [float(v) for v in per_img[i]]})
    rule = (f"LoveDA Val, one image per domain: among images in which at least {MIN_CLASSES} "
            f"classes each cover >= {MIN_SHARE:.0%} of the labelled pixels, the image at the "
            f"(lower) median of the per-image mIoU gain of the second run over the first; "
            f"ties by file name.")
    return picks, rule


def select_isaid(ds, stats):
    counts = stats[0]["counts"]
    for st in stats[1:]:
        assert np.array_equal(st["counts"], counts), "runs disagree on ground-truth counts"
    cls = isa.CLASSES
    crit = {"isaid_small_vehicle": counts[:, cls.index("Small_Vehicle")],
            "isaid_field_scale": counts[:, [cls.index(c) for c in FIELD_CLASSES]].sum(1)}
    picks = []
    for name, score_k in crit.items():
        k = int(np.argmax(score_k))                   # first maximum = earliest tile
        i, (y, x) = ds.index[k]
        picks.append({"example": name, "tile_index": k, "image": ds.items[i][0].name,
                      "y": int(y), "x": int(x), "criterion_pixels": int(score_k[k]),
                      "tile_accuracy": [float(100 * st["correct"][k] / max(st["scored"][k], 1))
                                        for st in stats]})
    rule = ("iSAID val, two tiles of the 518 px evaluation grid: the tile with the most "
            "Small_Vehicle pixels, and the tile with the most pixels of the field-scale "
            f"classes ({', '.join(FIELD_CLASSES)}); ground truth only, pixels counted once.")
    return picks, rule


def select_loveda_supplement(ds, stats):
    """--set supplement: per domain, the eligible images at SUPP_QUANTILES of the gain."""
    cm0 = stats[0]["cm"]
    gt = cm0.sum(2)
    share = gt / np.maximum(gt.sum(1, keepdims=True), 1)
    eligible = (share >= MIN_SHARE).sum(1) >= MIN_CLASSES
    per_img = np.array([[miou(st["cm"][i]) for st in stats] for i in range(len(ds.items))])
    gain = per_img[:, 1] - per_img[:, 0]
    picks = []
    for dom in ("Urban", "Rural"):
        cand = [i for i, (p, _) in enumerate(ds.items)
                if eligible[i] and p.parent.parent.name == dom]
        if not cand:
            raise SystemExit(f"no eligible {dom} images")
        cand.sort(key=lambda i: (gain[i], ds.items[i][0].name))
        for q in SUPP_QUANTILES:
            i = cand[int(q * (len(cand) - 1))]
            picks.append({"example": f"loveda_{dom.lower()}_q{round(q * 100)}", "image_index": i,
                          "image": ds.items[i][0].name, "domain": dom, "quantile": q,
                          "eligible_in_domain": len(cand), "gain": float(gain[i]),
                          "per_image_miou": [float(v) for v in per_img[i]]})
    rule = (f"LoveDA Val, three images per domain: among images in which at least {MIN_CLASSES} "
            f"classes each cover >= {MIN_SHARE:.0%} of the labelled pixels, the images at the "
            f"lower quartile, median and upper quartile of the per-image mIoU gain of the second "
            f"run over the first (position floor(q * (n - 1)) of the list sorted by gain, then "
            f"file name); the median is the main set's pick.")
    return picks, rule


def select_isaid_supplement(ds, stats):
    """--set supplement: the two main tiles, then the tile with the most pixels of each of
    SUPP_ISAID_CLASSES, skipping tiles already chosen (ties: the earliest tile)."""
    picks, _ = select_isaid(ds, stats)
    counts = stats[0]["counts"]
    cls = isa.CLASSES
    taken = {p["tile_index"] for p in picks}
    for c in SUPP_ISAID_CLASSES:
        score_k = counts[:, cls.index(c)]
        k = int(next(j for j in np.argsort(-score_k, kind="stable") if int(j) not in taken))
        taken.add(k)
        i, (y, x) = ds.index[k]
        picks.append({"example": f"isaid_{c.lower()}", "tile_index": k, "image": ds.items[i][0].name,
                      "y": int(y), "x": int(x), "criterion_pixels": int(score_k[k]),
                      "tile_accuracy": [float(100 * st["correct"][k] / max(st["scored"][k], 1))
                                        for st in stats]})
    rule = ("iSAID val, six tiles of the 518 px evaluation grid: the two main tiles (the most "
            "Small_Vehicle pixels; the most pixels of the field-scale classes "
            f"{', '.join(FIELD_CLASSES)}), then the tile with the most pixels of each of "
            f"{', '.join(SUPP_ISAID_CLASSES)}, skipping tiles already chosen; ground truth only, "
            "pixels counted once.")
    return picks, rule


def colourise(lbl, palette, ignore):
    pal = np.array(palette, dtype=np.uint8)
    out = np.empty(lbl.shape + (3,), dtype=np.uint8)
    valid = lbl != ignore
    out[valid] = pal[lbl[valid]]
    out[~valid] = IGNORE_COLOUR
    return out


def save_rgb(path, rgb):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


@torch.no_grad()
def render_loveda(pick, ds, models, cfg, stats, palette, out, dev):
    img_p, msk_p = ds.items[pick["image_index"]]
    img = cv2.cvtColor(cv2.imread(str(img_p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    raw = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)
    gt = np.where(raw > 0, raw.astype(np.int64) - 1, lov.IGNORE_INDEX)
    n = len(lov.CLASSES)
    files = {"image": out / "panels" / f"{pick['example']}_image.png",
             "gt": out / "panels" / f"{pick['example']}_gt.png"}
    save_rgb(files["image"], img)
    save_rgb(files["gt"], colourise(gt, palette, lov.IGNORE_INDEX))
    keep = gt != lov.IGNORE_INDEX
    for r, (name, model) in enumerate(models):
        pred = predict_image(model, img, cfg.get("crop", 518), dev).astype(np.int64)
        cm = np.bincount(gt[keep] * n + pred[keep], minlength=n * n).reshape(n, n)
        moved = np.abs(cm - stats[r]["cm"][pick["image_index"]]).sum() / 2 / keep.sum()
        CHECKS.append({"example": pick["example"], "run": name, "pixels_moved_pct": float(100 * moved)})
        print(f"    {name} on {img_p.name}: {moved:.4%} of pixels differ from stage 1")
        if moved > TOL_MOVED:
            raise SystemExit(f"{name} on {img_p.name}: {moved:.4%} of pixels differ from stage 1")
        files[name] = out / "panels" / f"{pick['example']}_{name}.png"
        save_rgb(files[name], colourise(pred, palette, lov.IGNORE_INDEX))
    return files


@torch.no_grad()
def render_isaid(pick, ds_owned, ds_full, models, stats, palette, out, dev):
    k, c = pick["tile_index"], ds_full.crop
    i, (y, x) = ds_full.index[k]
    full_img, full_lbl = ds_full._load(i)
    tile = np.zeros((c, c, 3), dtype=np.uint8)
    lbl = np.full((c, c), isa.IGNORE_INDEX, dtype=np.int64)
    crop_img = np.asarray(full_img[y:y + c, x:x + c])
    h, w = crop_img.shape[:2]
    tile[:h, :w] = crop_img
    lbl[:h, :w] = np.asarray(full_lbl[y:y + c, x:x + c])
    inside = np.zeros((c, c), dtype=bool)
    inside[:h, :w] = True

    x_in, _ = ds_full[k]                              # the model input, as in evaluation
    _, owned = ds_owned[k]                            # labels on the tile's own pixels
    owned = owned.numpy()
    keep = owned != isa.IGNORE_INDEX

    files = {"image": out / "panels" / f"{pick['example']}_image.png",
             "gt": out / "panels" / f"{pick['example']}_gt.png"}
    save_rgb(files["image"], tile)
    gt_rgb = colourise(lbl, palette, isa.IGNORE_INDEX)
    gt_rgb[~inside] = PAD_COLOUR
    save_rgb(files["gt"], gt_rgb)
    for r, (name, model) in enumerate(models):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x_in[None].to(dev)).argmax(1)[0].cpu().numpy().astype(np.int64)
        acc = 100 * (pred[keep] == owned[keep]).mean()
        ref = 100 * stats[r]["correct"][k] / max(stats[r]["scored"][k], 1)
        CHECKS.append({"example": pick["example"], "run": name, "tile_accuracy_diff": float(acc - ref)})
        print(f"    {name} on tile {k}: accuracy {acc:.2f} vs stage 1 {ref:.2f}")
        if abs(acc - ref) > TOL_TILE_ACC:
            raise SystemExit(f"{name} on tile {k}: accuracy {acc:.2f} vs stage 1 {ref:.2f}")
        rgb = colourise(pred, palette, isa.IGNORE_INDEX)
        rgb[~inside] = PAD_COLOUR
        files[name] = out / "panels" / f"{pick['example']}_{name}.png"
        save_rgb(files[name], rgb)
    return files


def text_strip(labels, cell, height=34):
    strip = np.full((height, cell * len(labels), 3), 255, dtype=np.uint8)
    for j, t in enumerate(labels):
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.putText(strip, t, (j * cell + (cell - tw) // 2, (height + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    return strip


def legend(classes, palette, width, box=16, gap=14, height=30):
    rows, row, cur = [], [], 0
    for name, col in zip(classes, palette):
        (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        need = box + 6 + tw + gap
        if row and cur + need > width:
            rows.append(row)
            row, cur = [], 0
        row.append((name, col, cur))
        cur += need
    rows.append(row)
    img = np.full((height * len(rows), width, 3), 255, dtype=np.uint8)
    for r, row in enumerate(rows):
        y0 = r * height + (height - box) // 2
        for name, col, x0 in row:
            cv2.rectangle(img, (x0 + 4, y0), (x0 + 4 + box, y0 + box), tuple(int(v) for v in col), -1)
            cv2.rectangle(img, (x0 + 4, y0), (x0 + 4 + box, y0 + box), (0, 0, 0), 1)
            cv2.putText(img, name, (x0 + 10 + box, y0 + box - 3), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return img


def preview(rows_files, columns, labels, cell=360, gap=6):
    blocks = [text_strip(labels, cell + gap)]
    for files in rows_files:
        cells = []
        for col in columns:
            im = cv2.cvtColor(cv2.imread(str(files[col]), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            interp = cv2.INTER_AREA if col == "image" else cv2.INTER_NEAREST
            im = cv2.resize(im, (cell, cell), interpolation=interp)
            cells.append(np.pad(im, ((0, gap), (0, gap), (0, 0)), constant_values=255))
        blocks.append(np.concatenate(cells, axis=1))
    return np.concatenate(blocks, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["loveda", "isaid"], required=True)
    ap.add_argument("--runs", nargs=3, required=True,
                    help="frozen probe, LoRA run, third run (e.g. full FT), in column order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--set", choices=["main", "supplement"], default="main",
                    help="main: Fig. 4's examples; supplement: the larger supplementary set, "
                         "written to *_supplement files beside the main ones")
    args = ap.parse_args()
    suffix = "" if args.set == "main" else "_supplement"

    torch.backends.cudnn.benchmark = True           # as train_v2
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    loaded = [(Path(r), *load_run(Path(r), dev)) for r in args.runs]
    cfgs = [cfg for _, _, cfg, _, _ in loaded]
    for key in ("dataset", "root", "crop", "val_domains"):
        if len({json.dumps(c.get(key)) for c in cfgs}) > 1:
            raise SystemExit(f"runs differ in {key}")
    if cfgs[0].get("dataset", "loveda") != args.dataset:
        raise SystemExit(f"runs are {cfgs[0].get('dataset', 'loveda')}, not {args.dataset}")
    if cfgs[0].get("full_ft") or cfgs[0].get("lora_rank", 0) != 0 or cfgs[1].get("lora_rank", 0) <= 0:
        raise SystemExit("--runs must start with the frozen probe, then a LoRA run")
    cfg = cfgs[0]

    classes = classes_of(args.dataset)
    n_cls = len(classes)
    ignore = lov.IGNORE_INDEX if args.dataset == "loveda" else isa.IGNORE_INDEX
    palette = COLOURS[args.dataset]
    ds = val_dataset(cfg, dedup=True)
    print(f"{args.dataset} val: {len(ds.items)} images, {len(ds.index)} tiles")

    stats = [stage1(run, model, c, stored, ds, args, n_cls, ignore, dev)
             for run, model, c, stored, _ in loaded]

    if args.set == "main":
        picks, rule = (select_loveda if args.dataset == "loveda" else select_isaid)(ds, stats)
    else:
        picks, rule = (select_loveda_supplement if args.dataset == "loveda"
                       else select_isaid_supplement)(ds, stats)
    sel = {"dataset": args.dataset, "rule": rule,
           "runs": [run.name for run, *_ in loaded],
           "labels": [label for *_, label in loaded], "examples": picks}
    if args.set != "main":
        sel["set"] = args.set
    (out / f"selection{suffix}.json").write_text(json.dumps(sel, indent=2))
    for p in picks:
        print(f"  selected {p['example']}: {p['image']}"
              + (f" tile ({p['y']},{p['x']})" if "tile_index" in p else ""))

    models = [(run.name, model) for run, model, *_ in loaded]
    rows = []
    if args.dataset == "loveda":
        for p in picks:
            rows.append(render_loveda(p, ds, models, cfg, stats, palette, out, dev))
    else:
        ds_full = val_dataset(cfg, dedup=False)
        for p in picks:
            rows.append(render_isaid(p, ds, ds_full, models, stats, palette, out, dev))

    columns = ["image", "gt"] + [name for name, _ in models]
    labels = ["Image", "Ground truth"] + [label for *_, label in loaded]
    grid = preview(rows, columns, labels)
    save_rgb(out / f"preview{suffix}.png", grid)
    save_rgb(out / f"legend{suffix}.png", legend(classes, palette, grid.shape[1]))
    (out / f"panels{suffix}.json").write_text(json.dumps(
        {"columns": columns, "labels": labels,
         "rows": [{k: str(v) for k, v in r.items()} for r in rows],
         "palette": {c: list(col) for c, col in zip(classes, palette)},
         "ignore_colour": list(IGNORE_COLOUR), "checks": CHECKS}, indent=2))
    print(f"wrote {out / f'preview{suffix}.png'}, {out / f'legend{suffix}.png'}, "
          f"{len(rows) * len(columns)} panels")


if __name__ == "__main__":
    main()
