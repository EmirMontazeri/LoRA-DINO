"""Full-image LoveDA predictions from a trained run, for the Codabench test server.

Each 1024x1024 image is tiled exactly as in validation (data.LoveDA._starts,
flush-edge 518 px tiles), and every pixel is taken from the one tile that owns
it under the once-per-pixel rule (data.owned_from) -- the same pixels protocol 2
scores.  A coverage count checks that every pixel is written exactly once.

  --split Val   stitches the validation images and scores them against the
                masks; the mIoU must equal the run's stored final mIoU, which
                shows the stitched maps are exactly what was evaluated.  Nothing
                is written except a small JSON.
  --split Test  writes one uint8 PNG per test image (class index 0..6, same
                file name, 1024x1024) and zips them flat into
                <out>/<run>_Result.zip, the format the LoveDA Semantic
                Segmentation server requires (1796 files, 4191.png ... 5986.png).
                The zip is named after the run so the server's submission list
                shows which run each score belongs to (it accepts any zip name).

    uv run python scripts/predict_loveda.py --run runs/p2_lora_r8_s0 --root <loveda> --split Val
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r8_s0 --root <loveda> --split Test --out submissions/p2_lora_r8_s0
"""
import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX, MEAN, STD, owned_from
from lora_dino.train_v2 import build_model

TEST_COUNT = 1796
TEST_IDS = range(4191, 5987)          # 4191.png ... 5986.png


def tiles(H, W, crop):
    """(y, x, oy, ox): tile origin and the offset where its own pixels begin."""
    ys, xs = LoveDA._starts(H, crop), LoveDA._starts(W, crop)
    return [(y, x, owned_from(y, ys, crop), owned_from(x, xs, crop)) for y in ys for x in xs]


def stitch(tile_preds, H, W, crop):
    """Assemble per-tile predictions; returns the map and a per-pixel write count."""
    out = np.zeros((H, W), dtype=np.uint8)
    cnt = np.zeros((H, W), dtype=np.uint8)
    for (y, x, oy, ox), p in zip(tiles(H, W, crop), tile_preds):
        out[y + oy:y + crop, x + ox:x + crop] = p[oy:, ox:]
        cnt[y + oy:y + crop, x + ox:x + crop] += 1
    return out, cnt


@torch.no_grad()
def predict_image(model, img_rgb, crop, dev):
    H, W = img_rgb.shape[:2]
    batch = []
    for y, x, _, _ in tiles(H, W, crop):
        t = img_rgb[y:y + crop, x:x + crop].astype(np.float32) / 255.0
        batch.append(((t - MEAN) / STD).transpose(2, 0, 1))
    xb = torch.from_numpy(np.ascontiguousarray(np.stack(batch))).to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred = model(xb).argmax(1).cpu().numpy().astype(np.uint8)
    out, cnt = stitch(list(pred), H, W, crop)
    if not (cnt == 1).all():
        raise RuntimeError(f"tiling wrote some pixels {cnt.min()}..{cnt.max()} times")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--root", required=True, help="LoveDA root with Train/Val/Test")
    ap.add_argument("--split", choices=["Val", "Test"], required=True)
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    ap.add_argument("--out", default=None, help="Test only: output folder")
    args = ap.parse_args()

    run = Path(args.run)
    res = json.loads((run / "results.json").read_text())
    cfg = res["args"]
    if cfg.get("dataset", "loveda") != "loveda":
        raise SystemExit("LoveDA runs only")
    crop = cfg.get("crop", 518)
    dev = "cuda"
    model = build_model(argparse.Namespace(**cfg), NUM_CLASSES)
    ck = torch.load(run / f"{args.ckpt}.pt", weights_only=True)
    missing, unexpected = model.load_state_dict(ck["state"], strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    lost = {k for k, p in model.named_parameters() if p.requires_grad} & set(missing)
    assert not lost, f"trainable params missing from checkpoint: {sorted(lost)[:5]}"
    model = model.to(dev).eval()
    print(f"loaded {run.name}/{args.ckpt}.pt (epoch {ck['epoch'] + 1}, stored mIoU {ck['miou']:.2f})")

    domains = tuple(cfg.get("val_domains", ["Urban", "Rural"]))
    imgs = []
    for dom in domains:
        d = Path(args.root) / args.split / dom / "images_png"
        if not d.is_dir():
            raise SystemExit(f"missing {d}")
        imgs += sorted(d.glob("*.png"))
    print(f"{args.split}: {len(imgs)} images from {domains}")

    if args.split == "Val":
        cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        for k, p in enumerate(imgs, 1):
            img = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            raw = cv2.imread(str(p.parent.parent / "masks_png" / p.name), cv2.IMREAD_GRAYSCALE)
            pred = predict_image(model, img, crop, dev)
            m = raw > 0                                   # 0 = no-data
            cm += np.bincount((raw[m].astype(np.int64) - 1) * NUM_CLASSES + pred[m],
                              minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)
            if k % 200 == 0:
                print(f"  {k}/{len(imgs)}")
        inter = np.diag(cm).astype(np.float64)
        union = cm.sum(0) + cm.sum(1) - np.diag(cm)
        iou = inter / np.maximum(union, 1) * 100
        miou = float(iou[union > 0].mean())
        stored = float(ck["miou"])
        ok = abs(miou - stored) < 0.05
        print(f"stitched full-image Val mIoU {miou:.2f} (scored pixels {cm.sum():,}); "
              f"reproduces the stored mIoU {stored:.2f}: {'YES' if ok else 'NO -- stop'}")
        (run / f"predict_val_{args.ckpt}.json").write_text(json.dumps(
            {"miou": miou, "stored": stored, "per_class": iou.tolist(),
             "scored_pixels": int(cm.sum())}, indent=2))
        if not ok:
            raise SystemExit(1)
        return

    # --- Test ------------------------------------------------------------------
    names = {p.name for p in imgs}
    want = {f"{i}.png" for i in TEST_IDS}
    if len(imgs) != TEST_COUNT or names != want:
        raise SystemExit(f"expected the {TEST_COUNT} test images 4191.png..5986.png, "
                         f"found {len(imgs)} ({len(names ^ want)} names differ)")
    if not args.out:
        raise SystemExit("--out is required for --split Test")
    out = Path(args.out)
    (out / "png").mkdir(parents=True, exist_ok=True)
    for k, p in enumerate(imgs, 1):
        img = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        pred = predict_image(model, img, crop, dev)
        assert pred.shape == img.shape[:2] == (1024, 1024) and pred.max() < NUM_CLASSES
        cv2.imwrite(str(out / "png" / p.name), pred)
        if k % 200 == 0:
            print(f"  {k}/{len(imgs)}")
    zp = out / f"{run.name}_Result.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted((out / "png").glob("*.png")):
            z.write(p, arcname=p.name)                     # flat, as the server requires
    with zipfile.ZipFile(zp) as z:
        listed = z.namelist()
        back = cv2.imdecode(np.frombuffer(z.read(listed[0]), np.uint8), cv2.IMREAD_UNCHANGED)
    ok = (len(listed) == TEST_COUNT and set(listed) == want and back.dtype == np.uint8
          and back.shape == (1024, 1024))
    print(f"wrote {zp}: {len(listed)} PNGs, flat, uint8 {back.shape}, values 0..{NUM_CLASSES - 1}: "
          f"{'OK' if ok else 'CHECK FAILED'}")
    (out / "submission.json").write_text(json.dumps(
        {"run": run.name, "commit": res["commit"], "ckpt": args.ckpt,
         "val_final_miou": res["final_miou"], "files": len(listed)}, indent=2))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()