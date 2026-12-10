"""iSAID dataset for DINOv2 segmentation.

Images are DOTA-v1.0 PNGs of wildly varying size (278 to 13383 px on a side).
Labels are RGB-coded PNGs: each class is one exact colour, background is black.
We emit:  0..15 = classes, 255 = ignore (padding only).

Preprocessing mirrors LoveDA in data.py -- same ImageNet statistics, same
random-crop-and-flip augmentation, same `_starts` tile rule -- so a
cross-dataset comparison is not confounded by the input pipeline.

Training crops are area-weighted: each image contributes one random crop per
crop-sized area (at least one), so every region of the training set is
equally likely to be seen and one epoch covers the training area once.  On
LoveDA, where every image is 1024x1024, one crop per image is the same rule;
on iSAID, whose images range from a few hundred to ~13k px, it is not.

With npy_root, images and labels are read from the memory-mapped copy made by
scripts/isaid_to_npy.py instead of decoding PNGs (byte-identical crops, but a
crop reads only its own region).  The copy is checked against the PNGs'
sizes and modification times, so a stale conversion is refused.

With scale > 1 (input upscaling), each crop is a (crop/scale)-px region of
the native image, upscaled `scale` times (bilinear) to the crop size the
model takes, so the model's patch grid is `scale` times finer on the ground
while its input size -- and DINOv2's positional embeddings -- stay unchanged.
Training labels are upscaled with it (each native label repeated scale x
scale, exact).  Validation tiles the image at the native region size and
returns the label at NATIVE resolution: every val pixel is still scored once,
on the original grid, so the numbers compare directly with scale-1 runs.
The number of training entries per image is kept at the scale-1 count, so an
epoch has the same number of optimizer steps as a scale-1 epoch (each step
sees 1/scale^2 of the area, at scale^2 the pixel density).

epoch_crop sets the crop size used to COUNT training entries (default: crop).
A smaller crop at scale 1 with epoch_crop=518 keeps the 518-px epoch length,
so a reduced-context run has the same number of steps as the baselines.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from .data import owned_from

Image.MAX_IMAGE_PIXELS = None          # iSAID exceeds PIL's decompression guard

# Order and colours follow the iSAID devkit (as used by mmsegmentation).
CLASSES = ["background", "ship", "store_tank", "baseball_diamond",
           "tennis_court", "basketball_court", "Ground_Track_Field", "Bridge",
           "Large_Vehicle", "Small_Vehicle", "Helicopter", "Swimming_pool",
           "Roundabout", "Soccer_ball_field", "plane", "Harbor"]
PALETTE = [(0, 0, 0), (0, 0, 63), (0, 63, 63), (0, 63, 0),
           (0, 63, 127), (0, 63, 191), (0, 63, 255), (0, 127, 63),
           (0, 127, 127), (0, 0, 127), (0, 0, 191), (0, 0, 255),
           (0, 191, 127), (0, 127, 191), (0, 127, 255), (0, 100, 155)]
NUM_CLASSES = len(CLASSES)
IGNORE_INDEX = 255

assert len(PALETTE) == NUM_CLASSES
assert len(set(PALETTE)) == NUM_CLASSES          # no colour serves two classes

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Packed-RGB lookup, sorted so searchsorted can be used.
_PACKED = np.array([(r << 16) | (g << 8) | b for r, g, b in PALETTE],
                   dtype=np.uint32)
_ORDER = np.argsort(_PACKED)
_KEYS = _PACKED[_ORDER]                           # sorted colours
_VALS = _ORDER.astype(np.uint8)                   # their class indices

# Mask filename suffixes seen in iSAID releases.
_MASK_SUFFIXES = ("_instance_color_RGB", "_instance_id_RGB", "_color_RGB")


def rgb_to_index(mask_rgb):
    """(H,W,3) uint8 RGB -> (H,W) uint8 class index; unknown colours -> ignore."""
    m = mask_rgb.astype(np.uint32)
    packed = (m[..., 0] << 16) | (m[..., 1] << 8) | m[..., 2]
    pos = np.searchsorted(_KEYS, packed)
    np.clip(pos, 0, len(_KEYS) - 1, out=pos)
    hit = _KEYS[pos] == packed
    out = np.full(packed.shape, IGNORE_INDEX, dtype=np.uint8)
    out[hit] = _VALS[pos[hit]]
    return out


class ISAID(Dataset):
    def __init__(self, root, split="train", crop=518, train=True, dedup_overlap=False,
                 npy_root=None, area_weighted=True, scale=1, epoch_crop=None):
        if scale < 1 or crop % scale:
            raise ValueError(f"crop {crop} is not divisible by scale {scale}")
        self.crop = crop                       # model input size
        self.scale = scale
        self.src = crop // scale               # native pixels per crop side
        self.train = train
        self.dedup_overlap = dedup_overlap

        root = Path(root)
        img_dir = root / split / "images"
        msk_dir = root / split / "Semantic_masks"
        for d in (img_dir, msk_dir):
            if not d.is_dir():
                raise FileNotFoundError(f"missing {d}")

        masks = {}
        for p in sorted(msk_dir.glob("*.png")):
            stem = p.stem
            for suf in _MASK_SUFFIXES:
                if stem.endswith(suf):
                    stem = stem[: -len(suf)]
                    break
            masks.setdefault(stem, p)

        self.items = []
        for f in sorted(img_dir.glob("*.png")):
            if f.stem in masks:
                self.items.append((f, masks[f.stem]))
        if not self.items:
            raise RuntimeError(f"no image/mask pairs under {root}/{split}")
        if len(self.items) != len(masks):
            print(f"warning: {len(masks) - len(self.items)} masks have no image")

        sizes = []
        for ip, _ in self.items:
            with Image.open(ip) as im:
                W, H = im.size                     # header read only
            sizes.append((H, W))

        self.npy_dir = None
        if npy_root is not None:
            self.npy_dir = self._check_npy(Path(npy_root), split, sizes)

        if train and area_weighted:
            # one random crop per epoch_crop-sized area of each image (at least
            # one).  Counted with the model crop size (or epoch_crop), not
            # self.src, so an epoch has the same number of steps at every scale
            # (see module docstring).
            n = epoch_crop or crop
            self.index = [(i, None) for i, (H, W) in enumerate(sizes)
                          for _ in range(max(1, int(np.ceil(H * W / n ** 2))))]
        elif train:
            # one random crop per image per epoch (legacy rule)
            self.index = [(i, None) for i in range(len(self.items))]
        else:
            # deterministic grid, per image because sizes vary
            self.index = [(i, (y, x)) for i, (H, W) in enumerate(sizes)
                          for y in self._starts(H, self.src)
                          for x in self._starts(W, self.src)]

        # One-image cache: val tiles arrive grouped by image, so this turns
        # ~12 decodes of a 13k-pixel PNG into one.  Each worker holds its own.
        self._cache = None

    def _check_npy(self, npy_root, split, sizes):
        """Refuse a memory-mapped copy that does not match these PNGs."""
        man = json.loads((npy_root / "manifest.json").read_text())
        if man["classes"] != CLASSES or man["palette"] != [list(c) for c in PALETTE]:
            raise RuntimeError(f"{npy_root} was converted with a different class list or palette")
        if split not in man["splits"]:
            raise RuntimeError(f"{npy_root} has no '{split}' split -- run isaid_to_npy.py")
        ent = {e["stem"]: e for e in man["splits"][split]["images"]}
        if len(ent) != len(self.items):
            raise RuntimeError(f"{npy_root}/{split}: {len(ent)} converted images, "
                               f"{len(self.items)} PNG pairs")
        for (ip, mp), (H, W) in zip(self.items, sizes):
            e = ent.get(ip.stem)
            if e is None or (e["h"], e["w"]) != (H, W):
                raise RuntimeError(f"{ip.name}: missing or wrong size in {npy_root}")
            for p, nb, mt in ((ip, "image_bytes", "image_mtime"),
                              (mp, "mask_bytes", "mask_mtime")):
                st = p.stat()
                if st.st_size != e[nb] or st.st_mtime != e[mt]:
                    raise RuntimeError(f"{p.name} changed since conversion -- "
                                       f"re-run isaid_to_npy.py")
        return npy_root / split

    @staticmethod
    def _starts(size, crop):
        """Tile origins covering `size`, last tile flush against the edge."""
        if size <= crop:
            return [0]
        n = int(np.ceil(size / crop))
        step = (size - crop) / (n - 1)
        return sorted({int(round(k * step)) for k in range(n)})

    def _load(self, i):
        if self.npy_dir is not None:
            # read-only memory maps: slicing a crop reads only that region
            stem = self.items[i][0].stem
            return (np.load(self.npy_dir / f"{stem}.img.npy", mmap_mode="r"),
                    np.load(self.npy_dir / f"{stem}.lbl.npy", mmap_mode="r"))

        if self._cache is not None and self._cache[0] == i:
            return self._cache[1], self._cache[2]

        img_p, msk_p = self.items[i]
        img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(msk_p), cv2.IMREAD_COLOR)
        if img is None or msk is None:
            raise RuntimeError(f"failed to read {img_p} / {msk_p}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        msk = rgb_to_index(cv2.cvtColor(msk, cv2.COLOR_BGR2RGB))

        if img.shape[:2] != msk.shape[:2]:
            raise RuntimeError(f"size mismatch {img_p.name}: "
                               f"{img.shape[:2]} vs {msk.shape[:2]}")
        if not self.train:
            self._cache = (i, img, msk)
        return img, msk

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, pos = self.index[k]
        img, msk = self._load(i)
        H, W = msk.shape
        c, s = self.src, self.scale             # c == self.crop when s == 1

        if self.train:
            y = np.random.randint(0, H - c + 1) if H > c else 0
            x = np.random.randint(0, W - c + 1) if W > c else 0
        else:
            y, x = pos

        img = img[y:y + c, x:x + c]
        msk = msk[y:y + c, x:x + c]

        if not self.train and self.dedup_overlap:
            msk = msk.copy()      # the slice is a view into the cached mask
            msk[:owned_from(y, self._starts(H, c), c)] = IGNORE_INDEX
            msk[:, :owned_from(x, self._starts(W, c), c)] = IGNORE_INDEX

        if s > 1:
            # cv2 uses pixel-centre alignment, matching the align_corners=False
            # resampling of the logits in train_v2.evaluate
            h, w = img.shape[:2]
            img = cv2.resize(np.ascontiguousarray(img), (w * s, h * s),
                             interpolation=cv2.INTER_LINEAR)
            if self.train:                     # val labels stay at native resolution
                msk = np.repeat(np.repeat(msk, s, axis=0), s, axis=1)

        # Images smaller than the crop are padded, never resized to fit: black
        # pixels, and ignore labels so the padding is never scored or trained on.
        # Padding goes at the bottom/right only, so image and label stay aligned.
        ph, pw = self.crop - img.shape[0], self.crop - img.shape[1]
        if ph > 0 or pw > 0:
            img = np.pad(img, ((0, ph), (0, pw), (0, 0)))
        mc = c * s if self.train else c         # label size: crop (train), native tile (val)
        mh, mw = mc - msk.shape[0], mc - msk.shape[1]
        if mh > 0 or mw > 0:
            msk = np.pad(msk, ((0, mh), (0, mw)), constant_values=IGNORE_INDEX)

        if self.train:
            if np.random.rand() < 0.5:
                img, msk = img[:, ::-1], msk[:, ::-1]
            if np.random.rand() < 0.5:
                img, msk = img[::-1], msk[::-1]

        img = np.ascontiguousarray(img).astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = torch.from_numpy(img.transpose(2, 0, 1))

        msk = torch.from_numpy(np.ascontiguousarray(msk).astype(np.int64))
        return img, msk


if __name__ == "__main__":
    # quick check:  python -m lora_dino.isaid <path to iSAID>
    import sys
    ROOT = Path(sys.argv[1])

    ds = ISAID(ROOT, split="train", train=True)
    print("train crops:", len(ds), "from", len(ds.items), "images")
    img, msk = ds[0]
    print("img:", img.shape, img.dtype, "mean:", float(img.mean()))
    print("msk:", msk.shape, msk.dtype, "unique:", torch.unique(msk).tolist())

    val = ISAID(ROOT, split="val", train=False)
    print("val tiles:", len(val), "from", len(val.items), "images")