"""LoveDA dataset for DINOv2 segmentation.

Raw PNG labels: 0 = no-data/ignore, 1..7 = classes.
We emit:        0..6 = classes, 255 = ignore.
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

CLASSES = ["background", "building", "road", "water",
           "barren", "forest", "agriculture"]
NUM_CLASSES = 7
IGNORE_INDEX = 255

# DINOv2 was pretrained with ImageNet statistics.
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def owned_from(start, starts, crop):
    """Offset inside the tile at `start` where its *own* pixels begin.

    The last tile is placed flush against the edge, so it overlaps the one
    before it.  Pixels before this offset were already covered by the previous
    tile; masking them to ignore makes every pixel count exactly once, while
    the model still sees the full crop as context.  Shared by both datasets.
    """
    k = starts.index(start)
    if k == 0:
        return 0
    return max(0, starts[k - 1] + crop - start)


class LoveDA(Dataset):
    def __init__(self, root, split="Train", domains=("Urban", "Rural"),
                 crop=518, train=True, dedup_overlap=False):
        self.crop = crop
        self.train = train
        self.dedup_overlap = dedup_overlap   # val only: score each pixel once

        self.items = []
        for dom in domains:
            img_dir = Path(root) / split / dom / "images_png"
            msk_dir = Path(root) / split / dom / "masks_png"
            if not img_dir.is_dir():
                raise FileNotFoundError(f"missing {img_dir}")
            for f in sorted(img_dir.glob("*.png")):
                self.items.append((f, msk_dir / f.name))

        if not self.items:
            raise RuntimeError(f"no images found under {root}/{split}")

        if train:
            # one random crop per image per epoch
            self.index = [(i, None) for i in range(len(self.items))]
        else:
            # deterministic tile grid, computed once
            probe = cv2.imread(str(self.items[0][0]))
            H, W = probe.shape[:2]
            ys, xs = self._starts(H, crop), self._starts(W, crop)
            self.index = [(i, (y, x))
                          for i in range(len(self.items))
                          for y in ys for x in xs]

    @staticmethod
    def _starts(size, crop):
        """Tile origins covering `size`, last tile flush against the edge."""
        if size <= crop:
            return [0]
        n = int(np.ceil(size / crop))
        step = (size - crop) / (n - 1)
        return sorted({int(round(k * step)) for k in range(n)})

    def __len__(self):
        return len(self.index)

    def __getitem__(self, k):
        i, pos = self.index[k]
        img_p, msk_p = self.items[i]

        img = cv2.imread(str(img_p), cv2.IMREAD_COLOR)
        msk = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)
        if img is None or msk is None:
            raise RuntimeError(f"failed to read {img_p} / {msk_p}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        H, W = msk.shape
        if self.train:
            y = np.random.randint(0, H - self.crop + 1)
            x = np.random.randint(0, W - self.crop + 1)
        else:
            y, x = pos

        img = img[y:y + self.crop, x:x + self.crop]
        msk = msk[y:y + self.crop, x:x + self.crop]

        if self.train:
            if np.random.rand() < 0.5:
                img, msk = img[:, ::-1], msk[:, ::-1]
            if np.random.rand() < 0.5:
                img, msk = img[::-1], msk[::-1]

        # image: BGR->RGB done above, now [0,1] -> normalized -> CHW float
        img = np.ascontiguousarray(img).astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = torch.from_numpy(img.transpose(2, 0, 1))

        # mask: 0->255 (ignore), 1..7 -> 0..6.  Stays integer throughout.
        msk = np.ascontiguousarray(msk).astype(np.int64)
        remapped = np.full_like(msk, IGNORE_INDEX)
        keep = msk > 0
        remapped[keep] = msk[keep] - 1

        if not self.train and self.dedup_overlap:
            c = self.crop
            remapped[:owned_from(y, self._starts(H, c), c)] = IGNORE_INDEX
            remapped[:, :owned_from(x, self._starts(W, c), c)] = IGNORE_INDEX

        msk = torch.from_numpy(remapped)

        return img, msk

if __name__ == "__main__":
    # quick check:  python -m lora_dino.data <path to LoveDA>
    import sys
    ROOT = Path(sys.argv[1])

    ds = LoveDA(ROOT, split="Train", domains=("Urban",), train=True)
    print("train samples:", len(ds))
    img, msk = ds[0]
    print("img:", img.shape, img.dtype, "mean:", float(img.mean()))
    print("msk:", msk.shape, msk.dtype, "unique:", torch.unique(msk))

    val = LoveDA(ROOT, split="Val", domains=("Urban",), train=False)
    print("val tiles:", len(val), "from", len(val.items), "images")