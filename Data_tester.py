from pathlib import Path
import cv2
import numpy as np

ROOT = Path(r"D:\UserFiles\Documents\CVPR\Datasets\LoveDA")

msk_dir = ROOT / "Train" / "Urban" / "masks_png"
img_dir = ROOT / "Train" / "Urban" / "images_png"

for p in sorted(msk_dir.glob("*.png"))[:3]:
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    i = cv2.imread(str(img_dir / p.name), cv2.IMREAD_COLOR)

    print(p.name)
    print(" mask shape: ", m.shape, m.dtype, "unique :", np.unique(m))
    print(" img shape: ", i.shape, i.dtype)