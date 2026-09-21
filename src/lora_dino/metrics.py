"""Segmentation metrics.

mIoU is computed from a confusion matrix accumulated over the FULL
evaluation set, never averaged per batch.
"""
import torch

from .data import IGNORE_INDEX


class ConfusionMatrix:
    def __init__(self, num_classes, device="cuda"):
        self.n = num_classes
        self.mat = torch.zeros((num_classes, num_classes),
                               dtype=torch.int64, device=device)

    @torch.no_grad()
    def update(self, pred, target):
        """pred, target: (B, H, W) int64 on the same device."""
        pred, target = pred.flatten(), target.flatten()
        keep = target != IGNORE_INDEX
        pred, target = pred[keep], target[keep]
        idx = target * self.n + pred
        self.mat += torch.bincount(idx, minlength=self.n ** 2).reshape(self.n, self.n)

    def compute(self):
        m = self.mat.float()
        inter = m.diag()
        union = m.sum(0) + m.sum(1) - inter
        iou = inter / union.clamp(min=1)
        valid = union > 0
        return {
            "miou": iou[valid].mean().item() * 100,
            "per_class": (iou * 100).tolist(),
            "oa": (inter.sum() / m.sum().clamp(min=1)).item() * 100,
        }

    def reset(self):
        self.mat.zero_()


if __name__ == "__main__":
    cm = ConfusionMatrix(3, device="cpu")
    pred = torch.tensor([[0, 0, 1, 2]])
    targ = torch.tensor([[0, 1, 1, IGNORE_INDEX]])
    cm.update(pred, targ)
    print(cm.mat)
    print(cm.compute())