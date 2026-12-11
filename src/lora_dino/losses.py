"""Lovász-Softmax loss (Berman, Triki & Blaschko, CVPR 2018).

Cross-entropy optimises per-pixel likelihood; mIoU is a set-overlap measure.
On this task the two decouple: training loss keeps falling after validation
mIoU has plateaued.  The Lovász-Softmax extension is a convex surrogate for
the Jaccard index, applied per class, so it targets the false-positive leakage
that dominates IoU for rare classes.

Used as `CE + weight * Lovasz`; the pure-Lovász objective is unstable early in
training, which is why the combination is standard.

lovasz_grad and _lovasz_softmax_flat are modified from
https://github.com/bermanmaxim/LovaszSoftmax/blob/master/pytorch/lovasz_losses.py
(Maxim Berman 2018, ESAT-PSI, KU Leuven; MIT License).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def lovasz_grad(gt_sorted):
    """Gradient of the Lovász extension w.r.t. the sorted errors."""
    p = gt_sorted.numel()
    gts = gt_sorted.sum()
    intersection = gts - gt_sorted.cumsum(0)
    union = gts + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union.clamp_min(1e-12)
    if p > 1:
        jaccard[1:p] = jaccard[1:p] - jaccard[0:-1]
    return jaccard


def _lovasz_softmax_flat(probas, labels, num_classes):
    """probas: (N, C) float32 probabilities.  labels: (N,) long, no ignore."""
    if probas.numel() == 0:
        return probas.sum() * 0.0
    losses = []
    for c in range(num_classes):
        fg = (labels == c).to(probas.dtype)
        if fg.sum() == 0:                      # class absent -> no IoU term
            continue
        errors = (fg - probas[:, c]).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        losses.append(torch.dot(errors_sorted, lovasz_grad(fg[perm])))
    if not losses:
        return probas.sum() * 0.0
    return torch.stack(losses).mean()


def lovasz_softmax(logits, target, ignore_index=255, per_image=True):
    """logits: (B, C, H, W).  target: (B, H, W) long, may contain ignore_index."""
    logits = logits.float()                    # sorting/cumsum need fp32
    B, C = logits.shape[0], logits.shape[1]

    if not per_image:
        probas = logits.softmax(1).permute(0, 2, 3, 1).reshape(-1, C)
        labels = target.reshape(-1)
        keep = labels != ignore_index
        return _lovasz_softmax_flat(probas[keep], labels[keep], C)

    losses = []
    for b in range(B):                         # bounded peak memory
        probas = logits[b].softmax(0).permute(1, 2, 0).reshape(-1, C)
        labels = target[b].reshape(-1)
        keep = labels != ignore_index
        if keep.sum() == 0:
            continue
        losses.append(_lovasz_softmax_flat(probas[keep], labels[keep], C))
    if not losses:
        return logits.sum() * 0.0
    return torch.stack(losses).mean()


class CEPlusLovasz(nn.Module):
    """CrossEntropy + weight * Lovasz-Softmax.  weight=0 is plain CE."""

    def __init__(self, ignore_index=255, weight=0.5, per_image=True):
        super().__init__()
        self.ignore_index = ignore_index
        self.weight = float(weight)
        self.per_image = per_image

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, ignore_index=self.ignore_index)
        if self.weight == 0.0:
            return ce
        lov = lovasz_softmax(logits, target, self.ignore_index, self.per_image)
        return ce + self.weight * lov
