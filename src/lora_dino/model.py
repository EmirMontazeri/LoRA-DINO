"""Frozen DINOv2 + linear segmentation head.

Week 1: backbone frozen, head trained (linear probe).
Week 2: LoRA adapters attach inside the backbone -- see attach_lora().
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel
import re
from contextlib import nullcontext

from .data import NUM_CLASSES

BACKBONE = "facebook/dinov2-with-registers-base"

class LoRALinear(nn.Module):
    """Frozen Linear + trainable low-rank update.

        y = W0 x + scaling * B @ A @ x

    B starts at zero, so at initialisation this is exactly the frozen layer --
    training begins from the linear-probe solution, not from a perturbed one.
    """

    def __init__(self, base, r, alpha=8.0, dropout=0.0, rs_scaling=True):
        super().__init__()
        assert isinstance(base, nn.Linear)
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.r = int(r)
        # rsLoRA: alpha/sqrt(r) instead of alpha/r.  See note below -- this
        # matters specifically because your method varies r across layers.
        self.scaling = alpha / (self.r ** 0.5 if rs_scaling else self.r)

        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r))
        nn.init.kaiming_uniform_(self.lora_A, a=5 ** 0.5)
        self.lora_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        upd = (self.lora_drop(x) @ self.lora_A.t()) @ self.lora_B.t()
        return self.base(x) + self.scaling * upd


def _get_module(root, dotted):
    obj = root
    for p in dotted.split("."):
        obj = obj[int(p)] if p.isdigit() else getattr(obj, p)
    return obj


def _set_module(root, dotted, new):
    parts = dotted.split(".")
    parent = _get_module(root, ".".join(parts[:-1])) if len(parts) > 1 else root
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new
    else:
        setattr(parent, last, new)

class DINOv2Seg(nn.Module):
    def __init__(self, backbone=BACKBONE, num_classes=NUM_CLASSES, layers=None):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone)
        for p in self.backbone.parameters():
            p.requires_grad = False

        cfg = self.backbone.config
        self.patch = cfg.patch_size
        self.n_skip = 1 + cfg.num_register_tokens
        self.layers = tuple(layers) if layers else (cfg.num_hidden_layers,)
        bad = [l for l in self.layers if not 1 <= l <= cfg.num_hidden_layers]
        if bad:
            raise ValueError(f"layer index out of range: {bad}")
        self.head = nn.Linear(cfg.hidden_size * len(self.layers), num_classes)
        self.lora_attached = False

    def train(self, mode=True):
        """Head follows the mode; backbone stays in eval permanently."""
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x):
        B, _, H, W = x.shape
        assert H % self.patch == 0 and W % self.patch == 0, \
            f"input {H}x{W} not divisible by patch size {self.patch}"
        h, w = H // self.patch, W // self.patch

        with (nullcontext() if self.lora_attached else torch.no_grad()):
            hs = self.backbone(pixel_values=x,
                               output_hidden_states=True).hidden_states

        tokens = torch.cat([self.backbone.layernorm(hs[l])[:, self.n_skip:, :]
                            for l in self.layers], dim=-1)   # (B, h*w, D*len)
        logits = self.head(tokens)                   # (B, h*w, C)
        logits = logits.transpose(1, 2).reshape(B, -1, h, w)
        return F.interpolate(logits, size=(H, W),
                             mode="bilinear", align_corners=False)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable, 100 * trainable / total

def trainable_state(model):
    """Only the parameters that actually train -- head + LoRA, never the backbone."""
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}

def attach_lora(model, rank=8, alpha=8.0, targets=("query", "value"),
                dropout=0.0, rs_scaling=True, ranks_per_layer=None):
    """Swap target Linears inside the frozen backbone for LoRALinear.

    rank            : uniform rank -- the week-2 baseline.
    ranks_per_layer : {layer_index: rank}.  This is the week-4 hook for your
                      scale-aware allocation.  Overrides `rank` where given;
                      rank 0 skips that layer entirely.
    """
    bb = model.backbone
    names = [n for n, m in bb.named_modules()
             if isinstance(m, nn.Linear) and n.split(".")[-1] in targets]
    if not names:
        raise RuntimeError(
            f"no nn.Linear matched {targets} -- print the module names first")

    attached = []
    for n in names:
        hit = re.search(r"layer\.(\d+)\.", n)
        li = int(hit.group(1)) if hit else -1
        r = rank if ranks_per_layer is None else ranks_per_layer.get(li, rank)
        if r <= 0:
            continue
        _set_module(bb, n, LoRALinear(_get_module(bb, n), r, alpha,
                                      dropout, rs_scaling))
        attached.append((n, r))

    model.lora_attached = True
    return attached

if __name__ == "__main__":
    m = DINOv2Seg().cuda().train()
    x = torch.randn(2, 3, 518, 518, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y = m(x)
    print("logits:", y.shape, y.dtype)
    total, trainable, pct = count_params(m)
    print(f"params: {total:,} total, {trainable:,} trainable ({pct:.4f}%)")
    print("peak VRAM:", torch.cuda.max_memory_allocated() / 1e9, "GB")