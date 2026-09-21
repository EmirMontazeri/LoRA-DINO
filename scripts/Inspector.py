"""Print the Linear layers inside the DINOv2 backbone.

attach_lora() finds its targets by matching the LAST component of each module's
dotted name (e.g. "...attention.attention.query" -> "query"). If the installed
transformers version fuses Q/K/V into a single Linear, or renames things, that
match returns nothing and LoRA silently attaches to an empty set.

This script confirms the names before any training code is written. CPU only,
no GPU needed, takes a few seconds. It does not depend on any edits to
model.py -- it loads the backbone straight from HuggingFace.

Run from the project root:
    uv run python scripts/inspect_modules.py
"""
import argparse

import torch.nn as nn
from transformers import AutoModel

BACKBONE = "facebook/dinov2-with-registers-base"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default=BACKBONE)
    ap.add_argument("--targets", nargs="+", default=["query", "value"],
                    help="leaf names attach_lora() will look for")
    args = ap.parse_args()

    model = AutoModel.from_pretrained(args.backbone)
    cfg = model.config
    hidden = cfg.hidden_size

    print(f"backbone      : {args.backbone}")
    print(f"hidden size   : {hidden}")
    print(f"encoder layers: {cfg.num_hidden_layers}")
    print(f"patch size    : {cfg.patch_size}")
    print(f"register toks : {getattr(cfg, 'num_register_tokens', 0)}")

    # ---- every Linear inside encoder block 0 -------------------------------
    print("\n--- nn.Linear modules in encoder layer 0 ---")
    print(f"{'leaf':<12} {'in':>6} {'out':>6}  full dotted name")
    block0 = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and ".layer.0." in f".{name}.":
            leaf = name.split(".")[-1]
            block0.append((leaf, mod.in_features, mod.out_features, name))
            print(f"{leaf:<12} {mod.in_features:>6} {mod.out_features:>6}  {name}")

    if not block0:
        print("  (none found -- the encoder is not named 'layer.N', see full "
              "inventory below)")

    # ---- leaf-name inventory across the whole backbone ---------------------
    counts = {}
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear):
            leaf = name.split(".")[-1]
            counts[leaf] = counts.get(leaf, 0) + 1

    print("\n--- all Linear leaf names in the backbone ---")
    for leaf, c in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {leaf:<16} x{c}")

    # ---- verdict -----------------------------------------------------------
    print("\n" + "=" * 62)
    fused = [b for b in block0 if b[2] in (3 * hidden, 2 * hidden)]
    matched = sum(counts.get(t, 0) for t in args.targets)

    if matched:
        expected = len(args.targets) * cfg.num_hidden_layers
        print(f"PASS: targets {tuple(args.targets)} match {matched} Linear "
              f"modules (expected {expected}).")
        if matched != expected:
            print("      WARNING: count differs from layers x targets -- some "
                  "matches may be outside the encoder blocks.")
        print("      attach_lora(targets=('query', 'value')) will work as written.")
    elif fused:
        print("FUSED: found a Linear projecting to a multiple of hidden size:")
        for leaf, i, o, n in fused:
            print(f"       {n}  ({i} -> {o})")
        print("       Q/K/V share one weight matrix. attach_lora() needs a "
              "different strategy -- send me this output.")
    else:
        print(f"NO MATCH: none of {tuple(args.targets)} appear as leaf names.")
        print("          Pick targets from the inventory above, or send me this "
              "output.")


if __name__ == "__main__":
    main()