"""Check the nested training subsets built by train_v2.build_loaders.

CPU only, no model: builds the loaders exactly as a training run would and
inspects which training crops each (fraction, seed) run trains on.

    uv run python scripts/check_subsets.py --root <loveda>
"""
import argparse

from lora_dino.train_v2 import build_loaders

FRACS = (0.05, 0.10, 0.25, 0.50)
DOMAINS = ("Urban", "Rural")


def crops(root, frac, subset_seed=12345):
    """Image indices a run with this fraction / subset seed would train on."""
    train_ds, *_ = build_loaders(root, 518, 32, 0, DOMAINS, DOMAINS,
                                 train_frac=frac, subset_seed=subset_seed)
    return {i for i, _ in train_ds.index}          # entries are (image, None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    root = ap.parse_args().root

    full = crops(root, 1.0)
    chains = {s: [crops(root, f, 12345 + s) for f in FRACS] for s in range(3)}

    print("\n=== results ===")
    print(f"full data: {len(full)} crops (expect 2522)")
    for s, ch in chains.items():
        sizes = [len(c) for c in ch]
        nested = all(a <= b for a, b in zip(ch, ch[1:]))
        print(f"seed {s}: sizes {sizes} (expect [126, 252, 630, 1261])  "
              f"nested: {nested}")
    a, b = chains[0][2], chains[1][2]
    print(f"25% subset, seed 0 vs seed 1: {len(a & b)}/{len(a)} shared "
          f"(independent chains -> about {len(a) * len(b) // len(full)})")


if __name__ == "__main__":
    main()