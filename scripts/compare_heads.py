"""Decoder-head experiment: linear -> mlp -> mlp_ctx, paired by seed.  No GPU.

For each dataset (LoveDA, iSAID) and backbone (LoRA r8, frozen probe):

    non-linearity  = mlp     - linear   per-token MLP instead of a linear map
    local context  = mlp_ctx - mlp      + 3x3 depthwise mixing on the token grid,
                                         at ~2.5% more parameters

final-epoch mIoU (and fg-mIoU for iSAID), mean +- sample std over seeds, the
per-seed paired differences, and a per-class table.  Also the LoRA-over-probe
gain under each head, and the LoveDA linear r8 reproduction on the decoder
commit.  Checks first that every run exists and is clean, that the decoder
runs of a dataset share one commit, and that each decoder run's args equal
its linear baseline's except --out, --head-type, --head-hidden (and options
added later, at their defaults).

    uv run python scripts/compare_heads.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = (0, 1, 2)
HEADS = ("linear", "mlp", "mlp_ctx")
# run name for (dataset, backbone, head, seed)
NAMES = {
    "loveda": {"r8": {"linear": "p2_lora_r8_s{}", "mlp": "p2_mlp_lora_r8_s{}",
                      "mlp_ctx": "p2_mlpctx_lora_r8_s{}"},
               "probe": {"linear": "p2_probe_s{}", "mlp": "p2_mlp_probe_s{}",
                         "mlp_ctx": "p2_mlpctx_probe_s{}"}},
    "isaid": {"r8": {"linear": "p2_isaid_r8_s{}", "mlp": "p2_isaid_mlp_r8_s{}",
                     "mlp_ctx": "p2_isaid_mlpctx_r8_s{}"},
              "probe": {"linear": "p2_isaid_probe_s{}", "mlp": "p2_isaid_mlp_probe_s{}",
                        "mlp_ctx": "p2_isaid_mlpctx_probe_s{}"}},
}
REPRO = ("p2_repro_lora_r8_s0", "p2_lora_r8_s0")
ALLOWED = {"out", "head_type", "head_hidden"}
LATER_DEFAULTS = {"head_type": "linear", "head_hidden": 256, "input_scale": 1,
                  "epoch_crop": None, "subset_seed": None, "npy_root": None}


def load(runs, name):
    p = runs / name / "results.json"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    r = json.loads(p.read_text())
    if r["commit"].endswith("-dirty"):
        raise SystemExit(f"{name}: dirty commit {r['commit']}")
    return r


def arg_diff(a, b):
    a = {**LATER_DEFAULTS, **a}
    b = {**LATER_DEFAULTS, **b}
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="runs/p2_decoder_compare.json")
    args = ap.parse_args()
    runs = Path(args.runs)
    R, out = {}, {}

    # --- provenance --------------------------------------------------------------
    for ds, by_bb in NAMES.items():
        dec_commits = set()
        for bb, by_head in by_bb.items():
            for s in SEEDS:
                base = load(runs, by_head["linear"].format(s))
                R[by_head["linear"].format(s)] = base
                for h in ("mlp", "mlp_ctx"):
                    n = by_head[h].format(s)
                    r = load(runs, n)
                    R[n] = r
                    dec_commits.add(r["commit"])
                    if r["args"].get("head_type") != h:
                        raise SystemExit(f"{n}: head_type {r['args'].get('head_type')}, expected {h}")
                    d = arg_diff(base["args"], r["args"]) - ALLOWED
                    if d:
                        raise SystemExit(f"{n}: args differ from {by_head['linear'].format(s)} in {sorted(d)}")
        base_commits = sorted({R[by_head["linear"].format(s)]["commit"]
                               for by_head in by_bb.values() for s in SEEDS})
        if len(dec_commits) != 1:
            raise SystemExit(f"{ds}: decoder runs from several commits {dec_commits}")
        print(f"{ds}: decoder runs commit {dec_commits.pop()}, linear baselines {base_commits}; "
              f"args = baseline except {sorted(ALLOWED)}")

    rep, ref = load(runs, REPRO[0]), load(runs, REPRO[1])
    if arg_diff(ref["args"], rep["args"]) - {"out"}:
        raise SystemExit(f"{REPRO[0]}: args differ from {REPRO[1]}")
    print(f"reproduction: {REPRO[1]} ({ref['commit']}) {ref['final_miou']:.2f}  ->  "
          f"{REPRO[0]} ({rep['commit']}) {rep['final_miou']:.2f}  "
          f"(diff {rep['final_miou'] - ref['final_miou']:+.2f})")
    out["reproduction"] = {"original": ref["final_miou"], "rerun": rep["final_miou"]}

    sd = lambda v: v.std(ddof=1)
    seeds = lambda v: " ".join(f"{x:+.2f}" for x in v)
    for ds, by_bb in NAMES.items():
        classes = list(R[by_bb["r8"]["linear"].format(0)]["final_per_class"])
        fg = ds == "isaid"
        out[ds] = {}
        M = {}
        for bb, by_head in by_bb.items():
            m = {h: np.array([R[by_head[h].format(s)]["final_miou"] for s in SEEDS]) for h in HEADS}
            pc = {h: np.array([[R[by_head[h].format(s)]["final_per_class"][k] for k in classes]
                               for s in SEEDS]) for h in HEADS}
            M[bb] = m
            print(f"\n{ds} / {'LoRA r8' if bb == 'r8' else 'frozen probe'}")
            for h in HEADS:
                line = f"  {h:8s} mIoU {m[h].mean():.2f} +- {sd(m[h]):.2f}"
                if fg:
                    f = pc[h][:, 1:].mean(1)
                    line += f"   fg-mIoU {f.mean():.2f} +- {sd(f):.2f}"
                print(line)
            nl, cx = m["mlp"] - m["linear"], m["mlp_ctx"] - m["mlp"]
            print(f"  non-linearity (mlp - linear)   per seed {seeds(nl)}  mean {nl.mean():+.2f}")
            print(f"  local context (mlp_ctx - mlp)  per seed {seeds(cx)}  mean {cx.mean():+.2f}")
            dn, dc = pc["mlp"] - pc["linear"], pc["mlp_ctx"] - pc["mlp"]
            print(f"  {'class':20s} {'linear':>6} {'mlp':>6} {'ctx':>6} | {'nonlin':>6} {'ctx':>6} | "
                  f"{'nonlin per seed':>17}  {'ctx per seed':>17}")
            for j in np.argsort(-(dn + dc).mean(0)):
                print(f"  {classes[j]:20s} {pc['linear'][:, j].mean():6.1f} {pc['mlp'][:, j].mean():6.1f} "
                      f"{pc['mlp_ctx'][:, j].mean():6.1f} | {dn[:, j].mean():+6.1f} {dc[:, j].mean():+6.1f} | "
                      f"{' '.join(f'{v:+5.1f}' for v in dn[:, j])}  "
                      f"{' '.join(f'{v:+5.1f}' for v in dc[:, j])}")
            out[ds][bb] = {"miou": {h: m[h].tolist() for h in HEADS},
                           "per_class": {h: {k: pc[h][:, j].tolist() for j, k in enumerate(classes)}
                                         for h in HEADS}}
        print(f"\n{ds}: LoRA r8 gain over the probe, per head (same seed): " +
              ", ".join(f"{h} {(M['r8'][h] - M['probe'][h]).mean():+.2f}" for h in HEADS))

    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()