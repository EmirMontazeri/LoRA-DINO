"""Native vs 2x input scale on iSAID: paired, per seed, per class.  No GPU.

For each configuration present at both scales (p2_isaid_<cfg>_s<k> and
p2_isaid_x2_<cfg>_s<k>), prints final-epoch mIoU and foreground mIoU per
scale (mean +- sample std over seeds), the per-seed paired difference, and a
per-class table sorted by the mean difference, next to each class's
resolution ceiling at both scales (grid-37 bilinear row of
runs/p2_resolution_ceiling_isaid.json and ..._c259.json).  Also prints the
LoRA-over-probe gain at each scale, and the 2x r8 vs native r32 comparison.
Checks first that every run exists, is from a clean commit, and that runs of
one scale share a commit and differ only in --seed/--out (and rank).

    uv run python scripts/compare_isaid_scale.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = (0, 1, 2)
ALLOWED = {"seed", "out", "lora_rank"}           # args that may differ within a scale


def load(runs, name):
    p = runs / name / "results.json"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    return json.loads(p.read_text())


def ceiling(path):
    rows = json.loads(Path(path).read_text())["rows"]
    r = [r for r in rows if r["grid"] == 37 and r["mode"] == "bilinear"]
    assert len(r) == 1, f"{path}: no unique grid-37 bilinear row"
    return r[0]["per_class"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--configs", nargs="+", default=["r8", "probe"])
    ap.add_argument("--ceil-native", default="runs/p2_resolution_ceiling_isaid.json")
    ap.add_argument("--ceil-x2", default="runs/p2_resolution_ceiling_isaid_c259.json")
    ap.add_argument("--out", default="runs/p2_isaid_scale_compare.json")
    args = ap.parse_args()
    runs = Path(args.runs)

    # --- load and check provenance -------------------------------------------
    R = {}
    for pre in ("p2_isaid", "p2_isaid_x2"):
        names = [f"{pre}_{c}_s{s}" for c in set(args.configs) | {"r32"} for s in SEEDS
                 if not (pre == "p2_isaid_x2" and c == "r32")]
        res = {n: load(runs, n) for n in names}
        commits = {r["commit"] for r in res.values()}
        dirty = [n for n, r in res.items() if r["commit"].endswith("-dirty")]
        if dirty or len(commits) != 1:
            raise SystemExit(f"{pre}: commits {commits}, dirty {dirty}")
        ref = next(iter(res.values()))["args"]
        for n, r in res.items():
            diff = {k for k in set(ref) | set(r["args"]) if ref.get(k) != r["args"].get(k)}
            if diff - ALLOWED:
                raise SystemExit(f"{n}: args differ from the others in {sorted(diff - ALLOWED)}")
        scales = {r["args"].get("input_scale", 1) for r in res.values()}
        want = 2 if pre.endswith("x2") else 1
        if scales != {want}:
            raise SystemExit(f"{pre}: input scales {scales}, expected {want}")
        print(f"{pre}_*: {len(res)} runs, commit {commits.pop()}, input scale {want}, "
              f"args identical except {sorted(ALLOWED)}")
        R.update(res)

    classes = list(R["p2_isaid_r8_s0"]["final_per_class"])
    c1, c2 = ceiling(args.ceil_native), ceiling(args.ceil_x2)

    def get(name_pre, cfg):
        rs = [R[f"{name_pre}_{cfg}_s{s}"] for s in SEEDS]
        m = np.array([r["final_miou"] for r in rs])
        pc = np.array([[r["final_per_class"][k] for k in classes] for r in rs])
        return m, pc

    out = {"seeds": list(SEEDS), "classes": classes, "pairs": {}}

    def report(label, a, b):
        (ma, pa), (mb, pb) = a, b
        fa, fb = pa[:, 1:].mean(1), pb[:, 1:].mean(1)
        print(f"\n{label}")
        print(f"  mIoU    {ma.mean():.2f} +- {ma.std(ddof=1):.2f}  ->  {mb.mean():.2f} +- "
              f"{mb.std(ddof=1):.2f}   per seed {' '.join(f'{x:+.2f}' for x in mb - ma)}  "
              f"mean {np.mean(mb - ma):+.2f}")
        print(f"  fg-mIoU {fa.mean():.2f} +- {fa.std(ddof=1):.2f}  ->  {fb.mean():.2f} +- "
              f"{fb.std(ddof=1):.2f}   per seed {' '.join(f'{x:+.2f}' for x in fb - fa)}  "
              f"mean {np.mean(fb - fa):+.2f}")
        return pb - pa

    for cfg in args.configs:
        nat, x2 = get("p2_isaid", cfg), get("p2_isaid_x2", cfg)
        d = report(f"{cfg}: native -> 2x (same seed)", nat, x2)
        order = np.argsort(-d.mean(0))
        print(f"  {'class':20s} {'native':>7} {'2x':>7} {'diff':>6}   {'per seed':>17}  "
              f"{'ceil 1x':>7} {'ceil 2x':>7} {'ceil gain':>9}")
        for j in order:
            k = classes[j]
            print(f"  {k:20s} {nat[1][:, j].mean():7.1f} {x2[1][:, j].mean():7.1f} "
                  f"{d[:, j].mean():+6.1f}   {' '.join(f'{v:+5.1f}' for v in d[:, j])}  "
                  f"{c1[k]:7.1f} {c2[k]:7.1f} {c2[k] - c1[k]:+9.1f}")
        fg = list(range(1, len(classes)))
        g = np.array([c2[classes[j]] - c1[classes[j]] for j in fg])
        y = d.mean(0)[fg]
        rank = lambda v: np.argsort(np.argsort(v))
        print(f"  correlation of ceiling gain with mean diff (15 fg classes): "
              f"Pearson {np.corrcoef(g, y)[0, 1]:.2f}, Spearman {np.corrcoef(rank(g), rank(y))[0, 1]:.2f}")
        out["pairs"][cfg] = {
            "native_miou": nat[0].tolist(), "x2_miou": x2[0].tolist(),
            "per_class_diff": {classes[j]: d[:, j].tolist() for j in range(len(classes))}}

    if {"r8", "probe"} <= set(args.configs):
        print("\nLoRA r8 gain over the probe, per scale (same seed)")
        g1 = get("p2_isaid", "r8")[1] - get("p2_isaid", "probe")[1]
        g2 = get("p2_isaid_x2", "r8")[1] - get("p2_isaid_x2", "probe")[1]
        m1 = get("p2_isaid", "r8")[0] - get("p2_isaid", "probe")[0]
        m2 = get("p2_isaid_x2", "r8")[0] - get("p2_isaid_x2", "probe")[0]
        print(f"  mIoU: native {m1.mean():+.2f}, 2x {m2.mean():+.2f}")
        print(f"  {'class':20s} {'native':>7} {'2x':>7}")
        for j, k in enumerate(classes):
            print(f"  {k:20s} {g1[:, j].mean():+7.1f} {g2[:, j].mean():+7.1f}")

    if "r8" in args.configs:
        report("native r32 -> 2x r8 (same seed): rank vs resolution",
               get("p2_isaid", "r32"), get("p2_isaid_x2", "r8"))

    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()