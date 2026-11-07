"""Split the 2x input-scale effect on iSAID into context and resolution.  No GPU.

Three settings, same steps, batch and schedule (35,797 crops per epoch):

    native   p2_isaid_<cfg>_s<k>       518 px crop, 14 px tokens  (518 px of ground)
    c266     p2_isaid_c266_<cfg>_s<k>  266 px crop, 14 px tokens  (266 px of ground)
    x2       p2_isaid_x2_<cfg>_s<k>    259 px region upscaled 2x, 7 px tokens

    context     = c266 - native   less ground per crop, same pixel density
    resolution  = x2   - c266     finer tokens over about the same ground
    total       = x2   - native   (= context + resolution, per seed)

All differences are paired by seed, at the final epoch.  Checks first that
every run exists, each setting comes from one clean commit, its runs differ
only in --seed/--out/--lora-rank, and its crop / input scale / epoch crop are
the ones above.

    uv run python scripts/compare_isaid_context.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = (0, 1, 2)
ALLOWED = {"seed", "out", "lora_rank"}
SETTINGS = {                     # prefix: (crop, input_scale, epoch_crop)
    "native": ("p2_isaid", (518, 1, None)),
    "c266": ("p2_isaid_c266", (266, 1, 518)),
    "x2": ("p2_isaid_x2", (518, 2, None)),
}


def load(runs, name):
    p = runs / name / "results.json"
    if not p.exists():
        raise SystemExit(f"missing {p}")
    return json.loads(p.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--configs", nargs="+", default=["r8", "probe"])
    ap.add_argument("--out", default="runs/p2_isaid_context_split.json")
    args = ap.parse_args()
    runs = Path(args.runs)

    R = {}
    for key, (pre, want) in SETTINGS.items():
        res = {n: load(runs, n) for n in
               (f"{pre}_{c}_s{s}" for c in args.configs for s in SEEDS)}
        commits = {r["commit"] for r in res.values()}
        dirty = [n for n, r in res.items() if r["commit"].endswith("-dirty")]
        if dirty or len(commits) != 1:
            raise SystemExit(f"{key}: commits {commits}, dirty {dirty}")
        ref = next(iter(res.values()))["args"]
        for n, r in res.items():
            a = r["args"]
            diff = {k for k in set(ref) | set(a) if ref.get(k) != a.get(k)} - ALLOWED
            if diff:
                raise SystemExit(f"{n}: args differ from the others in {sorted(diff)}")
            got = (a["crop"], a.get("input_scale", 1), a.get("epoch_crop"))
            if got != want:
                raise SystemExit(f"{n}: (crop, input_scale, epoch_crop) = {got}, expected {want}")
        print(f"{key:7s} {pre}_*: {len(res)} runs, commit {commits.pop()}, "
              f"crop {want[0]}, input scale {want[1]}, epoch crop {want[2]}")
        R.update(res)

    classes = list(R["p2_isaid_r8_s0"]["final_per_class"]) if "r8" in args.configs else \
        list(next(iter(R.values()))["final_per_class"])

    def get(key, cfg):
        rs = [R[f"{SETTINGS[key][0]}_{cfg}_s{s}"] for s in SEEDS]
        return (np.array([r["final_miou"] for r in rs]),
                np.array([[r["final_per_class"][k] for k in classes] for r in rs]))

    out = {"seeds": list(SEEDS), "classes": classes, "configs": {}}
    seeds = lambda v: " ".join(f"{x:+.2f}" for x in v)
    for cfg in args.configs:
        (m1, p1), (mc, pc), (m2, p2) = get("native", cfg), get("c266", cfg), get("x2", cfg)
        fg = lambda p: p[:, 1:].mean(1)
        print(f"\n{cfg}")
        for lab, m, p in (("native", m1, p1), ("c266", mc, pc), ("x2", m2, p2)):
            print(f"  {lab:7s} mIoU {m.mean():.2f} +- {m.std(ddof=1):.2f}   "
                  f"fg-mIoU {fg(p).mean():.2f} +- {fg(p).std(ddof=1):.2f}")
        print(f"  context    (c266 - native) per seed {seeds(mc - m1)}  mean {np.mean(mc - m1):+.2f}")
        print(f"  resolution (x2 - c266)     per seed {seeds(m2 - mc)}  mean {np.mean(m2 - mc):+.2f}")
        print(f"  total      (x2 - native)   per seed {seeds(m2 - m1)}  mean {np.mean(m2 - m1):+.2f}")
        dc, dr = pc - p1, p2 - pc
        print(f"  {'class':20s} {'native':>6} {'c266':>6} {'x2':>6} | {'context':>7} "
              f"{'resol':>6} {'total':>6} | {'context per seed':>17}  {'resolution per seed':>19}")
        for j in np.argsort(-(dc + dr).mean(0)):
            print(f"  {classes[j]:20s} {p1[:, j].mean():6.1f} {pc[:, j].mean():6.1f} "
                  f"{p2[:, j].mean():6.1f} | {dc[:, j].mean():+7.1f} {dr[:, j].mean():+6.1f} "
                  f"{(dc + dr)[:, j].mean():+6.1f} | "
                  f"{' '.join(f'{v:+5.1f}' for v in dc[:, j])}  "
                  f"{' '.join(f'{v:+5.1f}' for v in dr[:, j]):>19}")
        out["configs"][cfg] = {
            "miou": {"native": m1.tolist(), "c266": mc.tolist(), "x2": m2.tolist()},
            "context": {k: dc[:, j].tolist() for j, k in enumerate(classes)},
            "resolution": {k: dr[:, j].tolist() for j, k in enumerate(classes)}}

    if {"r8", "probe"} <= set(args.configs):
        g = {k: (get(k, "r8")[0] - get(k, "probe")[0]).mean() for k in SETTINGS}
        print(f"\nLoRA r8 gain over the probe: " +
              ", ".join(f"{k} {v:+.2f}" for k, v in g.items()))

    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()