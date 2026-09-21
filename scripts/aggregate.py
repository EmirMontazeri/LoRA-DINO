"""Mean +/- std across SEEDS of one configuration.

    uv run python scripts/aggregate.py runs/lora_r8_s0 runs/lora_r8_s1 runs/lora_r8_s2

Refuses to run if the directories hold different configurations -- averaging
across ranks or batch sizes produces a number that looks like a noise floor
but is not one.
"""
import json
import statistics as st
import sys
from pathlib import Path

# Settings that change what the metric means. `seed` and `out` are excluded
# on purpose: varying them is exactly what this script is for.
COMPARED_ARGS = ["epochs", "batch", "crop", "lr", "val_subset"]


def ms(xs):
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def signature(run):
    """A canonical string describing everything except the seed."""
    args = run.get("args", {})
    return json.dumps({
        "lora": run.get("lora"),
        **{k: args.get(k) for k in COMPARED_ARGS},
    }, sort_keys=True)


def main():
    dirs = sys.argv[1:]
    if not dirs:
        raise SystemExit("usage: aggregate.py RUN_DIR [RUN_DIR ...]")
    runs = [json.loads((Path(d) / "results.json").read_text()) for d in dirs]

    # --- guard: every run must be the same configuration --------------------
    sigs = {}
    for d, r in zip(dirs, runs):
        sigs.setdefault(signature(r), []).append(d)
    if len(sigs) > 1:
        print(f"ERROR: {len(sigs)} different configurations passed in.\n")
        for s, ds in sigs.items():
            print(f"  {', '.join(ds)}")
            print(f"    {s}\n")
        raise SystemExit("aggregate.py averages SEEDS of ONE config. "
                         "Averaging across configs is not a noise floor.")

    seeds = [r.get("args", {}).get("seed") for r in runs]
    if len(set(seeds)) != len(seeds):
        print(f"WARNING: duplicate seeds {seeds} -- std will be understated.\n")

    # --- aggregate ----------------------------------------------------------
    mkey = "final_miou" if "final_miou" in runs[0] else "best_miou"
    ckey = "final_per_class" if "final_per_class" in runs[0] else "per_class"
    okey = "final_oa" if "final_oa" in runs[0] else "oa"

    lora = runs[0].get("lora")
    cfg = "linear probe" if not lora else \
        f"LoRA r={lora['rank']} alpha={lora['alpha']} targets={lora['targets']}"
    print(f"{len(runs)} run(s), seeds {seeds}, metric '{mkey}'")
    print(f"config: {cfg}\n")

    m, s = ms([r[mkey] for r in runs])
    print(f"  mIoU  {m:6.2f} +/- {s:4.2f}")
    o, os_ = ms([r[okey] for r in runs])
    print(f"  OA    {o:6.2f} +/- {os_:4.2f}\n")

    for c in runs[0][ckey]:
        cm, cs = ms([r[ckey][c] for r in runs])
        print(f"  {c:12s} {cm:6.2f} +/- {cs:4.2f}")

    if len(runs) > 1:
        print(f"\n  --> a difference from THIS config counts as real only "
              f"above ~{2 * s:.1f} mIoU")
    else:
        print("\n  --> single run: no noise estimate, do not quote a std")


if __name__ == "__main__":
    main()