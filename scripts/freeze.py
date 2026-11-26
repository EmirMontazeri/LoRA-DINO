"""Freeze: build every number in the paper from the run records, in one place.

Stages (run in order; each writes to docs/freeze/ and reads only the run records and
the previous stages' outputs):

  registry   assign every protocol-2 run to its configuration family, check the
             families, and record each run's validation and test scores
  (next)     stats, tables, figures

Stage 'registry' -- checks, all of which must pass before anything is written:
  1. Every runs/p2_* and runs/p2n_* folder with a results.json is in exactly one
     family below or in EXCLUDED (with a reason); nothing is silently left out.
  2. Each family has exactly its expected seeds.  A run named ..._s<k> must have
     recorded seed k; a run without a suffix is identified by its recorded seed
     (p2_place_attn_late copies the legacy place_attn_late, which used seed 2).
  3. Within a family the recorded args are identical except seed, out and the
     nested-subset seed, which must be 12345 + seed for data-fraction runs.
  4. No run is stamped with a '-dirty' commit.
  5. Families marked 'test' have a test score for every run in
     runs/p2_test_scores.json; families marked 'val' have none; every scored run
     belongs to a family.
  6. Each results.json has a final mIoU and a final per-class IoU for every class
     of its dataset.

Runs are independent: within a configuration the three seeds are replicates, and
across configurations a shared seed number does not pair runs (the data order is
drawn after the model is built, which consumes the random stream differently per
method).  The one real pairing is the nested data-fraction chain of each seed,
whose runs share training images.  The stats stage uses this structure.

    uv run python scripts/freeze.py registry
"""
import argparse
import csv
import hashlib
import json
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

LOVEDA_CLASSES = ["background", "building", "road", "water", "barren", "forest", "agriculture"]
ISAID_CLASSES = ["background", "ship", "store_tank", "baseball_diamond", "tennis_court",
                 "basketball_court", "Ground_Track_Field", "Bridge", "Large_Vehicle",
                 "Small_Vehicle", "Helicopter", "Swimming_pool", "Roundabout",
                 "Soccer_ball_field", "plane", "Harbor"]
S3, S0 = (0, 1, 2), (0,)


def fam(study, dataset, split, seeds, label):
    return {"study": study, "dataset": dataset, "split": split, "seeds": seeds, "label": label}


# family (run name without _s<k>) -> study, dataset, scored split, expected seeds, label
FAMILIES = {
    # LoveDA, ViT-B, batch 32: rank sweep and full fine-tuning
    "p2_probe": fam("rank", "loveda", "test", S3, "Frozen probe"),
    **{f"p2_lora_r{r}": fam("rank", "loveda", "test", S3, f"LoRA r{r}") for r in (1, 2, 4, 8, 16, 32)},
    "p2_fullft_lr1e5": fam("full_ft", "loveda", "test", S3, "Full FT (backbone lr 1e-5)"),
    "p2_fullft_lr5e5": fam("full_ft", "loveda", "test", S0, "Full FT (backbone lr 5e-5)"),
    # LoveDA, batch 8: backbone scale
    **{f"p2_b8_vit{b}_{c}": fam("backbone", "loveda", "test", S3 if c == "r32" else S0,
                                f"ViT-{b.upper()} {'probe' if c == 'probe' else 'LoRA ' + c}")
       for b in ("s", "b", "l") for c in ("probe", "r8", "r32")},
    # LoveDA: nested data fractions (100% = p2_lora_r1 / p2_lora_r32)
    **{f"p2n_data{p:02d}_r{r}": fam("data", "loveda", "test", S3, f"LoRA r{r}, {p}% of Train")
       for p in (5, 10, 25, 50) for r in (1, 32)},
    # LoveDA: decoder heads, head layers, loss
    **{f"p2_{h}_{m}": fam("heads", "loveda", "test", S3, f"{h} head, {'LoRA r8' if m == 'lora_r8' else 'probe'}")
       for h in ("mlp", "mlpctx") for m in ("probe", "lora_r8")},
    "p2_hlspread_r8": fam("head_layers", "loveda", "test", S3, "LoRA r8, head on layers 3/6/9/12"),
    "p2_hl4_r8": fam("head_layers", "loveda", "test", S0, "LoRA r8, head on layers 9-12"),
    "p2_lovasz05": fam("loss", "loveda", "test", S3, "LoRA r8, CE + 0.5 Lovasz"),
    # LoveDA: adapter placement and LoRA sensitivity (screens, mostly n = 1)
    "p2_place_attn_all": fam("placement", "loveda", "test", S3, "r8 on q/k/v/o, all layers"),
    "p2_place_attn_late": fam("placement", "loveda", "test", (2,), "r8 on q/k/v/o, layers 6-11"),
    **{f"p2_place_{k}": fam("placement", "loveda", "test", S0, lab) for k, lab in (
        ("everything", "r8 on q/k/v/o + MLP, all layers"), ("mlp_all", "r8 on MLP, all layers"),
        ("mlp_late", "r8 on MLP, layers 6-11"), ("mlp_lr5e5", "r8 on MLP, LoRA lr 5e-5"),
        ("o_only", "r8 on attention output only"), ("qv_early", "r8 on q/v, layers 0-5"),
        ("qv_late", "r8 on q/v, layers 6-11"), ("qv_mlp", "r8 on q/v + MLP"))},
    **{f"p2_sens_r{r}_{k}": fam("sensitivity", "loveda", "test", S0, f"LoRA r{r}, {lab}")
       for r in (1, 32) for k, lab in (("a4", "alpha 4"), ("a16", "alpha 16"),
                                       ("lr1e3", "LoRA lr 1e-3"), ("lr5e5", "LoRA lr 5e-5"))},
    # LoveDA Urban -> Rural (validation only: the server scores both domains together)
    **{f"p2_u2r_{c}": fam("cross_domain", "loveda", "val", S3, f"Urban->Rural, {c if c == 'probe' else 'LoRA ' + c}")
       for c in ("probe", "r1", "r8", "r32")},
    # iSAID (validation only: no public test labels)
    **{f"p2_isaid_{c}": fam("isaid_rank", "isaid", "val", S3, c if c in ("probe", "fullft") else f"LoRA {c}")
       for c in ("probe", "r1", "r8", "r32", "fullft")},
    **{f"p2_isaid_{v}_{c}": fam("isaid_scale", "isaid", "val", S3, f"{v}, {c}")
       for v in ("x2", "c266") for c in ("probe", "r8")},
    **{f"p2_isaid_{h}_{c}": fam("isaid_heads", "isaid", "val", S3, f"{h} head, {c}")
       for h in ("mlp", "mlpctx") for c in ("probe", "r8")},
}

EXCLUDED = {
    **{f"p2_data{p:02d}_r{r}": "superseded non-nested data-fraction record; the paper uses p2n_* (PROVENANCE)"
       for p in (5, 10, 25, 50) for r in (1, 32)},
    "p2_repro_lora_r8": "reproduction check of p2_lora_r8_s0 on 1a5c1ae (PROVENANCE, decoder heads)",
}
ALLOWED_TO_DIFFER = {"seed", "out", "subset_seed"}


def family_of(name):
    return re.sub(r"_s\d+$", "", name)


def suffix_seed(name):
    m = re.search(r"_s(\d+)$", name)
    return int(m.group(1)) if m else None


def git_state():
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": sha, "dirty": dirty}
    except Exception as e:                      # not a git checkout: record why
        return {"commit": None, "dirty": None, "error": str(e)}


def mean_sd(xs):
    if not xs:
        return None, None
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else None)


def registry(args):
    runs_dir, out = Path(args.runs_dir), Path(args.out)
    scores_path = Path(args.test_scores)
    test = json.loads(scores_path.read_text())["runs"]
    fails, runs, families = [], {}, {}

    folders = sorted(d.name for d in runs_dir.iterdir()
                     if d.is_dir() and d.name.startswith(("p2_", "p2n_")) and (d / "results.json").is_file())
    by_family = {}
    for name in folders:
        f = family_of(name)
        if f in EXCLUDED:
            continue
        if f not in FAMILIES:
            fails.append(f"{name}: not in any family and not excluded")
            continue
        by_family.setdefault(f, []).append(name)

    for f, spec in FAMILIES.items():
        loaded = {n: json.loads((runs_dir / n / "results.json").read_text())
                  for n in by_family.get(f, [])}
        for n, res in loaded.items():
            k = suffix_seed(n)
            if k is not None and res["args"].get("seed") != k:
                fails.append(f"{n}: recorded seed {res['args'].get('seed')} does not match its name")
        names = sorted(loaded, key=lambda n: loaded[n]["args"].get("seed", -1))
        seeds = tuple(loaded[n]["args"].get("seed") for n in names)
        if seeds != spec["seeds"]:
            fails.append(f"{f}: seeds {seeds}, expected {spec['seeds']}")
        argsets = []
        for n in names:
            res = loaded[n]
            a = res["args"]
            classes = LOVEDA_CLASSES if spec["dataset"] == "loveda" else ISAID_CLASSES
            if a.get("dataset", "loveda") != spec["dataset"]:
                fails.append(f"{n}: dataset {a.get('dataset', 'loveda')}, family says {spec['dataset']}")
            if a.get("train_frac", 1.0) < 1.0 and a.get("subset_seed") not in (None, 12345 + a["seed"]):
                fails.append(f"{n}: subset_seed {a.get('subset_seed')} != 12345 + seed")
            if "dirty" in str(res.get("commit", "")):
                fails.append(f"{n}: commit {res.get('commit')} is dirty")
            pc = res.get("final_per_class") or {}
            if "final_miou" not in res or sorted(pc) != sorted(classes):
                fails.append(f"{n}: results.json lacks final_miou or a per-class IoU for every class")
                continue
            t = test.get(n)
            if spec["split"] == "test" and t is None:
                fails.append(f"{n}: no test score in {scores_path}")
            if spec["split"] == "val" and t is not None:
                fails.append(f"{n}: has a test score but its family is marked validation-only")
            argsets.append({k: v for k, v in a.items() if k not in ALLOWED_TO_DIFFER})
            runs[n] = {"family": f, "study": spec["study"], "dataset": spec["dataset"],
                       "seed": a["seed"], "commit": res["commit"],
                       "val_miou": res["final_miou"], "val_per_class": {c: pc[c] for c in classes},
                       "test_miou": t["test_miou"] if t else None,
                       "test_per_class": t["per_class"] if t else None,
                       "test_submission_id": t["submission_id"] if t else None}
        if argsets and any(json.dumps(x, sort_keys=True) != json.dumps(argsets[0], sort_keys=True)
                           for x in argsets[1:]):
            diff = sorted({k for x in argsets for k in set(x) | set(argsets[0])
                           if x.get(k) != argsets[0].get(k)})
            fails.append(f"{f}: args differ beyond seed/out/subset_seed: {diff}")
        families[f] = {**{k: (list(v) if isinstance(v, tuple) else v) for k, v in spec.items()},
                       "runs": names, "args": argsets[0] if argsets else None}

    unclaimed = sorted(set(test) - set(runs))
    if unclaimed:
        fails.append(f"test-scored runs outside every family: {unclaimed}")

    if fails:
        print(f"{len(fails)} check(s) failed -- nothing written:")
        for f in fails:
            print("  - " + f)
        sys.exit(1)

    out.mkdir(parents=True, exist_ok=True)
    doc = {"stage": "registry", "generated_at": git_state(),
           "inputs": {"test_scores": {"path": str(scores_path),
                                      "sha256": hashlib.sha256(scores_path.read_bytes()).hexdigest()}},
           "independence": "runs are independent replicates; nested data-fraction runs of one seed "
                           "share training images (chain = that seed)",
           "excluded": {f: EXCLUDED[f] for f in sorted(EXCLUDED)},
           "families": families, "runs": runs}
    (out / "registry.json").write_text(json.dumps(doc, indent=2))

    with open(out / "runs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "family", "study", "dataset", "seed", "commit", "val_miou", "test_miou"])
        for n in sorted(runs, key=lambda n: (runs[n]["study"], runs[n]["family"], runs[n]["seed"])):
            r = runs[n]
            w.writerow([n, r["family"], r["study"], r["dataset"], r["seed"], r["commit"],
                        f"{r['val_miou']:.4f}", "" if r["test_miou"] is None else f"{r['test_miou']:.4f}"])
    with open(out / "families.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "label", "study", "dataset", "n", "val_mean", "val_sd", "test_mean", "test_sd"])
        for f, spec in families.items():
            v = [runs[n]["val_miou"] for n in spec["runs"]]
            t = [runs[n]["test_miou"] for n in spec["runs"] if runs[n]["test_miou"] is not None]
            fmt = lambda x: "" if x is None else f"{x:.4f}"
            w.writerow([f, spec["label"], spec["study"], spec["dataset"], len(v),
                        *map(fmt, mean_sd(v)), *map(fmt, mean_sd(t))])

    n_test = sum(r["test_miou"] is not None for r in runs.values())
    print(f"all checks passed: {len(runs)} runs in {len(families)} families "
          f"({n_test} with test scores); {len(EXCLUDED)} families excluded with reasons")
    gs = doc["generated_at"]
    print(f"generated at commit {gs.get('commit')}{' (uncommitted changes present)' if gs.get('dirty') else ''}")
    print(f"wrote {out / 'registry.json'}, {out / 'runs.csv'}, {out / 'families.csv'}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("registry")
    r.add_argument("--runs-dir", default="runs")
    r.add_argument("--test-scores", default="runs/p2_test_scores.json")
    r.add_argument("--out", default="docs/freeze")
    args = ap.parse_args()
    if args.stage == "registry":
        registry(args)


if __name__ == "__main__":
    main()
