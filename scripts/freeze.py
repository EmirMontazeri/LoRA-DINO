"""Freeze: build every number in the paper from the run records, in one place.

Stages (run in order; each writes to docs/freeze/ and reads only the run records and
the previous stages' outputs):

  registry   assign every protocol-2 run to its configuration family, check the
             families, and record each run's validation and test scores
  stats      every effect the paper cites, with intervals, from the registry
  tables     Tables 1-5 as LaTeX and CSV, from stats.json and the efficiency benchmark
  figures    Figs. 1-3 as PDF and PNG, with the plotted values as CSV
  supplement Tables S1-S20 as LaTeX and CSV, from stats.json, the registry and the
             diagnostic records (S19 and S20 were the paper's Table 6 and the batch-8
             block of its Table 5 until 2026-12-08)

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
  6. Each results.json has a final mIoU, a best-epoch mIoU and a final per-class
     IoU for every class of its dataset.

Stage 'stats' reads only docs/freeze/registry.json (its hash is recorded) and writes
docs/freeze/stats.json.  Methods (decided 2026-11-26; Section III-E of the paper):
  - family summaries: mean, SD, min, max and every run's value;
  - two configurations: Welch 95% interval for the difference of means, plus the
    run-level ordering ("all a above all b", "all a below all b" or "overlap"),
    which is a description, not a test; with n = 1 on either side only the
    difference is given;
  - trends over LoRA rank: OLS slope of mIoU on log2(rank) over all runs, t interval;
  - data fraction: per nested chain (one seed's runs share training images): the
    chain's OLS slope on log2(fraction), its 5% -> 100% gain and each fraction as a
    share of 100%; the mean slope with a t interval over chains; a test of whether
    the chains share one slope (F test, separate vs common slope, chain intercepts);
  - same-run val -> test shifts: paired by run, t interval of the mean shift;
  - val/test agreement: Pearson and Spearman correlation over runs;
  - best-epoch optimism: best-epoch minus final-epoch validation mIoU, per run.
The t and F distributions are computed here (regularised incomplete beta), so the
numbers do not depend on scipy; when scipy is installed they are checked against it.
At the end, numbers quoted in the project notes are recomputed and compared (to the
precision they were quoted at); a mismatch is reported, not fatal.

Runs are independent: within a configuration the three seeds are replicates, and
across configurations a shared seed number does not pair runs (the data order is
drawn after the model is built, which consumes the random stream differently per
method).  The one real pairing is the nested data-fraction chain of each seed,
whose runs share training images.  The stats stage uses this structure.

Stage 'tables' reads docs/freeze/stats.json and the run records listed in TABLE_INPUTS
(the efficiency benchmark; for Table 4 the check_dedup and rescore records and the
token-probe outputs) and writes docs/freeze/tables/:
one .tex (a booktabs tabular, to \\input inside the paper's table environment; captions
are written in the paper) and one .csv (full-precision values) per table, tables.md (all
five for reading) and manifest.json (input hashes).  It computes nothing new: every number
is read from stats.json or the benchmark.  Table 1's verdicts follow one rule from the two
95% intervals: holds = same conclusion on both splits (same sign, or neither excludes
zero); validation-only = the validation conclusion is not seen on test (vanishes,
reverses, or a difference appears only on test); untestable = no test score.  The
verdicts stated in the paper are compared and any difference is reported.  Checks (fatal):
the stats notes check passed; every benchmarked run is present, at its own batch with its
stored peak memory reproduced; both dedup records
pass at a clean commit; the rescored run reproduces its stored mIoU; the token-probe
records are the protocol-2 ones (Val or Train split as named, last.pt).

Stage 'figures' reads docs/freeze/stats.json and docs/freeze/registry.json and writes
docs/freeze/figures/: per figure a PDF (vector, fonts embedded, no creation date, for the
paper), a PNG preview and a CSV of exactly the values drawn; manifest.json records the
input hashes and the matplotlib version.  Like the tables it computes nothing new except
Fig. 3's per-class intervals (Welch, from the per-run class IoUs in the registry).  Checks
(fatal): the stats notes check passed; stats.json was computed from this registry (hash);
Fig. 1's refitted slopes equal stats.json; Fig. 3's per-class differences equal the
stats comparisons.  Needs matplotlib (only this stage).
  Fig. 1  LoveDA rank, validation vs test: every run, the mean per rank, the OLS line
          and its slope with 95% CI; frozen probe and full FT as reference bands (min-max).
  Fig. 2  LoveDA test: (a) backbone size at batch 8, probe (1 run) and LoRA r32 (3 runs);
          (b) labelled fraction, one thin line per nested chain, chain means thick, r1 and r32.
  Fig. 3  iSAID val, per foreground class, frozen probe and LoRA r8: the effect of 2x input
          split into resolution (x2 - c266) and context (c266 - native), 95% Welch CIs;
          classes ordered by LoRA r8's resolution effect.

Stage 'supplement' reads docs/freeze/stats.json, docs/freeze/registry.json and the run
records in SUPP_INPUTS (token-probe, readout, purity, confusion and logit-adjustment outputs,
the resolution ceilings, the iSAID training-length runs, the LoveDA dedup record, the
two efficiency benchmarks and the two power-limit benchmarks) and writes
docs/freeze/supplement/: S01-S20 as .tex (longtables whose header rows repeat on continued
pages) and .csv, supplement.md and manifest.json (input
hashes).  New numbers are only means, SDs, min/max over a configuration's runs, the
per-run differences in S10, the 65%-vs-100% changes in S18 and, in S12 and S14, the share
of each class's missed pixels that were predicted as background (from each run's confusion
matrix, per class and pooled over the non-background classes).  Checks (fatal): the stats
notes check passed; stats.json was computed from this registry; every confusion matrix,
logit-adjustment tau = 0 row and trained readout head reproduces its run's stored mIoU
(within 0.05), and every confusion matrix reproduces its record's per-class recall row by
row (rows are true classes); token-probe records are the protocol-2 ones; the purity records count the
same pixels as check_dedup; the training-length runs differ only in epochs; the class IoUs
of every family average to its mIoU; the power-limit records (S18) were measured at the
setting their name says, with the limit unchanged and no failed nvidia-smi query, with
power_bench.py committed and no code file edited, on the registry's runs of those names,
after the temperature levelled off (last-minute rise at most 1 C), and at 65% each run's
sustained training speed is within 5% of its efficiency benchmark (Table 5 or S20); S19's
published values are typed from the papers (PUBLISHED, with their sources) and its own rows
read from stats.json; S20's rows pass the same benchmark checks as Table 5 (trained at
batch 8: benchmarked at their own batch with the stored peak reproduced; ViT-B full FT:
benchmarked at batch 8).

    uv run python scripts/freeze.py registry
    uv run python scripts/freeze.py stats
    uv run python scripts/freeze.py tables
    uv run python scripts/freeze.py figures
    uv run python scripts/freeze.py supplement
"""
import argparse
import csv
from decimal import ROUND_HALF_UP, Decimal
import hashlib
import json
import math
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
    except Exception as e:
        return {"commit": None, "dirty": None, "error": str(e)}


def mean_sd(xs):
    if not xs:
        return None, None
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else None)


def registry(args):
    runs_dir, out = Path(args.runs_dir), Path(args.out)
    scores_path = Path(args.test_scores)
    test = json.loads(scores_path.read_text(encoding="utf-8"))["runs"]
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
        loaded = {n: json.loads((runs_dir / n / "results.json").read_text(encoding="utf-8"))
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
            if "final_miou" not in res or "best_miou" not in res or sorted(pc) != sorted(classes):
                fails.append(f"{n}: results.json lacks final_miou, best_miou or a per-class IoU for every class")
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
                       "val_best_miou": res["best_miou"], "val_best_epoch": res.get("best_epoch"),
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
    (out / "registry.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")

    with open(out / "runs.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run", "family", "study", "dataset", "seed", "commit", "val_miou", "test_miou"])
        for n in sorted(runs, key=lambda n: (runs[n]["study"], runs[n]["family"], runs[n]["seed"])):
            r = runs[n]
            w.writerow([n, r["family"], r["study"], r["dataset"], r["seed"], r["commit"],
                        f"{r['val_miou']:.4f}", "" if r["test_miou"] is None else f"{r['test_miou']:.4f}"])
    with open(out / "families.csv", "w", newline="", encoding="utf-8") as fh:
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


def _betacf(a, b, x):
    """Continued fraction for the incomplete beta function (modified Lentz)."""
    tiny, qab, qap, qam = 1e-300, a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 10000):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            return h
    raise ArithmeticError("incomplete beta did not converge")


def betainc(a, b, x):
    """Regularised incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log1p(-x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(x, df):
    tail = 0.5 * betainc(df / 2.0, 0.5, df / (df + x * x))
    return 1.0 - tail if x >= 0 else tail


def t_ppf(p, df):
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2.0
        lo, hi = (mid, hi) if t_cdf(mid, df) < p else (lo, mid)
    return (lo + hi) / 2.0


def f_sf(f, d1, d2):
    """P(F > f) for an F(d1, d2) variable."""
    return betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * f)) if f > 0 else 1.0


def check_against_scipy():
    try:
        from scipy import stats as ss
    except ImportError:
        return "scipy not installed: own t/F functions used unchecked"
    for df in (1.3, 2, 2.8, 4, 11, 16, 101):
        assert abs(t_ppf(0.975, df) - ss.t.ppf(0.975, df)) < 1e-7, df
    for f, d1, d2 in ((7.44, 2, 9), (0.5, 3, 7), (12.0, 1, 4)):
        assert abs(f_sf(f, d1, d2) - ss.f.sf(f, d1, d2)) < 1e-9, (f, d1, d2)
    return "t and F functions match scipy"


def summary(xs):
    xs = [float(x) for x in xs]
    if not xs:
        return None
    n, m = len(xs), st.mean(xs)
    out = {"n": n, "mean": m, "sd": st.stdev(xs) if n > 1 else None,
           "min": min(xs), "max": max(xs), "values": xs}
    if n > 1:
        h = t_ppf(0.975, n - 1) * out["sd"] / math.sqrt(n)
        out["ci_lo"], out["ci_hi"] = m - h, m + h
    return out


def ordering(a, b):
    if min(a) > max(b):
        return "all a above all b"
    if max(a) < min(b):
        return "all a below all b"
    return "overlap"


def welch(a, b):
    """Difference of means a - b with a Welch 95% interval (independent runs)."""
    d = st.mean(a) - st.mean(b)
    out = {"diff": d, "n_a": len(a), "n_b": len(b), "ordering": ordering(a, b)}
    if len(a) < 2 or len(b) < 2:
        out["note"] = "n = 1 on one side: difference only, no interval"
        return out
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = t_ppf(0.975, df) * se
    out.update({"se": se, "df": df, "ci_lo": d - h, "ci_hi": d + h})
    return out


def ols(x, y):
    n = len(x)
    mx, my = st.mean(x), st.mean(y)
    sxx = sum((xi - mx) ** 2 for xi in x)
    slope = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y)) / sxx
    icpt = my - slope * mx
    out = {"slope": slope, "intercept": icpt, "n": n}
    if n > 2:
        rss = sum((yi - icpt - slope * xi) ** 2 for xi, yi in zip(x, y))
        se = math.sqrt(rss / (n - 2) / sxx)
        h = t_ppf(0.975, n - 2) * se
        out.update({"se": se, "df": n - 2, "ci_lo": slope - h, "ci_hi": slope + h})
    return out


def _ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i])
    r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return r


def pearson(x, y):
    mx, my = st.mean(x), st.mean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


def slope_heterogeneity(chains):
    """F test: one slope per chain vs a common slope, each chain with its own intercept."""
    def rss_common():
        xs = [x - st.mean(c[0]) for c in chains for x in c[0]]
        ys = [y - st.mean(c[1]) for c in chains for y in c[1]]
        b = sum(a * c for a, c in zip(xs, ys)) / sum(a * a for a in xs)
        return sum((c - b * a) ** 2 for a, c in zip(xs, ys))
    rss_sep = 0.0
    for x, y in chains:
        fit = ols(x, y)
        rss_sep += sum((yi - fit["intercept"] - fit["slope"] * xi) ** 2 for xi, yi in zip(x, y))
    k, n = len(chains), sum(len(c[0]) for c in chains)
    d1, d2 = k - 1, n - 2 * k
    f = ((rss_common() - rss_sep) / d1) / (rss_sep / d2)
    return {"F": f, "df1": d1, "df2": d2, "p": f_sf(f, d1, d2)}


def _cmp(cid, a, b, note=""):
    return (cid, a, b, note)


COMPARISONS = [
    # LoveDA, ViT-B, batch 32
    *[_cmp(f"r{r}_vs_probe", f"p2_lora_r{r}", "p2_probe") for r in (1, 2, 4, 8, 16, 32)],
    _cmp("r32_vs_r1", "p2_lora_r32", "p2_lora_r1"),
    _cmp("fullft_vs_probe", "p2_fullft_lr1e5", "p2_probe"),
    _cmp("fullft_vs_r8", "p2_fullft_lr1e5", "p2_lora_r8"),
    _cmp("fullft_vs_r32", "p2_fullft_lr1e5", "p2_lora_r32"),
    _cmp("fullft_lr5e5_vs_lr1e5", "p2_fullft_lr5e5", "p2_fullft_lr1e5", "screen, n = 1"),
    # LoveDA, backbone scale at batch 8
    *[_cmp(f"vit{b}_r32_vs_probe", f"p2_b8_vit{b}_r32", f"p2_b8_vit{b}_probe", "probe n = 1") for b in "sbl"],
    _cmp("vitb_r32_vs_vits_r32", "p2_b8_vitb_r32", "p2_b8_vits_r32"),
    _cmp("vitl_r32_vs_vitb_r32", "p2_b8_vitl_r32", "p2_b8_vitb_r32"),
    _cmp("vitl_r32_vs_vits_r32", "p2_b8_vitl_r32", "p2_b8_vits_r32"),
    _cmp("vitb_r32_b8_vs_b32", "p2_b8_vitb_r32", "p2_lora_r32", "same model, batch 8 vs 32"),
    _cmp("vitl_r32_b8_vs_vitb_fullft_b32", "p2_b8_vitl_r32", "p2_fullft_lr1e5", "batch confound: 8 vs 32"),
    # LoveDA heads, head layers, loss
    _cmp("mlp_vs_linear_probe", "p2_mlp_probe", "p2_probe"),
    _cmp("mlpctx_vs_linear_probe", "p2_mlpctx_probe", "p2_probe"),
    _cmp("mlpctx_vs_mlp_probe", "p2_mlpctx_probe", "p2_mlp_probe"),
    _cmp("mlp_vs_linear_r8", "p2_mlp_lora_r8", "p2_lora_r8"),
    _cmp("mlpctx_vs_linear_r8", "p2_mlpctx_lora_r8", "p2_lora_r8"),
    _cmp("mlpctx_vs_mlp_r8", "p2_mlpctx_lora_r8", "p2_mlp_lora_r8"),
    _cmp("r8_vs_probe_mlp_head", "p2_mlp_lora_r8", "p2_mlp_probe", "same head: MLP"),
    _cmp("r8_vs_probe_mlpctx_head", "p2_mlpctx_lora_r8", "p2_mlpctx_probe", "same head: MLP + context"),
    _cmp("hlspread_vs_last_r8", "p2_hlspread_r8", "p2_lora_r8"),
    _cmp("hl4_vs_last_r8", "p2_hl4_r8", "p2_lora_r8", "screen, n = 1"),
    _cmp("lovasz_vs_ce_r8", "p2_lovasz05", "p2_lora_r8"),
    # LoveDA placement and sensitivity (screens against the default configuration)
    _cmp("place_attn_all_vs_r16", "p2_place_attn_all", "p2_lora_r16", "matched parameter count"),
    *[_cmp(f"place_{k}_vs_r8", f"p2_place_{k}", "p2_lora_r8", "screen, n = 1")
      for k in ("attn_late", "everything", "mlp_all", "mlp_late", "mlp_lr5e5", "o_only",
                "qv_early", "qv_late", "qv_mlp")],
    *[_cmp(f"sens_r{r}_{k}_vs_default", f"p2_sens_r{r}_{k}", f"p2_lora_r{r}", "screen, n = 1")
      for r in (1, 32) for k in ("a4", "a16", "lr1e3", "lr5e5")],
    # LoveDA Urban -> Rural (validation only)
    *[_cmp(f"u2r_r{r}_vs_probe", f"p2_u2r_r{r}", "p2_u2r_probe") for r in (1, 8, 32)],
    _cmp("u2r_r32_vs_r1", "p2_u2r_r32", "p2_u2r_r1"),
    # iSAID (validation only)
    *[_cmp(f"isaid_{c}_vs_probe", f"p2_isaid_{c}", "p2_isaid_probe") for c in ("r1", "r8", "r32", "fullft")],
    _cmp("isaid_r32_vs_r1", "p2_isaid_r32", "p2_isaid_r1"),
    _cmp("isaid_fullft_vs_r32", "p2_isaid_fullft", "p2_isaid_r32"),
    _cmp("isaid_mlp_vs_linear_probe", "p2_isaid_mlp_probe", "p2_isaid_probe"),
    _cmp("isaid_mlpctx_vs_linear_probe", "p2_isaid_mlpctx_probe", "p2_isaid_probe"),
    _cmp("isaid_mlpctx_vs_mlp_probe", "p2_isaid_mlpctx_probe", "p2_isaid_mlp_probe"),
    _cmp("isaid_mlp_vs_linear_r8", "p2_isaid_mlp_r8", "p2_isaid_r8"),
    _cmp("isaid_mlpctx_vs_linear_r8", "p2_isaid_mlpctx_r8", "p2_isaid_r8"),
    _cmp("isaid_mlpctx_vs_mlp_r8", "p2_isaid_mlpctx_r8", "p2_isaid_mlp_r8"),
    _cmp("isaid_r8_vs_probe_mlp_head", "p2_isaid_mlp_r8", "p2_isaid_mlp_probe", "same head: MLP"),
    _cmp("isaid_r8_vs_probe_mlpctx_head", "p2_isaid_mlpctx_r8", "p2_isaid_mlpctx_probe", "same head: MLP + context"),
    *[_cmp(f"isaid_x2_vs_native_{c}", f"p2_isaid_x2_{c}", f"p2_isaid_{c}", "2x input upscaling")
      for c in ("probe", "r8")],
    *[_cmp(f"isaid_c266_vs_native_{c}", f"p2_isaid_c266_{c}", f"p2_isaid_{c}", "context effect")
      for c in ("probe", "r8")],
    *[_cmp(f"isaid_x2_vs_c266_{c}", f"p2_isaid_x2_{c}", f"p2_isaid_c266_{c}", "resolution effect")
      for c in ("probe", "r8")],
]

TRENDS = {
    "loveda_rank": {r: f"p2_lora_r{r}" for r in (1, 2, 4, 8, 16, 32)},
    "isaid_rank": {r: f"p2_isaid_r{r}" for r in (1, 8, 32)},
    "u2r_rank": {r: f"p2_u2r_r{r}" for r in (1, 8, 32)},
}
FRACTIONS = (5, 10, 25, 50, 100)
SENSITIVITY = {1: ["p2_lora_r1", "p2_sens_r1_a4", "p2_sens_r1_a16", "p2_sens_r1_lr1e3", "p2_sens_r1_lr5e5"],
               32: ["p2_lora_r32", "p2_sens_r32_a4", "p2_sens_r32_a16", "p2_sens_r32_lr1e3", "p2_sens_r32_lr5e5"]}

NOTES = [
    ("families.p2_probe.val.mean", "48.75"), ("families.p2_lora_r32.val.mean", "53.93"),
    ("families.p2_lora_r32.test.mean", "52.78"), ("families.p2_fullft_lr1e5.val.mean", "53.00"),
    ("families.p2_fullft_lr1e5.test.mean", "53.77"), ("families.p2_b8_vits_r32.test.mean", "51.27"),
    ("families.p2_b8_vitb_r32.test.mean", "52.40"), ("families.p2_b8_vitl_r32.test.mean", "54.33"),
    ("families.p2_u2r_r8.val.mean", "41.28"), ("families.p2_sens_r1_lr1e3.val.mean", "52.77"),
    ("families.p2_sens_r1_lr1e3.test.mean", "50.80"),
    ("families.p2_isaid_probe.val.mean", "53.48"), ("families.p2_isaid_r1.val.mean", "60.89"),
    ("families.p2_isaid_r8.val.mean", "63.26"), ("families.p2_isaid_r32.val.mean", "64.32"),
    ("families.p2_isaid_fullft.val.mean", "66.50"),
    ("comparisons.r1_vs_probe.test.diff", "+2.0"), ("comparisons.r8_vs_probe.test.diff", "+2.1"),
    ("comparisons.r8_vs_probe.val.diff", "+4.1"), ("comparisons.r32_vs_r1.val.diff", "+2.38"),
    ("comparisons.fullft_vs_r32.test.diff", "+0.98"),
    ("comparisons.vits_r32_vs_probe.val.diff", "+2.74"), ("comparisons.vitb_r32_vs_probe.val.diff", "+4.24"),
    ("comparisons.vitl_r32_vs_probe.val.diff", "+5.05"), ("comparisons.vits_r32_vs_probe.test.diff", "+2.9"),
    ("comparisons.vitb_r32_vs_probe.test.diff", "+1.7"), ("comparisons.vitl_r32_vs_probe.test.diff", "+2.9"),
    ("comparisons.mlp_vs_linear_probe.test.diff", "+1.33"), ("comparisons.mlpctx_vs_mlp_probe.test.diff", "+0.45"),
    ("comparisons.mlpctx_vs_linear_r8.test.diff", "+0.07"),
    ("comparisons.isaid_mlp_vs_linear_probe.val.diff", "+4.1"),
    ("comparisons.isaid_mlpctx_vs_mlp_probe.val.diff", "+1.3"),
    ("comparisons.isaid_mlp_vs_linear_r8.val.diff", "+1.4"), ("comparisons.isaid_mlpctx_vs_mlp_r8.val.diff", "-0.7"),
    ("comparisons.isaid_fullft_vs_r32.val.diff", "+2.18"),
    ("comparisons.isaid_x2_vs_native_r8.val.diff", "+1.05"), ("comparisons.isaid_c266_vs_native_r8.val.diff", "-2.79"),
    ("comparisons.isaid_x2_vs_c266_r8.val.diff", "+3.84"),
    ("comparisons.isaid_x2_vs_native_r8.val.per_class.Small_Vehicle", "+9.1"),
    ("comparisons.isaid_x2_vs_c266_r8.val.per_class.Small_Vehicle", "+11.2"),
    ("trends.loveda_rank.val.slope", "+0.41"), ("trends.loveda_rank.test.slope", "+0.06"),
    ("trends.loveda_rank.test.ci_lo", "-0.04"), ("trends.loveda_rank.test.ci_hi", "+0.17"),
    ("trends.isaid_rank.val.slope", "+0.69"),
    *[(f"data_fraction.r32.test.fraction_means.{p}", v) for p, v in zip(FRACTIONS, ("48.97", "51.07", "51.39", "52.13", "52.78"))],
    *[(f"data_fraction.r32.val.fraction_means.{p}", v) for p, v in zip(FRACTIONS, ("49.53", "51.17", "52.20", "52.80", "53.93"))],
    ("shifts.p2_lora_r1.mean", "+1.05"), ("shifts.p2_lora_r32.mean", "-1.15"),
    ("correlation.rank_sweep_lora.pearson", "0.05"),
]


def _get(doc, path):
    cur = doc
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def stats(args):
    reg_path, out = Path(args.registry), Path(args.out)
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    if reg.get("stage") != "registry":
        sys.exit(f"{reg_path} is not a registry file")
    F, RUNS = reg["families"], reg["runs"]

    def vals(fam, split):
        v = [RUNS[n][f"{split}_miou"] for n in F[fam]["runs"]]
        return v if all(x is not None for x in v) else None

    def class_means(fam, split):
        pcs = [RUNS[n][f"{split}_per_class"] for n in F[fam]["runs"]]
        if any(p is None for p in pcs):
            return None
        return {c: st.mean(p[c] for p in pcs) for c in pcs[0]}

    doc = {"stage": "stats", "generated_at": git_state(),
           "inputs": {"registry": {"path": str(reg_path),
                                   "sha256": hashlib.sha256(reg_path.read_bytes()).hexdigest(),
                                   "generated_at": reg.get("generated_at")}},
           "distributions": check_against_scipy()}

    # families
    fams = {}
    for f, spec in F.items():
        entry = {"label": spec["label"], "study": spec["study"], "dataset": spec["dataset"],
                 "runs": spec["runs"]}
        for split in ("val", "test"):
            v = vals(f, split)
            entry[split] = summary(v) if v else None
            if v:
                entry[split]["per_class"] = class_means(f, split)
        if spec["dataset"] == "isaid":
            fg = [st.mean(x for c, x in RUNS[n]["val_per_class"].items() if c != "background")
                  for n in spec["runs"]]
            entry["val_fg"] = summary(fg)
        fams[f] = entry
    doc["families"] = fams

    # comparisons
    comps = {}
    for cid, a, b, note in COMPARISONS:
        if a not in F or b not in F:
            sys.exit(f"comparison {cid}: unknown family {a if a not in F else b}")
        c = {"a": a, "b": b, "note": note}
        for split in ("val", "test"):
            va, vb = vals(a, split), vals(b, split)
            if va and vb:
                r = welch(va, vb)
                ca, cb = class_means(a, split), class_means(b, split)
                r["per_class"] = {k: ca[k] - cb[k] for k in ca}
                c[split] = r
        comps[cid] = c
    doc["comparisons"] = comps

    # rank trends
    trends = {}
    for tid, spec in TRENDS.items():
        t = {"families": {str(r): f for r, f in spec.items()}}
        for split in ("val", "test"):
            xs, ys = [], []
            for r, f in spec.items():
                v = vals(f, split)
                if not v:
                    break
                xs += [math.log2(r)] * len(v)
                ys += v
            else:
                t[split] = {**ols(xs, ys), "x": "log2(rank)"}
        trends[tid] = t
    doc["trends"] = trends

    # data fraction (nested chains: one per seed)
    def chain_runs(r, seed):
        return [f"p2n_data{p:02d}_r{r}_s{seed}" if p < 100 else f"p2_lora_r{r}_s{seed}" for p in FRACTIONS]
    data = {}
    for r in (1, 32):
        data[f"r{r}"] = {}
        for split in ("val", "test"):
            chains, out_chains = [], {}
            for seed in (0, 1, 2):
                names = chain_runs(r, seed)
                ys = [RUNS[n][f"{split}_miou"] for n in names]
                xs = [math.log2(p / 100) for p in FRACTIONS]
                fit = ols(xs, ys)
                chains.append((xs, ys))
                out_chains[str(seed)] = {"runs": names, "values": ys, "slope": fit["slope"],
                                         "gain_5_to_100": ys[-1] - ys[0],
                                         "share_of_100": {str(p): 100 * y / ys[-1] for p, y in zip(FRACTIONS, ys)},
                                         "monotone": all(b > a for a, b in zip(ys, ys[1:]))}
            slopes = [c["slope"] for c in out_chains.values()]
            data[f"r{r}"][split] = {
                "chains": out_chains,
                "fraction_means": {str(p): st.mean(c["values"][i] for c in out_chains.values())
                                   for i, p in enumerate(FRACTIONS)},
                "slope_over_chains": summary(slopes),
                "slope_heterogeneity": slope_heterogeneity(chains),
                "x": "log2(fraction)"}
        # r32 vs r1 at the same fraction and chain (same training images)
    pairs = {}
    for split in ("val", "test"):
        wins = []
        for seed in (0, 1, 2):
            for n32, n1 in zip(chain_runs(32, seed), chain_runs(1, seed)):
                wins.append(RUNS[n32][f"{split}_miou"] > RUNS[n1][f"{split}_miou"])
        pairs[split] = {"r32_above_r1": sum(wins), "of": len(wins)}
    data["r32_vs_r1_same_images"] = pairs
    doc["data_fraction"] = data

    # same-run val -> test shifts (paired by run)
    shifts = {}
    for f, spec in F.items():
        if spec["dataset"] == "loveda" and spec["split"] == "test" and len(spec["runs"]) > 1:
            shifts[f] = summary([RUNS[n]["test_miou"] - RUNS[n]["val_miou"] for n in spec["runs"]])
    doc["shifts"] = shifts

    # val/test agreement
    sets = {"rank_sweep_lora": [n for r in (1, 2, 4, 8, 16, 32) for n in F[f"p2_lora_r{r}"]["runs"]],
            "all_test_runs": sorted(n for n, x in RUNS.items() if x["test_miou"] is not None)}
    corr = {}
    for k, names in sets.items():
        v = [RUNS[n]["val_miou"] for n in names]
        t = [RUNS[n]["test_miou"] for n in names]
        corr[k] = {"n": len(names), "pearson": pearson(v, t), "spearman": pearson(_ranks(v), _ranks(t)),
                   "val_range": max(v) - min(v), "test_range": max(t) - min(t)}
    doc["correlation"] = corr

    noise = {f: {"val_sd": fams[f]["val"]["sd"], "test_sd": fams[f]["test"]["sd"]}
             for f in F if fams[f]["test"] and fams[f]["test"]["n"] == 3 and F[f]["study"] != "data"}
    doc["seed_noise"] = {
        "families": noise,
        "pooled_val_sd": math.sqrt(st.mean(x["val_sd"] ** 2 for x in noise.values())),
        "pooled_test_sd": math.sqrt(st.mean(x["test_sd"] ** 2 for x in noise.values())),
        "val_sd_larger_in": sum(x["val_sd"] > x["test_sd"] for x in noise.values()), "of": len(noise)}

    gaps = {n: RUNS[n]["val_best_miou"] - RUNS[n]["val_miou"] for n in RUNS}
    groups = {}
    for n, g in gaps.items():
        groups.setdefault(f"{RUNS[n]['dataset']}/{RUNS[n]['study']}", []).append(g)
    doc["best_epoch"] = {
        "per_run": gaps,
        "by_dataset": {ds: {"median": st.median(v), **summary(v)} for ds in ("loveda", "isaid")
                       for v in [[g for n, g in gaps.items() if RUNS[n]["dataset"] == ds]]},
        "by_study": {k: {"median": st.median(v), **summary(v)} for k, v in sorted(groups.items())}}

    sens = {}
    for r, famlist in SENSITIVITY.items():
        names = [F[f]["runs"][0] for f in famlist]
        rows = {n: {"val": RUNS[n]["val_miou"], "test": RUNS[n]["test_miou"]} for n in names}
        for split in ("val", "test"):
            for i, n in enumerate(sorted(names, key=lambda n: -rows[n][split]), 1):
                rows[n][f"{split}_rank"] = i
        sens[f"r{r}"] = rows
    allrows = {n: v for d in sens.values() for n, v in d.items()}
    for split in ("val", "test"):
        for i, n in enumerate(sorted(allrows, key=lambda n: -allrows[n][split]), 1):
            allrows[n][f"{split}_rank_all"] = i
    doc["sensitivity"] = sens

    checks = []
    for path, text in NOTES:
        v = _get(doc, path)
        dp = len(text.split(".")[1]) if "." in text else 0
        ok = v is not None and abs(v - float(text)) <= 0.5 * 10 ** -dp + 1e-9
        checks.append({"path": path, "notes": text, "freeze": v, "match": ok})
    doc["notes_check"] = checks

    out.mkdir(parents=True, exist_ok=True)
    (out / "stats.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")

    def ci(x):
        return f"{x['diff']:+.2f} [{x['ci_lo']:+.2f}, {x['ci_hi']:+.2f}]" if "ci_lo" in x else f"{x['diff']:+.2f} (n=1)"
    print(f"distributions: {doc['distributions']}")
    print("key effects (val | test), Welch 95% CI:")
    for cid in ("r1_vs_probe", "r8_vs_probe", "r32_vs_r1", "fullft_vs_r32", "vitl_r32_vs_vitb_r32",
                "mlpctx_vs_linear_probe", "mlpctx_vs_linear_r8"):
        c = comps[cid]
        print(f"  {cid:<24} {ci(c['val'])} ({c['val']['ordering']}) | {ci(c['test'])} ({c['test']['ordering']})")
    for tid in ("loveda_rank", "isaid_rank"):
        t = trends[tid]
        print(f"  {tid} slope per doubling: " + " | ".join(
            f"{s} {t[s]['slope']:+.3f} [{t[s]['ci_lo']:+.3f}, {t[s]['ci_hi']:+.3f}]" for s in ("val", "test") if s in t))
    d = data["r32"]["test"]
    print(f"  data r32 test: chain slopes {[round(c['slope'], 2) for c in d['chains'].values()]}, "
          f"heterogeneity p = {d['slope_heterogeneity']['p']:.3f}")
    c = corr["rank_sweep_lora"]
    print(f"  val/test correlation, 18 rank-sweep runs: Pearson {c['pearson']:.3f}, Spearman {c['spearman']:.3f}")
    bad = [x for x in checks if not x["match"]]
    print(f"notes check: {len(checks) - len(bad)}/{len(checks)} quoted numbers reproduced")
    for x in bad:
        print(f"  - {x['path']}: notes {x['notes']}, freeze {x['freeze']}")
    gs = doc["generated_at"]
    print(f"generated at commit {gs.get('commit')}{' (uncommitted changes present)' if gs.get('dirty') else ''}")
    print(f"wrote {out / 'stats.json'}")


_TEX = [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
        ("±", r"$\pm$"), ("→", r"$\rightarrow$"), ("×", r"$\times$"), ("≈", r"$\approx$"),
        ("≤", r"$\leq$"), ("≥", r"$\geq$"), ("Δ", r"$\Delta$"), ("†", r"$^\dagger$"),
        ("‡", r"$^\ddagger$"), ("*", r"$^{*}$"), ("↑", r"$^{\uparrow}$"), ("↓", r"$^{\downarrow}$"),
        ("–", "--"), ("−", r"$-$"), ("á", r"\'{a}"), ("<", r"$<$"), (">", r"$>$"), ("τ", r"$\tau$"), ("°", r"$^\circ$")]


def tex(s):
    s = str(s)
    for a, b in _TEX:
        s = s.replace(a, b)
    return re.sub(r"(?<![\w.\-])-(?=\d)", r"$-$", s)


def render(align, head, body):
    """One table as LaTeX (booktabs tabular, to \\input inside the paper's table environment)
    and as Markdown.  head: header rows, each a list of text or (text, span); body: rows of
    text, "mid" for a rule, or ("group", text) for a block label."""
    ncol = len(re.findall(r"p\{[^}]*\}|[lcr]", re.sub(r">\{[^}]*\}", "", align.replace("@{}", ""))))
    lines = [f"\\begin{{tabular}}{{{align}}}", r"\toprule"]
    for row in head:
        cells, rules, col = [], [], 1
        for c in row:
            text, span = (c, 1) if isinstance(c, str) else c
            cells.append(tex(text) if span == 1 else f"\\multicolumn{{{span}}}{{c}}{{{tex(text)}}}")
            if span > 1:
                rules.append(f"\\cmidrule(lr){{{col}-{col + span - 1}}}")
            col += span
        lines.append(" & ".join(cells) + r" \\")
        if rules:
            lines.append(" ".join(rules))
    lines.append(r"\midrule")
    for row in body:
        if row == "mid":
            lines.append(r"\midrule")
        elif isinstance(row, tuple):
            lines.append(f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{{tex(row[1])}}}}} \\\\")
        else:
            lines.append(" & ".join(tex(c) for c in row) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]

    labels = [""] * ncol
    for row in head:
        col = 0
        for c in row:
            text, span = (c, 1) if isinstance(c, str) else c
            for k in range(col, col + span):
                labels[k] = (labels[k] + " " + text).strip()
            col += span
    md = ["| " + " | ".join(labels) + " |", "|" + "---|" * ncol]
    for row in body:
        if row == "mid":
            continue
        cells = [f"*{row[1]}*"] + [""] * (ncol - 1) if isinstance(row, tuple) else list(row)
        if not isinstance(row, tuple):
            cells = [c.replace("|", "/").replace("*", "\\*") for c in cells]
        md.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n", "\n".join(md) + "\n"


def _longtable(tex_s, label):
    """A supplementary table (rendered as a tabular) as a longtable: it may continue on the
    next page, where its header rows repeat under a '(continued)' line.  The longtable must
    be set outside a float (supplement_tgrs.tex sets every table in place)."""
    lines = tex_s.rstrip("\n").split("\n")
    start = next((i for i, l in enumerate(lines) if l.startswith("\\begin{tabular}{")), None)
    if start is None:
        raise ValueError(f"{label}: not a rendered tabular")
    pre, lines = lines[:start], lines[start:]          # e.g. a \tabcolsep setting
    if not (lines[0].startswith("\\begin{tabular}{") and lines[1] == "\\toprule"
            and lines[-1] == "\\end{tabular}"):
        raise ValueError(f"{label}: not a rendered tabular")
    align = lines[0][len("\\begin{tabular}{"):-1]
    ncol = len(re.findall(r"p\{[^}]*\}|[lcr]", re.sub(r">\{[^}]*\}", "", align.replace("@{}", ""))))
    k = lines.index("\\midrule")                      # the rule under the header rows
    head = lines[2:k]
    cont = f"\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\textit{{Table {label} (continued)}}}} \\\\"
    out = ([f"\\begin{{longtable}}{{{align}}}", "\\toprule", *head, "\\midrule", "\\endfirsthead",
            cont, "\\toprule", *head, "\\midrule", "\\endhead"]
           + lines[k + 1:-1] + ["\\end{longtable}"])
    return "\n".join(pre + out) + "\n"


def _ms(s, dp=2):
    """mean ± SD of a family summary; a single run is marked with a dagger."""
    if s is None:
        return "–"
    return f"{s['mean']:.{dp}f}†" if s["n"] == 1 else f"{s['mean']:.{dp}f} ± {s['sd']:.{dp}f}"


_MARK = {"all a above all b": "↑", "all a below all b": "↓"}


def _d(x, key="diff", dp=2):
    """Difference (or slope) with its 95% interval; arrows mark run-level orderings."""
    if x is None:
        return "–"
    m = _MARK.get(x.get("ordering"), "")
    if "ci_lo" not in x:
        return f"{x[key]:+.{dp}f}{m}"
    return f"{x[key]:+.{dp}f} [{x['ci_lo']:+.{dp}f}, {x['ci_hi']:+.{dp}f}]{m}"


def _sig(x):
    return 1 if x["ci_lo"] > 0 else -1 if x["ci_hi"] < 0 else 0


def _verdict(v, t):
    """Validation conclusion checked on test, from the two intervals."""
    if t is None:
        return "untestable", "no test score (validation only)"
    a, b = _sig(v), _sig(t)
    if a == b:
        return "holds", "same direction" if a else "no difference on either split"
    if a and not b:
        return "validation-only", "vanishes on test"
    if b and not a:
        return "validation-only", "difference on test only"
    return "validation-only", "reverses on test"


def _sig3(x):
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 10 else f"{x:.2f}"


def _r1(x):
    """One decimal, ties rounded up (98.25 -> 98.3, as written in PROVENANCE)."""
    return str(Decimal(f"{x:.6f}").quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _params(n):
    return f"{n / 1e3:.1f}K" if n < 1e6 else f"{n / 1e6:.2f}M"


LEDGER = [
    ("adapt_r1", "Adaptation and capacity", "LoRA r1 − frozen probe", "cmp", "r1_vs_probe", "holds"),
    ("adapt_r8", "Adaptation and capacity", "LoRA r8 − frozen probe", "cmp", "r8_vs_probe", "holds"),
    ("rank_slope", "Adaptation and capacity", "Rank r1–r32, slope per doubling", "trend", "loveda_rank",
     "validation-only"),
    ("r32_vs_r1", "Adaptation and capacity", "LoRA r32 − r1", "cmp", "r32_vs_r1", "validation-only"),
    ("fullft_vs_r32", "Adaptation and capacity", "Full FT − LoRA r32", "cmp", "fullft_vs_r32",
     "validation-only"),
    ("vitl_vs_vitb", "Adaptation and capacity", "ViT-L − ViT-B, LoRA r32 (batch 8)", "cmp",
     "vitl_r32_vs_vitb_r32", "holds"),
    ("interaction", "Adaptation and capacity", "LoRA gain grows S < B < L (r32, batch 8)", "monotone",
     ["vits_r32_vs_probe", "vitb_r32_vs_probe", "vitl_r32_vs_probe"], "validation-only"),
    ("labels", "Labels (nested chains)", "5% → 100% of labels, gain > 0", "chains", None, "holds"),
    ("labels_rank", "Labels (nested chains)", "LoRA r32 > r1 at the same images", "pairs", None,
     "validation-only"),
    ("mlp_probe", "Heads, head layers, loss", "MLP − linear head, frozen", "cmp", "mlp_vs_linear_probe", None),
    ("mlpctx_probe", "Heads, head layers, loss", "MLP + context − linear head, frozen", "cmp",
     "mlpctx_vs_linear_probe", "holds"),
    ("mlp_r8", "Heads, head layers, loss", "MLP − linear head, LoRA r8", "cmp", "mlp_vs_linear_r8", None),
    ("mlpctx_r8", "Heads, head layers, loss", "MLP + context − linear head, LoRA r8", "cmp",
     "mlpctx_vs_linear_r8", "holds"),
    ("head_layers", "Heads, head layers, loss", "Layers 3/6/9/12 − last layer, LoRA r8", "cmp",
     "hlspread_vs_last_r8", "holds"),
    ("lovasz", "Heads, head layers, loss", "CE + 0.5 Lovász − CE, LoRA r8", "cmp", "lovasz_vs_ce_r8", "holds"),
    ("qkvo", "Placement", "q/k/v/o r8 − q/v r16 (matched params)", "cmp", "place_attn_all_vs_r16", None),
    ("u2r_rank", "Urban → Rural (server scores both domains together)", "Rank r1–r32, slope per doubling",
     "trend", "u2r_rank", "untestable"),
]


def table1(S):
    C, T, D = S["comparisons"], S["trends"], S["data_fraction"]
    body, rows, group = [], [], None
    for rid, grp, text, kind, src, expect in LEDGER:
        rec = {"id": rid, "group": grp, "comparison": text, "kind": kind,
               "source": src if isinstance(src, str) or src is None else " ".join(src)}
        if kind in ("cmp", "trend"):
            x = C[src] if kind == "cmp" else T[src]
            key = "diff" if kind == "cmp" else "slope"
            v, t = x.get("val"), x.get("test")
            verdict, detail = _verdict(v, t)
            cells = (_d(v, key), _d(t, key))
            for split, y in (("val", v), ("test", t)):
                rec.update({f"{split}_estimate": y and y[key], f"{split}_ci_lo": y and y.get("ci_lo"),
                            f"{split}_ci_hi": y and y.get("ci_hi"),
                            f"{split}_ordering": y and y.get("ordering")})
        elif kind == "monotone":
            d = {split: [C[c][split]["diff"] for c in src] for split in ("val", "test")}
            mono = {split: all(b > a for a, b in zip(v, v[1:])) for split, v in d.items()}
            verdict, detail = (("holds", "same order") if mono["val"] == mono["test"] else
                               ("validation-only", "order not on test"))
            cells = tuple(" / ".join(f"{x:+.2f}" for x in d[s]) for s in ("val", "test"))
            for split in ("val", "test"):
                rec.update({f"{split}_estimate": json.dumps([round(x, 4) for x in d[split]]),
                            f"{split}_ordering": "S<B<L" if mono[split] else "not monotone"})
        elif kind == "chains":
            k = {s: sum(D[f"r{r}"][s]["chains"][c]["gain_5_to_100"] > 0 for r in (1, 32)
                        for c in D[f"r{r}"][s]["chains"]) for s in ("val", "test")}
            n = sum(len(D[f"r{r}"]["val"]["chains"]) for r in (1, 32))
            verdict, detail = (("holds", "every chain, both ranks") if k["val"] == k["test"] == n else
                               ("validation-only", "not every chain on test") if k["val"] == n else
                               ("holds", "not every chain on either split"))
            cells = tuple(f"{k[s]}/{n} chains" for s in ("val", "test"))
            rec.update({"val_estimate": k["val"], "test_estimate": k["test"], "of": n})
        elif kind == "pairs":
            p = D["r32_vs_r1_same_images"]
            k, n = {s: p[s]["r32_above_r1"] for s in ("val", "test")}, p["val"]["of"]
            verdict, detail = (("holds", "every pair") if k["val"] == k["test"] == n else
                               ("validation-only", "not every pair on test") if k["val"] == n else
                               ("holds", "not every pair on either split"))
            cells = tuple(f"{k[s]}/{n} pairs" for s in ("val", "test"))
            rec.update({"val_estimate": k["val"], "test_estimate": k["test"], "of": n})
        if grp != group:
            body.append(("group", grp))
            group = grp
        body.append([text, *cells, verdict])
        rec.update({"verdict": verdict, "detail": detail, "expected": expect,
                    "matches_expected": None if expect is None else verdict == expect})
        rows.append(rec)
    head = [["Comparison (a − b)", "Validation Δ [95% CI]", "Test Δ [95% CI]", "On test"]]
    return render("@{}llll@{}", head, body), rows


def table2(S):
    F, C, T = S["families"], S["comparisons"], S["trends"]
    spec = [("Probe", "p2_isaid_probe", None), ("LoRA r1", "p2_isaid_r1", "isaid_r1_vs_probe"),
            ("LoRA r8", "p2_isaid_r8", "isaid_r8_vs_probe"), ("LoRA r32", "p2_isaid_r32", "isaid_r32_vs_probe"),
            ("Full FT", "p2_isaid_fullft", "isaid_fullft_vs_probe")]
    body, rows = [], []
    for label, f, cid in spec:
        v, fg = F[f]["val"], F[f]["val_fg"]
        c = C[cid]["val"] if cid else None
        body.append([label, _ms(v), f"{fg['mean']:.2f}", _d(c) if c else "–"])
        rows.append({"row": label, "family": f, "n": v["n"], "miou_mean": v["mean"], "miou_sd": v["sd"],
                     "fg_miou_mean": fg["mean"], "fg_miou_sd": fg["sd"],
                     "diff_vs_probe": c and c["diff"], "ci_lo": c and c["ci_lo"], "ci_hi": c and c["ci_hi"],
                     "ordering": c and c["ordering"]})
    body.append("mid")
    tr, ff = T["isaid_rank"]["val"], C["isaid_fullft_vs_r32"]["val"]
    body.append(["Per rank ×2", "", "", _d(tr, "slope")])
    body.append(["Full FT − r32", "", "", _d(ff)])
    rows.append({"row": "rank slope per doubling", "diff_vs_probe": tr["slope"], "ci_lo": tr["ci_lo"],
                 "ci_hi": tr["ci_hi"]})
    rows.append({"row": "full FT - LoRA r32", "diff_vs_probe": ff["diff"], "ci_lo": ff["ci_lo"],
                 "ci_hi": ff["ci_hi"], "ordering": ff["ordering"]})
    head = [["", "mIoU", "fg-mIoU", "Δ vs probe [95% CI]"]]
    return render("@{}lllr@{}", head, body), rows


HEADS = [("Linear", "", "_probe", "_r8"), ("MLP", "mlp", "_probe", "_r8"), ("MLP + context", "mlpctx", "_probe", "_r8")]


def table3(S):
    F, C = S["families"], S["comparisons"]
    fam = {("loveda", "probe", ""): "p2_probe", ("loveda", "r8", ""): "p2_lora_r8",
           ("isaid", "probe", ""): "p2_isaid_probe", ("isaid", "r8", ""): "p2_isaid_r8"}
    for h in ("mlp", "mlpctx"):
        fam.update({("loveda", "probe", h): f"p2_{h}_probe", ("loveda", "r8", h): f"p2_{h}_lora_r8",
                    ("isaid", "probe", h): f"p2_isaid_{h}_probe", ("isaid", "r8", h): f"p2_isaid_{h}_r8"})

    def cmp_id(ds, h, m):
        base = "" if ds == "loveda" else "isaid_"
        return f"{base}{h}_vs_linear_{m}" if h else None

    def same_head(ds, h):
        base = "" if ds == "loveda" else "isaid_"
        return f"{base}r8_vs_probe" + (f"_{h}_head" if h else "")

    body, rows = [], []
    for m, title in (("probe", "Frozen backbone"), ("r8", "LoRA r8")):
        body.append(("group", title))
        for label, h, _, _ in HEADS:
            cells, rec = [label], {"block": title, "head": label}
            for ds, split in (("loveda", "test"), ("isaid", "val")):
                s = F[fam[(ds, m, h)]][split]
                c = C[cmp_id(ds, h, m)][split] if h else None
                cells += [_ms(s), _d(c) if c else "–"]
                rec.update({f"{ds}_family": fam[(ds, m, h)], f"{ds}_mean": s["mean"], f"{ds}_sd": s["sd"],
                            f"{ds}_diff": c and c["diff"], f"{ds}_ci_lo": c and c["ci_lo"],
                            f"{ds}_ci_hi": c and c["ci_hi"], f"{ds}_ordering": c and c["ordering"]})
            body.append(cells)
            rows.append(rec)
    body.append(("group", "LoRA r8 − frozen, same head"))
    for label, h, _, _ in HEADS:
        cells, rec = [label], {"block": "LoRA r8 - frozen, same head", "head": label}
        for ds, split in (("loveda", "test"), ("isaid", "val")):
            c = C[same_head(ds, h)][split]
            cells += ["", _d(c)]
            rec.update({f"{ds}_comparison": same_head(ds, h), f"{ds}_diff": c["diff"],
                        f"{ds}_ci_lo": c["ci_lo"], f"{ds}_ci_hi": c["ci_hi"], f"{ds}_ordering": c["ordering"]})
        body.append(cells)
        rows.append(rec)
    head = [["", ("LoveDA (test)", 2), ("iSAID (val)", 2)], ["Head", "mIoU", "Δ [95% CI]", "mIoU", "Δ [95% CI]"]]
    return render("@{}lllll@{}", head, body), rows


def table4(S, X, fails):
    F, C, T = S["families"], S["comparisons"], S["trends"]
    be = S["best_epoch"]
    lv, isd = be["by_dataset"]["loveda"], be["by_dataset"]["isaid"]
    ft = be["by_study"]["loveda/full_ft"]
    corr = S["correlation"]
    sens = S["sensitivity"]["r1"]
    val_best = max(sens, key=lambda n: sens[n]["val"])
    n_all = sum(len(v) for v in S["sensitivity"].values())
    sn = S["seed_noise"]
    worst = max(sn["families"], key=lambda f: sn["families"][f]["val_sd"])

    # tile overlap: pixel counts from check_dedup.py; mIoU effect from rescore.py on one run
    dd = {ds: X[f"dedup_{ds}"] for ds in ("loveda", "isaid")}
    for ds, d in dd.items():
        if d.get("dataset") != ds or d.get("pass") is not True:
            fails.append(f"Table 4: the {ds} check_dedup record does not show a pass")
        if not d.get("commit") or str(d["commit"]).endswith("-dirty"):
            fails.append(f"Table 4: the {ds} check_dedup record has no clean commit ({d.get('commit')})")
    rs, r8 = X["rescore_r8_s0"], F["p2_lora_r8"]
    stored = r8["val"]["values"][r8["runs"].index("p2_lora_r8_s0")]
    if abs(rs["once"]["miou"] - stored) > 0.01:
        fails.append(f"Table 4: rescore 'once' {rs['once']['miou']:.3f} does not reproduce p2_lora_r8_s0 ({stored:.3f})")
    overlap_effect = rs["once"]["miou"] - rs["overlap"]["miou"]

    # token probe: legacy design (random token split, few images) vs protocol 2 (split by image)
    sep = {k[4:]: X[k] for k in X if k.startswith("sep_")}
    for k in ("frozen_train", "frozen_val", "lora_r8_s0", "lora_r8_s1", "lora_r8_s2"):
        want = "Train" if k == "frozen_train" else "Val"
        if sep[k].get("split") != want or sep[k].get("ckpt") != "last":
            fails.append(f"Table 4: separability record {k} is not split {want}, last.pt")
    acc = {k: 100 * v["balanced_acc"] for k, v in sep.items()}
    lora = [acc[f"lora_r8_s{k}"] for k in range(3)]

    rows = [
        ("Validation reported as the test result (LoveDA)",
         f"Rank slope per doubling {T['loveda_rank']['val']['slope']:+.2f} (val) vs "
         f"{T['loveda_rank']['test']['slope']:+.2f} (test); full FT − LoRA r32 "
         f"{C['fullft_vs_r32']['val']['diff']:+.2f} vs {C['fullft_vs_r32']['test']['diff']:+.2f}; "
         f"run-level val/test correlation {corr['rank_sweep_lora']['pearson']:.2f} within the rank sweep "
         f"({corr['rank_sweep_lora']['n']} runs; {corr['all_test_runs']['pearson']:.2f} over all "
         f"{corr['all_test_runs']['n']})",
         "Every run scored on the test server",
         {"rank_slope_val": T["loveda_rank"]["val"]["slope"], "rank_slope_test": T["loveda_rank"]["test"]["slope"],
          "fullft_vs_r32_val": C["fullft_vs_r32"]["val"]["diff"],
          "fullft_vs_r32_test": C["fullft_vs_r32"]["test"]["diff"],
          "r_rank_sweep": corr["rank_sweep_lora"]["pearson"], "n_rank_sweep": corr["rank_sweep_lora"]["n"],
          "r_all": corr["all_test_runs"]["pearson"], "n_all": corr["all_test_runs"]["n"]}),
        ("Checkpoint chosen on validation (best epoch)",
         f"LoveDA median +{lv['median']:.2f} (max +{lv['max']:.2f}, {lv['n']} runs; full FT +{ft['median']:.2f}); "
         f"iSAID median +{isd['median']:.2f} (max +{isd['max']:.2f}, {isd['n']} runs)",
         "Final epoch", {"loveda": lv["median"], "loveda_max": lv["max"], "loveda_n": lv["n"],
                         "loveda_full_ft": ft["median"], "isaid": isd["median"], "isaid_max": isd["max"],
                         "isaid_n": isd["n"]}),
        ("Hyperparameters chosen on validation",
         f"Best of {len(sens)} r1 settings on val ({sens[val_best]['val']:.2f}) ranks "
         f"{sens[val_best]['test_rank_all']} of {n_all} on test ({sens[val_best]['test']:.2f})",
         "Fixed defaults; sensitivity runs reported as screens",
         {"run": val_best, "val": sens[val_best]["val"], "test": sens[val_best]["test"],
          "test_rank_all": sens[val_best]["test_rank_all"], "of": n_all}),
        ("One run per configuration",
         f"Within-configuration SD, pooled over {sn['of']} configurations: val {sn['pooled_val_sd']:.2f}, test "
         f"{sn['pooled_test_sd']:.2f}; up to {sn['families'][worst]['val_sd']:.2f} on val ({F[worst]['label']})",
         "n = 3 per configuration; Welch intervals",
         {"pooled_val_sd": sn["pooled_val_sd"], "pooled_test_sd": sn["pooled_test_sd"], "of": sn["of"],
          "max_val_sd": sn["families"][worst]["val_sd"], "max_val_sd_family": worst}),
        ("Overlapping tiles scored twice",
         f"{dd['loveda']['overlap_excess_pct']:.2f}% of LoveDA and {dd['isaid']['overlap_excess_pct']:.2f}% of "
         f"iSAID val pixels counted twice; LoveDA mIoU effect {overlap_effect:+.2f} (one run)",
         "Every labelled pixel scored once (checked pixel-exact)",
         {"loveda_pct": dd["loveda"]["overlap_excess_pct"], "isaid_pct": dd["isaid"]["overlap_excess_pct"],
          "loveda_miou_once_minus_overlap": overlap_effect, "rescored_run": "p2_lora_r8_s0"}),
        ("Token probe split by token, from few images",
         f"Frozen backbone, balanced accuracy: {_r1(acc['legacy_frozen'])}% vs {_r1(acc['frozen_train'])}% split "
         f"by image ({_r1(acc['frozen_val'])}% on Val tokens); LoRA r8 {_r1(acc['legacy_lora_r8_s0'])}% "
         f"(superseded checkpoint) vs {_r1(st.mean(lora))} ± {_r1(st.stdev(lora))}%",
         f"Val tokens, split by image, at most {sep['frozen_val']['per_tile']} tokens per class per tile",
         {"legacy_frozen": acc["legacy_frozen"], "frozen_train_by_image": acc["frozen_train"],
          "frozen_val_by_image": acc["frozen_val"], "legacy_lora_r8_s0": acc["legacy_lora_r8_s0"],
          "lora_r8_val_by_image": lora}),
    ]
    body = [[a, b, c] for a, b, c, _ in rows]
    csv_rows = [{"pitfall": a, "measured": b, "protocol_here": c, "values": json.dumps(v)} for a, b, c, v in rows]
    head = [["Pitfall", "Measured size here", "Protocol in this paper"]]
    rr = ">{\\raggedright\\arraybackslash}"
    _, md_s = render("@{}lll@{}", head, body)
    # LaTeX: one column (fits the column width at footnotesize); the protocol follows each measurement
    lines = [f"\\begin{{tabular}}{{@{{}}{rr}p{{0.28\\linewidth}}{rr}p{{0.67\\linewidth}}@{{}}}}", r"\toprule",
             r"Pitfall & Measured size here; protocol in this paper \\", r"\midrule"]
    for k, (a, b, c) in enumerate(body):
        lines.append(f"{tex(a)} & {tex(b)}. \\emph{{Here: {tex(c[0].lower() + c[1:])}.}} \\\\")
        if k < len(body) - 1:
            lines.append(r"\addlinespace[2pt]")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return ("\n".join(lines) + "\n", md_s), csv_rows


EFFICIENCY = [   # Table 5: ViT-B at batch 32 (its batch-8 block is Table S20 since 2026-12-08)
    ("ViT-B, batch 32", [("Frozen probe", "trained", "p2_probe_s0", "p2_probe", "*"),
                         ("LoRA r1", "trained", "p2_lora_r1_s0", "p2_lora_r1", ""),
                         ("LoRA r8", "trained", "p2_lora_r8_s0", "p2_lora_r8", ""),
                         ("LoRA r32", "trained", "p2_lora_r32_s0", "p2_lora_r32", ""),
                         ("Full FT", "trained", "p2_fullft_lr1e5", "p2_fullft_lr1e5", "")]),
]
EFFICIENCY_B8 = [   # Table S20: every backbone at batch 8, ViT-B full FT benchmarked at batch 8
    ("Batch 8", [("ViT-S probe", "trained", "p2_b8_vits_probe_s0", "p2_b8_vits_probe", "*"),
                 ("ViT-S LoRA r32", "trained", "p2_b8_vits_r32_s0", "p2_b8_vits_r32", ""),
                 ("ViT-B probe", "trained", "p2_b8_vitb_probe_s0", "p2_b8_vitb_probe", "*"),
                 ("ViT-B LoRA r32", "trained", "p2_b8_vitb_r32_s0", "p2_b8_vitb_r32", ""),
                 ("ViT-B full FT‡", "b8", "p2_fullft_lr1e5", "p2_fullft_lr1e5", ""),
                 ("ViT-L probe", "trained", "p2_b8_vitl_probe_s0", "p2_b8_vitl_probe", "*"),
                 ("ViT-L LoRA r32", "trained", "p2_b8_vitl_r32_s0", "p2_b8_vitl_r32", "")]),
]


def _efficiency(S, X, fails, blocks, where):
    """Rows of the efficiency benchmark (Table 5, Table S20).  'trained' rows must have been
    benchmarked at their own batch with their stored peak memory reproduced; 'b8' rows come
    from the batch-8 benchmark of runs trained at another batch.  A single block is printed
    without a block label."""
    F = S["families"]
    srcs = sorted({src for _, spec in blocks for _, src, _, _, _ in spec})
    bench = {k: {r["run"]: r for r in X[f"bench_{k}"]["rows"]} for k in srcs}
    body, rows = [], []
    for title, spec in blocks:
        if len(blocks) > 1:
            body.append(("group", title))
        for label, src, run, f, mark in spec:
            b = bench[src].get(run)
            if b is None:
                fails.append(f"{where}: {run} missing from the {src} benchmark")
                continue
            if src == "trained":
                if b["batch_bench"] != b["batch_trained"] or b["reproduces_stored_peak"] is not True:
                    fails.append(f"{where}: {run} was not benchmarked at its own batch with its stored peak reproduced")
                peak = b["peak_gb_stored"]
            else:
                if b["batch_bench"] != 8:
                    fails.append(f"{where}: {run} in the batch-8 benchmark ran at batch {b['batch_bench']}")
                peak = b["peak_gb_bench"]
            t = F[f]["test"]
            body.append([label, _params(b["params_trainable"]), _sig3(b["checkpoint_mb"]), f"{peak:.2f}{mark}",
                         _sig3(b["train_img_per_s"]), f"{b['infer_ms_per_1024_image']:.1f}", _ms(t)])
            rows.append({"block": title, "row": label, "run": run, "bench": src, "batch_bench": b["batch_bench"],
                         "batch_trained": b["batch_trained"], "params_trainable": b["params_trainable"],
                         "checkpoint_mb": b["checkpoint_mb"], "peak_gb": peak,
                         "peak_from": "stored run value (reproduced)" if src == "trained" else "benchmark",
                         "train_img_per_s": b["train_img_per_s"], "infer_ms_per_1024_image": b["infer_ms_per_1024_image"],
                         "test_family": f, "test_n": t["n"], "test_mean": t["mean"], "test_sd": t["sd"]})
    head = [["Method", "Trainable", "Checkpoint", "Peak memory", "Training", "Inference", "Test"],
            ["", "params", "(MB)", "(GB)", "(img/s)", "(ms/img)", "mIoU"]]
    return render("@{}lrrrrrr@{}", head, body), rows


def table5(S, X, fails):
    return _efficiency(S, X, fails, EFFICIENCY, "Table 5")


PUBLISHED = [
    ("Train", "HRNet-W32", "wang2021loveda", "HRNet-W32", "49.79", "none", "official baseline",
     "https://datasets-benchmarks-proceedings.neurips.cc/paper/2021/file/4e732ced3463d06de0ca9a15b6153677-Paper-round2.pdf"),
    ("Train", "UNetFormer", "WANG2022Unetformer", "ResNet18", "52.4", "MS + flip", "",
     "https://doi.org/10.1016/j.isprsjprs.2022.06.008"),
    ("Train", "DecoupleNet-D2", "lu2024decouplenet", "DecoupleNet-D2", "53.1", "n.s.", "split by ref.",
     "https://doi.org/10.1109/TGRS.2024.3465496"),
    ("Train", "SFA-Net", "hwang2024SFAnet", "EfficientNet-B3", "54.9", "n.s.", "", "https://doi.org/10.3390/rs16173278"),
    ("Train", "D2LS", "zou2025dynamic", "ConvNeXt-B", "55.27", "n.s.", "split by ref.; one run",
     "https://arxiv.org/abs/2503.06683"),
    ("Train", "U-Net", "Dimitrovski2024Unet", "MaxViT-S", "56.16", "none", "val selection",
     "https://doi.org/10.3390/rs16122077"),
    ("Train", "U-Net ensemble", "Dimitrovski2024Unet", "3 backbones", "57.36", "none", "ensemble; val selection",
     "https://doi.org/10.3390/rs16122077"),
    ("Train + Val", "AerialFormer-B", "hanyu2024Aerialformer", "Swin-B", "54.1", "n.s.", "",
     "https://doi.org/10.3390/rs16162930"),
    ("Train + Val", "MTP", "wang2024mtp", "ViT-L+RVSA / InternImage-XL", "54.17", "n.s.", "",
     "https://doi.org/10.1109/JSTARS.2024.3408154"),
    ("Train + Val", "SelectiveMAE", "Wang2025masked", "ViT-L", "54.31", "n.s.", "their Table 1 variant",
     "https://openaccess.thecvf.com/content/ICCV2025/html/Wang_Harnessing_Massive_Satellite_Imagery_with_Efficient_Masked_Image_Modeling_ICCV_2025_paper.html"),
]
OURS = [("LoRA r32", "DINOv2 ViT-B/14", "p2_lora_r32"), ("Full FT", "DINOv2 ViT-B/14", "p2_fullft_lr1e5"),
        ("LoRA r32 (batch 8)", "DINOv2 ViT-L/14", "p2_b8_vitl_r32")]


def published_table(S):
    """Published LoveDA test results and ours: Table S19 (the paper's Table 6 until 2026-12-08)."""
    F = S["families"]
    body, rows = [], []
    for split in ("Train", "Train + Val"):
        body.append(("group", f"Published, trained on {split}"))
        for sp, method, key, bb, miou, tta, sel, url in sorted((p for p in PUBLISHED if p[0] == split),
                                                               key=lambda p: float(p[4])):
            body.append([f"{method}⟦{key}⟧", bb, tta, sel or "–", miou])
            rows.append({"group": f"published, {split}", "method": method, "cite": key, "backbone": bb,
                         "train_split": split, "tta": tta, "notes": sel, "test_miou": miou, "sd": None,
                         "n": None, "source": url})
    body.append(("group", "Ours, trained on Train"))
    for method, bb, f in OURS:
        t = F[f]["test"]
        body.append([method, bb, "none", f"final epoch; n = {t['n']}", _ms(t)])
        rows.append({"group": "ours, Train", "method": method, "cite": "", "backbone": bb, "train_split": "Train",
                     "tta": "none", "notes": f"final epoch; n = {t['n']}", "test_miou": t["mean"],
                     "sd": t["sd"], "n": t["n"], "source": f"docs/freeze/stats.json families.{f}.test"})
    (tex_s, md) = render("@{}llllr@{}", [["Method", "Backbone", "TTA", "Notes", "Test mIoU"]], body)
    tex_s = re.sub(r"⟦([^⟧]+)⟧", r"~\\cite{\1}", tex_s)
    md = re.sub(r"⟦[^⟧]+⟧", "", md)
    return (tex_s, md), rows


TABLE_INPUTS = {
    "bench_trained": "p2_bench_trained.json",
    "dedup_loveda": "p2_dedup_loveda.json",
    "dedup_isaid": "p2_dedup_isaid.json",
    "rescore_r8_s0": "p2_lora_r8_s0/rescore_last.json",
    "sep_legacy_frozen": "separability_frozen.json",
    "sep_legacy_lora_r8_s0": "separability_lora_r8_s0.json",
    "sep_frozen_train": "p2_separability_frozen_Train.json",
    "sep_frozen_val": "p2_separability_frozen_Val.json",
    "sep_lora_r8_s0": "p2_lora_r8_s0/separability_Val_last.json",
    "sep_lora_r8_s1": "p2_lora_r8_s1/separability_Val_last.json",
    "sep_lora_r8_s2": "p2_lora_r8_s2/separability_Val_last.json",
}

TABLES = [("table1_loveda_ledger", "Table 1. LoveDA: validation conclusions checked on the test set", table1),
          ("table2_isaid", "Table 2. iSAID (validation): adaptation capacity", table2),
          ("table3_heads", "Table 3. Decoder heads, frozen vs LoRA", table3),
          ("table4_pitfalls", "Table 4. Evaluation pitfalls, measured on our runs", table4),
          ("table5_efficiency", "Table 5. Efficiency (RTX 3090 Ti), ViT-B at batch 32", table5)]


def tables(args):
    stats_path, out = Path(args.stats), Path(args.out)
    S = json.loads(stats_path.read_text(encoding="utf-8"))
    if S.get("stage") != "stats":
        sys.exit(f"{stats_path} is not a stats file")
    fails = []
    bad_notes = [x for x in S["notes_check"] if not x["match"]]
    if bad_notes:
        fails.append(f"stats.json notes check has {len(bad_notes)} mismatch(es); fix the stats stage first")
    paths = {k: Path(args.runs_dir) / v for k, v in TABLE_INPUTS.items()}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        print(f"{len(missing)} input(s) missing -- nothing written:")
        for m in missing:
            print("  - " + m)
        if any("p2_dedup_" in m for m in missing):
            print("  make the dedup records with: uv run python scripts/check_dedup.py --dataset <loveda|isaid> "
                  "--root <data root> --out runs/p2_dedup_<loveda|isaid>.json")
        sys.exit(1)
    X = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in paths.items()}

    built = {}
    for name, title, fn in TABLES:
        built[name] = (title, fn(S, X, fails) if fn in (table4, table5) else fn(S))
    if fails:
        print(f"{len(fails)} check(s) failed -- nothing written:")
        for f in fails:
            print("  - " + f)
        sys.exit(1)

    out.mkdir(parents=True, exist_ok=True)
    gs = git_state()
    stamp = (f"% generated by scripts/freeze.py tables (commit {gs.get('commit')}"
             f"{', uncommitted changes' if gs.get('dirty') else ''}) from {stats_path}; do not edit\n"
             "% needs \\usepackage{booktabs} (and {array} for Table 4; Tables 2 and 4 are one column wide)\n")
    md = ["# Paper tables (generated by scripts/freeze.py tables; do not edit)\n",
          "Arrows: all three runs of a above all three of b (↑) or below (↓). † single run. "
          "Intervals: Welch 95% (differences), t 95% (slopes). Table 5: * peak memory set by the "
          "validation pass. The published results and the batch-8 cost block are supplementary "
          "Tables S19 and S20.\n"]
    for name, (title, ((tex_s, md_s), rows)) in built.items():
        (out / f"{name}.tex").write_text(stamp + tex_s, encoding="utf-8")
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        md += [f"## {title}\n", md_s]
    (out / "tables.md").write_text("\n".join(md), encoding="utf-8")

    ledger = built["table1_loveda_ledger"][1][1]
    mism = [r for r in ledger if r["matches_expected"] is False]
    manifest = {"stage": "tables", "generated_at": gs,
                "inputs": {"stats": {"path": str(stats_path), "sha256": hashlib.sha256(stats_path.read_bytes()).hexdigest(),
                                     "generated_at": S.get("generated_at")},
                           **{k: {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                              for k, p in paths.items()}},
                "ledger_vs_paper": [{"id": r["id"], "verdict": r["verdict"], "expected": r["expected"]}
                                      for r in ledger if r["expected"] is not None],
                "files": sorted([f"{n}{e}" for n in built for e in (".tex", ".csv")] + ["tables.md"])}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    stale = sorted(p.name for p in out.iterdir() if p.suffix in (".tex", ".csv") and p.stem not in built)
    if stale:
        print("no longer produced by this stage (delete them): " + ", ".join(stale))

    print("Table 1 verdicts:")
    for r in ledger:
        flag = "" if r["matches_expected"] is not False else f"   <-- paper states {r['expected']}"
        print(f"  {r['comparison']:<52} {r['verdict']:<16} ({r['detail']}){flag}")
    print(f"ledger vs paper: {sum(r['matches_expected'] is True for r in ledger)}/"
          f"{sum(r['expected'] is not None for r in ledger)} as stated" + (f", {len(mism)} differ" if mism else ""))
    print(f"generated at commit {gs.get('commit')}{' (uncommitted changes present)' if gs.get('dirty') else ''}")
    print(f"wrote {len(built)} tables (.tex, .csv) and tables.md, manifest.json to {out}")


FIG_COLOURS = {
    "lora": "#257de0", "r1": "#84b9f3", "r32": "#1b64be",
    "probe": "#8c8c8c", "fullft": "#4d4d4d",
    "resolution": "#257de0", "context": "#f47230",
    "text": "#191919", "text2": "#666666", "grid": "#e6e6e6", "axis": "#b3b3b3",
}
ONE_COLUMN, TWO_COLUMNS = 252 / 72.27, 516 / 72.27  # IEEEtran \columnwidth 252pt and \textwidth 516pt, in inches

ISAID_LABELS = {
    "ship": "Ship", "store_tank": "Storage tank", "baseball_diamond": "Baseball diamond",
    "tennis_court": "Tennis court", "basketball_court": "Basketball court",
    "Ground_Track_Field": "Ground track field", "Bridge": "Bridge", "Large_Vehicle": "Large vehicle",
    "Small_Vehicle": "Small vehicle", "Helicopter": "Helicopter", "Swimming_pool": "Swimming pool",
    "Roundabout": "Roundabout", "Soccer_ball_field": "Soccer field", "plane": "Plane", "Harbor": "Harbor",
}


def _pyplot():
    try:
        import matplotlib
    except ImportError:
        sys.exit("the figures stage needs matplotlib: uv add matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = FIG_COLOURS
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": c["axis"], "axes.linewidth": 0.6, "axes.labelcolor": c["text"],
        "text.color": c["text"], "xtick.color": c["text2"], "ytick.color": c["text2"],
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": c["grid"], "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.axisbelow": True, "legend.frameon": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
    })
    return plt


def _num(x, fmt="+.2f"):
    """A number for figure text, with a true minus sign."""
    return format(x, fmt).replace("-", "\u2212")


def _jitter(k, n=3, step=0.09):
    """Fixed horizontal offsets for the runs of one configuration (no randomness)."""
    return (k - (n - 1) / 2) * step


def _ref_band(ax, fam_split, colour, label, x_label, above=True):
    lo, hi, m = fam_split["min"], fam_split["max"], fam_split["mean"]
    ax.axhspan(lo, hi, color=colour, alpha=0.14, lw=0, zorder=1)
    ax.axhline(m, color=colour, lw=0.9, zorder=2)
    ax.text(x_label, hi + 0.12 if above else lo - 0.12, label, color=FIG_COLOURS["text2"], fontsize=7,
            va="bottom" if above else "top", ha="left", zorder=5)


def fig1_rank(S, R, plt, fails):
    """LoveDA: LoRA rank on validation vs test, every run shown, OLS slope, probe and full FT."""
    F, T = S["families"], S["trends"]["loveda_rank"]
    ranks = sorted(int(r) for r in T["families"])
    fig, axes = plt.subplots(1, 2, figsize=(ONE_COLUMN, 2.35), sharey=True)
    lo = min(min(F[f][s]["values"]) for f in ["p2_probe"] + list(T["families"].values()) for s in ("val", "test"))
    hi = max(max(F[f][s]["values"]) for f in ["p2_fullft_lr1e5"] + list(T["families"].values()) for s in ("val", "test"))
    ylim = (math.floor(lo - 0.3), math.ceil(hi + 0.4))
    rows = []
    for ax, split, title in zip(axes, ("val", "test"), ("Validation", "Test (server)")):
        _ref_band(ax, F["p2_fullft_lr1e5"][split], FIG_COLOURS["fullft"], "Full FT", -0.25)
        _ref_band(ax, F["p2_probe"][split], FIG_COLOURS["probe"], "Frozen probe", -0.25)
        xs, ys = [], []
        for r in ranks:
            fam = F[T["families"][str(r)]][split]
            x0 = math.log2(r)
            for k, v in enumerate(fam["values"]):
                ax.plot(x0 + _jitter(k), v, "o", ms=2.6, color=FIG_COLOURS["r1"], mec="none", zorder=3)
                xs.append(x0); ys.append(v)
                rows.append({"panel": split, "series": "LoRA", "rank": r,
                             "run": F[T["families"][str(r)]]["runs"][k], "miou": v})
            ax.plot(x0, fam["mean"], "o", ms=4.2, color=FIG_COLOURS["lora"], mec="white", mew=0.6, zorder=4)
            rows.append({"panel": split, "series": "LoRA mean", "rank": r, "run": "", "miou": fam["mean"]})
        fit = ols(xs, ys)
        if abs(fit["slope"] - T[split]["slope"]) > 1e-9:
            fails.append(f"Fig. 1: {split} slope {fit['slope']:.4f} differs from stats.json {T[split]['slope']:.4f}")
        gx = [math.log2(ranks[0]) - 0.15, math.log2(ranks[-1]) + 0.15]
        ax.plot(gx, [fit["intercept"] + fit["slope"] * g for g in gx], color=FIG_COLOURS["lora"], lw=1.0, zorder=3)
        t = T[split]
        ax.text(0.97, ylim[0] + 1.35, f"{_num(t['slope'])} [{_num(t['ci_lo'])}, {_num(t['ci_hi'])}]\nper rank doubling",
                transform=ax.get_yaxis_transform(), ha="right", va="bottom", fontsize=7,
                color=FIG_COLOURS["text"], linespacing=1.15)
        for name, fam in (("probe", "p2_probe"), ("full FT", "p2_fullft_lr1e5")):
            for k, v in enumerate(F[fam][split]["values"]):
                rows.append({"panel": split, "series": name, "rank": "", "run": F[fam]["runs"][k], "miou": v})
        rows.append({"panel": split, "series": "OLS fit", "rank": "", "run": "",
                     "miou": "", "slope": t["slope"], "ci_lo": t["ci_lo"], "ci_hi": t["ci_hi"],
                     "intercept": t["intercept"]})
        ax.set_title(title, pad=3)
        ax.set_xticks([math.log2(r) for r in ranks], [str(r) for r in ranks])
        ax.set_xlim(-0.45, math.log2(ranks[-1]) + 0.45)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mIoU (%)")
    axes[0].set_ylim(*ylim)
    fig.supxlabel("LoRA rank", fontsize=8, y=0.02)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.91, bottom=0.17, wspace=0.08)
    return fig, rows


def fig2_scale_data(S, R, plt, fails):
    """LoveDA test: (a) backbone size, probe and LoRA r32 at batch 8; (b) labelled fraction per chain."""
    F, D = S["families"], S["data_fraction"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(ONE_COLUMN, 2.35), sharey=True,
                               gridspec_kw={"width_ratios": [1, 1.55]})
    rows = []
    # (a) backbone
    sizes = [("vits", "ViT-S"), ("vitb", "ViT-B"), ("vitl", "ViT-L")]
    for series, colour, mfc, lab in (("probe", FIG_COLOURS["probe"], "white", "Frozen probe (1 run)"),
                                     ("r32", FIG_COLOURS["lora"], FIG_COLOURS["lora"], "LoRA r32 (3 runs)")):
        means = []
        for i, (key, name) in enumerate(sizes):
            fam = F[f"p2_b8_{key}_{series}"]
            vals = fam["test"]["values"]
            if series == "r32":
                for k, v in enumerate(vals):
                    a.plot(i + _jitter(k), v, "o", ms=2.6, color=FIG_COLOURS["r1"], mec="none", zorder=3)
            means.append(fam["test"]["mean"])
            for k, v in enumerate(vals):
                rows.append({"panel": "backbone", "series": series, "x": name, "run": fam["runs"][k], "miou": v})
        a.plot(range(3), means, "-", color=colour, lw=0.9, zorder=2)
        a.plot(range(3), means, "o", ms=4.2, color=colour, mfc=mfc, mec=colour if mfc == "white" else "white",
               mew=0.8 if mfc == "white" else 0.6, zorder=4, label=lab)
    a.set_xticks(range(3), [n for _, n in sizes])
    a.set_xlim(-0.4, 2.4)
    a.grid(axis="x", visible=False)
    a.set_ylabel("Test mIoU (%)")
    a.set_title("(a) Backbone (batch 8)", pad=3)
    a.legend(loc="lower right", handlelength=1.0, borderaxespad=0.2, handletextpad=0.4)
    # (b) labelled fraction, one line per nested chain
    for rank, colour, lab, dx in (("r1", FIG_COLOURS["r1"], "LoRA r1", -0.08),
                                  ("r32", FIG_COLOURS["r32"], "LoRA r32", 0.08)):
        d = D[rank]["test"]
        fr = [int(f) for f in d["fraction_means"]]
        xs = [math.log2(f) for f in fr]
        for c, ch in sorted(d["chains"].items()):
            b.plot(xs, ch["values"], "-", color=colour, lw=0.6, alpha=0.9, zorder=2)
            for f, run, v in zip(fr, ch["runs"], ch["values"]):
                rows.append({"panel": "labels", "series": f"{rank} chain {c}", "x": f, "run": run, "miou": v})
        means = [d["fraction_means"][str(f)] for f in fr]
        b.plot([x + dx for x in xs], means, "-o", color=colour, lw=1.3, ms=4.2, mec="white", mew=0.6,
               zorder=4, label=lab)
        for f, v in zip(fr, means):
            rows.append({"panel": "labels", "series": f"{rank} mean", "x": f, "run": "", "miou": v})
    fr = [int(f) for f in D["r32"]["test"]["fraction_means"]]
    b.set_xticks([math.log2(f) for f in fr], [str(f) for f in fr])
    b.set_xlim(math.log2(fr[0]) - 0.3, math.log2(fr[-1]) + 0.3)
    b.grid(axis="x", visible=False)
    b.set_xlabel("Labelled training images (%)")
    b.set_title("(b) Labels (nested chains)", pad=3)
    b.legend(loc="lower right", handlelength=1.4, borderaxespad=0.2, handletextpad=0.4)
    allv = [r["miou"] for r in rows]
    a.set_ylim(math.floor(min(allv) - 0.4), math.ceil(max(allv) + 0.3))
    fig.subplots_adjust(left=0.13, right=0.99, top=0.91, bottom=0.17, wspace=0.08)
    return fig, rows


def fig3_isaid_split(S, R, plt, fails):
    """iSAID val, per class: what 2x input does, split into less context and more resolution."""
    F, C, runs = S["families"], S["comparisons"], R["runs"]
    models = [("probe", "Frozen probe"), ("r8", "LoRA r8")]
    parts = [("resolution", "x2", "c266", "2× input, same context (x2 − c266)"),
             ("context", "c266", "", "Less context, native resolution (c266 − native)")]

    def fam(model, setting):
        return f"p2_isaid_{setting + '_' if setting else ''}{model}"

    eff, rows = {}, []
    for model, _ in models:
        for part, a_set, b_set, _ in parts:
            fa, fb = fam(model, a_set), fam(model, b_set)
            cid = f"isaid_{a_set}_vs_{b_set or 'native'}_{model}"
            ref = C[cid]["val"]["per_class"]
            for cls in ISAID_LABELS:
                va = [runs[r]["val_per_class"][cls] for r in F[fa]["runs"]]
                vb = [runs[r]["val_per_class"][cls] for r in F[fb]["runs"]]
                w = welch(va, vb)
                if abs(w["diff"] - ref[cls]) > 1e-6:
                    fails.append(f"Fig. 3: {cid} {cls} {w['diff']:.4f} differs from stats.json {ref[cls]:.4f}")
                eff[(model, part, cls)] = w
                rows.append({"model": model, "effect": part, "class": cls, "a": fa, "b": fb, "diff": w["diff"],
                             "ci_lo": w["ci_lo"], "ci_hi": w["ci_hi"], "ordering": w["ordering"],
                             "n_a": w["n_a"], "n_b": w["n_b"]})
    order = sorted(ISAID_LABELS, key=lambda c: -eff[("r8", "resolution", c)]["diff"])  # largest gain on top
    lim = max(max(abs(w["ci_lo"]), abs(w["ci_hi"])) for w in eff.values())
    lim = math.ceil(lim + 0.5)
    fig, axes = plt.subplots(1, 2, figsize=(TWO_COLUMNS, 3.0), sharey=True, sharex=True)
    h, off = 0.34, 0.19
    for ax, (model, title) in zip(axes, models):
        for j, (part, _, _, lab) in enumerate(parts):
            colour = FIG_COLOURS[part]
            ys = [i + (off if j == 0 else -off) for i in range(len(order))][::-1]
            ws = [eff[(model, part, c)] for c in order]
            ax.barh(ys, [w["diff"] for w in ws], height=h, color=colour, lw=0, zorder=2, label=lab)
            ax.errorbar([w["diff"] for w in ws], ys,
                        xerr=[[w["diff"] - w["ci_lo"] for w in ws], [w["ci_hi"] - w["diff"] for w in ws]],
                        fmt="none", ecolor=FIG_COLOURS["text2"], elinewidth=0.6, capsize=0, zorder=3)
        ax.axvline(0, color=FIG_COLOURS["axis"], lw=0.6, zorder=1)
        ctx = C[f"isaid_c266_vs_native_{model}"]["val"]["diff"]
        res = C[f"isaid_x2_vs_c266_{model}"]["val"]["diff"]
        ax.set_title(f"{title}: mIoU {_num(res)} from resolution, {_num(ctx)} from context", pad=3)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-lim, lim)
    axes[0].set_yticks(range(len(order))[::-1], [ISAID_LABELS[c] for c in order])
    axes[0].tick_params(axis="y", length=0)
    axes[1].tick_params(axis="y", length=0)
    axes[0].set_ylim(-0.6, len(order) - 0.4)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.0), handlelength=1.2)
    fig.supxlabel("Δ IoU (points): mean and Welch 95% CI, 3 runs per setting", fontsize=8, y=0.02)
    fig.subplots_adjust(left=0.13, right=0.99, top=0.84, bottom=0.15, wspace=0.05)
    return fig, rows


FIGURES = [("fig1_loveda_rank", "Fig. 1. LoveDA: LoRA rank on validation vs test", fig1_rank),
           ("fig2_loveda_scale_labels", "Fig. 2. LoveDA test: backbone size and labelled fraction", fig2_scale_data),
           ("fig3_isaid_context_resolution", "Fig. 3. iSAID val: context vs resolution, per class", fig3_isaid_split)]


def figures(args):
    stats_path, reg_path, out = Path(args.stats), Path(args.registry), Path(args.out)
    S = json.loads(stats_path.read_text(encoding="utf-8"))
    R = json.loads(reg_path.read_text(encoding="utf-8"))
    if S.get("stage") != "stats":
        sys.exit(f"{stats_path} is not a stats file")
    fails = []
    if [x for x in S["notes_check"] if not x["match"]]:
        fails.append("stats.json notes check has mismatches; fix the stats stage first")
    reg_sha = hashlib.sha256(reg_path.read_bytes()).hexdigest()
    if S.get("inputs", {}).get("registry", {}).get("sha256") != reg_sha:
        fails.append(f"{stats_path} was not computed from this {reg_path} (sha256 differs); rerun stats")
    plt = _pyplot()
    import matplotlib
    built = {}
    for name, title, fn in FIGURES:
        built[name] = (title,) + fn(S, R, plt, fails)
    if fails:
        print(f"{len(fails)} check(s) failed -- nothing written:")
        for f in fails:
            print("  - " + f)
        sys.exit(1)

    out.mkdir(parents=True, exist_ok=True)
    gs = git_state()
    tag = f"scripts/freeze.py figures (commit {gs.get('commit')}{', uncommitted changes' if gs.get('dirty') else ''})"
    for name, (title, fig, rows) in built.items():
        fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "Creator": tag, "Title": title})
        fig.savefig(out / f"{name}.png", metadata={"Software": tag})
        plt.close(fig)
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    manifest = {"stage": "figures", "generated_at": gs, "matplotlib": matplotlib.__version__,
                "inputs": {"stats": {"path": str(stats_path), "sha256": hashlib.sha256(stats_path.read_bytes()).hexdigest(),
                                     "generated_at": S.get("generated_at")},
                           "registry": {"path": str(reg_path), "sha256": reg_sha}},
                "figures": {n: t for n, (t, _, _) in built.items()},
                "files": sorted(p.name for p in out.iterdir() if p.suffix in (".pdf", ".png", ".csv"))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"generated at commit {gs.get('commit')}{' (uncommitted changes present)' if gs.get('dirty') else ''}")
    print(f"wrote {len(built)} figures (.pdf, .png, .csv) and manifest.json to {out}")


SUPP_INPUTS = {
    "dedup_loveda": "p2_dedup_loveda.json",
    "sep_legacy_frozen": "separability_frozen.json",
    "sep_legacy_lora_r8_s0": "separability_lora_r8_s0.json",
    "sep_frozen_train": "p2_separability_frozen_Train.json",
    "sep_frozen_val": "p2_separability_frozen_Val.json",
    "sep_lora_r8_s0_train": "p2_lora_r8_s0/separability_Train_last.json",
    **{f"sep_lora_r8_s{k}_val": f"p2_lora_r8_s{k}/separability_Val_last.json" for k in range(3)},
    **{f"readout_{r}": f"{r}/probe_head_eval.json" for r in ("p2_lora_r8_s0", "p2_lora_r8_s1", "p2_lora_r8_s2", "p2_probe_s0")},
    **{f"purity_{r}": f"{r}/error_by_purity.json" for r in ("p2_lora_r8_s0", "p2_lora_r8_s1", "p2_lora_r8_s2", "p2_probe_s0")},
    **{f"confusion_{m}_s{k}": f"{m}_s{k}/confusion_last.json"
       for m in ("p2_lora_r8", "p2_probe", "p2_isaid_r8", "p2_isaid_probe") for k in range(3)},
    **{f"logit_{m}_s{k}": f"{m}_s{k}/logit_adjust_last.json"
       for m in ("p2_lora_r8", "p2_probe", "p2_isaid_r8", "p2_isaid_probe") for k in range(3)},
    "ceiling_loveda": "p2_resolution_ceiling_loveda.json",
    "ceiling_isaid": "p2_resolution_ceiling_isaid.json",
    "ceiling_isaid_c259": "p2_resolution_ceiling_isaid_c259.json",
    **{f"conv_e{e}": f"isaid_conv_e{e}/results.json" for e in (2, 4, 8, 16)},
    "conv_e2_stock": "isaid_conv_e2_stock/results.json",
    "bench_trained": "p2_bench_trained.json",
    "bench_b8": "p2_bench_b8.json",
    "power_pl65": "p2_power_pl65.json",
    "power_pl100": "p2_power_pl100.json",
}

ISAID_SHORT = {"background": "Background", **ISAID_LABELS}
LOVEDA_SHORT = {"background": "Backgr.", "building": "Build.", "road": "Road", "water": "Water",
                "barren": "Barren", "forest": "Forest", "agriculture": "Agric."}


def _f(x, dp=1):
    return "–" if x is None else f"{x:.{dp}f}"


def _mean(xs):
    return st.mean(xs)


def _mmm(xs, dp=2, signed=True):
    """mean (min, max) over runs."""
    fmt = f"+.{dp}f" if signed else f".{dp}f"
    return f"{format(st.mean(xs), fmt)} ({format(min(xs), fmt)}, {format(max(xs), fmt)})"


DATASET_NAMES = {"loveda": "LoveDA", "isaid": "iSAID"}


def _label(F, fam):
    return (F[fam]["label"].replace("->", "→").replace("Lovasz", "Lovász")
            .replace("mlpctx head", "MLP + context head").replace("mlp head", "MLP head"))


STUDY_LABELS = {"full_ft": "full fine-tuning", "cross_domain": "urban-to-rural",
                "data": "label fractions", "scale": "resolution and context"}


def _study(dataset, study):
    s = study.replace("isaid_", "")
    return f"{DATASET_NAMES[dataset]}: {STUDY_LABELS.get(s, s.replace('_', ' '))}"


def _run_miou(R, run, split="val"):
    return R["runs"][run][f"{split}_miou"]


def _shares(d):
    """Class shares as percentages, whatever scale the record uses."""
    t, p = d["true_share"], d["pred_share"]
    k = 100.0 if sum(t) < 1.5 else 1.0
    return [x * k for x in t], [x * k for x in p]


def s01_loveda_per_class(S, R, X, fails):
    F, cls = S["families"], LOVEDA_CLASSES
    groups = [("Rank sweep, ViT-B, batch 32", ["p2_probe", "p2_lora_r1", "p2_lora_r2", "p2_lora_r4", "p2_lora_r8",
                                               "p2_lora_r16", "p2_lora_r32", "p2_fullft_lr1e5"]),
              ("Backbone, batch 8", ["p2_b8_vits_probe", "p2_b8_vits_r32", "p2_b8_vitb_probe", "p2_b8_vitb_r32",
                                     "p2_b8_vitl_probe", "p2_b8_vitl_r32"]),
              ("Decoder heads, ViT-B", ["p2_mlp_probe", "p2_mlpctx_probe", "p2_mlp_lora_r8", "p2_mlpctx_lora_r8"])]
    head = [["Configuration", "n"] + [LOVEDA_SHORT[c] for c in cls] + ["mIoU"]]
    body, rows = [], []
    for split, name in (("val", "Validation"), ("test", "Test (server)")):
        body.append(("group", name))
        for gname, fams in groups:
            body.append(("group", gname))
            for f in fams:
                s = F[f][split]
                pc = s["per_class"]
                if abs(st.mean(pc[c] for c in cls) - s["mean"]) > 0.01:
                    fails.append(f"S1: {f} {split} class IoUs do not average to its mIoU")
                body.append([_label(F, f), str(s["n"])] + [_f(pc[c]) for c in cls] + [_f(s["mean"], 2)])
                rows.append({"split": split, "family": f, "n": s["n"], **{c: pc[c] for c in cls}, "miou": s["mean"]})
    return render("@{}l" + "r" * (len(cls) + 2) + "@{}", head, body), rows


def s02_isaid_per_class(S, R, X, fails):
    F, cls = S["families"], ISAID_CLASSES
    cols = [("p2_isaid_probe", "Probe"), ("p2_isaid_r1", "r1"), ("p2_isaid_r8", "r8"), ("p2_isaid_r32", "r32"),
            ("p2_isaid_fullft", "Full FT"), ("p2_isaid_x2_probe", "Probe"), ("p2_isaid_x2_r8", "r8"),
            ("p2_isaid_c266_probe", "Probe"), ("p2_isaid_c266_r8", "r8"), ("p2_isaid_mlp_probe", "Probe"),
            ("p2_isaid_mlpctx_probe", "Probe"), ("p2_isaid_mlp_r8", "r8"), ("p2_isaid_mlpctx_r8", "r8")]
    head = [["", ("Native, linear head", 5), ("2× input", 2), ("266 px crop", 2), ("MLP", 1), ("MLP + ctx", 1),
             ("MLP", 1), ("MLP + ctx", 1)],
            ["Class"] + [c for _, c in cols]]
    body, rows = [], []
    for c in cls:
        body.append([ISAID_SHORT[c]] + [_f(F[f]["val"]["per_class"][c]) for f, _ in cols])
        rows.append({"class": c, **{f: F[f]["val"]["per_class"][c] for f, _ in cols}})
    body.append("mid")
    body.append(["mIoU"] + [_f(F[f]["val"]["mean"]) for f, _ in cols])
    body.append(["fg-mIoU"] + [_f(F[f]["val_fg"]["mean"]) for f, _ in cols])
    body.append(["Runs"] + [str(F[f]["val"]["n"]) for f, _ in cols])
    rows += [{"class": "mIoU", **{f: F[f]["val"]["mean"] for f, _ in cols}},
             {"class": "fg-mIoU", **{f: F[f]["val_fg"]["mean"] for f, _ in cols}}]
    for f, _ in cols:
        pc = F[f]["val"]["per_class"]
        if abs(st.mean(pc[c] for c in cls) - F[f]["val"]["mean"]) > 0.01:
            fails.append(f"S2: {f} class IoUs do not average to its mIoU")
    tex_s, md_s = render("@{}l" + "r" * len(cols) + "@{}", head, body)
    return ("\\setlength{\\tabcolsep}{4pt}\n" + tex_s, md_s), rows


SCREENS = ["hlspread_vs_last_r8", "hl4_vs_last_r8", "lovasz_vs_ce_r8", "place_attn_late_vs_r8",
           "place_everything_vs_r8", "place_mlp_all_vs_r8", "place_mlp_late_vs_r8", "place_mlp_lr5e5_vs_r8",
           "place_o_only_vs_r8", "place_qv_early_vs_r8", "place_qv_late_vs_r8", "place_qv_mlp_vs_r8",
           "place_attn_all_vs_r16", "fullft_lr5e5_vs_lr1e5"]


def s03_screens(S, R, X, fails):
    F, C = S["families"], S["comparisons"]
    head = [["Configuration", "Val", "Val Δ vs reference", "Test", "Test Δ vs reference"]]
    body, rows, ref = [], [], None
    for cid in SCREENS:
        c = C[cid]
        a, b = c["a"], c["b"]
        if b != ref:
            ref = b
            body.append(("group", f"Reference: {_label(F, b)}, val {_ms(F[b]['val'])}, test {_ms(F[b]['test'])} "
                                  f"({F[b]['val']['n']} runs)"))
        body.append([_label(F, a), _ms(F[a]["val"]), _d(c["val"]), _ms(F[a]["test"]), _d(c["test"])])
        rows.append({"comparison": cid, "a": a, "b": b, "n_a": F[a]["val"]["n"], "n_b": F[b]["val"]["n"],
                     "val_a": F[a]["val"]["mean"], "val_diff": c["val"]["diff"], "val_ci_lo": c["val"].get("ci_lo"),
                     "val_ci_hi": c["val"].get("ci_hi"), "test_a": F[a]["test"]["mean"], "test_diff": c["test"]["diff"],
                     "test_ci_lo": c["test"].get("ci_lo"), "test_ci_hi": c["test"].get("ci_hi")})
    return render("@{}lrrrr@{}", head, body), rows


def s04_sensitivity(S, R, X, fails):
    sens, runs = S["sensitivity"], R["runs"]
    head = [["Setting (single run)", "Val", "Test", "Val rank", "Test rank"]]
    body, rows = [], []
    n_all = sum(len(v) for v in sens.values())
    for rank in ("r1", "r32"):
        body.append(("group", f"LoRA {rank} (ranks among all {n_all} runs)"))
        for run, v in sens[rank].items():
            fam = runs[run]["family"]
            lab = f"LoRA {rank}, defaults (seed 0)" if fam.startswith("p2_lora_") else S["families"][fam]["label"]
            body.append([lab, _f(v["val"], 2), _f(v["test"], 2), str(v["val_rank_all"]), str(v["test_rank_all"])])
            rows.append({"rank": rank, "run": run, **v})
    return render("@{}lrrrr@{}", head, body), rows


def s05_data_fraction(S, R, X, fails):
    D = S["data_fraction"]
    fr = [int(f) for f in D["r32"]["test"]["fraction_means"]]
    head = [["", ("Validation mIoU at % of labels", len(fr)), ("Test mIoU at % of labels", len(fr)), ("Test", 2)],
            ["Chain"] + [str(f) for f in fr] + [str(f) for f in fr] + ["slope", "25% share"]]
    body, rows = [], []
    for rank in ("r1", "r32"):
        body.append(("group", f"LoRA {rank}"))
        for c in sorted(D[rank]["test"]["chains"]):
            v, t = D[rank]["val"]["chains"][c], D[rank]["test"]["chains"][c]
            body.append([f"seed {c}"] + [_f(x) for x in v["values"]] + [_f(x) for x in t["values"]]
                        + [f"{t['slope']:+.2f}", f"{t['share_of_100']['25']:.1f}%"])
            rows.append({"rank": rank, "chain": c, **{f"val_{f}": x for f, x in zip(fr, v["values"])},
                         **{f"test_{f}": x for f, x in zip(fr, t["values"])}, "test_slope": t["slope"],
                         "val_slope": v["slope"], "test_share_25": t["share_of_100"]["25"]})
        so = D[rank]["test"]["slope_over_chains"]
        body.append(["mean"] + [_f(D[rank]["val"]["fraction_means"][str(f)]) for f in fr]
                    + [_f(D[rank]["test"]["fraction_means"][str(f)]) for f in fr] + [f"{so['mean']:+.2f}", ""])
    body.append("mid")
    for rank in ("r1", "r32"):
        for split in ("val", "test"):
            h = D[rank][split]["slope_heterogeneity"]
            so = D[rank][split]["slope_over_chains"]
            body.append(("group", f"{rank} {split}: common-slope test F({h['df1']},{h['df2']}) = {h['F']:.1f}, "
                                  f"p = {h['p']:.3f}; mean chain slope {so['mean']:+.2f} "
                                  f"[{so['ci_lo']:+.2f}, {so['ci_hi']:+.2f}] per doubling"))
            rows.append({"rank": rank, "chain": f"heterogeneity {split}", "F": h["F"], "df1": h["df1"], "df2": h["df2"],
                         "p": h["p"], "mean_slope": so["mean"], "ci_lo": so["ci_lo"], "ci_hi": so["ci_hi"]})
    return render("@{}l" + "r" * (2 * len(fr) + 2) + "@{}", head, body), rows


def s06_u2r(S, R, X, fails):
    F, C, T = S["families"], S["comparisons"], S["trends"]["u2r_rank"]
    head = [["Configuration", "Val mIoU", "Δ vs probe [95% CI]"]]
    body, rows = [], []
    for f, cid in (("p2_u2r_probe", None), ("p2_u2r_r1", "u2r_r1_vs_probe"), ("p2_u2r_r8", "u2r_r8_vs_probe"),
                   ("p2_u2r_r32", "u2r_r32_vs_probe")):
        body.append([_label(F, f), _ms(F[f]["val"]), _d(C[cid]["val"]) if cid else "–"])
        rows.append({"family": f, "val_mean": F[f]["val"]["mean"], "val_sd": F[f]["val"]["sd"],
                     "diff": C[cid]["val"]["diff"] if cid else None})
    body.append("mid")
    body.append(["LoRA r32 − r1", "", _d(C["u2r_r32_vs_r1"]["val"])])
    body.append(["Slope per rank doubling (r1–r32)", "", _d(T["val"], "slope")])
    rows.append({"family": "slope", "diff": T["val"]["slope"], "ci_lo": T["val"]["ci_lo"], "ci_hi": T["val"]["ci_hi"]})
    return render("@{}lrr@{}", head, body), rows


def s07_noise_shift(S, R, X, fails):
    F, sn, sh = S["families"], S["seed_noise"], S["shifts"]
    head = [["Configuration", "Val SD", "Test SD", "Val", "Test", "Shift test − val [95% CI]"]]
    body, rows = [], []
    full = [f for f in sh if f in sn["families"]]
    rest = [f for f in sh if f not in sn["families"]]
    for gname, fams in (("Full training data", full), ("Nested data fractions (one chain per seed)", rest)):
        body.append(("group", gname))
        for f in fams:
            v, t = F[f]["val"], F[f]["test"]
            body.append([_label(F, f), _f(v["sd"], 2), _f(t["sd"], 2), _f(v["mean"], 2), _f(t["mean"], 2),
                         _d(sh[f], "mean")])
            rows.append({"family": f, "val_sd": v["sd"], "test_sd": t["sd"], "val": v["mean"], "test": t["mean"],
                         "shift": sh[f]["mean"], "ci_lo": sh[f]["ci_lo"], "ci_hi": sh[f]["ci_hi"]})
    body.append("mid")
    body.append([f"Pooled SD, {sn['of']} full-data configurations", _f(sn["pooled_val_sd"], 2),
                 _f(sn["pooled_test_sd"], 2), "", "", f"val SD larger in {sn['val_sd_larger_in']} of {sn['of']}"])
    return render("@{}lrrrrr@{}", head, body), rows


def s08_best_epoch(S, R, X, fails):
    be = S["best_epoch"]
    head = [["Dataset / study", "Runs", "Median", "Mean", "Max"]]
    body, rows = [], []
    for key, v in be["by_study"].items():
        body.append([_study(*key.split("/")), str(v["n"]), f"+{v['median']:.2f}", f"+{v['mean']:.2f}", f"+{v['max']:.2f}"])
        rows.append({"group": key, **{k: v[k] for k in ("n", "median", "mean", "max")}})
    body.append("mid")
    for key, v in be["by_dataset"].items():
        body.append([f"All {DATASET_NAMES[key]} runs", str(v["n"]), f"+{v['median']:.2f}", f"+{v['mean']:.2f}", f"+{v['max']:.2f}"])
        rows.append({"group": f"all {key}", **{k: v[k] for k in ("n", "median", "mean", "max")}})
    return render("@{}lrrrr@{}", head, body), rows


def s09_separability(S, R, X, fails):
    acc = lambda k: 100 * X[k]["balanced_acc"]
    lora = [acc(f"sep_lora_r8_s{k}_val") for k in range(3)]
    for k in ["sep_frozen_val", "sep_lora_r8_s0_val", "sep_lora_r8_s1_val", "sep_lora_r8_s2_val"]:
        if X[k].get("split") != "Val" or X[k].get("ckpt") != "last":
            fails.append(f"S9: {k} is not Val tokens from last.pt")
    for k in ["sep_frozen_train", "sep_lora_r8_s0_train"]:
        if X[k].get("split") != "Train":
            fails.append(f"S9: {k} is not Train tokens")
    spec = [("Frozen backbone", "Val", "by image", f"{acc('sep_frozen_val'):.2f}"),
            ("Frozen backbone", "Train", "by image", f"{acc('sep_frozen_train'):.2f}"),
            ("LoRA r8 (3 runs)", "Val", "by image", f"{st.mean(lora):.2f} ± {st.stdev(lora):.2f}"),
            ("LoRA r8, seed 0", "Train", "by image", f"{acc('sep_lora_r8_s0_train'):.2f}"),
            ("Frozen backbone, legacy design", "Train", "by token", f"{acc('sep_legacy_frozen'):.2f}"),
            ("LoRA r8, legacy design (superseded checkpoint)", "Train", "by token", f"{acc('sep_legacy_lora_r8_s0'):.2f}")]
    head = [["Features", "Tokens", "Probe split", "Balanced accuracy (%)"]]
    rows = [{"features": a, "tokens": b, "split": c, "balanced_acc": d} for a, b, c, d in spec]
    return render("@{}lllr@{}", head, [list(x) for x in spec]), rows


READOUT_HEADS = [("trained (reference)", "Trained linear head (the run's own)"),
                 ("A balanced + pure", "Fitted: balanced classes, pure tokens"),
                 ("B natural + pure", "Fitted: natural class frequencies, pure tokens"),
                 ("C natural + all", "Fitted: natural class frequencies, all tokens")]


def s10_readout(S, R, X, fails):
    runs = ["p2_lora_r8_s0", "p2_lora_r8_s1", "p2_lora_r8_s2"]
    val = {r: {x["head"]: x["miou"] for x in X[f"readout_{r}"]["rows"]} for r in runs + ["p2_probe_s0"]}
    for r in val:
        if abs(val[r]["trained (reference)"] - _run_miou(R, r)) > 0.05:
            fails.append(f"S10: {r} trained head {val[r]['trained (reference)']:.3f} does not reproduce its run")
    head = [["Head on last-layer tokens", "LoRA r8 (3 runs)", "Frozen (seed 0)"]]
    body, rows = [], []
    for key, lab in READOUT_HEADS:
        xs = [val[r][key] for r in runs]
        body.append([lab, f"{st.mean(xs):.2f} ± {st.stdev(xs):.2f}", f"{val['p2_probe_s0'][key]:.2f}"])
        rows.append({"head": key, "lora_r8_mean": st.mean(xs), "lora_r8_sd": st.stdev(xs), "frozen_s0": val["p2_probe_s0"][key]})
    gap = [val[r]["trained (reference)"] - max(v for k, v in val[r].items() if k != "trained (reference)") for r in runs]
    bal = [val[r]["B natural + pure"] - val[r]["A balanced + pure"] for r in runs]
    gf = val["p2_probe_s0"]["trained (reference)"] - max(v for k, v in val["p2_probe_s0"].items() if k != "trained (reference)")
    body.append("mid")
    body.append(["Trained − best fitted (per run)", f"+{st.mean(gap):.2f} ± {st.stdev(gap):.2f}", f"+{gf:.2f}"])
    body.append(["Cost of balancing classes (B − A, per run)", f"{st.mean(bal):+.2f} ± {st.stdev(bal):.2f}",
                 f"{val['p2_probe_s0']['B natural + pure'] - val['p2_probe_s0']['A balanced + pure']:+.2f}"])
    rows.append({"head": "trained - best fitted", "lora_r8_mean": st.mean(gap), "lora_r8_sd": st.stdev(gap), "frozen_s0": gf})
    return render("@{}lrr@{}", head, body), rows


def s11_purity(S, R, X, fails):
    runs = ["p2_lora_r8_s0", "p2_lora_r8_s1", "p2_lora_r8_s2"]
    P = {r: X[f"purity_{r}"] for r in runs + ["p2_probe_s0"]}
    total = X["dedup_loveda"]["raw_labelled_px"]
    for r, d in P.items():
        if d["total_pixels"] != total:
            fails.append(f"S11: {r} counts {d['total_pixels']:,} pixels, check_dedup counts {total:,}")
    bins = P["p2_lora_r8_s0"]["bins"]
    head = [["Token purity", "Pixels (%)", "Errors, LoRA r8 (%)", "Error ratio", "Accuracy, LoRA r8 (%)",
             "Errors, frozen (%)"]]
    body, rows = [], []
    for i, b in enumerate(bins):
        es = [P[r]["overall"][i]["error_share"] for r in runs]
        rat = [P[r]["overall"][i]["ratio"] for r in runs]
        ac = [P[r]["overall"][i]["accuracy"] for r in runs]
        px = P["p2_lora_r8_s0"]["overall"][i]["pixel_share"]
        body.append([b.replace("-", "–"), _f(px), _f(st.mean(es)), _f(st.mean(rat), 2), _f(st.mean(ac)),
                     _f(P["p2_probe_s0"]["overall"][i]["error_share"])])
        rows.append({"bin": b, "pixel_share": px, "error_share_lora": st.mean(es), "ratio_lora": st.mean(rat),
                     "accuracy_lora": st.mean(ac), "error_share_frozen_s0": P["p2_probe_s0"]["overall"][i]["error_share"]})
    return render("@{}lrrrrr@{}", head, body), rows


def _to_background(d):
    """Where missed pixels went: for each true class, the share (%) of its missed pixels that
    were predicted as background, and the same share pooled over all non-background classes.
    Rows of the confusion matrix are true classes; background is class 0."""
    m = d["matrix"]
    miss = [sum(m[i]) - m[i][i] for i in range(len(m))]
    per = [None] + [100.0 * m[i][0] / miss[i] if miss[i] else None for i in range(1, len(m))]
    pooled = 100.0 * sum(m[i][0] for i in range(1, len(m))) / sum(miss[1:])
    return per, pooled


def _confusion_table(S, R, X, fails, models, classes, names, tag):
    head = [["", "", ("Predicted / true share", 2), ("Recall (%)", 2), ("Precision (%)", 2),
             ("Misses to background (%)", 2)],
            ["Class", "True share (%)", "LoRA r8", "Frozen", "LoRA r8", "Frozen", "LoRA r8", "Frozen",
             "LoRA r8", "Frozen"]]
    if classes[0] != "background":
        fails.append(f"{tag}: class 0 is {classes[0]}, not background")
    agg = {}
    for m in models:
        recs = [X[f"confusion_{m}_s{k}"] for k in range(3)]
        for k, d in enumerate(recs):
            if d["classes"] != classes:
                fails.append(f"{tag}: {m}_s{k} class order differs")
            if abs(d["miou"] - _run_miou(R, f"{m}_s{k}")) > 0.05:
                fails.append(f"{tag}: {m}_s{k} confusion mIoU {d['miou']:.3f} does not reproduce its run")
        shares = [_shares(d) for d in recs]
        tobg = [_to_background(d) for d in recs]
        for k, (d, (per, _)) in enumerate(zip(recs, tobg)):
            mx = d["matrix"]   # rows must be true classes: the row-wise recall must match the record
            if any(abs(100.0 * mx[i][i] / sum(mx[i]) - d["recall"][i]) > 1e-6 for i in range(len(classes))):
                fails.append(f"{tag}: {m}_s{k} matrix rows do not reproduce the record's recall")
            if "miss_share" in d and any(per[i] is not None and abs(per[i] - d["miss_share"][i][0]) > 1e-6
                                         for i in range(len(classes))):
                fails.append(f"{tag}: {m}_s{k} misses to background differ from the record's miss_share")
        agg[m] = {"true": [st.mean(s[0][i] for s in shares) for i in range(len(classes))],
                  "ratio": [st.mean(s[1][i] / s[0][i] for s in shares) for i in range(len(classes))],
                  "recall": [st.mean(d["recall"][i] for d in recs) for i in range(len(classes))],
                  "precision": [st.mean(d["precision"][i] for d in recs) for i in range(len(classes))],
                  "to_bg": [None] + [st.mean(t[0][i] for t in tobg) for i in range(1, len(classes))],
                  "pooled": st.mean(t[1] for t in tobg)}
    lo, fr = agg[models[0]], agg[models[1]]
    body, rows = [], []
    for i, c in enumerate(classes):
        body.append([names[c], _f(lo["true"][i], 2), _f(lo["ratio"][i], 2), _f(fr["ratio"][i], 2), _f(lo["recall"][i]),
                     _f(fr["recall"][i]), _f(lo["precision"][i]), _f(fr["precision"][i]),
                     _f(lo["to_bg"][i]), _f(fr["to_bg"][i])])
        rows.append({"class": c, "true_share": lo["true"][i], "ratio_lora": lo["ratio"][i], "ratio_frozen": fr["ratio"][i],
                     "recall_lora": lo["recall"][i], "recall_frozen": fr["recall"][i],
                     "precision_lora": lo["precision"][i], "precision_frozen": fr["precision"][i],
                     "to_background_lora": lo["to_bg"][i], "to_background_frozen": fr["to_bg"][i]})
    body += ["mid", ["All other classes", _f(100 - lo["true"][0], 2), "–", "–", "–", "–", "–", "–",
                     _f(lo["pooled"]), _f(fr["pooled"])]]
    rows.append({"class": "all non-background (pooled)", "true_share": 100 - lo["true"][0],
                 "to_background_lora": lo["pooled"], "to_background_frozen": fr["pooled"]})
    return render("@{}lrrrrrrrrr@{}", head, body), rows


def s12_confusion_loveda(S, R, X, fails):
    names = {c: c.capitalize() for c in LOVEDA_CLASSES}
    return _confusion_table(S, R, X, fails, ["p2_lora_r8", "p2_probe"], LOVEDA_CLASSES, names, "S12")


def s13_logit(S, R, X, fails):
    head = [["τ", "LoRA r8: Δ mIoU, mean (min, max)", "Frozen: Δ mIoU, mean (min, max)"]]
    body, rows = [], []
    for ds, models in (("LoveDA val", ["p2_lora_r8", "p2_probe"]), ("iSAID val", ["p2_isaid_r8", "p2_isaid_probe"])):
        body.append(("group", ds))
        recs = {m: [X[f"logit_{m}_s{k}"] for k in range(3)] for m in models}
        for m in models:
            for k, d in enumerate(recs[m]):
                if abs(d["rows"][0]["miou"] - _run_miou(R, f"{m}_s{k}")) > 0.05 or d["rows"][0]["tau"] != 0:
                    fails.append(f"S13: {m}_s{k} tau = 0 does not reproduce its run")
        taus = [x["tau"] for x in recs[models[0]][0]["rows"]]
        for i, tau in enumerate(taus):
            if tau == 0:
                continue
            cells = [f"{tau:g}"]
            row = {"dataset": ds, "tau": tau}
            for m in models:
                ds_ = [d["rows"][i]["delta_vs_tau0"] for d in recs[m]]
                if any(d["rows"][i]["tau"] != tau for d in recs[m]):
                    fails.append(f"S13: {m} tau grids differ between seeds")
                cells.append(_mmm(ds_))
                row[f"{m}_mean"], row[f"{m}_min"], row[f"{m}_max"] = st.mean(ds_), min(ds_), max(ds_)
            body.append(cells)
            rows.append(row)
    return render("@{}lrr@{}", head, body), rows


def s14_confusion_isaid(S, R, X, fails):
    return _confusion_table(S, R, X, fails, ["p2_isaid_r8", "p2_isaid_probe"], ISAID_CLASSES, ISAID_SHORT, "S14")


def s15_convergence(S, R, X, fails):
    F = S["families"]
    recs = {e: X[f"conv_e{e}"] for e in (2, 4, 8, 16)}
    base = {k: v for k, v in recs[16]["args"].items() if k not in ("epochs", "out")}
    for e, r in recs.items():
        if {k: v for k, v in r["args"].items() if k not in ("epochs", "out")} != base or r["args"]["epochs"] != e:
            fails.append(f"S15: isaid_conv_e{e} differs from isaid_conv_e16 in more than epochs and out")
    stock = X["conv_e2_stock"]
    if abs(stock["final_miou"] - recs[2]["final_miou"]) > 0.01:
        fails.append("S15: isaid_conv_e2_stock does not repeat isaid_conv_e2")
    head = [["Training length", "Final mIoU", "Best-epoch mIoU", "Commit"]]
    body, rows = [], []
    for e, r in recs.items():
        body.append([f"{e} epochs (LoRA r8, seed 0)", _f(r["final_miou"], 2), _f(r["best_miou"], 2), r["commit"]])
        rows.append({"epochs": e, "final_miou": r["final_miou"], "best_miou": r["best_miou"], "commit": r["commit"]})
    body.append("mid")
    body.append(["16 epochs, paper runs (LoRA r8, 3 runs)", _ms(F["p2_isaid_r8"]["val"]), "", "e4f978c"])
    return render("@{}lrrl@{}", head, body), rows


def s16_ceilings(S, R, X, fails):
    files = [("ceiling_loveda", "LoveDA"), ("ceiling_isaid", "iSAID"), ("ceiling_isaid_c259", "iSAID, 259 px tiles")]
    tab = {}
    for k, _ in files:
        rws = X[k]["rows"]
        if not (rws[0]["mode"] == "nearest" and abs(rws[0]["miou"] - 100) < 1e-9):
            fails.append(f"S16: {k} identity row is not 100")
        for i, r in enumerate(rws):
            tab.setdefault(("identity", "") if i == 0 else (r["grid"], r["mode"]), {})[k] = r
    head = [["Token grid", "Upsampling", "LoveDA mIoU", "iSAID mIoU", "iSAID fg-mIoU", "iSAID 259 px mIoU", "fg-mIoU"]]
    body, rows = [], []
    for (grid, mode), d in tab.items():
        g = "none (tile itself)" if grid == "identity" else f"{grid} × {grid}"
        body.append([g, mode or "–", _f(d["ceiling_loveda"]["miou"], 2), _f(d["ceiling_isaid"]["miou"], 2),
                     _f(d["ceiling_isaid"]["fg_miou"], 2), _f(d["ceiling_isaid_c259"]["miou"], 2),
                     _f(d["ceiling_isaid_c259"]["fg_miou"], 2)])
        rows.append({"grid": grid, "mode": mode, **{f"{k}_miou": d[k]["miou"] for k, _ in files},
                     **{f"{k}_fg": d[k].get("fg_miou") for k, _ in files}})
    return render("@{}llrrrrr@{}", head, body), rows


def s17_provenance(S, R, X, fails):
    runs, fams = R["runs"], R["families"]
    by = {}
    for name, r in runs.items():
        b = by.setdefault(r["commit"], {"runs": 0, "test": 0, "studies": set()})
        b["runs"] += 1
        b["test"] += r.get("test_miou") is not None
        b["studies"].add(_study(r["dataset"], r["study"]))
    head = [["Commit", "Runs", "Test-scored", "Studies"]]
    body, rows = [], []
    for c, b in sorted(by.items(), key=lambda kv: -kv[1]["runs"]):
        body.append([c, str(b["runs"]), str(b["test"]), ", ".join(sorted(b["studies"]))])
        rows.append({"commit": c, "runs": b["runs"], "test_scored": b["test"], "studies": "; ".join(sorted(b["studies"]))})
    body.append("mid")
    body.append(["Total", str(len(runs)), str(sum(b["test"] for b in by.values())), f"{len(fams)} configuration families"])
    reasons = {}
    for fam, why in R["excluded"].items():
        reasons.setdefault(why.split(";")[0].split(" (")[0], []).append(fam)
    for why, fs in reasons.items():
        body.append(["Not in the paper", "", "", f"{len(fs)} {'family' if len(fs) == 1 else 'families'}: {why} ({', '.join(sorted(fs))})"])
        rows.append({"commit": "excluded", "runs": None, "test_scored": None, "studies": f"{why}: {'; '.join(sorted(fs))}"})
    rr = ">{\\raggedright\\arraybackslash}"
    return render(f"@{{}}lrr{rr}p{{0.55\\linewidth}}@{{}}", head, body), rows


POWER_SETTINGS = (("power_pl65", 65), ("power_pl100", 100))
SETTLED_C = 1.0        # last-minute temperature rise allowed in a power benchmark (as power_bench.py)
TABLE5_SPEED_TOL = 0.05


def _config_name(row):
    vit = next((v for k, v in (("small", "ViT-S"), ("base", "ViT-B"), ("large", "ViT-L"))
                if k in row["backbone"]), row["backbone"])
    method = "Full FT" if row["full_ft"] else "Probe" if not row["lora_rank"] else f"LoRA r{row['lora_rank']}"
    return f"{method}, {vit}, batch {row['batch']}"


def _pct(a, b):
    return f"{100 * (a / b - 1):+.1f}%"


def s18_power(S, R, X, fails):
    """The same runs benchmarked by power_bench.py at 65% and 100% of the default power limit."""
    recs = {pct: X[k] for k, pct in POWER_SETTINGS}
    bench = {r["run"]: r for r in X["bench_trained"]["rows"]}
    for pct, rec in recs.items():
        i, tag = rec["info"], f"S18: p2_power_pl{pct}"
        gpu = i["gpu_before"]
        if i["label"] != f"pl{pct}" or abs(gpu["power.limit"] - pct / 100 * gpu["power.default_limit"]) > 0.5:
            fails.append(f"{tag} was not measured at {pct}% of the default power limit")
        if not i["power_limit_unchanged"] or i["failed_queries"]:
            fails.append(f"{tag}: the power limit changed or nvidia-smi queries failed")
        if not i["script_committed"] or any(f.endswith(".py") for f in i["edited_files"] or []):
            fails.append(f"{tag}: code was not committed when it ran ({i['code_commit']}, {i['edited_files']})")
        for r in rec["rows"]:
            if r["commit"] != R["runs"].get(r["run"], {}).get("commit"):
                fails.append(f"{tag}: {r['run']} is not the registry's run of that name")
            rise = r["train"]["temp_rise_last_minute_c"]
            if rise is None or rise > SETTLED_C:
                fails.append(f"{tag}: {r['run']} was still heating in the last minute of training")
    lo, hi = recs[65], recs[100]
    if [r["run"] for r in lo["rows"]] != [r["run"] for r in hi["rows"]]:
        fails.append("S18: the two power settings did not benchmark the same runs")
    for r in lo["rows"]:
        b = bench.get(r["run"])
        if b is None or b["batch_bench"] != r["batch"] or \
                abs(r["train"]["img_per_s"] / b["train_img_per_s"] - 1) > TABLE5_SPEED_TOL:
            fails.append(f"S18: {r['run']} at 65% is not within {TABLE5_SPEED_TOL:.0%} of its efficiency benchmark (Table 5 or S20)")

    head = [["", ("Training", 4), ("Inference, one 1024 px image", 3)],
            ["Power limit", "img/s", "W", "J/img", "°C", "ms", "W", "J"]]
    body, rows = [], []
    for a, b in zip(lo["rows"], hi["rows"]):
        body.append(("group", _config_name(a)))
        for pct, rec, r in ((65, lo, a), (100, hi, b)):
            t, f, gpu = r["train"], r["infer"], rec["info"]["gpu_before"]
            body.append([f"{gpu['power.limit']:g} W ({pct}%)", f"{t['img_per_s']:.1f}", f"{t['power_mean_w']:.0f}",
                         f"{t['j_per_img']:.2f}", f"{t['temp_last_minute_c']:.1f}", f"{f['ms_per_img']:.1f}",
                         f"{f['power_mean_w']:.0f}", f"{f['j_per_img']:.2f}"])
            rows.append({"run": r["run"], "config": _config_name(r), "power_limit_w": gpu["power.limit"],
                         "power_limit_pct": pct, "train_img_per_s": t["img_per_s"], "train_power_w": t["power_mean_w"],
                         "train_j_per_img": t["j_per_img"], "temp_last_minute_c": t["temp_last_minute_c"],
                         "temp_rise_last_minute_c": t["temp_rise_last_minute_c"], "temp_peak_c": t["temp_peak_c"],
                         "sm_clock_mean_mhz": t["sm_clock_mean_mhz"], "fan_mean_pct": t["fan_mean_pct"],
                         "infer_ms_per_img": f["ms_per_img"], "infer_power_w": f["power_mean_w"],
                         "infer_j_per_img": f["j_per_img"],
                         "table5_train_img_per_s": bench.get(r["run"], {}).get("train_img_per_s"),
                         "note": rec["info"]["note"], "code_commit": rec["info"]["code_commit"]})
        ta, tb, fa, fb = a["train"], b["train"], a["infer"], b["infer"]
        body.append(["65% vs 100%", _pct(ta["img_per_s"], tb["img_per_s"]), _pct(ta["power_mean_w"], tb["power_mean_w"]),
                     _pct(ta["j_per_img"], tb["j_per_img"]),
                     f"{ta['temp_last_minute_c'] - tb['temp_last_minute_c']:+.1f}",
                     _pct(fa["ms_per_img"], fb["ms_per_img"]), _pct(fa["power_mean_w"], fb["power_mean_w"]),
                     _pct(fa["j_per_img"], fb["j_per_img"])])
    return render("@{}lrrrrrrr@{}", head, body), rows


def s19_published(S, R, X, fails):
    """Published LoveDA test results and ours (the paper's Table 6 until 2026-12-08)."""
    return published_table(S)


def s20_cost_b8(S, R, X, fails):
    """Every backbone at batch 8, probe and LoRA r32, with ViT-B full FT benchmarked at batch 8
    (the batch-8 block of the paper's Table 5 until 2026-12-08)."""
    return _efficiency(S, X, fails, EFFICIENCY_B8, "S20")


SUPPLEMENT = [
    ("S01_loveda_per_class", "Table S1. LoveDA per-class IoU (%), validation and test (mean over runs)", s01_loveda_per_class),
    ("S02_isaid_per_class", "Table S2. iSAID per-class IoU (%), validation (mean over runs)", s02_isaid_per_class),
    ("S03_screens", "Table S3. Head layers, loss, full-FT learning rate and adapter placement, LoveDA", s03_screens),
    ("S04_sensitivity", "Table S4. LoRA alpha and learning-rate sensitivity (single runs), LoveDA", s04_sensitivity),
    ("S05_data_fraction", "Table S5. Labelled fraction per nested chain, LoveDA", s05_data_fraction),
    ("S06_urban_rural", "Table S6. Urban → Rural (validation only), LoveDA", s06_u2r),
    ("S07_noise_shift", "Table S7. Run-to-run spread and same-run val → test shift, LoveDA", s07_noise_shift),
    ("S08_best_epoch", "Table S8. Best-epoch optimism: best-epoch minus final-epoch val mIoU", s08_best_epoch),
    ("S09_separability", "Table S9. Token separability, LoveDA (7 classes)", s09_separability),
    ("S10_readout", "Table S10. Readout: the trained head vs heads fitted to the tokens, LoveDA val", s10_readout),
    ("S11_purity", "Table S11. Errors by token purity, LoveDA val", s11_purity),
    ("S12_confusion_loveda", "Table S12. Confusion summary, LoveDA val (mean over 3 runs)", s12_confusion_loveda),
    ("S13_logit_adjustment", "Table S13. Post-hoc logit adjustment, change in val mIoU", s13_logit),
    ("S14_confusion_isaid", "Table S14. Confusion summary, iSAID val (mean over 3 runs)", s14_confusion_isaid),
    ("S15_isaid_convergence", "Table S15. iSAID training length", s15_convergence),
    ("S16_resolution_ceiling", "Table S16. Resolution ceilings: labels through the token grid and back", s16_ceilings),
    ("S17_provenance", "Table S17. Training runs per commit", s17_provenance),
    ("S18_power_limit", "Table S18. GPU power limit: training and inference speed, energy and temperature", s18_power),
    ("S19_published", "Table S19. Published LoveDA test results and ours, for context", s19_published),
    ("S20_cost_batch8", "Table S20. Cost at batch size 8: every backbone, with ViT-B full FT (RTX 3090 Ti)", s20_cost_b8),
]


def supplement(args):
    stats_path, reg_path, out = Path(args.stats), Path(args.registry), Path(args.out)
    S = json.loads(stats_path.read_text(encoding="utf-8"))
    R = json.loads(reg_path.read_text(encoding="utf-8"))
    fails = []
    if [x for x in S["notes_check"] if not x["match"]]:
        fails.append("stats.json notes check has mismatches; fix the stats stage first")
    reg_sha = hashlib.sha256(reg_path.read_bytes()).hexdigest()
    if S.get("inputs", {}).get("registry", {}).get("sha256") != reg_sha:
        fails.append(f"{stats_path} was not computed from this {reg_path} (sha256 differs); rerun stats")
    paths = {k: Path(args.runs_dir) / v for k, v in SUPP_INPUTS.items()}
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        print(f"{len(missing)} input(s) missing -- nothing written:")
        for m in missing:
            print("  - " + m)
        sys.exit(1)
    X = {k: json.loads(p.read_text(encoding="utf-8")) for k, p in paths.items()}
    built = {name: (title, fn(S, R, X, fails)) for name, title, fn in SUPPLEMENT}
    if fails:
        print(f"{len(fails)} check(s) failed -- nothing written:")
        for f in fails:
            print("  - " + f)
        sys.exit(1)

    out.mkdir(parents=True, exist_ok=True)
    gs = git_state()
    stamp = (f"% generated by scripts/freeze.py supplement (commit {gs.get('commit')}"
             f"{', uncommitted changes' if gs.get('dirty') else ''}) from {stats_path}; do not edit\n"
             "% needs \\usepackage{booktabs,array,longtable}; a longtable (header rows repeat on continued "
             "pages), set outside a float; sized for the full text width at \\footnotesize\n")
    md = ["# Supplementary tables (generated by scripts/freeze.py supplement; do not edit)\n",
          "Means over runs unless marked. † single run. Arrows: all runs of a above (↑) or below (↓) all runs "
          "of b. Intervals: Welch 95% (differences), t 95% (slopes and shifts). S20: * peak memory set "
          "by the validation pass; ‡ trained at batch 32, benchmarked at batch 8.\n"]
    for name, (title, ((tex_s, md_s), rows)) in built.items():
        (out / f"{name}.tex").write_text(stamp + _longtable(tex_s, f"S{int(name[1:3])}"), encoding="utf-8")
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        md += [f"## {title}\n", md_s]
    (out / "supplement.md").write_text("\n".join(md), encoding="utf-8")
    manifest = {"stage": "supplement", "generated_at": gs,
                "inputs": {"stats": {"path": str(stats_path), "sha256": hashlib.sha256(stats_path.read_bytes()).hexdigest()},
                           "registry": {"path": str(reg_path), "sha256": reg_sha},
                           **{k: {"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                              for k, p in paths.items()}},
                "tables": {n: t for n, (t, _) in built.items()},
                "files": sorted(p.name for p in out.iterdir() if p.suffix in (".tex", ".csv", ".md"))}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"generated at commit {gs.get('commit')}{' (uncommitted changes present)' if gs.get('dirty') else ''}")
    print(f"wrote {len(built)} supplementary tables (.tex, .csv), supplement.md and manifest.json to {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="stage", required=True)
    r = sub.add_parser("registry")
    r.add_argument("--runs-dir", default="runs")
    r.add_argument("--test-scores", default="runs/p2_test_scores.json")
    r.add_argument("--out", default="docs/freeze")
    s = sub.add_parser("stats")
    s.add_argument("--registry", default="docs/freeze/registry.json")
    s.add_argument("--out", default="docs/freeze")
    t = sub.add_parser("tables")
    t.add_argument("--stats", default="docs/freeze/stats.json")
    t.add_argument("--runs-dir", default="runs")
    t.add_argument("--out", default="docs/freeze/tables")
    f = sub.add_parser("figures")
    f.add_argument("--stats", default="docs/freeze/stats.json")
    f.add_argument("--registry", default="docs/freeze/registry.json")
    f.add_argument("--out", default="docs/freeze/figures")
    u = sub.add_parser("supplement")
    u.add_argument("--stats", default="docs/freeze/stats.json")
    u.add_argument("--registry", default="docs/freeze/registry.json")
    u.add_argument("--runs-dir", default="runs")
    u.add_argument("--out", default="docs/freeze/supplement")
    args = ap.parse_args()
    if args.stage == "registry":
        registry(args)
    elif args.stage == "stats":
        stats(args)
    elif args.stage == "tables":
        tables(args)
    elif args.stage == "figures":
        figures(args)
    elif args.stage == "supplement":
        supplement(args)


if __name__ == "__main__":
    main()
