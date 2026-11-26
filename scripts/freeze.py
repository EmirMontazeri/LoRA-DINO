"""Freeze: build every number in the paper from the run records, in one place.

Stages (run in order; each writes to docs/freeze/ and reads only the run records and
the previous stages' outputs):

  registry   assign every protocol-2 run to its configuration family, check the
             families, and record each run's validation and test scores
  stats      every effect the paper cites, with intervals, from the registry
  (next)     tables, figures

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
docs/freeze/stats.json.  Methods, fixed in advance (see the outline, 2026-11-26):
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

    uv run python scripts/freeze.py registry
    uv run python scripts/freeze.py stats
"""
import argparse
import csv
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
    reg = json.loads(reg_path.read_text())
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
    (out / "stats.json").write_text(json.dumps(doc, indent=2))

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
    args = ap.parse_args()
    if args.stage == "registry":
        registry(args)
    elif args.stage == "stats":
        stats(args)


if __name__ == "__main__":
    main()
