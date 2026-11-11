"""Seed-level summary of the confusion and logit-adjustment diagnostics.  No GPU.

Reads confusion_last.json and logit_adjust_last.json of each run (written by
analyze_confusion.py and logit_adjust.py) for LoRA r8 and the frozen probe,
3 seeds each, and prints:

  * per class: recall, precision and predicted/true share, mean +- std over
    seeds, and where its missed pixels go (mean share of its misses)
  * logit adjustment: mIoU change vs tau = 0 per seed at every tau (and
    foreground mIoU for iSAID), and the mean per-class IoU change

Checks first that each output reproduces its run's final mIoU (confusion
matrix and tau = 0), so a stale output or a different checkpoint is caught.

    uv run python scripts/summarize_diagnostics.py --dataset isaid
"""
import argparse
import json
from pathlib import Path

import numpy as np

SEEDS = (0, 1, 2)
RUNS = {"loveda": {"LoRA r8": "p2_lora_r8_s{}", "frozen": "p2_probe_s{}"},
        "isaid": {"LoRA r8": "p2_isaid_r8_s{}", "frozen": "p2_isaid_probe_s{}"}}


def metrics(cm):
    cm = cm.astype(np.float64)
    inter = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), np.nan) * 100
    return float(np.nanmean(iou)), iou


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=list(RUNS), required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--top", type=int, default=3)
    args = ap.parse_args()
    runs = Path(args.runs)
    fg = args.dataset == "isaid"

    for label, pat in RUNS[args.dataset].items():
        C, L = [], []
        for s in SEEDS:
            r = runs / pat.format(s)
            res = json.loads((r / "results.json").read_text())
            conf = json.loads((r / "confusion_last.json").read_text())
            la = json.loads((r / "logit_adjust_last.json").read_text())
            cm = np.array(conf["matrix"], dtype=np.int64)
            miou, _ = metrics(cm)
            t0 = [row for row in la["rows"] if row["tau"] == 0.0][0]["miou"]
            final = res["final_miou"]
            if abs(miou - final) > 0.05 or abs(t0 - final) > 0.05:
                raise SystemExit(f"{r.name}: confusion {miou:.3f} / tau0 {t0:.3f} do not "
                                 f"reproduce final mIoU {final:.3f} -- stale output?")
            C.append(cm)
            L.append(la)
        classes = conf["classes"]
        n = len(classes)
        print(f"\n=== {args.dataset} / {label}: {', '.join(pat.format(s) for s in SEEDS)} "
              f"(commit {res['commit']}); outputs reproduce final mIoU: YES")

        # --- confusion ----------------------------------------------------------
        rec = np.array([np.diag(c) / np.maximum(c.sum(1), 1) * 100 for c in C])
        pre = np.array([np.diag(c) / np.maximum(c.sum(0), 1) * 100 for c in C])
        ratio = np.array([c.sum(0) / np.maximum(c.sum(1), 1) for c in C])
        miss = []
        for c in C:
            m = c.astype(np.float64).copy()
            np.fill_diagonal(m, 0)
            miss.append(m / np.maximum(m.sum(1, keepdims=True), 1) * 100)
        miss = np.mean(miss, 0)
        w = max(len(c) for c in classes)
        print(f"{'class':>{w}}  {'recall':>12}  {'precision':>12}  {'pred/true':>11}  "
              f"missed pixels go to (mean share of misses)")
        for i, k in enumerate(classes):
            top = [j for j in np.argsort(-miss[i]) if j != i][:args.top]
            print(f"{k:>{w}}  {rec[:, i].mean():5.1f} +- {rec[:, i].std(ddof=1):4.1f}  "
                  f"{pre[:, i].mean():5.1f} +- {pre[:, i].std(ddof=1):4.1f}  "
                  f"{ratio[:, i].mean():5.2f} +- {ratio[:, i].std(ddof=1):3.2f}  " +
                  ", ".join(f"{classes[j]} {miss[i, j]:.0f}%" for j in top))

        # --- logit adjustment -------------------------------------------------------
        taus = [row["tau"] for row in L[0]["rows"]]
        print(f"\nlogit adjustment: mIoU change vs tau = 0, per seed" +
              (" (foreground mIoU in brackets)" if fg else ""))
        for t in taus:
            d = [[row for row in la["rows"] if row["tau"] == t][0] for la in L]
            dm = np.array([x["delta_vs_tau0"] for x in d])
            line = f"  tau {t:5.3f}: {' '.join(f'{v:+6.2f}' for v in dm)}  mean {dm.mean():+6.2f}"
            if fg:
                f0 = np.array([[row for row in la["rows"] if row["tau"] == 0.0][0]["fg_miou"]
                               for la in L])
                df = np.array([x["fg_miou"] for x in d]) - f0
                line += f"   ({' '.join(f'{v:+6.2f}' for v in df)}  mean {df.mean():+6.2f})"
            print(line)
        print(f"\nmean per-class IoU change vs tau = 0")
        print(f"{'class':>{w}}  " + "  ".join(f"{t:>6.3f}" for t in taus[1:]))
        for k in classes:
            base = np.array([[row for row in la["rows"] if row["tau"] == 0.0][0]["per_class"][k]
                             for la in L], dtype=float)
            vals = []
            for t in taus[1:]:
                v = np.array([[row for row in la["rows"] if row["tau"] == t][0]["per_class"][k]
                              for la in L], dtype=float)
                vals.append(np.nanmean(v - base))
            print(f"{k:>{w}}  " + "  ".join(f"{v:+6.1f}" for v in vals))


if __name__ == "__main__":
    main()