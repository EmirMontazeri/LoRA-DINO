"""Build the protocol-2 retrain queue from the old runs' own results.json.

Each new run copies its configuration from an existing run's recorded args,
so nothing is retyped by hand.  Only these change:

    --out            runs/p2_<name>
    --root           the path given here (old runs' stored roots vary)
    --eval-protocol  once
    --seed           only where a missing seed is being added
    --eval-every     data-fraction runs only: epochs // 30, so a 600-epoch
                     run is evaluated 30 times like every other run instead
                     of 600 (only the best-epoch resolution changes; final
                     mIoU, the reported number, is unaffected)

Writes scripts/p2_queue.ps1.  The queue is resumable: a run whose
results.json exists is skipped, so after a crash or reboot just start it
again.  Every run logs to runs/p2_<name>/train.log; failures are appended
to runs/p2_failed.txt and the queue moves on.

    uv run python scripts/make_p2_queue.py --root "D:\\Userfiles\\documents\\cvpr\\datasets\\loveda"
"""
import argparse
import json
from pathlib import Path

# Flags train_v2 currently accepts.  A recorded arg outside this set means the
# source run used an option that no longer exists -- reported, never dropped
# silently.
KNOWN = {"root", "epochs", "batch", "crop", "lr", "workers", "out", "eval_every",
         "val_subset", "seed", "lora_rank", "lora_alpha", "lora_lr",
         "lora_targets", "train_domains", "val_domains", "lora_layers",
         "train_frac", "lovasz", "full_ft", "backbone", "backbone_lr",
         "head_layers", "dataset", "eval_protocol"}
SET_HERE = {"root", "out", "eval_protocol"}


def plan():
    """(group, source run, new name, overrides), in priority order."""
    P = []
    # 1. Rank sweep, ViT-B, n=3 -- the paper's spine.  Sources are the verified
    #    commit-093a910 set: v2_* for probe/r1/r2/r8, and v2_*_s0 plus the
    #    batch-32 lora_*_s1/s2 for r4/r16/r32.  (probe_s* and the remaining
    #    lora_* runs are an older batch-16, eval-every-5 generation.)
    for s in range(3):
        P.append(("1 rank sweep", f"v2_probe_s{s}", f"probe_s{s}", {}))
    for r in (1, 2, 4, 8, 16, 32):
        for s in range(3):
            src = (f"v2_r{r}_s{s}" if r in (1, 2, 8) or s == 0
                   else f"lora_r{r}_s{s}")
            P.append(("1 rank sweep", src, f"lora_r{r}_s{s}", {}))
    # 2. Backbone scale at matched batch 8.
    for b in ("vits", "vitb", "vitl"):
        P.append(("2 backbone scale", f"b8_{b}_probe_s0", f"b8_{b}_probe_s0", {}))
        P.append(("2 backbone scale", f"b8_{b}_r8_s0", f"b8_{b}_r8_s0", {}))
        for s in range(3):
            P.append(("2 backbone scale", f"b8_{b}_r32_s{s}", f"b8_{b}_r32_s{s}", {}))
    # 3. Full fine-tuning upper bound.
    for src in ("fullft_lr1e5", "fullft_lr1e5_s1", "fullft_lr1e5_s2", "fullft_lr5e5"):
        P.append(("3 full fine-tune", src, src, {}))
    # 4. Cross-domain Urban -> Rural, n=3.
    for m in ("probe", "r1", "r8", "r32"):
        for s in range(3):
            P.append(("4 cross-domain", f"v2_u2r_{m}_s{s}", f"u2r_{m}_s{s}", {}))
    # 5. Rank x data fraction, n=3 in every cell -- the claim is a trend
    #    across cells, so no cell can rest on one seed.  Seeds 1-2 copy the
    #    seed-0 run's config with only --seed changed.  100% points come
    #    from group 1.
    for f in ("05", "10", "25", "50"):
        for r in (1, 32):
            for s in range(3):
                P.append(("5 data fraction", f"data{f}_r{r}", f"data{f}_r{r}_s{s}",
                          {"seed": s} if s else {}))
    # 6. Head-layer fusion.
    P.append(("6 head layers", "hl4_r8_s0", "hl4_r8_s0", {}))
    for s in range(3):
        P.append(("6 head layers", f"hlspread_r8_s{s}", f"hlspread_r8_s{s}", {}))
    # 7. Lovasz auxiliary loss.
    for s in range(3):
        P.append(("7 lovasz", f"lovasz05_s{s}", f"lovasz05_s{s}", {}))
    # 8. Alpha / LR sensitivity (the rsLoRA scaling confound).
    for r in (1, 32):
        for v in ("a4", "a16", "lr1e3", "lr5e5"):
            P.append(("8 sensitivity", f"sens_r{r}_{v}", f"sens_r{r}_{v}", {}))
    # 9. Adapter placement.
    for v in ("attn_all", "attn_all_s1", "attn_all_s2", "attn_late", "everything",
              "mlp_all", "mlp_late", "mlp_lr5e5", "o_only", "qv_early",
              "qv_late", "qv_mlp"):
        P.append(("9 placement", f"place_{v}", f"place_{v}", {}))
    return P


def to_cli(args):
    parts = []
    for k, v in args.items():
        if v is None or v is False:
            continue
        flag = "--" + k.replace("_", "-")
        if v is True:
            parts.append(flag)
        elif isinstance(v, list):
            parts.append(flag + " " + " ".join(str(x) for x in v))
        elif isinstance(v, str) and (" " in v or "\\" in v):
            parts.append(f'{flag} "{v}"')
        else:
            parts.append(f"{flag} {v}")
    return " ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="LoveDA root for every run")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="scripts/p2_queue.ps1")
    a = ap.parse_args()
    runs = Path(a.runs)

    lines = ["# Generated by scripts/make_p2_queue.py -- regenerate, don't hand-edit.",
             "# Resumable: runs with an existing results.json are skipped.",
             "$ErrorActionPreference = 'Continue'",
             "$env:PYTHONUNBUFFERED = '1'   # piped output would otherwise arrive in bursts",
             ""]
    problems, rows, group = [], [], None
    for g, src, name, over in plan():
        rj = runs / src / "results.json"
        if not rj.exists():
            problems.append(f"{src}: no results.json -- skipped")
            continue
        args = json.loads(rj.read_text())["args"]
        unknown = set(args) - KNOWN
        if unknown:
            problems.append(f"{src}: unknown args {sorted(unknown)} -- skipped")
            continue
        args = {k: v for k, v in args.items() if k not in SET_HERE}
        if args.get("train_frac", 1.0) < 1.0:
            args["eval_every"] = max(1, args["epochs"] // 30)
        args.update(over)

        # Study protocol guard: batch 8 for the backbone-scale group, 32 for
        # everything else; eval every epoch except the data-fraction runs.
        want_batch = 8 if g.startswith("2 ") else 32
        want_ee = max(1, args["epochs"] // 30) if args.get("train_frac", 1.0) < 1.0 else 1
        if args.get("batch") != want_batch or args.get("eval_every") != want_ee:
            problems.append(f"{src}: batch {args.get('batch')} / eval_every "
                            f"{args.get('eval_every')}, expected {want_batch} / "
                            f"{want_ee} -- skipped")
            continue

        new = f"p2_{name}"
        cmd = (f'uv run python -m lora_dino.train_v2 --root "{a.root}" '
               f"--out runs/{new} --eval-protocol once {to_cli(args)}")
        if g != group:
            lines += ["", f"# ===== {g} ====="]
            group = g
        lines += [
            f"if (-not (Test-Path runs/{new}/results.json)) {{",
            f'    Write-Host "`n===== {new}  (from {src})  $(Get-Date -Format s) ====="',
            f"    New-Item -ItemType Directory -Force runs/{new} | Out-Null",
            f"    {cmd} 2>&1 | Tee-Object -FilePath runs/{new}/train.log",
            f"    if ($LASTEXITCODE -ne 0) {{ Add-Content runs/p2_failed.txt \"{new}  $(Get-Date -Format s)\" }}",
            "}"]
        rows.append((g, src, new, args.get("seed"), args.get("epochs"),
                     args.get("eval_every", 1)))

    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"{'group':<18} {'source':<22} {'new run':<26} seed  ep  eval")
    for g, src, new, seed, ep, ee in rows:
        print(f"{g:<18} {src:<22} {new:<26} {seed!s:>4} {ep!s:>4} {ee:>4}")
    done = sum((runs / r[2] / "results.json").exists() for r in rows)
    print(f"\n{len(rows)} runs queued ({done} already done) -> {a.out}")
    for p in problems:
        print("PROBLEM:", p)


if __name__ == "__main__":
    main()