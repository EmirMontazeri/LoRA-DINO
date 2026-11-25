"""Controlled efficiency benchmark for Table 5 (GPU, synthetic inputs, ~15 min in all).

For each run it rebuilds the model exactly as the run was trained
(train_v2.build_model from the run's own results.json) and measures, in one
process and under identical conditions:

  1. Training step: forward + backward + AdamW step on a synthetic batch, with
     the same optimizer groups, bf16 autocast and loss as train_v2.  Reports the
     median ms per step and images/s.  No data loader and no validation pass:
     this is the GPU cost alone.  The per-epoch times in train.log are not
     comparable across methods, because each one also contains a full
     validation pass and the data loader, and seeds run in different sessions
     differ by up to ~10% for the same configuration.
  2. Peak memory: torch.cuda.max_memory_allocated over the training steps plus
     train_v2.evaluate on a few validation batches, reset at the same point
     as train_v2 (after model.to(device)).  At the run's own batch size this
     must reproduce the run's stored peak_vram_gb; if it does not, the
     benchmark is not measuring what the run did -- stop and check.
  3. Inference: one 1024x1024 LoveDA image = the four flush-edge 518 px tiles
     that predict_loveda.py uses, bf16 autocast, forward + argmax on the GPU,
     LoRA unmerged (as trained).  A merged LoRA has exactly the frozen
     architecture, so its cost is the probe row of the same backbone.

Synthetic inputs give the same cost as real ones here: every operation's cost
depends only on tensor shapes.  Timings depend on the GPU's power limit and
clocks, so only compare numbers from the same invocation, close other GPU
work first, and state the GPU and power limit in the paper.

Pass 1 (each run at its own batch; includes the memory reproduction check):
    uv run python scripts/bench_efficiency.py --out runs/p2_bench_trained.json --runs
        runs/p2_probe_s0 runs/p2_lora_r1_s0 runs/p2_lora_r8_s0 runs/p2_lora_r32_s0
        runs/p2_fullft_lr1e5 runs/p2_b8_vits_probe_s0 runs/p2_b8_vits_r32_s0
        runs/p2_b8_vitb_probe_s0 runs/p2_b8_vitb_r32_s0 runs/p2_b8_vitl_probe_s0
        runs/p2_b8_vitl_r32_s0
Pass 2 (the batch-32 ViT-B runs at batch 8, matched to the backbone-scale runs):
    uv run python scripts/bench_efficiency.py --batch 8 --out runs/p2_bench_b8.json --runs
        runs/p2_probe_s0 runs/p2_lora_r1_s0 runs/p2_lora_r8_s0 runs/p2_lora_r32_s0
        runs/p2_fullft_lr1e5
"""
import argparse
import gc
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX
from lora_dino.losses import CEPlusLovasz
from lora_dino.model import count_params
from lora_dino.train_v2 import build_model, evaluate

TOL_GB = 0.25          # allowed gap between benchmark and stored peak memory

VAL_IMAGES = 1669      # LoveDA Val, both domains (train.log: 6676 validation tiles)

def gpu_info():
    try:
        q = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,power.limit,clocks.max.sm,driver_version",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        return q.stdout.strip()
    except Exception as e:                      # nvidia-smi missing: keep going
        return f"nvidia-smi unavailable ({e})"


def make_optimizer(model, cfg):
    """The optimizer groups of train_v2.main, so AdamW state memory matches."""
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    lora_p = [p for n, p in named if "lora_" in n]
    bb_p = [p for n, p in named if n.startswith("backbone.") and "lora_" not in n]
    head_p = [p for n, p in named if not n.startswith("backbone.")]
    groups = [{"params": head_p, "lr": cfg["lr"], "weight_decay": 1e-4}]
    if bb_p:
        groups.append({"params": bb_p, "lr": cfg.get("backbone_lr", 1e-5), "weight_decay": 0.05})
    if lora_p:
        groups.append({"params": lora_p, "lr": cfg.get("lora_lr") or cfg["lr"] / 10,
                       "weight_decay": 0.0})
    return torch.optim.AdamW(groups)


def timed(fn, warmup, iters):
    """Median wall time of fn() in ms, measured with CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b))
    return float(np.median(times)), float(np.percentile(times, 25)), float(np.percentile(times, 75))


def bench_run(run, batch_override, warmup, iters, dev):
    res = json.loads((run / "results.json").read_text())
    cfg = res["args"]
    if cfg.get("dataset", "loveda") != "loveda":
        raise SystemExit(f"{run.name}: LoveDA runs only")
    if tuple(cfg.get("val_domains", ["Urban", "Rural"])) != ("Urban", "Rural"):
        raise SystemExit(f"{run.name}: runs validated on both domains only (VAL_IMAGES)")
    crop = cfg.get("crop", 518)
    batch = batch_override or cfg["batch"]

    torch.manual_seed(0)
    model = build_model(argparse.Namespace(**cfg), NUM_CLASSES).to(dev)
    torch.cuda.reset_peak_memory_stats()            # same point as train_v2
    total, trainable, _ = count_params(model)
    opt = make_optimizer(model, cfg)
    crit = CEPlusLovasz(ignore_index=IGNORE_INDEX, weight=cfg.get("lovasz", 0.0))

    img = torch.randn(batch, 3, crop, crop, device=dev)
    msk = torch.randint(0, NUM_CLASSES, (batch, crop, crop), device=dev)

    def train_step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = crit(model(img), msk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    model.train()
    t_med, t_q1, t_q3 = timed(train_step, warmup, iters)

    torch.cuda.synchronize()
    peak_train = torch.cuda.max_memory_allocated() / 1e9

    n_tiles = len(LoveDA._starts(1024, crop)) ** 2   # the tiling predict_loveda.py uses
    rem = (VAL_IMAGES * n_tiles) % batch
    sizes = [batch] * 3 + ([rem] if rem else [])
    val_batches = [(torch.randn(b, 3, crop, crop),
                    torch.randint(0, NUM_CLASSES, (b, crop, crop))) for b in sizes]
    evaluate(model, val_batches, dev, NUM_CLASSES)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1e9   # decimal GB, as results.json
    tiles = torch.randn(n_tiles, 3, crop, crop, device=dev)

    @torch.no_grad()
    def infer_image():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(tiles).argmax(1)

    i_med, i_q1, i_q3 = timed(infer_image, warmup, iters)

    stored = res.get("peak_vram_gb")
    same_batch = batch == cfg["batch"]
    reproduces = (abs(peak - stored) <= TOL_GB) if (same_batch and stored is not None) else None
    row = {
        "run": run.name, "commit": res["commit"],
        "backbone": cfg["backbone"], "lora_rank": cfg.get("lora_rank", 0),
        "full_ft": bool(cfg.get("full_ft", False)),
        "batch_trained": cfg["batch"], "batch_bench": batch, "crop": crop,
        "params_total": total, "params_trainable": trainable,
        "checkpoint_mb": (run / "last.pt").stat().st_size / 1e6,
        "peak_gb_train_steps": peak_train, "peak_gb_bench": peak, "peak_gb_stored": stored, "reproduces_stored_peak": reproduces,
        "train_ms_step": t_med, "train_ms_step_iqr": [t_q1, t_q3],
        "train_img_per_s": batch / (t_med / 1000),
        "tiles_per_1024_image": n_tiles, "infer_ms_per_1024_image": i_med, "infer_ms_iqr": [i_q1, i_q3],
        "infer_img_per_s": 1000 / i_med,
    }
    del model, opt, img, msk, tiles, val_batches
    gc.collect()
    torch.cuda.empty_cache()
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--batch", type=int, default=0, help="0 = each run's own batch size")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True           # as train_v2
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    info = {"gpu": gpu_info(), "torch": torch.__version__,
            "batch_override": args.batch or None, "warmup": args.warmup, "iters": args.iters}
    print(f"GPU: {info['gpu']}  torch {info['torch']}")

    rows = []
    for r in args.runs:
        row = bench_run(Path(r), args.batch, args.warmup, args.iters, dev)
        rows.append(row)
        rep = {True: "yes", False: "NO", None: "n/a (batch differs)"}[row["reproduces_stored_peak"]]
        print(f"{row['run']:<24} b{row['batch_bench']:<3} trainable {row['params_trainable']:>11,}  "
              f"ckpt {row['checkpoint_mb']:7.2f} MB  peak {row['peak_gb_bench']:5.2f} GB "
              f"[train steps {row['peak_gb_train_steps']:5.2f}] "
              f"(stored {row['peak_gb_stored']:.2f}, reproduces: {rep})  "
              f"train {row['train_ms_step']:7.1f} ms/step  infer {row['infer_ms_per_1024_image']:6.1f} ms/img")

    Path(args.out).write_text(json.dumps({"info": info, "rows": rows}, indent=2))
    print(f"wrote {args.out}")
    if any(r["reproduces_stored_peak"] is False for r in rows):
        print("peak memory does not reproduce a stored run -- stop and check before using these numbers")
        raise SystemExit(1)


if __name__ == "__main__":
    main()