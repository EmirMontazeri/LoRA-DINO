"""Power-limit benchmark: training and inference speed, power, energy and temperature.

Measures what the GPU power limit costs and saves, for the hardware note in
Section 3 and a small supplementary table.  One invocation measures every run
in --runs at whatever power limit the GPU has at that moment.  Set the limit
by hand between invocations (MSI Afterburner's power-limit slider, or
`nvidia-smi -pl <watts>` in an administrator terminal) and leave the clocks at
stock.  The label is taken from the measured limit (pl65 = 65% of the default
limit), and so is the output name (runs/p2_power_<label>.json unless --out is
given); an existing output is never overwritten.  --note records what
nvidia-smi cannot read, e.g. the Afterburner temperature target and fan setting.

Each run is rebuilt exactly as bench_efficiency.py rebuilds it for Table 5
(train_v2.build_model from the run's own results.json, synthetic inputs, the
same optimizer groups, bf16 autocast, the same inference tiling), then:

  1. warm-up    training steps for --warmup-seconds, not scored, so clocks,
                fan and temperature leave their idle state;
  2. train      training steps for --train-seconds; images/s from the number
                of steps and the wall time between two CUDA synchronisations;
  3. infer      after --infer-warmup-seconds, one 1024x1024 LoveDA image per
                call (the four flush-edge 518 px tiles of predict_loveda.py)
                for --infer-seconds;
  4. cool-down  --cooldown-seconds idle before the next run (not scored), so
                every run starts from a similar temperature.

A background thread queries nvidia-smi every --interval-ms for power draw,
temperature, SM and memory clocks, fan speed and utilisation.  For each scored
phase the output gives mean and peak power and temperature, the temperature at
the start and end of the phase, mean clocks, and energy = mean power x wall
time, so energy per image = energy / images.  For phases of two minutes or
more it also gives the mean temperature of the last minute and its rise over
the minute before, which shows whether the temperature has levelled off.  An
idle phase (--idle-seconds,
before the first run) gives the baseline draw.  All readings are the driver's
(nvidia-smi power.draw, temperature.gpu).  Room temperature and case airflow
are not measured, so temperatures compare only between invocations made the
same day under the same conditions.  Close other GPU work first.

Checks: the output must not exist yet (checked before anything runs); the
power limit must be the same at the start and the end (the output is still
written, but the script exits with an error if it changed); every scored phase
needs at least MIN_SAMPLES readings; with --reference, each run's sustained
training speed is printed next to its short Table 5 benchmark.  The code stamp
is the commit, with -dirty if any tracked file has uncommitted edits; the
edited files are listed next to it, and script_committed says whether this
script itself is committed unchanged.

Writes --out (JSON summary) and <out stem>_samples.csv (every reading, tagged
with its run and phase).

    uv run python scripts/power_bench.py --train-seconds 300
        --reference runs/p2_bench_trained.json
        --note "Afterburner: power 65%, temperature target 65 C, fan fixed 65%"
        --runs runs/p2_probe_s0 runs/p2_lora_r32_s0 runs/p2_fullft_lr1e5 runs/p2_b8_vitl_r32_s0
then set the power limit to 100% and run the same command with its own --note.
"""
import argparse
import csv
import gc
import json
import subprocess
import threading
import time
from pathlib import Path

import torch

from bench_efficiency import make_optimizer          # Table 5's optimizer groups
from lora_dino.data import LoveDA, NUM_CLASSES, IGNORE_INDEX
from lora_dino.losses import CEPlusLovasz
from lora_dino.train_v2 import build_model

SAMPLE_FIELDS = ["power.draw", "temperature.gpu", "clocks.sm", "clocks.mem",
                 "fan.speed", "utilization.gpu"]
STATIC_FIELDS = ["name", "driver_version", "power.limit", "enforced.power.limit",
                 "power.default_limit", "power.max_limit", "clocks.max.sm", "clocks.max.mem"]
MIN_SAMPLES = 5        # readings needed in a scored phase
SETTLED_C = 1.0        # last minute this much warmer than the minute before (readings are whole degrees): still heating


def _num(text):
    """One nvidia-smi value -> float; None for [N/A] or [Not Supported]."""
    try:
        return float(text.strip())
    except ValueError:
        return None


def git_state():
    """Commit (with -dirty if tracked files have uncommitted edits), the edited files,
    and whether this script itself is committed unchanged."""
    def git(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout
    try:
        sha = git("rev-parse", "--short", "HEAD").strip()
        edited = [line[3:] for line in git("status", "--porcelain", "--untracked-files=no").splitlines()]
        me = Path(__file__).resolve()
        rel = me.relative_to(Path(git("rev-parse", "--show-toplevel").strip()).resolve()).as_posix()
        tracked = bool(git("ls-files", rel).strip())
        return {"code_commit": sha + ("-dirty" if edited else ""), "edited_files": edited,
                "script_committed": tracked and rel not in edited}
    except (OSError, ValueError, subprocess.CalledProcessError):
        return {"code_commit": "unknown", "edited_files": None, "script_committed": None}


def query_static(gpu):
    """GPU name, driver, power limits and maximum clocks, read once."""
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), f"--query-gpu={','.join(STATIC_FIELDS)}",
                          "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, timeout=30, check=True).stdout.strip()
    vals = [v.strip() for v in out.split(",")]
    if len(vals) != len(STATIC_FIELDS):
        raise SystemExit(f"unexpected nvidia-smi output: {out!r}")
    info = dict(zip(STATIC_FIELDS, vals))
    for k in STATIC_FIELDS[2:]:
        info[k] = _num(info[k])
    return info


class Sampler:
    """Queries nvidia-smi every `interval` seconds on a background thread.

    One query per tick (not nvidia-smi's own -lms loop, whose output can arrive
    in buffered bursts), stamped with the midpoint of the query, so a sample's
    time is accurate to well under a second.
    """

    def __init__(self, gpu, interval):
        self.cmd = ["nvidia-smi", "-i", str(gpu), f"--query-gpu={','.join(SAMPLE_FIELDS)}",
                    "--format=csv,noheader,nounits"]
        self.interval = interval
        self.samples, self.failed = [], 0
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        tick = time.perf_counter()
        while not self.stop_event.is_set():
            a = time.perf_counter()
            try:
                out = subprocess.run(self.cmd, capture_output=True, text=True, timeout=10).stdout
                parts = out.strip().split(",")
                if len(parts) == len(SAMPLE_FIELDS):
                    t = (a + time.perf_counter()) / 2
                    with self.lock:
                        self.samples.append((t, dict(zip(SAMPLE_FIELDS, map(_num, parts)))))
                else:
                    self.failed += 1
            except (OSError, subprocess.SubprocessError):
                self.failed += 1
            tick += self.interval
            self.stop_event.wait(max(0.0, tick - time.perf_counter()))

    def between(self, t0, t1):
        """(time, reading) pairs inside [t0, t1]."""
        with self.lock:
            return [(t, v) for t, v in self.samples if t0 <= t <= t1]

    def all(self):
        with self.lock:
            return list(self.samples)

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=15)


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def phase_stats(timed, seconds, what):
    """Power, temperature and clocks over one phase; energy = mean power x wall time.

    timed: (time, reading) pairs.  For phases of at least two minutes, also the
    mean temperature of the last minute and its rise over the minute before.
    """
    if len(timed) < MIN_SAMPLES:
        raise SystemExit(f"{what}: only {len(timed)} nvidia-smi readings in {seconds:.0f} s "
                         f"(need {MIN_SAMPLES}); lower --interval-ms or lengthen the phase")
    samples = [v for _, v in timed]
    col = {k: [s[k] for s in samples if s[k] is not None] for k in SAMPLE_FIELDS}
    power, temp = col["power.draw"], col["temperature.gpu"]
    if not power or not temp:
        raise SystemExit(f"{what}: nvidia-smi reports no power draw or temperature for this GPU")
    last_min = prev_min = None
    if seconds >= 120:
        end = timed[-1][0]
        last_min = _mean([v["temperature.gpu"] for t, v in timed
                          if t > end - 60 and v["temperature.gpu"] is not None])
        prev_min = _mean([v["temperature.gpu"] for t, v in timed
                          if end - 120 < t <= end - 60 and v["temperature.gpu"] is not None])
    return {
        "seconds": seconds, "n_samples": len(samples),
        "power_mean_w": _mean(power), "power_peak_w": max(power),
        "temp_mean_c": _mean(temp), "temp_peak_c": max(temp),
        "temp_first_c": temp[0], "temp_last_c": temp[-1],
        "temp_last_minute_c": last_min,
        "temp_rise_last_minute_c": (last_min - prev_min) if None not in (last_min, prev_min) else None,
        "sm_clock_mean_mhz": _mean(col["clocks.sm"]), "mem_clock_mean_mhz": _mean(col["clocks.mem"]),
        "fan_mean_pct": _mean(col["fan.speed"]), "util_mean_pct": _mean(col["utilization.gpu"]),
        "energy_j": _mean(power) * seconds,
    }


def run_for(fn, seconds):
    """Call fn() until `seconds` have passed; returns (calls, t0, t1) between CUDA syncs."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    calls = 0
    while time.perf_counter() - t0 < seconds:
        fn()
        torch.cuda.synchronize()        # one step at a time, as in training
        calls += 1
    return calls, t0, time.perf_counter()


def bench_run(run, sampler, args, dev, phases):
    res = json.loads((run / "results.json").read_text(encoding="utf-8"))
    cfg = res["args"]
    if cfg.get("dataset", "loveda") != "loveda":
        raise SystemExit(f"{run.name}: LoveDA runs only (the synthetic batch uses LoveDA's classes)")
    crop, batch = cfg.get("crop", 518), cfg["batch"]

    torch.manual_seed(0)
    model = build_model(argparse.Namespace(**cfg), NUM_CLASSES).to(dev)
    opt = make_optimizer(model, cfg)
    crit = CEPlusLovasz(ignore_index=IGNORE_INDEX, weight=cfg.get("lovasz", 0.0))
    img = torch.randn(batch, 3, crop, crop, device=dev)
    msk = torch.randint(0, NUM_CLASSES, (batch, crop, crop), device=dev)
    n_tiles = len(LoveDA._starts(1024, crop)) ** 2        # the tiling predict_loveda.py uses
    tiles = torch.randn(n_tiles, 3, crop, crop, device=dev)

    def train_step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = crit(model(img), msk)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    @torch.no_grad()
    def infer_image():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(tiles).argmax(1)

    model.train()
    _, a, b = run_for(train_step, args.warmup_seconds)
    phases.append((run.name, "warmup", a, b))
    steps, t0, t1 = run_for(train_step, args.train_seconds)
    phases.append((run.name, "train", t0, t1))

    model.eval()
    _, a, b = run_for(infer_image, args.infer_warmup_seconds)
    phases.append((run.name, "infer_warmup", a, b))
    calls, i0, i1 = run_for(infer_image, args.infer_seconds)
    phases.append((run.name, "infer", i0, i1))

    train = phase_stats(sampler.between(t0, t1), t1 - t0, f"{run.name} train")
    train.update(steps=steps, images=steps * batch, img_per_s=steps * batch / (t1 - t0),
                 ms_per_step=1000 * (t1 - t0) / steps)
    train["j_per_img"] = train["energy_j"] / train["images"]
    infer = phase_stats(sampler.between(i0, i1), i1 - i0, f"{run.name} infer")
    infer.update(images=calls, img_per_s=calls / (i1 - i0), ms_per_img=1000 * (i1 - i0) / calls)
    infer["j_per_img"] = infer["energy_j"] / calls

    row = {"run": run.name, "commit": res["commit"], "backbone": cfg["backbone"],
           "lora_rank": cfg.get("lora_rank", 0), "full_ft": bool(cfg.get("full_ft", False)),
           "batch": batch, "crop": crop, "tiles_per_1024_image": n_tiles,
           "train": train, "infer": infer}
    del model, opt, img, msk, tiles
    gc.collect()
    torch.cuda.empty_cache()
    return row


def write_samples(path, samples, phases):
    """Every reading, with the run and phase it fell in (\"idle\", \"cooldown\", ...)."""
    if not samples:
        return
    start = samples[0][0]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "run", "phase"] + SAMPLE_FIELDS)
        for t, v in samples:
            run, phase = next(((r, p) for r, p, a, b in phases if a <= t <= b), ("", "between"))
            w.writerow([f"{t - start:.2f}", run, phase] + [v[k] for k in SAMPLE_FIELDS])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", help="default: runs/p2_power_<label>.json, label from the measured limit")
    ap.add_argument("--note", default="", help="settings nvidia-smi cannot read (temperature target, fan)")
    ap.add_argument("--reference", help="bench_efficiency.py output to compare training speed with")
    ap.add_argument("--gpu", type=int, default=0, help="nvidia-smi index of the GPU torch uses")
    ap.add_argument("--interval-ms", type=int, default=500)
    ap.add_argument("--idle-seconds", type=float, default=20)
    ap.add_argument("--warmup-seconds", type=float, default=60)
    ap.add_argument("--train-seconds", type=float, default=180)
    ap.add_argument("--infer-warmup-seconds", type=float, default=10)
    ap.add_argument("--infer-seconds", type=float, default=60)
    ap.add_argument("--cooldown-seconds", type=float, default=60)
    args = ap.parse_args()

    torch.backends.cudnn.benchmark = True                 # as train_v2
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    ref = {}
    if args.reference:
        ref = {r["run"]: r for r in json.loads(Path(args.reference).read_text(encoding="utf-8"))["rows"]}

    before = query_static(args.gpu)
    pct = 100 * before["power.limit"] / before["power.default_limit"]
    label = f"pl{pct:.0f}"
    out = Path(args.out or f"runs/p2_power_{label}.json")
    samples_path = out.with_name(out.stem + "_samples.csv")
    for p in (out, samples_path):
        if p.exists():
            raise SystemExit(f"{p} exists; move or rename it first (results are never overwritten)")
    print(f"{before['name']}: power limit {before['power.limit']:.1f} W of "
          f"{before['power.default_limit']:.1f} W default ({pct:.0f}%) -> {out}")
    info = {"label": label, "note": args.note, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            **git_state(), "torch": torch.__version__, "gpu_before": before,
            "power_limit_pct": pct, "settings": {k: v for k, v in vars(args).items() if k != "runs"}}
    if info["edited_files"]:
        print(f"uncommitted edits to {', '.join(info['edited_files'])}: the record will say {info['code_commit']}")

    sampler = Sampler(args.gpu, args.interval_ms / 1000)
    phases, rows = [], []
    try:
        a = time.perf_counter()
        time.sleep(args.idle_seconds)
        b = time.perf_counter()
        phases.append(("", "idle", a, b))
        info["idle"] = phase_stats(sampler.between(a, b), b - a, "idle")
        print(f"idle: {info['idle']['power_mean_w']:.0f} W, {info['idle']['temp_mean_c']:.0f} C")

        for k, r in enumerate(args.runs):
            if k:
                a = time.perf_counter()
                time.sleep(args.cooldown_seconds)
                phases.append(("", "cooldown", a, time.perf_counter()))
            row = bench_run(Path(r), sampler, args, dev, phases)
            ref_row = ref.get(row["run"])
            if ref_row and ref_row.get("batch_bench") == row["batch"]:
                row["reference_train_img_per_s"] = ref_row["train_img_per_s"]
            rows.append(row)
            tr, inf = row["train"], row["infer"]
            line = (f"{row['run']:<24} b{row['batch']:<3} train {tr['img_per_s']:6.1f} img/s "
                    f"{tr['power_mean_w']:4.0f} W (peak {tr['power_peak_w']:3.0f}) "
                    f"{tr['j_per_img']:5.2f} J/img  {tr['temp_first_c']:.0f}->{tr['temp_last_c']:.0f} C "
                    f"(peak {tr['temp_peak_c']:.0f})  |  infer {inf['ms_per_img']:6.1f} ms/img "
                    f"{inf['power_mean_w']:4.0f} W {inf['j_per_img']:5.2f} J/img")
            if "reference_train_img_per_s" in row:
                line += f"  |  sustained/Table 5 speed {tr['img_per_s'] / row['reference_train_img_per_s']:.3f}"
            print(line)
            rise = tr["temp_rise_last_minute_c"]
            if rise is not None and rise > SETTLED_C:
                print(f"  temperature still rising in the last minute of training "
                      f"(+{rise:.1f} C over the minute before); consider a longer --train-seconds")
    finally:
        sampler.stop()

    after = query_static(args.gpu)
    info["gpu_after"] = after
    info["power_limit_unchanged"] = before["power.limit"] == after["power.limit"]
    info["failed_queries"] = sampler.failed
    out.write_text(json.dumps({"info": info, "rows": rows}, indent=2), encoding="utf-8")
    write_samples(samples_path, sampler.all(), phases)
    print(f"wrote {out} and {samples_path}")
    if not info["power_limit_unchanged"]:
        print(f"power limit changed during the benchmark ({before['power.limit']} -> "
              f"{after['power.limit']} W); do not use these numbers")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
