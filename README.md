<div align="center">

# What Validation Misses: Evaluating Low-Rank Adaptation of DINOv2 for Aerial Semantic Segmentation

[Overview](#introduction) | [Install](#installation) | [Use Guide](#use-guide) | [Cite](#citation)

[![arXiv](https://img.shields.io/badge/arXiv-2612.24184-b31b1b)](https://arxiv.org/abs/2612.24184) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

</div>

> **Abstract:** Foundation models such as DINOv2 are adapted to aerial image segmentation by full or parameter-efficient fine-tuning, such as low-rank adaptation (LoRA). Choices between them are usually made, and often reported, on validation, because benchmarks such as LoveDA withhold test labels. We test whether validation conclusions hold on held-out test areas by adapting a frozen DINOv2 with LoRA, varying rank, backbone size, labeled fraction and decoder head, against full fine-tuning. Configurations are trained three times, and all 103 LoveDA runs are scored on the official test server, none chosen on test. On LoveDA test, validation conclusions about small differences fail: each rank doubling adds 0.41 points of mean intersection over union on validation but 0.06 on test, full fine-tuning, below LoRA on validation, is 0.98 points above it on test, and LoRA's gain over the frozen model no longer grows with model size. Validation and test scores correlate at 0.80 across all runs but 0.05 within the rank sweep: validation separates large differences, not the small ones that decide adaptation choices; these should be selected on validation and confirmed with repeated test runs. On test, adapting at all, a larger backbone rather than a larger adapter, and more labels still help. On iSAID, with many small objects and validation labels only, adaptation adds 7.4 to 13.0 points; resolution limits small objects, context large ones. Stronger decoder heads help frozen features far more than adapted ones. We also measure six evaluation pitfalls.


## Introduction

This repository contains the official code of our paper and the records of every run reported in it. Every configuration was trained with one script, [`train_v2.py`](src/lora_dino/train_v2.py), and each run saved a `results.json` with its arguments, scores and the commit of the code that trained it. [`scripts/freeze.py`](scripts/freeze.py) builds every number in the paper's tables and figures from these records alone, so the numbers can be checked on any computer, without a GPU or the datasets.

Included:
- The training and evaluation code (`src/lora_dino/`).
- The records of every run in the paper (`runs/`), including the LoveDA test-server results (`runs/submissions/`) of all 103 test-scored runs.
- The scripts behind every table, figure and diagnostic in the paper and its supplement (`scripts/`).
- The frozen paper numbers (`docs/freeze/`) and the run-to-commit map ([`PROVENANCE.md`](PROVENANCE.md)).

**Not included**:  To follow policy rules and avoid excessive storage usage, model checkpoints, prediction files, training logs and the datasets (see [Dataset](#dataset)) are not shared.


## Methodology

<p align="center">
  <img src="docs/images/fig1_loveda_rank.png" width="900" alt="LoveDA Rank">
  <br>
  <em>Fig. 1. LoveDA mIoU over LoRA rank on validation and test: every run, the mean per rank and the OLS fit, with the frozen probe and full fine-tuning as reference bands.</em>
</p>

We adapt a frozen DINOv2 ViT-B/14 with registers ([`facebook/dinov2-with-registers-base`](https://huggingface.co/facebook/dinov2-with-registers-base)) to semantic segmentation and compare:

1. **Frozen probe:** only a linear head on the last layer's patch tokens is trained.
2. **LoRA:** low-rank adapters on the query and value projections of every block (rank 1 to 32, alpha 8), trained together with the head.
3. **Full fine-tuning:** the whole backbone is trained (backbone learning rate 1e-5), as the reference.

Around these three, the paper varies the backbone size (ViT-S, ViT-B, ViT-L), the labeled fraction (5% to 100%, nested subsets), the decoder head (linear, MLP, MLP with local context), the adapter placement, the loss (cross-entropy with and without Lovász-Softmax) and, on iSAID, the input resolution and context.

**Protocol:**
- Training: 518 × 518 random crops with flips, batch 32, head learning rate 2e-3 (LoRA 2e-4), 30 epochs on LoveDA and 16 on iSAID. The final epoch is reported, never the best one.
- Seeds: three per configuration, unless the paper marks a single run.
- Validation: each image is tiled with 518-pixel tiles and every labeled pixel is scored exactly once (`--eval-protocol once`).
- LoveDA test: every test-scored run was submitted to the official [LoveDA test server](https://www.codabench.org/competitions/13030/) (103 submissions); none was chosen on test.
- Statistics: Welch 95% intervals for differences between configurations, OLS slopes over log2(rank) with t intervals, and per-chain slopes for the nested label fractions; every run's value is kept.

**Key results** (LoveDA, mIoU differences, from Table 1 of the paper):

| Comparison (a − b) | Validation Δ [95% CI] | Test Δ [95% CI] | On test |
|---|---|---|---|
| LoRA r1 − frozen probe | +2.79 [+1.84, +3.75] | +2.00 [+0.94, +3.06] | holds |
| Rank r1–r32, slope per doubling | +0.41 [+0.26, +0.57] | +0.06 [-0.04, +0.17] | validation-only |
| LoRA r32 − r1 | +2.38 [+1.54, +3.22] | +0.18 [-0.76, +1.12] | validation-only |
| Full FT − LoRA r32 | -0.93 [-2.41, +0.56] | +0.98 [+0.19, +1.78] | validation-only |
| ViT-L − ViT-B, LoRA r32 (batch 8) | +1.39 [+0.53, +2.26] | +1.93 [+1.44, +2.43] | holds |

All tables of the paper are in [`docs/freeze/tables/tables.md`](docs/freeze/tables/tables.md) and the supplementary tables in [`docs/freeze/supplement/supplement.md`](docs/freeze/supplement/supplement.md).


## Repository Structure

```
LoRA-DINO/
├── src/lora_dino/
│   ├── train_v2.py     # Trains and evaluates one configuration (every run in the paper)
│   ├── model.py        # DINOv2 backbone, LoRA adapters and segmentation heads
│   ├── data.py         # LoveDA loader and the once-per-pixel validation tiling
│   ├── isaid.py        # iSAID loader (PNG or memory-mapped .npy)
│   ├── losses.py       # Lovász-Softmax loss
│   └── metrics.py      # Confusion matrix and mIoU
├── scripts/            # Paper numbers, test-server predictions, diagnostics, checks and run queues
├── runs/               # Run records (see Run Records and Provenance)
├── docs/freeze/        # Every number in the paper, built by scripts/freeze.py
├── PROVENANCE.md       # Which commit made which run
├── pyproject.toml      # Project descriptions (read by pip and uv)
└── uv.lock             # uv lock-file for recreating environment
```


## Dataset

The datasets are **not included** in this repository. They can be downloaded from their official sources, which also set their terms of use (see [License](#license)).

### LoveDA

Download `Train.zip`, `Val.zip` and `Test.zip` from [Zenodo](https://zenodo.org/records/5706578) and extract them into one folder with the structure shown below:

```
loveda/
├── Train/
│   ├── Urban/
│   │   ├── images_png/    1366.png, ...
│   │   └── masks_png/     1366.png, ...
│   └── Rural/
│       ├── images_png/    0.png, ...
│       └── masks_png/     0.png, ...
├── Val/ 
│   ├── Urban/
│   │   ├── images_png/    3514.png, ...
│   │   └── masks_png/     3514.png, ...
│   └── Rural/
│       ├── images_png/    2522.png, ...
│       └── masks_png/     2522.png, ...
└── Test/
    ├── Urban/images_png/    5167.png, ...
    └── Rural/images_png/    4191.png, ...
```

Pass this folder with `--root`, or set it once with the `LOVEDA_ROOT` environment variable. The raw masks use 0 for no-data and 1–7 for the classes; the loader maps them to 0–6 and 255 (ignored). Test labels are not public; test scores come from the [LoveDA test server](https://www.codabench.org/competitions/13030/) (see [LoveDA test-server submission](#loveda-test-server-submission)).

### iSAID

Download the images (the same as DOTA-v1.0) and the semantic masks from the [iSAID website](https://captain-whu.github.io/iSAID/), for the train and val splits and set them in the shown structure:

```
isaid/
├── train/
│   ├── images/            P0000.png, ...
│   └── Semantic_masks/    P0000_instance_color_RGB.png, ...
└── val/
    ├── images/            P0003.png, ...
    └── Semantic_masks/    P0003_instance_color_RGB.png, ...
```

iSAID test labels are not public, so all iSAID results are on the validation split. iSAID images are large (up to about 13,000 pixels on a side), and decoding a whole PNG for every training crop makes training loader-bound. Convert the dataset once to memory-mapped `.npy` arrays, outside the repository:

```bash
uv run python scripts/isaid_to_npy.py --root path/to/isaid --out path/to/isaid_npy
```

The arrays are uncompressed, so they need much more disk space than the PNGs. The conversion checks itself against the PNGs, can be interrupted and resumed, and only reads the original dataset.


## Installation

Training requires an NVIDIA GPU. At the default batch of 32, ViT-B LoRA runs peak at about 13 GB of GPU memory and full fine-tuning at about 21 GB (Table 5 of the paper). Memory scales with the batch size, set with `--batch` (default 32; see [Training](#training)). At batch 8, ViT-B LoRA r32 peaks at about 3.7 GB, ViT-B full fine-tuning at about 6.4 GB and ViT-L LoRA r32 at about 9.8 GB (Table S20); the paper's backbone-size study was trained at batch 8. A different batch size changes the training (the number of steps per epoch), so results will not exactly match runs at another batch size.
Reproducing the paper's numbers from the run records needs neither a GPU nor the datasets (see [Reproducing the paper's numbers](#reproducing-the-papers-numbers)).

Tested on:

| OS | Python | PyTorch | CUDA | Method |
|----|--------|---------|------|--------|
| Windows 11 | 3.10.11 | 2.13.0 | 12.6 | uv **(`uv.lock` version)** |
| Ubuntu 24.04 (WSL2) | 3.10.21 | 2.13.0 | 12.6 | uv **(`uv.lock` version)** |
| Windows 11 | 3.10.11 | 2.10.0 | 13.0 | uv |
| Windows 11 | 3.10.11 | 2.14.0 | 12.6 | pip |



### Option A: uv (Recommended)
***No prior Python or PyTorch installation required***

1- Install Astral's [uv](https://docs.astral.sh/uv/).

- Windows:
    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```

- macOS / Linux:
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

2- Clone and enter the repository. (Requires [git](https://git-scm.com/))
```bash
git clone https://github.com/EmirMontazeri/LoRA-DINO.git
cd LoRA-DINO
```

3- Create the environment and install all dependencies.
```bash
uv sync
```

uv creates the project environment and installs the tested versions from `uv.lock`, including PyTorch built for CUDA 12.6. All commands run with the prefix `uv run`, with no need to activate the environment. The DINOv2 weights are downloaded automatically from Hugging Face on the first run.

### Option B: pip
***Prior Python installation required***

1- Clone and enter the repository. (Requires [git](https://git-scm.com/))
```bash
git clone https://github.com/EmirMontazeri/LoRA-DINO.git
cd LoRA-DINO
```

2- Create and activate a Python environment. Change `.venv` for the desired name.
* Windows:
    ```powershell
    python -m venv .venv
    .venv\Scripts\activate
    ```
* macOS / Linux:
    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    ```

3- Upgrade `pip`.
```bash
python -m pip install --upgrade pip
```

pip installs the newest versions that `pyproject.toml` allows, not the exact tested ones in `uv.lock`; for those, use uv.

4- Install PyTorch with CUDA using the official command for your system from [pytorch.org](https://pytorch.org/get-started/locally/). **Do this before step 5**; otherwise pip installs the default PyPI build, which on Windows has no CUDA support.

5- Install the package and the remaining dependencies (read from `pyproject.toml`).
```bash
pip install -e .
```

### Troubleshooting

- **uv warning "Failed to hardlink files"**: Harmless; it appears when the project and uv's cache are on different drives. Set `UV_LINK_MODE=copy` to silence it.
- **NVIDIA driver too old, or another CUDA build wanted**: The locked PyTorch is built for CUDA 12.6 and needs a driver that supports CUDA 12.6 or newer (`nvidia-smi` shows the supported version); update the driver if it is older. To use another CUDA build, change `cu126` in the three places it appears in `pyproject.toml` (for example to `cu130`) and run `uv lock` followed by `uv sync`. PyTorch 2.10 or newer is required (also tested: 2.10.0 with CUDA 13.0).
- **`Torch not compiled with CUDA enabled`**: PyTorch was installed without CUDA. Reinstall it for your system from [pytorch.org](https://pytorch.org/get-started/locally/).
- **Debian/Ubuntu `No module named venv/pip`**: First install them with `sudo apt install python3 python3-pip python3-venv`.


## Use Guide

**(When using pip, remove the prefix `uv run` from every command and use your activated environment instead.)**

### Reproducing the paper's numbers

`scripts/freeze.py` rebuilds every number in the paper from the run records in five stages, each reading only the records and the previous stages' outputs:

```bash
uv run python scripts/freeze.py registry     # assign every run to its configuration and check them
uv run python scripts/freeze.py stats        # every effect the paper cites, with intervals
uv run python scripts/freeze.py tables       # Tables 1-5
uv run python scripts/freeze.py figures      # Figures. 1-3
uv run python scripts/freeze.py supplement   # Tables S1-S20
```

Each stage runs its checks before writing anything, writes to `docs/freeze/`, and takes a few seconds on a CPU. The `.json`, `.csv` and `.md` outputs are in the repository, so after a run `git status` lists only `stats.json`, `registry.json` and the three `manifest.json` files, which record the commit, file paths and input hashes of the run. The `.tex` (tables), `.pdf` and `.png` (figures) files are not in the repository and are created by the stages.

`registry`, `stats`, `tables` and `supplement` need only Python's standard library, and `figures` needs matplotlib, so the environment with PyTorch is not needed for this step. Without `uv sync`:

```bash
uv run --no-project python scripts/freeze.py registry
uv run --no-project --with matplotlib python scripts/freeze.py figures
```

### Training

`train_v2.py` trains and evaluates one configuration. A few examples on LoveDA:

```bash
# Frozen probe (head only)
uv run python -m lora_dino.train_v2 --root path/to/loveda --out runs/my_probe_s0 --seed 0

# LoRA r8 on query and value
uv run python -m lora_dino.train_v2 --root path/to/loveda --out runs/my_lora_r8_s0 --lora-rank 8 --seed 0

# Full fine-tuning
uv run python -m lora_dino.train_v2 --root path/to/loveda --out runs/my_fullft_s0 --full-ft --backbone-lr 1e-5 --seed 0
```

and on iSAID:

```bash
uv run python -m lora_dino.train_v2 --dataset isaid --root path/to/isaid --npy-root path/to/isaid_npy --epochs 16 --lora-rank 8 --out runs/my_isaid_r8_s0 --seed 0
```

The defaults are the paper's LoveDA settings. The exact arguments of every run in the paper are stored in its `runs/<run>/results.json` (`args`), and the commands as we ran them are in the PowerShell queues in `scripts/*.ps1` (with our dataset paths).

| Option | Description |
|---|---|
| `--root` | Dataset folder (LoveDA default: the `LOVEDA_ROOT` environment variable) |
| `--out` | Output folder of the run (default: `runs/linear_probe`) |
| `--dataset` | `loveda` or `isaid` (default: `loveda`) |
| `--npy-root` | iSAID only: the `.npy` copy made by `scripts/isaid_to_npy.py` |
| `--seed` | Random seed (default: `0`) |
| `--epochs` | Training epochs (default: `30`; the paper uses `16` on iSAID) |
| `--batch` | Batch size (default: `32`) |
| `--lora-rank` | LoRA rank; `0` trains the frozen probe (default: `0`) |
| `--lora-alpha` | LoRA alpha (default: `8`) |
| `--lora-targets` | Projections that get adapters (default: `query value`) |
| `--lora-layers` | Blocks that get adapters: `all`, a range like `6-11` or a list like `0,3,6` (default: `all`) |
| `--full-ft` | Train the whole backbone, at `--backbone-lr` (default: `1e-5`) |
| `--backbone` | Hugging Face model (default: `facebook/dinov2-with-registers-base`) |
| `--head-type` | `linear`, `mlp` or `mlp_ctx` (default: `linear`) |
| `--train-frac` | Fraction of the training images, as nested subsets (default: `1.0`) |
| `--lovasz` | Weight of the Lovász-Softmax term added to cross-entropy (default: `0`) |
| `--input-scale` | iSAID only: upscale the input by this factor (default: `1`) |

`uv run python -m lora_dino.train_v2 --help` lists all options.

| Output | Content |
|---|---|
| `last.pt` | Trainable weights after the final epoch (the reported ones) |
| `best.pt` | Trainable weights of the best validation epoch (used only for the best-epoch numbers) |
| `results.json` | Final and best-epoch mIoU, per-class IoU, peak GPU memory, arguments and code commit |

### LoveDA test-server submission

`predict_loveda.py` predicts full LoveDA images from a trained run, tiled exactly as in validation. First check the run on the validation split; the stitched maps must reproduce the run's stored validation mIoU:

```bash
uv run python scripts/predict_loveda.py --run runs/my_lora_r8_s0 --root path/to/loveda --split Val
```

Then write the test predictions:

```bash
uv run python scripts/predict_loveda.py --run runs/my_lora_r8_s0 --root path/to/loveda --split Test --out submissions/my_lora_r8_s0
```

This writes `submissions/my_lora_r8_s0/my_lora_r8_s0_Result.zip` (1,796 PNGs, the format the server requires), ready to upload to the [LoveDA test server](https://www.codabench.org/competitions/13030/).

### Other scripts

Each script's docstring explains what it does and how to run it.

| Scripts | Purpose |
|---|---|
| `freeze.py` | Every number in the paper (see above) |
| `qualitative.py` | Fig. 4 and Figs. S1–S2, with the examples chosen by a fixed rule |
| `bench_efficiency.py`, `power_bench.py` | Efficiency (Table 5, Table S20) and power-limit (Table S18) benchmarks |
| `predict_loveda.py`, `read_test_scores.py` | LoveDA test predictions and test-score collection (`read_test_scores.py` needs the saved server pages, which are not included) |
| `separability_probe.py`, `probe_head_eval.py`, `analyze_confusion.py`, `logit_adjust.py`, `error_by_purity.py`, `resolution_ceiling.py`, `summarize_diagnostics.py` | Diagnostics in the paper and its supplement |
| `compare_*.py`, `aggregate.py`, `rescore.py` | Paired comparisons and re-scoring of saved runs |
| `check_*.py`, `isaid_*.py`, `Inspector.py` | Data, loader and protocol checks, and the iSAID conversion |
| `*.ps1`, `make_p2_queue.py` | The training and prediction queues as run (PowerShell, our dataset paths) |


## Run Records and Provenance

`runs/` holds the records the paper is built from:
- `results.json` of every `p2_*`, `p2n_*` and `isaid_conv_*` run (LoveDA and iSAID).
- The diagnostic, benchmark and power records that the freeze stages read.
- For each test-scored run, `runs/submissions/<run>/submission.json` (the prediction's run, commit and validation mIoU) and `scoring_result.zip` (the server's per-class scores), collected in `runs/p2_test_scores.json`.
- The example selections behind Fig. 4 and Figs. S1–S2 (`runs/qualitative/`).

[`PROVENANCE.md`](PROVENANCE.md) maps every run to the commit of the code that trained it, lists the test-server submissions by batch, and documents each freeze stage.


## Citation

If you find our work useful, please cite:

```bibtex
@misc{montazeri2026validation,
    title         = {What Validation Misses: Evaluating Low-Rank Adaptation of {DINOv2} for Aerial Semantic Segmentation},
    author        = {Montazeri, Amirmohammad and Dang, L. Minh and Moon, Hyeonjoon},
    year          = {2026},
    eprint        = {2612.24184},
    archivePrefix = {arXiv},
    primaryClass  = {cs.CV},
    doi           = {10.48550/arXiv.2612.24184},
    url           = {https://arxiv.org/abs/2612.24184}
}
```


## License

The code and run records in this repository are released under the [MIT License](LICENSE).

Third-party code, models and data:
- **Lovász-Softmax:** `lovasz_grad` and `_lovasz_softmax_flat` in [`losses.py`](src/lora_dino/losses.py) are modified from [Maxim Berman's implementation](https://github.com/bermanmaxim/LovaszSoftmax) (MIT License); see [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES).
- **DINOv2:** the pretrained weights are not included; they are downloaded from Hugging Face ([`facebook/dinov2-with-registers-base`](https://huggingface.co/facebook/dinov2-with-registers-base), Apache License 2.0).
- **LoveDA:** not included. The data and its copyright belong to RSIDEA, Wuhan University; it is provided for academic use only, commercial use is prohibited, and its Zenodo record states CC BY-NC-SA 4.0. Use of its Google Earth images must respect the Google Earth terms of use.
- **iSAID:** not included. Its images are those of DOTA-v1.0 (Google Earth, and the JL-1 and GF-2 satellites); the images and annotations are for academic purposes only, commercial use is prohibited, and use of the Google Earth images must respect the Google Earth terms of use.

The run records contain scores, arguments and metadata only, with no images from either dataset.


## Acknowledgements

This work was supported by the Basic Science Research Program through the National Research Foundation of Korea (NRF) funded by the Ministry of Education (2020R1A6A1A03038540).
