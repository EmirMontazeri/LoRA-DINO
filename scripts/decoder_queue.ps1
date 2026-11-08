# Decoder-head experiment (protocol 2): mlp and mlp_ctx heads (hidden 256) on LoRA r8
# and the frozen probe, n=3, LoveDA then iSAID.  Every command is the recorded args of
# the matching linear-head baseline (runs/<baseline>/results.json) with --head-type,
# --head-hidden 256 and --out added.  First run: the LoveDA linear r8 s0 baseline
# again on the current code, to show the code changes since its commit leave it unchanged.
# Resumable: finished runs are skipped.
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'   # piped output would otherwise arrive in bursts

if (-not (Test-Path runs/p2_repro_lora_r8_s0/results.json)) {
    Write-Host "`n===== p2_repro_lora_r8_s0  (from p2_lora_r8_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_repro_lora_r8_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_repro_lora_r8_s0 --eval-every 1 --val-subset 0 --seed 0 --lora-rank 8 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_repro_lora_r8_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_repro_lora_r8_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlp_lora_r8_s0/results.json)) {
    Write-Host "`n===== p2_mlp_lora_r8_s0  (from p2_lora_r8_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlp_lora_r8_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlp_lora_r8_s0 --eval-every 1 --val-subset 0 --seed 0 --lora-rank 8 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlp_lora_r8_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlp_lora_r8_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlp_lora_r8_s1/results.json)) {
    Write-Host "`n===== p2_mlp_lora_r8_s1  (from p2_lora_r8_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlp_lora_r8_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlp_lora_r8_s1 --eval-every 1 --val-subset 0 --seed 1 --lora-rank 8 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlp_lora_r8_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlp_lora_r8_s1  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlp_lora_r8_s2/results.json)) {
    Write-Host "`n===== p2_mlp_lora_r8_s2  (from p2_lora_r8_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlp_lora_r8_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlp_lora_r8_s2 --eval-every 1 --val-subset 0 --seed 2 --lora-rank 8 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlp_lora_r8_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlp_lora_r8_s2  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlp_probe_s0/results.json)) {
    Write-Host "`n===== p2_mlp_probe_s0  (from p2_probe_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlp_probe_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlp_probe_s0 --eval-every 1 --val-subset 0 --seed 0 --lora-rank 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlp_probe_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlp_probe_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlp_probe_s1/results.json)) {
    Write-Host "`n===== p2_mlp_probe_s1  (from p2_probe_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlp_probe_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlp_probe_s1 --eval-every 1 --val-subset 0 --seed 1 --lora-rank 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlp_probe_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlp_probe_s1  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlp_probe_s2/results.json)) {
    Write-Host "`n===== p2_mlp_probe_s2  (from p2_probe_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlp_probe_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlp_probe_s2 --eval-every 1 --val-subset 0 --seed 2 --lora-rank 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlp_probe_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlp_probe_s2  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlpctx_lora_r8_s0/results.json)) {
    Write-Host "`n===== p2_mlpctx_lora_r8_s0  (from p2_lora_r8_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlpctx_lora_r8_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlpctx_lora_r8_s0 --eval-every 1 --val-subset 0 --seed 0 --lora-rank 8 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlpctx_lora_r8_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlpctx_lora_r8_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlpctx_lora_r8_s1/results.json)) {
    Write-Host "`n===== p2_mlpctx_lora_r8_s1  (from p2_lora_r8_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlpctx_lora_r8_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlpctx_lora_r8_s1 --eval-every 1 --val-subset 0 --seed 1 --lora-rank 8 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlpctx_lora_r8_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlpctx_lora_r8_s1  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlpctx_lora_r8_s2/results.json)) {
    Write-Host "`n===== p2_mlpctx_lora_r8_s2  (from p2_lora_r8_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlpctx_lora_r8_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlpctx_lora_r8_s2 --eval-every 1 --val-subset 0 --seed 2 --lora-rank 8 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlpctx_lora_r8_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlpctx_lora_r8_s2  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlpctx_probe_s0/results.json)) {
    Write-Host "`n===== p2_mlpctx_probe_s0  (from p2_probe_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlpctx_probe_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlpctx_probe_s0 --eval-every 1 --val-subset 0 --seed 0 --lora-rank 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlpctx_probe_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlpctx_probe_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlpctx_probe_s1/results.json)) {
    Write-Host "`n===== p2_mlpctx_probe_s1  (from p2_probe_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlpctx_probe_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlpctx_probe_s1 --eval-every 1 --val-subset 0 --seed 1 --lora-rank 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlpctx_probe_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlpctx_probe_s1  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_mlpctx_probe_s2/results.json)) {
    Write-Host "`n===== p2_mlpctx_probe_s2  (from p2_probe_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_mlpctx_probe_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --epochs 30 --batch 32 --crop 518 --lr 0.002 --workers 4 --out runs/p2_mlpctx_probe_s2 --eval-every 1 --val-subset 0 --seed 2 --lora-rank 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda --eval-protocol once --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_mlpctx_probe_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_mlpctx_probe_s2  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlp_r8_s0/results.json)) {
    Write-Host "`n===== p2_isaid_mlp_r8_s0  (from p2_isaid_r8_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlp_r8_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlp_r8_s0 --seed 0 --lora-rank 8 --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlp_r8_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlp_r8_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlp_r8_s1/results.json)) {
    Write-Host "`n===== p2_isaid_mlp_r8_s1  (from p2_isaid_r8_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlp_r8_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlp_r8_s1 --seed 1 --lora-rank 8 --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlp_r8_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlp_r8_s1  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlp_r8_s2/results.json)) {
    Write-Host "`n===== p2_isaid_mlp_r8_s2  (from p2_isaid_r8_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlp_r8_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlp_r8_s2 --seed 2 --lora-rank 8 --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlp_r8_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlp_r8_s2  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlp_probe_s0/results.json)) {
    Write-Host "`n===== p2_isaid_mlp_probe_s0  (from p2_isaid_probe_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlp_probe_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlp_probe_s0 --seed 0 --lora-rank 0 --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlp_probe_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlp_probe_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlp_probe_s1/results.json)) {
    Write-Host "`n===== p2_isaid_mlp_probe_s1  (from p2_isaid_probe_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlp_probe_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlp_probe_s1 --seed 1 --lora-rank 0 --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlp_probe_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlp_probe_s1  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlp_probe_s2/results.json)) {
    Write-Host "`n===== p2_isaid_mlp_probe_s2  (from p2_isaid_probe_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlp_probe_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlp_probe_s2 --seed 2 --lora-rank 0 --head-type mlp --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlp_probe_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlp_probe_s2  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlpctx_r8_s0/results.json)) {
    Write-Host "`n===== p2_isaid_mlpctx_r8_s0  (from p2_isaid_r8_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlpctx_r8_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlpctx_r8_s0 --seed 0 --lora-rank 8 --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlpctx_r8_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlpctx_r8_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlpctx_r8_s1/results.json)) {
    Write-Host "`n===== p2_isaid_mlpctx_r8_s1  (from p2_isaid_r8_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlpctx_r8_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlpctx_r8_s1 --seed 1 --lora-rank 8 --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlpctx_r8_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlpctx_r8_s1  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlpctx_r8_s2/results.json)) {
    Write-Host "`n===== p2_isaid_mlpctx_r8_s2  (from p2_isaid_r8_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlpctx_r8_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlpctx_r8_s2 --seed 2 --lora-rank 8 --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlpctx_r8_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlpctx_r8_s2  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlpctx_probe_s0/results.json)) {
    Write-Host "`n===== p2_isaid_mlpctx_probe_s0  (from p2_isaid_probe_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlpctx_probe_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlpctx_probe_s0 --seed 0 --lora-rank 0 --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlpctx_probe_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlpctx_probe_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlpctx_probe_s1/results.json)) {
    Write-Host "`n===== p2_isaid_mlpctx_probe_s1  (from p2_isaid_probe_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlpctx_probe_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlpctx_probe_s1 --seed 1 --lora-rank 0 --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlpctx_probe_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlpctx_probe_s1  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_mlpctx_probe_s2/results.json)) {
    Write-Host "`n===== p2_isaid_mlpctx_probe_s2  (from p2_isaid_probe_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_mlpctx_probe_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_mlpctx_probe_s2 --seed 2 --lora-rank 0 --head-type mlp_ctx --head-hidden 256 2>&1 | Tee-Object -FilePath runs/p2_isaid_mlpctx_probe_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_decoder_failed.txt "p2_isaid_mlpctx_probe_s2  $(Get-Date -Format s)" }
}