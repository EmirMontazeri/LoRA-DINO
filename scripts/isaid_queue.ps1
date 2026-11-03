# iSAID native-scale baselines (protocol 2): probe, r1, r8, r32 x seeds 0-2, 16 epochs.
# Every command copies the recorded args of runs/isaid_conv_e16 (the convergence
# run), changing only --seed, --lora-rank and --out.  p2_isaid_r8_s0 IS that run
# (renamed), so it is skipped here.  Resumable: finished runs are skipped.
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'   # piped output would otherwise arrive in bursts

if (-not (Test-Path runs/p2_isaid_probe_s0/results.json)) {
    Write-Host "`n===== p2_isaid_probe_s0  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_probe_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_probe_s0 --seed 0 --lora-rank 0 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_probe_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_probe_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2_isaid_probe_s1/results.json)) {
    Write-Host "`n===== p2_isaid_probe_s1  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_probe_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_probe_s1 --seed 1 --lora-rank 0 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_probe_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_probe_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2_isaid_probe_s2/results.json)) {
    Write-Host "`n===== p2_isaid_probe_s2  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_probe_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_probe_s2 --seed 2 --lora-rank 0 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_probe_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_probe_s2  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2_isaid_r1_s0/results.json)) {
    Write-Host "`n===== p2_isaid_r1_s0  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_r1_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_r1_s0 --seed 0 --lora-rank 1 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_r1_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_r1_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2_isaid_r1_s1/results.json)) {
    Write-Host "`n===== p2_isaid_r1_s1  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_r1_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_r1_s1 --seed 1 --lora-rank 1 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_r1_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_r1_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2_isaid_r1_s2/results.json)) {
    Write-Host "`n===== p2_isaid_r1_s2  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_r1_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_r1_s2 --seed 2 --lora-rank 1 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_r1_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_r1_s2  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2_isaid_r8_s0/results.json)) {
    Write-Host "`n===== p2_isaid_r8_s0  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_r8_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_r8_s0 --seed 0 --lora-rank 8 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_r8_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_r8_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2_isaid_r8_s1/results.json)) {
    Write-Host "`n===== p2_isaid_r8_s1  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_r8_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_r8_s1 --seed 1 --lora-rank 8 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_r8_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_r8_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2_isaid_r8_s2/results.json)) {
    Write-Host "`n===== p2_isaid_r8_s2  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_r8_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_r8_s2 --seed 2 --lora-rank 8 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_r8_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_r8_s2  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2_isaid_r32_s0/results.json)) {
    Write-Host "`n===== p2_isaid_r32_s0  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_r32_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_r32_s0 --seed 0 --lora-rank 32 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_r32_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_r32_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2_isaid_r32_s1/results.json)) {
    Write-Host "`n===== p2_isaid_r32_s1  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_r32_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_r32_s1 --seed 1 --lora-rank 32 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_r32_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_r32_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2_isaid_r32_s2/results.json)) {
    Write-Host "`n===== p2_isaid_r32_s2  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_r32_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_r32_s2 --seed 2 --lora-rank 32 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once 2>&1 | Tee-Object -FilePath runs/p2_isaid_r32_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_failed.txt "p2_isaid_r32_s2  $(Get-Date -Format s)" }
}