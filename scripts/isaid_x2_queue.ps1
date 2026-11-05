# iSAID 2x input-scale runs (protocol 2): r8 x seeds 0-2, then probe x seeds 0-2.
# Each command is the matching native-scale baseline from scripts/isaid_queue.ps1
# with --input-scale 2 added and the run renamed p2_isaid_x2_*.  Same steps per
# epoch (35,797 crops), so training budget matches the baselines; val is scored
# at native resolution, every labelled pixel once.
# The probe runs come last: delete those three blocks to run r8 only.
# Resumable: finished runs are skipped.
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'   # piped output would otherwise arrive in bursts

if (-not (Test-Path runs/p2_isaid_x2_r8_s0/results.json)) {
    Write-Host "`n===== p2_isaid_x2_r8_s0  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_x2_r8_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_x2_r8_s0 --seed 0 --lora-rank 8 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once --input-scale 2 2>&1 | Tee-Object -FilePath runs/p2_isaid_x2_r8_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_x2_failed.txt "p2_isaid_x2_r8_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_x2_r8_s1/results.json)) {
    Write-Host "`n===== p2_isaid_x2_r8_s1  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_x2_r8_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_x2_r8_s1 --seed 1 --lora-rank 8 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once --input-scale 2 2>&1 | Tee-Object -FilePath runs/p2_isaid_x2_r8_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_x2_failed.txt "p2_isaid_x2_r8_s1  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_x2_r8_s2/results.json)) {
    Write-Host "`n===== p2_isaid_x2_r8_s2  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_x2_r8_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_x2_r8_s2 --seed 2 --lora-rank 8 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once --input-scale 2 2>&1 | Tee-Object -FilePath runs/p2_isaid_x2_r8_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_x2_failed.txt "p2_isaid_x2_r8_s2  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_x2_probe_s0/results.json)) {
    Write-Host "`n===== p2_isaid_x2_probe_s0  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_x2_probe_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_x2_probe_s0 --seed 0 --lora-rank 0 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once --input-scale 2 2>&1 | Tee-Object -FilePath runs/p2_isaid_x2_probe_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_x2_failed.txt "p2_isaid_x2_probe_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_x2_probe_s1/results.json)) {
    Write-Host "`n===== p2_isaid_x2_probe_s1  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_x2_probe_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_x2_probe_s1 --seed 1 --lora-rank 0 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once --input-scale 2 2>&1 | Tee-Object -FilePath runs/p2_isaid_x2_probe_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_x2_failed.txt "p2_isaid_x2_probe_s1  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_x2_probe_s2/results.json)) {
    Write-Host "`n===== p2_isaid_x2_probe_s2  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_x2_probe_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --out runs/p2_isaid_x2_probe_s2 --seed 2 --lora-rank 0 --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --eval-protocol once --input-scale 2 2>&1 | Tee-Object -FilePath runs/p2_isaid_x2_probe_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_x2_failed.txt "p2_isaid_x2_probe_s2  $(Get-Date -Format s)" }
}