# Nested data-fraction runs (protocol 2): 4 fractions x rank {1, 32} x seeds {0, 1, 2}.
# Each command copies the recorded args of the matching p2_data run; only the
# output name differs.  train_v2 sets --subset-seed to 12345 + seed, so each
# seed trains on its own nested chain (5% < 10% < 25% < 50%).
# Resumable: runs with an existing results.json are skipped.
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'   # piped output would otherwise arrive in bursts


# ===== 05% of the training crops =====
if (-not (Test-Path runs/p2n_data05_r1_s0/results.json)) {
    Write-Host "`n===== p2n_data05_r1_s0  (config of p2_data05_r1_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data05_r1_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data05_r1_s0 --eval-protocol once --epochs 600 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 20 --val-subset 0 --seed 0 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.05 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data05_r1_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data05_r1_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data05_r1_s1/results.json)) {
    Write-Host "`n===== p2n_data05_r1_s1  (config of p2_data05_r1_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data05_r1_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data05_r1_s1 --eval-protocol once --epochs 600 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 20 --val-subset 0 --seed 1 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.05 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data05_r1_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data05_r1_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data05_r1_s2/results.json)) {
    Write-Host "`n===== p2n_data05_r1_s2  (config of p2_data05_r1_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data05_r1_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data05_r1_s2 --eval-protocol once --epochs 600 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 20 --val-subset 0 --seed 2 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.05 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data05_r1_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data05_r1_s2  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data05_r32_s0/results.json)) {
    Write-Host "`n===== p2n_data05_r32_s0  (config of p2_data05_r32_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data05_r32_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data05_r32_s0 --eval-protocol once --epochs 600 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 20 --val-subset 0 --seed 0 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.05 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data05_r32_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data05_r32_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data05_r32_s1/results.json)) {
    Write-Host "`n===== p2n_data05_r32_s1  (config of p2_data05_r32_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data05_r32_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data05_r32_s1 --eval-protocol once --epochs 600 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 20 --val-subset 0 --seed 1 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.05 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data05_r32_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data05_r32_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data05_r32_s2/results.json)) {
    Write-Host "`n===== p2n_data05_r32_s2  (config of p2_data05_r32_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data05_r32_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data05_r32_s2 --eval-protocol once --epochs 600 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 20 --val-subset 0 --seed 2 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.05 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data05_r32_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data05_r32_s2  $(Get-Date -Format s)" }
}

# ===== 10% of the training crops =====
if (-not (Test-Path runs/p2n_data10_r1_s0/results.json)) {
    Write-Host "`n===== p2n_data10_r1_s0  (config of p2_data10_r1_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data10_r1_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data10_r1_s0 --eval-protocol once --epochs 300 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 10 --val-subset 0 --seed 0 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.1 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data10_r1_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data10_r1_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data10_r1_s1/results.json)) {
    Write-Host "`n===== p2n_data10_r1_s1  (config of p2_data10_r1_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data10_r1_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data10_r1_s1 --eval-protocol once --epochs 300 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 10 --val-subset 0 --seed 1 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.1 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data10_r1_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data10_r1_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data10_r1_s2/results.json)) {
    Write-Host "`n===== p2n_data10_r1_s2  (config of p2_data10_r1_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data10_r1_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data10_r1_s2 --eval-protocol once --epochs 300 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 10 --val-subset 0 --seed 2 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.1 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data10_r1_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data10_r1_s2  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data10_r32_s0/results.json)) {
    Write-Host "`n===== p2n_data10_r32_s0  (config of p2_data10_r32_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data10_r32_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data10_r32_s0 --eval-protocol once --epochs 300 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 10 --val-subset 0 --seed 0 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.1 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data10_r32_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data10_r32_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data10_r32_s1/results.json)) {
    Write-Host "`n===== p2n_data10_r32_s1  (config of p2_data10_r32_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data10_r32_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data10_r32_s1 --eval-protocol once --epochs 300 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 10 --val-subset 0 --seed 1 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.1 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data10_r32_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data10_r32_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data10_r32_s2/results.json)) {
    Write-Host "`n===== p2n_data10_r32_s2  (config of p2_data10_r32_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data10_r32_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data10_r32_s2 --eval-protocol once --epochs 300 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 10 --val-subset 0 --seed 2 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.1 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data10_r32_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data10_r32_s2  $(Get-Date -Format s)" }
}

# ===== 25% of the training crops =====
if (-not (Test-Path runs/p2n_data25_r1_s0/results.json)) {
    Write-Host "`n===== p2n_data25_r1_s0  (config of p2_data25_r1_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data25_r1_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data25_r1_s0 --eval-protocol once --epochs 120 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 4 --val-subset 0 --seed 0 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.25 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data25_r1_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data25_r1_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data25_r1_s1/results.json)) {
    Write-Host "`n===== p2n_data25_r1_s1  (config of p2_data25_r1_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data25_r1_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data25_r1_s1 --eval-protocol once --epochs 120 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 4 --val-subset 0 --seed 1 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.25 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data25_r1_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data25_r1_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data25_r1_s2/results.json)) {
    Write-Host "`n===== p2n_data25_r1_s2  (config of p2_data25_r1_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data25_r1_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data25_r1_s2 --eval-protocol once --epochs 120 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 4 --val-subset 0 --seed 2 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.25 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data25_r1_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data25_r1_s2  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data25_r32_s0/results.json)) {
    Write-Host "`n===== p2n_data25_r32_s0  (config of p2_data25_r32_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data25_r32_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data25_r32_s0 --eval-protocol once --epochs 120 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 4 --val-subset 0 --seed 0 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.25 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data25_r32_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data25_r32_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data25_r32_s1/results.json)) {
    Write-Host "`n===== p2n_data25_r32_s1  (config of p2_data25_r32_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data25_r32_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data25_r32_s1 --eval-protocol once --epochs 120 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 4 --val-subset 0 --seed 1 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.25 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data25_r32_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data25_r32_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data25_r32_s2/results.json)) {
    Write-Host "`n===== p2n_data25_r32_s2  (config of p2_data25_r32_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data25_r32_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data25_r32_s2 --eval-protocol once --epochs 120 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 4 --val-subset 0 --seed 2 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.25 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data25_r32_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data25_r32_s2  $(Get-Date -Format s)" }
}

# ===== 50% of the training crops =====
if (-not (Test-Path runs/p2n_data50_r1_s0/results.json)) {
    Write-Host "`n===== p2n_data50_r1_s0  (config of p2_data50_r1_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data50_r1_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data50_r1_s0 --eval-protocol once --epochs 60 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 2 --val-subset 0 --seed 0 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.5 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data50_r1_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data50_r1_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data50_r1_s1/results.json)) {
    Write-Host "`n===== p2n_data50_r1_s1  (config of p2_data50_r1_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data50_r1_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data50_r1_s1 --eval-protocol once --epochs 60 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 2 --val-subset 0 --seed 1 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.5 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data50_r1_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data50_r1_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data50_r1_s2/results.json)) {
    Write-Host "`n===== p2n_data50_r1_s2  (config of p2_data50_r1_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data50_r1_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data50_r1_s2 --eval-protocol once --epochs 60 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 2 --val-subset 0 --seed 2 --lora-rank 1 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.5 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data50_r1_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data50_r1_s2  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data50_r32_s0/results.json)) {
    Write-Host "`n===== p2n_data50_r32_s0  (config of p2_data50_r32_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data50_r32_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data50_r32_s0 --eval-protocol once --epochs 60 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 2 --val-subset 0 --seed 0 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.5 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data50_r32_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data50_r32_s0  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data50_r32_s1/results.json)) {
    Write-Host "`n===== p2n_data50_r32_s1  (config of p2_data50_r32_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data50_r32_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data50_r32_s1 --eval-protocol once --epochs 60 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 2 --val-subset 0 --seed 1 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.5 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data50_r32_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data50_r32_s1  $(Get-Date -Format s)" }
}
if (-not (Test-Path runs/p2n_data50_r32_s2/results.json)) {
    Write-Host "`n===== p2n_data50_r32_s2  (config of p2_data50_r32_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2n_data50_r32_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --out runs/p2n_data50_r32_s2 --eval-protocol once --epochs 60 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 2 --val-subset 0 --seed 2 --lora-rank 32 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 0.5 --lovasz 0.0 --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset loveda 2>&1 | Tee-Object -FilePath runs/p2n_data50_r32_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2n_failed.txt "p2n_data50_r32_s2  $(Get-Date -Format s)" }
}