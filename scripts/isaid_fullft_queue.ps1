# iSAID full fine-tuning (protocol 2), seeds 0-2, 16 epochs.  Every command is the recorded
# args of the matching frozen-probe baseline (runs/p2_isaid_probe_s<k>/results.json) with
# --full-ft and --out added: whole backbone trained at --backbone-lr 1e-05 (the LoveDA
# full-fine-tuning setting, not re-tuned for iSAID), head at --lr 0.002.
# Peak VRAM ~21 GB: do not run other GPU jobs while this queue runs.
# Resumable: finished runs are skipped.
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'   # piped output would otherwise arrive in bursts

if (-not (Test-Path runs/p2_isaid_fullft_s0/results.json)) {
    Write-Host "`n===== p2_isaid_fullft_s0  (from p2_isaid_probe_s0)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_fullft_s0 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --full-ft --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_fullft_s0 --seed 0 --lora-rank 0 2>&1 | Tee-Object -FilePath runs/p2_isaid_fullft_s0/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_fullft_failed.txt "p2_isaid_fullft_s0  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_fullft_s1/results.json)) {
    Write-Host "`n===== p2_isaid_fullft_s1  (from p2_isaid_probe_s1)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_fullft_s1 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --full-ft --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_fullft_s1 --seed 1 --lora-rank 0 2>&1 | Tee-Object -FilePath runs/p2_isaid_fullft_s1/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_fullft_failed.txt "p2_isaid_fullft_s1  $(Get-Date -Format s)" }
}

if (-not (Test-Path runs/p2_isaid_fullft_s2/results.json)) {
    Write-Host "`n===== p2_isaid_fullft_s2  (from p2_isaid_probe_s2)  $(Get-Date -Format s) ====="
    New-Item -ItemType Directory -Force runs/p2_isaid_fullft_s2 | Out-Null
    uv run python -m lora_dino.train_v2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" --epochs 16 --batch 32 --crop 518 --lr 0.002 --workers 4 --eval-every 1 --val-subset 0 --lora-alpha 8.0 --lora-targets query value --train-domains Urban Rural --val-domains Urban Rural --lora-layers all --train-frac 1.0 --lovasz 0.0 --full-ft --backbone facebook/dinov2-with-registers-base --backbone-lr 1e-05 --dataset isaid --npy-root "D:\Userfiles\documents\cvpr\datasets\isaid_npy" --eval-protocol once --out runs/p2_isaid_fullft_s2 --seed 2 --lora-rank 0 2>&1 | Tee-Object -FilePath runs/p2_isaid_fullft_s2/train.log
    if ($LASTEXITCODE -ne 0) { Add-Content runs/p2_isaid_fullft_failed.txt "p2_isaid_fullft_s2  $(Get-Date -Format s)" }
}