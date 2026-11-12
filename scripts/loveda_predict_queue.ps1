# LoveDA test-server submissions: frozen probe, LoRA r8, LoRA r32, full fine-tuning, LoRA r8 + mlp
# head, 3 seeds each.  For every run: stitched full-image Val predictions must reproduce its stored
# mIoU first, then the Test predictions are written to runs/submissions/<run>/Result.zip.
# No training.  Output: runs/p2_predict_loveda.log
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'
$log = 'runs/p2_predict_loveda.log'

Write-Output "`n===== p2_probe_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_probe_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_probe_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_probe_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_probe_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_probe_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_probe_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_probe_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_probe_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_probe_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_probe_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_probe_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_probe_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r8_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r8_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r8_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r8_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r8_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r8_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r8_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r8_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r8_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r8_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r8_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r8_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r8_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r32_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r32_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r32_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r32_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r32_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r32_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r32_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r32_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r32_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_fullft_lr1e5  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_fullft_lr1e5 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_fullft_lr1e5 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_fullft_lr1e5 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_fullft_lr1e5: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_fullft_lr1e5_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_fullft_lr1e5_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_fullft_lr1e5_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_fullft_lr1e5_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_fullft_lr1e5_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_fullft_lr1e5_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_fullft_lr1e5_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_fullft_lr1e5_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_fullft_lr1e5_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_fullft_lr1e5_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_mlp_lora_r8_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlp_lora_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlp_lora_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlp_lora_r8_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlp_lora_r8_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_mlp_lora_r8_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlp_lora_r8_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlp_lora_r8_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlp_lora_r8_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlp_lora_r8_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_mlp_lora_r8_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlp_lora_r8_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlp_lora_r8_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlp_lora_r8_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlp_lora_r8_s2: Val check failed" | Tee-Object -FilePath $log -Append }