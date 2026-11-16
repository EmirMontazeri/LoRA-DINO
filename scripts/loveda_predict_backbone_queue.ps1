# LoveDA test-server submissions for the backbone-scale study (batch 8): ViT-S / ViT-B / ViT-L, each
# frozen probe (s0), LoRA r8 (s0) and LoRA r32 (s0-2) -- every run of that study.  For every run:
# stitched full-image Val predictions must reproduce its stored mIoU first, then the Test predictions
# are written to runs/submissions/<run>/<run>_Result.zip.  No training.
# Output: runs/p2_predict_loveda_backbone.log
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'
$log = 'runs/p2_predict_loveda_backbone.log'

Write-Output "`n===== p2_b8_vits_probe_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vits_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vits_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vits_probe_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vits_probe_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vits_r8_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vits_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vits_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vits_r8_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vits_r8_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vits_r32_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vits_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vits_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vits_r32_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vits_r32_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vits_r32_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vits_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vits_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vits_r32_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vits_r32_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vits_r32_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vits_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vits_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vits_r32_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vits_r32_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vitb_probe_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vitb_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vitb_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vitb_probe_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vitb_probe_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vitb_r8_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vitb_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vitb_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vitb_r8_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vitb_r8_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vitb_r32_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vitb_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vitb_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vitb_r32_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vitb_r32_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vitb_r32_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vitb_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vitb_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vitb_r32_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vitb_r32_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vitb_r32_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vitb_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vitb_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vitb_r32_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vitb_r32_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vitl_probe_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vitl_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vitl_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vitl_probe_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vitl_probe_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vitl_r8_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vitl_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vitl_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vitl_r8_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vitl_r8_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vitl_r32_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vitl_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vitl_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vitl_r32_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vitl_r32_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vitl_r32_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vitl_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vitl_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vitl_r32_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vitl_r32_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_b8_vitl_r32_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_b8_vitl_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_b8_vitl_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_b8_vitl_r32_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_b8_vitl_r32_s2: Val check failed" | Tee-Object -FilePath $log -Append }