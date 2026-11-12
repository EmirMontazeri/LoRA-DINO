# LoveDA test-server submissions for the rest of the rank sweep: LoRA r1, r2, r4, r16, 3 seeds each
# (r8, r32 and the frozen probe were submitted in the first batch).  For every run: stitched
# full-image Val predictions must reproduce its stored mIoU first, then the Test predictions are
# written to runs/submissions/<run>/<run>_Result.zip.  No training.  Output: runs/p2_predict_loveda_ranks.log
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'
$log = 'runs/p2_predict_loveda_ranks.log'

Write-Output "`n===== p2_lora_r1_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r1_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r1_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r1_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r1_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r1_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r1_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r1_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r1_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r1_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r1_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r1_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r1_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r1_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r1_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r2_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r2_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r2_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r2_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r2_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r2_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r2_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r2_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r2_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r2_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r2_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r2_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r2_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r2_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r2_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r4_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r4_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r4_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r4_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r4_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r4_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r4_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r4_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r4_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r4_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r4_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r4_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r4_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r4_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r4_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r16_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r16_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r16_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r16_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r16_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r16_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r16_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r16_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r16_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r16_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lora_r16_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lora_r16_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lora_r16_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lora_r16_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lora_r16_s2: Val check failed" | Tee-Object -FilePath $log -Append }