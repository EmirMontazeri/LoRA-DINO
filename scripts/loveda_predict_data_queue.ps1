# LoveDA test-server submissions for the nested data-fraction study: 5 / 10 / 25 / 50% of the training
# images, LoRA r1 and r32, 3 nested chains each (the p2n_* runs; the non-nested p2_data* runs are
# superseded and not submitted).  The 100% points are the rank-sweep runs already submitted.  For every
# run: stitched full-image Val predictions must reproduce its stored mIoU first, then the Test predictions
# are written to runs/submissions/<run>/<run>_Result.zip.  No training.
# Output: runs/p2_predict_loveda_data.log
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'
$log = 'runs/p2_predict_loveda_data.log'

Write-Output "`n===== p2n_data05_r1_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data05_r1_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data05_r1_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data05_r1_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data05_r1_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data05_r1_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data05_r1_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data05_r1_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data05_r1_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data05_r1_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data05_r1_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data05_r1_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data05_r1_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data05_r1_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data05_r1_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data05_r32_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data05_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data05_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data05_r32_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data05_r32_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data05_r32_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data05_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data05_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data05_r32_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data05_r32_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data05_r32_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data05_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data05_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data05_r32_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data05_r32_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data10_r1_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data10_r1_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data10_r1_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data10_r1_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data10_r1_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data10_r1_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data10_r1_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data10_r1_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data10_r1_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data10_r1_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data10_r1_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data10_r1_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data10_r1_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data10_r1_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data10_r1_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data10_r32_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data10_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data10_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data10_r32_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data10_r32_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data10_r32_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data10_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data10_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data10_r32_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data10_r32_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data10_r32_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data10_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data10_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data10_r32_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data10_r32_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data25_r1_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data25_r1_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data25_r1_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data25_r1_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data25_r1_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data25_r1_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data25_r1_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data25_r1_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data25_r1_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data25_r1_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data25_r1_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data25_r1_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data25_r1_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data25_r1_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data25_r1_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data25_r32_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data25_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data25_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data25_r32_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data25_r32_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data25_r32_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data25_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data25_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data25_r32_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data25_r32_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data25_r32_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data25_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data25_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data25_r32_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data25_r32_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data50_r1_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data50_r1_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data50_r1_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data50_r1_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data50_r1_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data50_r1_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data50_r1_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data50_r1_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data50_r1_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data50_r1_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data50_r1_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data50_r1_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data50_r1_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data50_r1_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data50_r1_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data50_r32_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data50_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data50_r32_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data50_r32_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data50_r32_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data50_r32_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data50_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data50_r32_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data50_r32_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data50_r32_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2n_data50_r32_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2n_data50_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2n_data50_r32_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2n_data50_r32_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2n_data50_r32_s2: Val check failed" | Tee-Object -FilePath $log -Append }