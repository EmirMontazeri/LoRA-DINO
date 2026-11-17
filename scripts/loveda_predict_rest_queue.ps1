# LoveDA test-server submissions for the remaining validation-only LoveDA studies (37 runs):
#   decoder heads (rest of the head experiment): 9
#   adapter placement: 12
#   multi-layer head: 4
#   Lovasz loss: 3
#   lr / alpha sensitivity: 8
#   full fine-tuning at backbone lr 5e-5: 1
# Cross-domain (Urban -> Rural) cannot be scored this way -- the server scores Urban and Rural together.
# For every run: stitched full-image Val predictions must reproduce its stored mIoU first, then the Test
# predictions are written to runs/submissions/<run>/<run>_Result.zip.  No training.
# Output: runs/p2_predict_loveda_rest.log
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'
$log = 'runs/p2_predict_loveda_rest.log'

Write-Output "`n===== p2_mlp_probe_s0  (decoder heads (rest of the head experiment))  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlp_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlp_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlp_probe_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlp_probe_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_mlp_probe_s1  (decoder heads (rest of the head experiment))  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlp_probe_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlp_probe_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlp_probe_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlp_probe_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_mlp_probe_s2  (decoder heads (rest of the head experiment))  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlp_probe_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlp_probe_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlp_probe_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlp_probe_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_mlpctx_lora_r8_s0  (decoder heads (rest of the head experiment))  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_lora_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_lora_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlpctx_lora_r8_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlpctx_lora_r8_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_mlpctx_lora_r8_s1  (decoder heads (rest of the head experiment))  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_lora_r8_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_lora_r8_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlpctx_lora_r8_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlpctx_lora_r8_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_mlpctx_lora_r8_s2  (decoder heads (rest of the head experiment))  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_lora_r8_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_lora_r8_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlpctx_lora_r8_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlpctx_lora_r8_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_mlpctx_probe_s0  (decoder heads (rest of the head experiment))  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlpctx_probe_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlpctx_probe_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_mlpctx_probe_s1  (decoder heads (rest of the head experiment))  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_probe_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_probe_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlpctx_probe_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlpctx_probe_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_mlpctx_probe_s2  (decoder heads (rest of the head experiment))  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_probe_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_mlpctx_probe_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_mlpctx_probe_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_mlpctx_probe_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_qv_early  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_qv_early --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_qv_early --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_qv_early 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_qv_early: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_qv_late  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_qv_late --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_qv_late --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_qv_late 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_qv_late: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_attn_all  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_attn_all --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_attn_all --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_attn_all 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_attn_all: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_attn_all_s1  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_attn_all_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_attn_all_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_attn_all_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_attn_all_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_attn_all_s2  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_attn_all_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_attn_all_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_attn_all_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_attn_all_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_attn_late  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_attn_late --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_attn_late --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_attn_late 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_attn_late: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_o_only  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_o_only --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_o_only --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_o_only 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_o_only: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_qv_mlp  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_qv_mlp --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_qv_mlp --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_qv_mlp 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_qv_mlp: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_mlp_all  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_mlp_all --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_mlp_all --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_mlp_all 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_mlp_all: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_mlp_late  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_mlp_late --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_mlp_late --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_mlp_late 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_mlp_late: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_mlp_lr5e5  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_mlp_lr5e5 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_mlp_lr5e5 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_mlp_lr5e5 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_mlp_lr5e5: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_place_everything  (adapter placement)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_place_everything --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_place_everything --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_place_everything 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_place_everything: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_hl4_r8_s0  (multi-layer head)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_hl4_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_hl4_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_hl4_r8_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_hl4_r8_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_hlspread_r8_s0  (multi-layer head)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_hlspread_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_hlspread_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_hlspread_r8_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_hlspread_r8_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_hlspread_r8_s1  (multi-layer head)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_hlspread_r8_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_hlspread_r8_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_hlspread_r8_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_hlspread_r8_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_hlspread_r8_s2  (multi-layer head)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_hlspread_r8_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_hlspread_r8_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_hlspread_r8_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_hlspread_r8_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lovasz05_s0  (Lovasz loss)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lovasz05_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lovasz05_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lovasz05_s0 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lovasz05_s0: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lovasz05_s1  (Lovasz loss)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lovasz05_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lovasz05_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lovasz05_s1 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lovasz05_s1: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_lovasz05_s2  (Lovasz loss)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_lovasz05_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_lovasz05_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_lovasz05_s2 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_lovasz05_s2: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_sens_r1_a4  (lr / alpha sensitivity)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_sens_r1_a4 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_sens_r1_a4 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_sens_r1_a4 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_sens_r1_a4: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_sens_r1_a16  (lr / alpha sensitivity)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_sens_r1_a16 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_sens_r1_a16 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_sens_r1_a16 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_sens_r1_a16: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_sens_r1_lr5e5  (lr / alpha sensitivity)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_sens_r1_lr5e5 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_sens_r1_lr5e5 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_sens_r1_lr5e5 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_sens_r1_lr5e5: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_sens_r1_lr1e3  (lr / alpha sensitivity)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_sens_r1_lr1e3 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_sens_r1_lr1e3 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_sens_r1_lr1e3 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_sens_r1_lr1e3: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_sens_r32_a4  (lr / alpha sensitivity)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_sens_r32_a4 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_sens_r32_a4 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_sens_r32_a4 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_sens_r32_a4: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_sens_r32_a16  (lr / alpha sensitivity)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_sens_r32_a16 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_sens_r32_a16 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_sens_r32_a16 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_sens_r32_a16: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_sens_r32_lr5e5  (lr / alpha sensitivity)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_sens_r32_lr5e5 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_sens_r32_lr5e5 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_sens_r32_lr5e5 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_sens_r32_lr5e5: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_sens_r32_lr1e3  (lr / alpha sensitivity)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_sens_r32_lr1e3 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_sens_r32_lr1e3 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_sens_r32_lr1e3 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_sens_r32_lr1e3: Val check failed" | Tee-Object -FilePath $log -Append }

Write-Output "`n===== p2_fullft_lr5e5  (full fine-tuning at backbone lr 5e-5)  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/predict_loveda.py --run runs/p2_fullft_lr5e5 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Val 2>&1 | Tee-Object -FilePath $log -Append
if ($LASTEXITCODE -eq 0) {
    uv run python scripts/predict_loveda.py --run runs/p2_fullft_lr5e5 --root "D:\Userfiles\documents\cvpr\datasets\loveda" --split Test --out runs/submissions/p2_fullft_lr5e5 2>&1 | Tee-Object -FilePath $log -Append
} else { Write-Output "SKIPPED Test for p2_fullft_lr5e5: Val check failed" | Tee-Object -FilePath $log -Append }