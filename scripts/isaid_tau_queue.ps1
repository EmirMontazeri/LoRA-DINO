# iSAID logit adjustment again, on the finer default tau grid (see logit_adjust.py), for
# LoRA r8 and the frozen probe, 3 seeds; then the iSAID summary.  No training.  The train
# priors are read from the cache written by the first pass.  Output: runs/p2_diag_isaid_tau.log
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'
$log = 'runs/p2_diag_isaid_tau.log'

Write-Output "`n===== logit_adjust p2_isaid_r8_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_isaid_r8_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_r8_s1 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_isaid_r8_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_r8_s2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_isaid_probe_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_isaid_probe_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_probe_s1 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_isaid_probe_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_probe_s2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== summary =====" | Tee-Object -FilePath $log -Append
uv run python scripts/summarize_diagnostics.py --dataset isaid 2>&1 | Tee-Object -FilePath $log -Append