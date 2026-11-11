# Confusion and logit-adjustment diagnostics: iSAID LoRA r8 and frozen probe (3 seeds),
# plus a regression check of the generalised scripts on one LoveDA run (p2_lora_r8_s0):
# its existing outputs are copied to runs/p2_lora_r8_s0/prev_diag/ first, and each script
# reports whether its new result matches the old one.  No training.  All output goes to
# runs/p2_diag_isaid.log.  Also fills the LoveDA frozen-probe gap: confusion and logit
# adjustment existed only for p2_probe_s0, so seeds 1 and 2 are added here.
$ErrorActionPreference = 'Continue'
$env:PYTHONUNBUFFERED = '1'
$log = 'runs/p2_diag_isaid.log'
New-Item -ItemType Directory -Force runs/p2_lora_r8_s0/prev_diag | Out-Null
Copy-Item runs/p2_lora_r8_s0/confusion_last.json, runs/p2_lora_r8_s0/confusion_last.npy, runs/p2_lora_r8_s0/logit_adjust_last.json runs/p2_lora_r8_s0/prev_diag/

Write-Output "`n===== analyze_confusion p2_lora_r8_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/analyze_confusion.py --run runs/p2_lora_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_lora_r8_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_lora_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\loveda" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== analyze_confusion p2_probe_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/analyze_confusion.py --run runs/p2_probe_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_probe_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_probe_s1 --root "D:\Userfiles\documents\cvpr\datasets\loveda" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== analyze_confusion p2_probe_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/analyze_confusion.py --run runs/p2_probe_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_probe_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_probe_s2 --root "D:\Userfiles\documents\cvpr\datasets\loveda" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== analyze_confusion p2_isaid_r8_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/analyze_confusion.py --run runs/p2_isaid_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_isaid_r8_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_r8_s0 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== analyze_confusion p2_isaid_r8_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/analyze_confusion.py --run runs/p2_isaid_r8_s1 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_isaid_r8_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_r8_s1 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== analyze_confusion p2_isaid_r8_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/analyze_confusion.py --run runs/p2_isaid_r8_s2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_isaid_r8_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_r8_s2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== analyze_confusion p2_isaid_probe_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/analyze_confusion.py --run runs/p2_isaid_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_isaid_probe_s0  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_probe_s0 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== analyze_confusion p2_isaid_probe_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/analyze_confusion.py --run runs/p2_isaid_probe_s1 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_isaid_probe_s1  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_probe_s1 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== analyze_confusion p2_isaid_probe_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/analyze_confusion.py --run runs/p2_isaid_probe_s2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== logit_adjust p2_isaid_probe_s2  $(Get-Date -Format s) =====" | Tee-Object -FilePath $log -Append
uv run python scripts/logit_adjust.py --run runs/p2_isaid_probe_s2 --root "D:\Userfiles\documents\cvpr\datasets\isaid" 2>&1 | Tee-Object -FilePath $log -Append

Write-Output "`n===== summaries =====" | Tee-Object -FilePath $log -Append
uv run python scripts/summarize_diagnostics.py --dataset loveda 2>&1 | Tee-Object -FilePath $log -Append
uv run python scripts/summarize_diagnostics.py --dataset isaid 2>&1 | Tee-Object -FilePath $log -Append