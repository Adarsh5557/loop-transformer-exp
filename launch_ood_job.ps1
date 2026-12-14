param(
    [string]$Flavor = "l4x1",
    [string]$Timeout = "1h",
    [string]$HubRepo = "Adarshraj31415/qwen25-05b-looped-gsm8k",
    [switch]$Detach,
    [switch]$DryRun
)

$hf = Join-Path $PSScriptRoot ".venv\Scripts\hf.exe"
if (-not (Test-Path $hf)) {
    Write-Error "Could not find $hf."
    exit 1
}

$cmd = "set -e; apt-get update -qq && apt-get install -y -qq git; git clone https://github.com/Adarsh5557/loop-transformer-exp.git; cd loop-transformer-exp; pip uninstall -y -q torchvision torchaudio; pip install -q -U 'jinja2>=3.1.6' transformers datasets accelerate peft matplotlib tqdm huggingface_hub; python -m src.eval_ood --checkpoint $HubRepo --hub-repo $HubRepo --batch-size 32"

$argsList = @(
    "jobs", "run",
    "--name", "looped-qwen-ood-eval",
    "--flavor", $Flavor,
    "--timeout", $Timeout,
    "--secrets", "HF_TOKEN"
)
if ($Detach) { $argsList += "--detach" }
if ($DryRun) { $argsList += "--dry-run" }

$argsList += @(
    "pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime",
    "bash", "-lc", $cmd
)

Write-Host "Launching OOD SVAMP + Full GSM8K Eval on $Flavor ..." -ForegroundColor Cyan
& $hf @argsList
