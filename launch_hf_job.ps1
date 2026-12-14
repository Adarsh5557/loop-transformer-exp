param(
    [string]$Flavor = "l4x1",
    [string]$Timeout = "2h",
    [string]$HubRepo = "Adarshraj31415/qwen25-05b-looped-gsm8k",
    [switch]$Detach,
    [switch]$DryRun
)

$hf = Join-Path $PSScriptRoot ".venv\Scripts\hf.exe"
if (-not (Test-Path $hf)) {
    Write-Error "Could not find $hf. Make sure .venv is installed."
    exit 1
}

$cmd = "set -e; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; apt-get update -qq && apt-get install -y -qq git build-essential; git clone https://github.com/Adarsh5557/loop-transformer-exp.git; cd loop-transformer-exp; pip uninstall -y -q torchvision torchaudio; pip install -q -U 'jinja2>=3.1.6' transformers datasets accelerate peft matplotlib tqdm huggingface_hub; bash run_experiment.sh $HubRepo"

$argsList = @(
    "jobs", "run",
    "--name", "looped-qwen-gsm8k",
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

Write-Host "Launching Hugging Face Job on $Flavor -> $HubRepo ..." -ForegroundColor Cyan
& $hf @argsList
