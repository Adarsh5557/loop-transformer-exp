param(
    [string]$Flavor = "rtx-pro-6000",
    [string]$Timeout = "1h",
    [string]$HubRepo = "Adarshraj31415/qwen25-05b-looped-pointer-v2b",
    [switch]$Detach,
    [switch]$DryRun
)

$hf = Join-Path $PSScriptRoot ".venv\Scripts\hf.exe"
if (-not (Test-Path $hf)) {
    Write-Error "Could not find $hf."
    exit 1
}

$cmd = "set -e; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; apt-get update -qq && apt-get install -y -qq git build-essential; git clone https://github.com/Adarsh5557/loop-transformer-exp.git; cd loop-transformer-exp; pip uninstall -y -q torchvision torchaudio; pip install -q -U 'jinja2>=3.1.6' transformers datasets accelerate peft matplotlib tqdm huggingface_hub; python -m src.train_latent --config configs/v2b_pointer_chasing.json --task pointer_chasing --output-dir checkpoints/pointer_v2b --hub-repo $HubRepo; python -m src.eval_latent --checkpoint checkpoints/pointer_v2b --task pointer_chasing --eval-step-counts 1 2 4 6 8 10 --ks 1 2 3 4 6 8 12 --batch-size 128 --max-new-tokens 8 --output-json results_v2b/pointer_eval.json --output-png results_v2b/pointer_heatmap.png --hub-repo $HubRepo"

$argsList = @(
    "jobs", "run",
    "--name", "looped-qwen-pointer-v2b",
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

Write-Host "Launching Experiment v2b (Multi-Hop Pointer Chasing) on $Flavor -> $HubRepo ..." -ForegroundColor Cyan
& $hf @argsList
