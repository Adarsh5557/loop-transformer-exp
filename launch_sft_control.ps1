param(
    [string]$Flavor = "rtx-pro-6000",
    [string]$Timeout = "1h",
    [string]$HubRepo = "Adarshraj31415/qwen25-05b-sft-control-gsm8k",
    [switch]$Detach,
    [switch]$DryRun
)

$hf = Join-Path $PSScriptRoot ".venv\Scripts\hf.exe"
if (-not (Test-Path $hf)) {
    Write-Error "Could not find $hf."
    exit 1
}

# Exact apples-to-apples non-looped SFT control: K=1, gate=none, no step embeddings,
# same 3 epochs, same LR=3e-5, same effective batch size 32, same teacher_kl=0.1, same GSM8K train set.
$cmd = "set -e; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; apt-get update -qq && apt-get install -y -qq git build-essential; git clone https://github.com/Adarsh5557/loop-transformer-exp.git; cd loop-transformer-exp; pip uninstall -y -q torchvision torchaudio; pip install -q -U 'jinja2>=3.1.6' transformers datasets accelerate peft matplotlib tqdm huggingface_hub; python -m src.train --config configs/qwen25_05b_gsm8k.json --k-train 1 --gate-type none --no-step-embed --batch-size 16 --grad-accum-steps 2 --output-dir checkpoints/sft_control --hub-repo $HubRepo; python -m src.eval_ood --checkpoint checkpoints/sft_control --svamp-ks 1 --gsm8k-ks 1 --batch-size 64 --skip-base --output-dir results_sft --output-prefix sft_control --hub-repo $HubRepo"

$argsList = @(
    "jobs", "run",
    "--name", "qwen25-sft-control-gsm8k",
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

Write-Host "Launching Plain Non-Looped SFT Control Baseline on $Flavor -> $HubRepo ..." -ForegroundColor Cyan
& $hf @argsList
