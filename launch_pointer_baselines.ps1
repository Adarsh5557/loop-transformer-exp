param(
    [string]$HubRepo = "Adarshraj31415/qwen25-05b-pointer-baselines",
    [string]$Flavor = "rtx-pro-6000",
    [string]$Timeout = "45m"
)

$ErrorActionPreference = "Stop"
$hfExe = Join-Path $PSScriptRoot ".venv\Scripts\hf.exe"
if (-not (Test-Path $hfExe)) {
    throw "hf.exe not found at $hfExe"
}

$remoteCmd = "set -e; " +
    "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; " +
    "apt-get update -qq && apt-get install -y -qq git build-essential; " +
    "git clone https://github.com/Adarsh5557/loop-transformer-exp.git; " +
    "cd loop-transformer-exp; " +
    "pip uninstall -y -q torchvision torchaudio; " +
    "pip install -q -U 'jinja2>=3.1.6' transformers datasets accelerate peft matplotlib tqdm huggingface_hub; " +
    "python -m src.train_latent --config configs/v2b_pointer_chasing.json --task pointer_chasing --k-train 1 --gate-type none --no-step-embed --output-dir checkpoints/pointer_sft_control --hub-repo $HubRepo; " +
    "python -m src.eval_pointer_baselines --sft-checkpoint checkpoints/pointer_sft_control --base-models Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct --eval-step-counts 1 2 4 6 8 10 --batch-size 128 --cot-batch-size 64 --cot-max-tokens 192 --output-json results_pointer_baselines/pointer_baselines.json --hub-repo $HubRepo"

Write-Host "Launching Pointer Chasing Baselines (Plain SFT K=1 + Qwen 0.5B/1.5B/3B Zero-CoT & CoT) on $Flavor -> $HubRepo ..." -ForegroundColor Cyan

& $hfExe jobs run `
    --flavor $Flavor `
    --timeout $Timeout `
    --secrets HF_TOKEN `
    --label name=pointer-chasing-baselines `
    pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime `
    bash -lc $remoteCmd
