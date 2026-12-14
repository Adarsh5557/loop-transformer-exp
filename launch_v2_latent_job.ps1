param(
    [string]$Flavor = "h200",
    [string]$Timeout = "1h",
    [string]$Config = "configs/v2_latent_state.json",
    [string]$Task = "state_tracking",
    [string]$HubRepo = "Adarshraj31415/qwen25-05b-looped-latent-v2",
    [int]$TrainBatchSize = 16,
    [int]$GradAccum = 2,
    [int]$EvalBatchSize = 128,
    [switch]$Detach,
    [switch]$DryRun
)

$hf = Join-Path $PSScriptRoot ".venv\Scripts\hf.exe"
if (-not (Test-Path $hf)) {
    Write-Error "Could not find $hf."
    exit 1
}

$cmd = "set -e; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; apt-get update -qq && apt-get install -y -qq git build-essential; git clone https://github.com/Adarsh5557/loop-transformer-exp.git; cd loop-transformer-exp; pip uninstall -y -q torchvision torchaudio; pip install -q -U 'jinja2>=3.1.6' transformers datasets accelerate peft matplotlib tqdm huggingface_hub; python -m src.train_latent --config $Config --task $Task --batch-size $TrainBatchSize --grad-accum-steps $GradAccum --output-dir checkpoints/latent_v2 --hub-repo $HubRepo; python -m src.eval_latent --checkpoint checkpoints/latent_v2 --task $Task --batch-size $EvalBatchSize --hub-repo $HubRepo"

$argsList = @(
    "jobs", "run",
    "--name", "looped-qwen-latent-v2",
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

Write-Host "Launching v2 Latent-Only Looped Qwen ($Task) on $Flavor -> $HubRepo ..." -ForegroundColor Cyan
& $hf @argsList
