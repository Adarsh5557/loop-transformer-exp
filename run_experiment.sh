#!/usr/bin/env bash
set -euo pipefail

HUB_REPO="${1:-}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen2.5-0.5B-Instruct}"
CKPT_DIR="checkpoints/qwen25_05b_looped"

echo "=== Phase 0 + 1: Zero-Shot Baseline (K=1) & Naive Loop Control (K=1..4) ==="
python -m src.eval \
  --model-name "$MODEL_NAME" \
  --gate-type none \
  --ks 1 2 3 4 \
  --max-samples 100 \
  --output-json results/phase1_zeroshot.json

echo "=== Phase 2: Deep Supervision + Teacher KL Uptraining (K_train=4) ==="
TRAIN_ARGS=(
  --config configs/qwen25_05b_gsm8k.json
  --model-name "$MODEL_NAME"
  --output-dir "$CKPT_DIR"
)
if [ -n "$HUB_REPO" ]; then
  TRAIN_ARGS+=(--hub-repo "$HUB_REPO")
fi
python -m src.train "${TRAIN_ARGS[@]}"

echo "=== Phase 3: Scaling & Extrapolation Eval (K=1,2,3,4,6,8) ==="
python -m src.eval \
  --checkpoint "$CKPT_DIR" \
  --ks 1 2 3 4 6 8 \
  --max-samples 200 \
  --output-json results/phase3_trained.json

echo "=== Generating Scaling Plots ==="
python -m src.plot_results \
  --zeroshot-json results/phase1_zeroshot.json \
  --trained-json results/phase3_trained.json \
  --k-train 4 \
  --output-png results/scaling_comparison.png

if [ -n "$HUB_REPO" ]; then
  echo "=== Uploading results/ and plots to https://huggingface.co/$HUB_REPO ==="
  python -c "from huggingface_hub import HfApi; api = HfApi(); api.create_repo('$HUB_REPO', exist_ok=True); api.upload_folder(folder_path='results', path_in_repo='results', repo_id='$HUB_REPO')"
fi

echo "Done! Check results/scaling_comparison.png and results/phase3_trained.json"
