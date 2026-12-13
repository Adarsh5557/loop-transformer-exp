# Running on Hugging Face GPU (Using Your $150 Credit)

Your **$150 Hugging Face credit** is more than enough for this entire experiment and several follow-up ablations.

## Estimated Cost & Runtime (`Qwen/Qwen2.5-0.5B-Instruct` on GSM8K)

| GPU Flavor (HF) | VRAM | Approx. Rate | Full Run (Phase 1 + 3 Epochs Train + Phase 3 Eval) | Est. Cost |
|---|---|---|---|---|
| `l4x1` *(Recommended)* | 24 GB | ~$0.80 / hr | ~35–50 min | **~$0.60–$0.70** |
| `a10g-small` | 24 GB | ~$1.00 / hr | ~30–45 min | **~$0.60–$0.75** |
| `a100-large` | 80 GB | ~$2.50 / hr | ~15–20 min | **~$0.75–$0.85** |

> Even if you later scale up to `Qwen/Qwen3-0.6B` or `Qwen/Qwen2.5-Math-1.5B` and run 5–10 ablations (different splits, LoRA vs. full fine-tune, early exit), you'll still use under **$25** of your $150 credit.

---

## Option 1: Run via Hugging Face Jobs (Fastest, No UI Setup)

1. **Log in to Hugging Face CLI** (use a write token from https://huggingface.co/settings/tokens):
   ```bash
   pip install -U huggingface_hub
   hf auth login
   ```

2. **Push this folder to a private GitHub repo or HF Dataset/Space**, or upload the script directly. If pushed to a repo (e.g. `https://github.com/<you>/loop-transformer-exp`), launch a single GPU job:
   ```bash
   hf jobs run --flavor l4x1 \
     --secrets HF_TOKEN \
     pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime \
     bash -lc "
       git clone https://github.com/<you>/loop-transformer-exp.git &&
       cd loop-transformer-exp &&
       pip install -q transformers datasets accelerate peft matplotlib tqdm huggingface_hub &&
       bash run_experiment.sh <your-hf-username>/qwen25-05b-looped-gsm8k
     "
   ```
   - The script automatically pushes the trained checkpoint + `results/` back to your HF Hub repo so nothing is lost when the job finishes.

---

## Option 2: Run in a Hugging Face Space (Interactive Jupyter / VS Code)

1. Go to **Hugging Face → Spaces → Create new Space**.
2. Choose **Docker → JupyterLab** (or Gradio/Dev Mode) and attach an **`l4x1`** or **`a10g-small`** GPU (remember to set **Sleep time** to e.g. 30 minutes so you never burn idle credits!).
3. Upload or clone `loop-transformer-exp/`, then run in the terminal:
   ```bash
   pip install -q transformers datasets accelerate peft matplotlib tqdm huggingface_hub
   bash run_experiment.sh
   ```

---

## Running Individual Phases Manually

```bash
# Phase 0 + Phase 1: Baseline (K=1) & Zero-Shot Naive Loop Collapse (K=1,2,3,4)
python -m src.eval \
  --model-name Qwen/Qwen2.5-0.5B-Instruct \
  --gate-type none \
  --ks 1 2 3 4 \
  --max-samples 100 \
  --output-json results/phase1_zeroshot.json

# Phase 2: Uptrain with Deep Supervision (K_train=4) + Frozen Teacher KL
python -m src.train \
  --config configs/qwen25_05b_gsm8k.json \
  --output-dir checkpoints/qwen25_05b_looped

# Phase 3: Evaluate In-Distribution (K=1..4) & Extrapolation (K=6, 8)
python -m src.eval \
  --checkpoint checkpoints/qwen25_05b_looped \
  --ks 1 2 3 4 6 8 \
  --max-samples 200 \
  --output-json results/phase3_trained.json

# Plot Before vs. After Scaling Curves
python -m src.plot_results \
  --zeroshot-json results/phase1_zeroshot.json \
  --trained-json results/phase3_trained.json \
  --k-train 4 \
  --output-png results/scaling_comparison.png
```

### Want to Try `Qwen/Qwen3-0.6B` Instead?
`Qwen/Qwen3-0.6B` has 28 layers, so just override `--model-name` and the split (`7` prelude / `14` core / `7` coda):
```bash
python -m src.train \
  --config configs/qwen25_05b_gsm8k.json \
  --model-name Qwen/Qwen3-0.6B \
  --prelude-layers 7 \
  --coda-layers 7 \
  --output-dir checkpoints/qwen3_06b_looped
```
