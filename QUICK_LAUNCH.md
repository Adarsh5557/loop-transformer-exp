# Looped Transformer Conversion Experiment — Quick Launch

> **Goal:** Convert an off-the-shelf pretrained LLM into a **Looped (Recursive) Transformer** via lightweight uptraining/retrofitting, and measure whether increasing test-time loop depth ($K = 1, 2, 4, 6, 8$) improves latent reasoning without adding extra parameters.

---

## 1. Morning Decisions (Lock These In First)

Before writing code, pick one option from each row:

- **Compute Environment**
  - [ ] **Local CPU** (`Python 3.11.3` + `uv 0.13.1` detected) — best for architecture prototyping + tiny models (`GPT-2` / `SmolLM2-135M`).
  - [ ] **Cloud GPU (Colab / Kaggle / RunPod)** — recommended for full uptraining (`Qwen2.5-0.5B` / `Qwen3-0.6B` / `SmolLM2-360M`).
- **Experiment Paradigm**
  - [ ] **Option A — Latent Reasoning Scaling (LoopUS-style):** Keep all weights, loop middle layers $K$ times so extra compute = higher accuracy.
  - [ ] **Option B — Parameter Compression (Relaxed Recursive Transformer):** Tie layers into a smaller shared core + tiny per-step LoRA adapters, distill from the original model.
- **Starter Benchmark (Pick 1–2)**
  - [ ] Synthetic multi-step reasoning (multi-digit addition, parity, graph reachability, variable tracking) — fastest signal for depth scaling.
  - [ ] Real reasoning benchmark (`GSM8K` or `Countdown` / math word problems).
  - [ ] Perplexity vs. loop depth on WikiText-2 / FineWeb-Edu (sanity & retention check).

---

## 2. Target Architecture (`Prelude -> Looped Core × K -> Coda`)

```text
Tokens ──► [ Embeddings ]
               │
               ▼
       ┌───────────────┐
       │   Prelude     │   First `a` layers (never looped — aligns token space)
       └───────┬───────┘
               │ h₀
               ▼
   ┌───────────────────────┐
   │  Looped Core (× K)    │◄──┐  Middle `b` layers (shared weights)
   │  • Input-injected gate│   │  hₜ = Core(αₜ·hₜ₋₁ + (1 - αₜ)·h₀)
   │  • Optional step LoRA │───┘  (Initialized so K=1 ≈ original model)
   └───────────┬───────────┘
               │ hₖ
               ▼
       ┌───────────────┐
       │     Coda      │   Last `c` layers (never looped — projects to logits)
       └───────┬───────┘
               │
               ▼
          [ LM Head ] ──► Next-token logits (supervised across t = 1..K)
```

### Core Stability Ingredients
1. **Identity-Safe Init:** Initialize the loop injection gate so that $K=1$ matches the pretrained checkpoint out of the box.
2. **Input Injection / Selective Gate:** Anchor each iteration to $h_0$ to prevent hidden-state drift and representation collapse.
3. **Step Awareness:** Add either a lightweight step embedding or per-iteration LoRA (`r=8` or `r=16`) so the shared core knows which pass $t$ it is executing.
4. **Random Deep Supervision + Teacher KL:** Compute loss across multiple loop depths $t \in \{1 \dots K\}$ plus optional KL divergence against the frozen original LLM to preserve language fluency.
5. **KV-Cache Indexing:** For autoregressive decoding, index the KV cache by `(loop_step, layer_idx)` first (correctness baseline), then optionally explore shared KV caches.

---

## 3. Quick Environment Setup

Run from `C:\Users\adars\loop-transformer-exp` (using `uv` already installed on this machine):

```powershell
cd C:\Users\adars\loop-transformer-exp
uv init --no-readme
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv add torch transformers datasets accelerate peft matplotlib tqdm
```

*(If running on Kaggle / Colab GPU, install the same packages with `pip install -q transformers datasets accelerate peft` and upload/clone the `src/` scripts.)*

---

## 4. Step-by-Step Experiment Roadmap

### Phase 0 — Baseline ($K=1$, Frozen Pretrained Model)
- [ ] Load base checkpoint (e.g., `HuggingFaceTB/SmolLM2-135M` or `Qwen/Qwen2.5-0.5B`).
- [ ] Run baseline evaluation on chosen dataset and save metrics to `results/baseline.json`.

### Phase 1 — Zero-Shot Naive Looping Control
- [ ] Wrap middle layers `[a : N-c]` in a loop for $K \in \{1, 2, 3, 4\}$ **with zero training**.
- [ ] Log perplexity, accuracy, and hidden-state norm / cosine similarity across iterations.
- [ ] *Expected result:* Performance collapses for $K \ge 2$ — this gives us a clean "before" curve proving why retrofitting is necessary.

### Phase 2 — Retrofit & Uptrain
- [ ] Implement `LoopedLLMWrapper` (`src/model.py`) with:
  - Configurable split `(prelude, core, coda)`
  - Input-injection gate + optional step-specific LoRA / step embedding
  - Multi-step forward returning logits at every depth $t = 1 \dots K$
- [ ] Train (`src/train.py`) with:
  - Multi-step CE loss over $t \in \{1 \dots K_{\text{train}}\}$ (e.g., $K_{\text{train}} = 4$)
  - Optional frozen teacher KL loss to prevent catastrophic forgetting
  - Gradient checkpointing / truncated BPTT if memory-constrained

### Phase 3 — Scaling & Extrapolation Evaluation
- [ ] Evaluate accuracy & perplexity at:
  - **In-distribution depths:** $K = 1, 2, 3, 4$
  - **Extrapolation depths:** $K = 6, 8$
- [ ] Plot `Accuracy vs. Loop Depth K` and `Hidden-State Drift vs. Loop Depth K` into `results/`.

### Phase 4 — Stretch Ideas (Once Core Loop Works)
- [ ] **Adaptive Early Exit:** Add a small per-token halting/confidence head so easy tokens exit at $K=1$ and hard tokens loop deeper.
- [ ] **KV-Cache Sharing:** Compare per-step KV cache vs. shared-across-loops KV cache on latency & quality.
- [ ] **Compare Splits:** Does looping `4` middle layers $4\times$ beat looping `8` middle layers $2\times$?

---

## 5. Planned Folder Layout

```text
loop-transformer-exp/
├── QUICK_LAUNCH.md      # This launchpad
├── configs/             # YAML/JSON configs for splits, K, LR, LoRA rank
├── src/
│   ├── model.py         # LoopedLLMWrapper (Prelude / Core x K / Coda + Gate)
│   ├── data.py          # Synthetic reasoning & benchmark data loaders
│   ├── train.py         # Deep supervision + teacher KL uptraining loop
│   └── eval.py          # Multi-K accuracy, perplexity, and hidden-state diagnostics
├── notebooks/           # Optional Colab/Kaggle launcher notebook
└── results/             # JSON metrics & scaling plots
```

---

## 6. Morning Resume Prompt

When you sit down in the morning, just open this folder and send:

> *"Let's kick off `loop-transformer-exp` from `QUICK_LAUNCH.md`. I'm using **[Colab GPU / Local CPU]**, base model **[Qwen2.5-0.5B / SmolLM2-135M / GPT-2]**, and I want to start with **Option [A/B]** on **[task]**. Scaffold `src/` and run Phase 0 + Phase 1 first."*
