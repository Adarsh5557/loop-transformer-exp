# Retrofitting Qwen2.5-0.5B into a Looped (Recursive) Transformer

An end-to-end empirical study converting an off-the-shelf pretrained LLM ([`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), 24 layers, 494M parameters) into a **Looped (Recursive) Transformer** with test-time latent depth scaling — evaluated against a **matched non-looped SFT control**, **out-of-distribution (OOD) math**, and **pure zero-CoT latent multi-hop reasoning**.

**Total cloud GPU budget across all 6 runs:** ~**$4.50** on Hugging Face Jobs (`l4x1`, `a10g-small`, and `rtx-pro-6000`).

---

## Executive Summary (TL;DR)

| Question Tested | Empirical Verdict | Headline Numbers |
| :--- | :--- | :--- |
| **1. Can you naively loop a pretrained LLM zero-shot?** | **No — catastrophic collapse.** | GSM8K drops `29.0% (K=1)` → `4.0% (K=2)` → `0.0% (K=4)`; PPL blows up `1.95 → 10.63`; `‖h_t‖₂` diverges `35.1 → 60.5`. |
| **2. Does retrofitting + uptraining beat a matched Plain SFT baseline on Full GSM8K (n=1,319)?** | **Yes (+1.97% / +26 problems).** | Pretrained Base `27.90%` → Plain SFT Control `36.77%` → **Looped Qwen `K=6`: `38.74%`** (`511/1,319`), with only `+0.33%` extra params. |
| **3. Does looping hurt or help OOD generalization (SVAMP, n=300)?** | **Dramatically beats Plain SFT (+4.3% to +7.0%).** | Pretrained Base `55.0%` → Plain SFT Control crashes to `43.0%` (`-12.0%`) → **Looped Qwen holds `50.0% (K=1)` / `47.3% (K=6)`**. |
| **4. How strong is Zero-CoT Looped Qwen vs. Plain SFT & 6× bigger models (Pointer Chasing)?** | **Crushes all Zero-CoT baselines (+59.5% vs Plain SFT) and matches 3B + CoT up to 4 hops.** | Seen 1–6 hops avg: Base `0.5B` `11.3%` / Base `3B` `26.3%` / **Plain SFT `0.5B` `32.8%`** / `0.5B+CoT` `36.5%` / **`1.5B+CoT` `79.5%`** → **Looped `0.5B` (`K=6`, 1 tok): `92.3%`** (`98%` at 4 hops, `71%` at 6 hops). |
| **5. Where does looped retrofitting hit a wall?** | **Pseudorandom modular arithmetic & unseen integer horizons.** | Chained `mod 97` arithmetic stalls at `1/97` chance (`loss ≈ ln(97)/3`); pointer chasing at unseen horizons (`8, 10` hops) scores `0%` (while `1.5B/3B + CoT` hold `81–93%`). |

---

## Controlled Benchmark Overview

![Controlled 3-Way Comparison: Full GSM8K, OOD SVAMP, and Fixed-Point Hidden-State Stability](assets/gsm8k_svamp_3way.png)

---

## 1. Architecture: Prelude / Looped Core × K / Coda

Rather than training a recursive transformer from scratch, we partition the 24 pretrained decoder layers of `Qwen/Qwen2.5-0.5B-Instruct` (`hidden_size = 896`) into three stages ([`src/model.py`](src/model.py)):

```text
Tokens ──► Embed ──► Prelude (Layers 0..5) ──► h_0
                                                │
                         ┌──────────────────────▼───────────────────────┐
                         │  Loop t = 1..K:                              │
                         │    x_t = Gate(h_{t-1}, h_0) + e_t            │
                         │    h_t = CoreLayers[6..17](x_t, kv_cache[t]) │
                         └──────────────────────┬───────────────────────┘
                                                │ h_K
                                                ▼
                     Coda (Layers 18..23) ──► RMSNorm ──► LM Head ──► Logits
```

Key design choices that prevent activation drift and preserve pretrained knowledge:

1. **Exact `K=1` Initialization Equivalence:** At initialization, step embeddings `e_t` are zero-initialized and the loop input-injection gate is bypassed for `t=1`. Unit tests ([`tests/test_looped_model.py`](tests/test_looped_model.py)) verify **bit-exact** equivalence with untouched `Qwen2.5-0.5B-Instruct` at `K=1` (`max |logit_diff| = 0.00e+00`).
2. **LoopUS-Style Selective Input-Injection Gate:** For loop steps `t ≥ 2`, the gate anchors the recurrent hidden state `h_{t-1}` back to the pre-loop anchor `h_0`:
   $$g = \sigma\!\left(W_g [h_{t-1};\, h_0] + b_g\right), \qquad x_t = g \odot h_{t-1} + (1 - g) \odot h_0 + e_t$$
   This adds only **1.62M parameters** (`+0.33%` over the 494M base model: `1,606,528` gate + `14,336` step embeddings).
3. **Deep Supervision + Frozen-Teacher KL Regularization:** During training, the coda and LM head decode predictions at **every** loop step `t = 1..K_train`, with linearly or quadratically increasing step weights plus a KL anchor (`λ = 0.1`) to the frozen pretrained teacher at `t = 1`.
4. **Per-Step Isolated KV Caching (`generate_looped`):** During autoregressive decoding, each loop iteration `t ∈ {1..K}` maintains its own dedicated `DynamicCache` instance (so keys/values from depth `t` never corrupt depth `t'`), supporting fast left-padded batched generation and automatic cache-kwarg detection across `transformers` 4.x and 5.x.

---

## 2. Phase 1 vs. Phase 3: Eliminating Zero-Shot Loop Collapse

When `Qwen2.5-0.5B-Instruct` is looped without uptraining (`gate=none`), repeated application of the middle 12 layers drives hidden states off-manifold: L2 norms climb linearly (`35.1 → 60.5`), answer perplexity explodes (`1.95 → 10.63`), and greedy completions degenerate into repetitive loops (`"### 1.1.1.1..."`, `"10000000..."`).

After 3 epochs of looped uptraining on GSM8K (`K_train=4`, `lr=3e-5`, `gate_lr=3e-4`, `KL=0.1`, effective batch `32`), the model converges to a **stable fixed point** that extrapolates smoothly to `K=8` (2× training depth):

![Before vs. After Uptraining: Accuracy, Perplexity, and Hidden-State Drift](assets/scaling_comparison.png)

| Loop Depth `K` | Zero-Shot Acc (n=100) | Zero-Shot PPL | Zero-Shot `‖h_t‖₂` | Uptrained Acc (n=200) | Uptrained PPL | Uptrained `‖h_t‖₂` | `cos(h_t, h_{t-1})` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 29.0% | 1.953 | 35.07 | 34.5% | 1.662 | 37.87 | 0.5365 |
| **2** | 4.0% | 3.349 | 43.28 | **38.5%** | **1.640** | 37.22 | 0.9559 |
| **3** | 2.0% | 6.175 | 52.02 | 37.0% | 1.643 | 37.12 | 0.9918 |
| **4** (`K_train`) | **0.0%** | **10.634** | **60.53** | 35.0% | 1.645 | 37.01 | 0.9969 |
| **6** (`1.5×`) | — | — | — | 37.0% | 1.643 | 37.05 | 0.9992 |
| **8** (`2.0×`) | — | — | — | 36.5% | 1.646 | 36.99 | **0.9995** |

*Source files:* [`results/phase1_zeroshot.json`](results/phase1_zeroshot.json), [`results/phase3_trained.json`](results/phase3_trained.json).

---

## 3. Controlled Comparison: Full GSM8K (1,319) & OOD SVAMP (300)

To separate genuine **looping gains** from ordinary GSM8K fine-tuning gains, we trained an exact **Plain Non-Looped SFT Control** (`K=1`, `gate=none`, `--no-step-embed`) using the identical base model, 3 epochs, LR (`3e-5`), effective batch (`32`), and teacher KL (`0.1`), and evaluated all three models on the **entire** GSM8K test split (`1,319` problems) and out-of-distribution [`ChilleD/SVAMP`](https://huggingface.co/datasets/ChilleD/SVAMP) (`300` problems, zero SVAMP training data):

| Model | Params | Full GSM8K (`n=1,319`) | Δ vs. Plain SFT | OOD SVAMP (`n=300`) | Δ vs. Plain SFT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Pretrained `Qwen2.5-0.5B-Instruct` (`K=1`) | 494.0M | 27.90% (368/1,319) | -8.87% | **55.00%** (165/300) | +12.00% |
| **Plain Non-Looped SFT Control (`K=1`)** | 494.0M | 36.77% (485/1,319) | *baseline* | 43.00% (129/300) | *baseline* |
| Looped Qwen (`K=1`) | 495.6M | 35.41% (467/1,319) | -1.36% | **50.00%** (150/300) | **+7.00%** |
| Looped Qwen (`K=2`) | 495.6M | 37.83% (499/1,319) | **+1.06%** | **49.00%** (147/300) | **+6.00%** |
| Looped Qwen (`K=3`) | 495.6M | — | — | 46.67% (140/300) | +3.67% |
| Looped Qwen (`K=4`, `K_train`) | 495.6M | 37.45% (494/1,319) | **+0.68%** | 45.67% (137/300) | +2.67% |
| **Looped Qwen (`K=6`, `1.5×` extrap.)** | 495.6M | **38.74%** (511/1,319) | **+1.97% (+26)** | **47.33%** (142/300) | **+4.33%** |
| Looped Qwen (`K=8`, `2.0×` extrap.) | 495.6M | — | — | 44.67% (134/300) | +1.67% |

### Scientific Takeaway
1. **Test-time compute beats matched SFT on Full GSM8K:** At `K=1`, Looped Qwen (`35.41%`) sits slightly below Plain SFT (`36.77%`) because deep supervision shares core capacity across steps `t=1..4`. Adding test-time loops (`K=2 → 37.83%`, `K=6 → 38.74%`) pushes accuracy **+1.97% (+26 solved problems) past Plain SFT** and **+10.84% (+143 problems) past the pretrained base**.
2. **Deep-supervised looping acts as strong OOD regularization:** Plain SFT overfits GSM8K's `<<calc>>` template (`epoch 3 train CE = 0.2315`), collapsing OOD SVAMP from `55.0%` down to **`43.0%` (`-12.0%`)**. Looped Qwen (`epoch 3 t=1..4 CE = 0.317 → 0.255`) retains **44.7%–50.0% on SVAMP**, beating Plain SFT at **every single loop depth** by `+1.7%` to `+7.0%`.
3. **Why GSM8K scaling plateaus around +3.3% (`K=1 → K=6`):** On GSM8K, the model is allowed to emit explicit Chain-of-Thought tokens, offloading most sequential computation into the token stream rather than latent depth. This directly motivated Experiment v2 below.

*Source files:* [`results/full_gsm8k_1319.json`](results/full_gsm8k_1319.json), [`results/ood_svamp.json`](results/ood_svamp.json), [`results_sft/results/sft_control_full_gsm8k_1319.json`](results_sft/results/sft_control_full_gsm8k_1319.json), [`results_sft/results/sft_control_ood_svamp.json`](results_sft/results/sft_control_ood_svamp.json).

---

## 4. Pure Latent Reasoning Without CoT (Experiments v2 & v2b)

To isolate **latent** test-time compute — where external Chain-of-Thought is strictly forbidden and the model must output the final answer in **one token** — we designed two sequential latent benchmarks:

### 4a. Experiment v2b: Multi-Hop Pointer Chasing (Success — Strong Latent Scaling)

The model receives a shuffled 12-node directed cycle over single-letter tokens (`A..P`), e.g.:
> `Graph: G->B, K->M, B->F, ... Start at G. Follow 6 steps. Answer with ONLY the final node letter:`

We trained `Qwen2.5-0.5B-Instruct` (`K_train=6`, quadratic deep supervision, 4 epochs, 18,000 examples across `1..6` hops; [`configs/v2b_pointer_chasing.json`](configs/v2b_pointer_chasing.json)) and evaluated across `hops ∈ {1, 2, 4, 6, 8, 10}` and test-time loop depth `K ∈ {1, 2, 3, 4, 6, 8, 12}` (`100` problems per hop count = `600` total):

![Multi-Hop Pointer Chasing: Accuracy vs Loop Depth K & Depth-by-K Heatmap](assets/pointer_heatmap.png)

| Problem Depth | `K=1` (24L) | `K=2` (36L) | `K=3` (48L) | `K=4` (60L) | `K=6` (84L, `K_train`) | `K=8` (108L) | `K=12` (156L, `2×`) | Gain (`K=1 → K=6`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1 hop** | 100% | 100% | 100% | 100% | 100% | 100% | 100% | `0%` (saturated) |
| **2 hops** | 99% | 100% | 100% | 100% | 100% | 100% | 100% | `+1%` |
| **4 hops** | 83% | 97% | 96% | 96% | **98%** | **98%** | 96% | **`+15%`** |
| **6 hops** | 47% | 67% | 67% | 68% | **71%** | **71%** | 70% | **`+24%`** |
| **8 hops (OOD)** | 0% | 0% | 0% | 0% | 0% | 0% | 0% | *horizon wall* |
| **10 hops (OOD)** | 0% | 0% | 0% | 0% | 0% | 0% | 0% | *horizon wall* |

**Key findings from Pointer Chasing v2b:**
- **Strictly monotonic latent refinement:** Epoch 4 training cross-entropy dropped monotonically across every single loop iteration (`t=1: 0.3023 → t=2: 0.0901 → t=3: 0.0734 → t=4: 0.0703 → t=5: 0.0699 → t=6: 0.0697`), proving the model genuinely uses extra loop iterations to refine multi-hop pointer lookups inside its residual stream.
- **Massive zero-CoT scaling:** On 6-hop queries (too deep for a single 24-layer pass at `47%`), looping lifts exact-match accuracy by **+24 percentage points to `71%`** with zero extra output tokens and remains stable even at `K=12` (**156 effective transformer layers**: `96%` at 4 hops, `70%` at 6 hops).
- **Sharp boundary diagnosis on OOD `8` & `10` hops (`0%`, below `8.3%` random chance):** Why `0%` rather than `1/12 = 8.3%`? On a 12-node directed cycle, the node reached after `h ∈ {1..6}` hops is *guaranteed to be distinct* from the node at `8` or `10` hops. Scoring literally `0%` indicates the model learned a horizon-conditioned lookup parser over the training step tokens `"1".."6"` (executing ~2–4 hops per 12-layer core pass) rather than an unbounded `1-hop-per-loop` counter. True algorithmic length generalization requires decoupling loop execution from explicit integer horizon tokens.

*Source files:* [`results_v2b/results/pointer_eval.json`](results_v2b/results/pointer_eval.json), [`results_v2b/train_metrics.json`](results_v2b/train_metrics.json).

### 4b. Head-to-Head Accuracy: Zero-CoT Looped `0.5B` vs. Plain SFT & Qwen `0.5B / 1.5B / 3B` (Zero-CoT & Explicit CoT)

To measure exactly how good our Zero-CoT Looped `0.5B` model is against real alternatives, we evaluated **7 baselines** on the **exact same 600 test problems** (`seed = 50042`), including a **matched Plain Non-Looped SFT Control (`K=1`, 24L)** trained on the identical 18,000 examples for 4 epochs, plus untouched `Qwen2.5-0.5B / 1.5B / 3B-Instruct` in both Zero-CoT and Explicit CoT modes:

![Head-to-Head Pointer Chasing Comparison: Zero-CoT Arena and Explicit CoT Tradeoff](assets/pointer_baselines_comparison.png)

| Model & Method | Params | Avg Gen Tokens | 1-hop | 2-hop | 4-hop | 6-hop | **Seen (1–6) Avg** | 8-hop (OOD) | 10-hop (OOD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Chance (12 nodes) | — | 1 | 8.3% | 8.3% | 8.3% | 8.3% | **8.3%** | 8.3% | 8.3% |
| Base `Qwen2.5-0.5B-Instruct` (Zero-CoT) | 0.5B | 2.0 | 35% | 5% | 0% | 5% | **11.3%** | 8% | 4% |
| Base `Qwen2.5-1.5B-Instruct` (Zero-CoT, `3×`) | 1.5B | 2.0 | 18% | 16% | 11% | 9% | **13.5%** | 7% | 11% |
| Base `Qwen2.5-3B-Instruct` (Zero-CoT, `6×`) | 3.0B | 2.0 | 76% | 9% | 12% | 8% | **26.3%** | 7% | 11% |
| **Matched Plain SFT `0.5B` (`K=1`, 24L, Zero-CoT)** | 0.5B | 2.0 | 100% | 11% | 10% | 10% | **32.8%** | 11% | 0% |
| **Looped `0.5B` @ `K=1` (24L, Zero-CoT)** | 0.5B | 2.0 | 100% | 99% | 83% | 47% | **82.3%** | 0% | 0% |
| **Looped `0.5B` @ `K=6` (84L, Zero-CoT)** | **0.5B** | **2.0** | **100%** | **100%** | **98%** | **71%** | **92.3%** | 0% | 0% |
| Base `Qwen2.5-0.5B-Instruct` (Explicit CoT) | 0.5B | 46.6 | 48% | 29% | 34% | 35% | **36.5%** | 24% | 20% |
| Base `Qwen2.5-1.5B-Instruct` (Explicit CoT, `3×`) | 1.5B | 47.9 | 81% | 71% | 82% | 84% | **79.5%** | 81% | 83% |
| Base `Qwen2.5-3B-Instruct` (Explicit CoT, `6×`) | 3.0B | 49.1 | 14%\* | 92% | 96% | **98%** | **75.0%** | **86%** | **93%** |

*\*On `Hops: 1`, `Qwen2.5-3B-Instruct (CoT)` frequently kept traversing past Step 1 (e.g., outputting 6 hops instead of stopping at 1); on `2–10` hops it achieves `86%–98%`.*

**Three major takeaways from the head-to-head benchmark:**
1. **Looping unlocks multi-hop grokking where Plain SFT completely fails:** On the exact same 18,000 examples and 4 epochs, Matched Plain Non-Looped SFT (`K=1`) stalled at `train loss = 0.9186` — memorizing 1-hop (`100%`) while staying at **random chance on 2/4/6 hops (`11% / 10% / 10%`)**. By contrast, recurrent weight-sharing + deep supervision (`K_train=6`) triggered a sharp Epoch 3 grokking phase transition (`loss: 1.193 → 0.863 → 0.273 → 0.074`), lifting seen-horizon accuracy by **+59.5 percentage points (`32.8% → 92.3%`)** — and crushing even 6× larger `Qwen2.5-3B` Zero-CoT (`26.3%`) by **+66.0 points**.
2. **Beats same-size CoT (`+55.8%`) and matches `3B + CoT` up to 4 hops at `24×` fewer tokens:** With only 1 answer token (+EOS), Looped `0.5B` (`K=6`) beats `0.5B + CoT` across all seen depths (`92.3%` vs. `36.5%`), beats `1.5B + CoT` on 1–4 hops (`100%/100%/98%` vs. `81%/71%/82%`), and edges out 6× larger `3B + CoT` at 4 hops (`98%` vs. `96%`).
3. **Clear division of labor vs. Explicit CoT:** Larger CoT models (`1.5B/3B + CoT`) spend ~48 tokens of text as external scratchpad memory, allowing them to dominate at 6 hops (`84% / 98%` vs. `71%`) and generalize seamlessly to unseen `8–10` hops (`81%–93%` vs. `0%`).

*Source files:* [`results_pointer_baselines/results/pointer_baselines.json`](results_pointer_baselines/results/pointer_baselines.json), [`results_pointer_baselines/train_metrics.json`](results_pointer_baselines/train_metrics.json).

### 4c. Experiment v2: `mod 97` Modular State Tracking (Instructive Negative Control)

Before pointer chasing, we tested zero-CoT chained modular arithmetic (`s_i = (a_i · s_{i-1} + b_i) mod 97`, `2..8` ops, [`configs/v2_latent_state.json`](configs/v2_latent_state.json)). Across 4 epochs and `K = 1..12`, training loss plateaued at `1.580 ≈ ln(97)/3 = 1.525` and evaluation stayed at `~1.0%` (`1/97` random guessing) across all depths ([`results_v2/results/latent_eval.json`](results_v2/results/latent_eval.json)).

**Why:** Unlike attention-friendly pointer lookup (smooth token-to-token routing), chained `mod 97` multiplication acts like a pseudorandom hash over multi-digit tokens with no smooth gradient signal from only final-answer supervision. Contrast v2 (`1%`) vs. v2b (`47% → 71%`) — **latent looping amplifies learnable attention/routing depth, but does not bypass cryptographic optimization cliffs.**

---

## 5. Published Checkpoints & Compute Log

All trained checkpoints, training histories, and evaluation JSONs are publicly hosted on Hugging Face Hub:

| Experiment | HF Hub Repo | GPU Flavor | Runtime | Est. Cost |
| :--- | :--- | :---: | :---: | :---: |
| v1 Looped Qwen (GSM8K, `K_train=4`) | [`Adarshraj31415/qwen25-05b-looped-gsm8k`](https://huggingface.co/Adarshraj31415/qwen25-05b-looped-gsm8k) | `l4x1` | 84.8 min | ~$1.13 |
| OOD SVAMP + Full GSM8K (1,319) Eval | *(uploaded to `qwen25-05b-looped-gsm8k`)* | `a10g-small` | ~50 min | ~$0.80 |
| Plain Non-Looped SFT Control (`K=1`) | [`Adarshraj31415/qwen25-05b-sft-control-gsm8k`](https://huggingface.co/Adarshraj31415/qwen25-05b-sft-control-gsm8k) | `rtx-pro-6000` | 8.0 min | ~$0.36 |
| v2 `mod 97` Latent Diagnostic | [`Adarshraj31415/qwen25-05b-looped-latent-v2`](https://huggingface.co/Adarshraj31415/qwen25-05b-looped-latent-v2) | `rtx-pro-6000` | 28.5 min | ~$1.30 |
| v2b Multi-Hop Pointer Chasing (`K_train=6`) | [`Adarshraj31415/qwen25-05b-looped-pointer-v2b`](https://huggingface.co/Adarshraj31415/qwen25-05b-looped-pointer-v2b) | `rtx-pro-6000` | 13.9 min | ~$0.63 |
| Pointer Chasing Baselines (Plain SFT + `0.5B/1.5B/3B`) | [`Adarshraj31415/qwen25-05b-pointer-baselines`](https://huggingface.co/Adarshraj31415/qwen25-05b-pointer-baselines) | `rtx-pro-6000` | 6.5 min | ~$0.30 |

---

## 6. Quickstart & Reproduction

### Local Verification (CPU)
Verify exact `K=1` equivalence, selective gate zero-init, gradient flow through all loop steps, KV-cached autoregressive generation, and batched generation parity:
```bash
pytest tests/test_looped_model.py
```

### Load a Trained Looped Checkpoint from Hugging Face Hub
```python
import torch
from transformers import AutoTokenizer
from src.model import LoopedCausalLM

model = LoopedCausalLM.from_pretrained(
    "Adarshraj31415/qwen25-05b-looped-gsm8k",
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
tokenizer = AutoTokenizer.from_pretrained("Adarshraj31415/qwen25-05b-looped-gsm8k")

# Adjust test-time compute dynamically via num_loops (K=1, 2, 4, 6, 8...)
inputs = tokenizer("Solve step by step: What is 17 * 24?", return_tensors="pt").to(model.device)
output_ids = model.generate_looped(**inputs, num_loops=6, max_new_tokens=128)
print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
```

### Reproduce Any Experiment via Hugging Face Jobs
```powershell
# 1. Main v1 Looped GSM8K pipeline (Phase 0 + 1 + 2 + 3 + plots)
.\launch_hf_job.ps1

# 2. Full GSM8K (1,319) + OOD SVAMP (300) evaluation
.\launch_ood_job.ps1

# 3. Matched Plain Non-Looped SFT Control baseline
.\launch_sft_control.ps1

# 4. Experiment v2b: Zero-CoT Multi-Hop Pointer Chasing
.\launch_v2b_pointer_job.ps1

# 5. Head-to-head Pointer Chasing baselines (Plain SFT K=1 + Qwen 0.5B/1.5B/3B Zero-CoT & CoT)
.\launch_pointer_baselines.ps1
```

### Repository Structure
```text
loop-transformer-exp/
├── src/
│   ├── model.py           # LoopedCausalLM, InputInjectionGate, per-step DynamicCache generation
│   ├── data.py            # GSM8K chat formatting, prompt masking, answer extraction
│   ├── train.py           # Deep supervision + teacher KL uptraining (+ --no-step-embed SFT control)
│   ├── eval.py            # Batched generation, teacher-forced PPL, hidden-state drift diagnostics
│   ├── eval_ood.py        # OOD SVAMP (300) & Full GSM8K (1,319) evaluator
│   ├── latent_data.py     # Zero-CoT Pointer Chasing & mod-97 synthetic generators
│   ├── train_latent.py    # Latent deep-supervision trainer
│   ├── eval_latent.py     # Depth × Loop-K evaluation & heatmap generator
│   ├── plot_results.py    # Phase 1 vs Phase 3 scaling curves
│   └── plot_summary.py    # Controlled 3-way comparison figure generator
├── configs/               # JSON experiment configs (GSM8K, v2 mod-97, v2b pointer chasing)
├── tests/                 # Unit tests verifying exact K=1 parity, BPTT gradients, and KV caching
├── assets/                # Publication-ready figures rendered in this README
└── results*/              # Verified evaluation JSONs and training histories
```
