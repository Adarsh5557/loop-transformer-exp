"""Evaluate a base or uptrained Looped Transformer across loop depths K on GSM8K.

Measures at each K:
  - Exact-match GSM8K accuracy (greedy generation with per-step KV caches)
  - Teacher-forced answer cross-entropy loss & perplexity
  - Hidden-state diagnostics (L2 norm, cosine similarity to h0 and previous step)
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import (
    extract_gsm8k_gold,
    extract_predicted_answer,
    format_gsm8k_prompt,
    is_correct_answer,
)
from src.model import LoopConfig, LoopedCausalLM


@torch.no_grad()
def evaluate_perplexity_and_diagnostics(
    model: LoopedCausalLM,
    tokenizer,
    rows: List[Dict[str, str]],
    ks: List[int],
    max_seq_len: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Computes teacher-forced answer perplexity at each K and hidden-state drift up to max(ks)."""
    max_k = max(ks)
    step_loss_sums = {k: 0.0 for k in ks}
    step_tok_counts = {k: 0 for k in ks}
    diag_accum = {
        s: {"l2_norm": 0.0, "cos_sim_to_h0": 0.0, "cos_sim_to_prev": 0.0, "count": 0}
        for s in range(1, max_k + 1)
    }

    for row in tqdm(rows, desc="PPL & Diagnostics", leave=False):
        prompt = format_gsm8k_prompt(row["question"], tokenizer=tokenizer)
        answer = row["answer"].strip()
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        answer_ids = tokenizer.encode(answer, add_special_tokens=False)
        if tokenizer.eos_token_id is not None:
            answer_ids = answer_ids + [tokenizer.eos_token_id]

        input_ids = (prompt_ids + answer_ids)[:max_seq_len]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:max_seq_len]
        if all(lbl == -100 for lbl in labels):
            continue

        inp_t = torch.tensor([input_ids], dtype=torch.long, device=device)
        lbl_t = torch.tensor([labels], dtype=torch.long, device=device)

        out = model(
            input_ids=inp_t,
            num_loops=max_k,
            return_all_steps=True,
            return_diagnostics=True,
        )

        for d in out["diagnostics"]:
            s = d["step"]
            diag_accum[s]["l2_norm"] += d["l2_norm"]
            diag_accum[s]["cos_sim_to_h0"] += d["cos_sim_to_h0"]
            diag_accum[s]["cos_sim_to_prev"] += d["cos_sim_to_prev"]
            diag_accum[s]["count"] += 1

        shift_labels = lbl_t[:, 1:].contiguous().view(-1)
        valid_tokens = int((shift_labels != -100).sum().item())
        if valid_tokens == 0:
            continue

        for k in ks:
            logits_k = out["all_logits"][k - 1]
            shift_logits = logits_k[:, :-1, :].contiguous().view(-1, logits_k.size(-1))
            loss_sum = F.cross_entropy(
                shift_logits, shift_labels, ignore_index=-100, reduction="sum"
            ).item()
            step_loss_sums[k] += loss_sum
            step_tok_counts[k] += valid_tokens

    ppl_by_k = {}
    loss_by_k = {}
    for k in ks:
        avg_nll = step_loss_sums[k] / max(1, step_tok_counts[k])
        loss_by_k[str(k)] = round(avg_nll, 4)
        ppl_by_k[str(k)] = round(math.exp(min(avg_nll, 20.0)), 4)

    diagnostics = []
    for s in range(1, max_k + 1):
        c = max(1, diag_accum[s]["count"])
        diagnostics.append(
            {
                "step": s,
                "l2_norm": round(diag_accum[s]["l2_norm"] / c, 4),
                "cos_sim_to_h0": round(diag_accum[s]["cos_sim_to_h0"] / c, 4),
                "cos_sim_to_prev": round(diag_accum[s]["cos_sim_to_prev"] / c, 4),
            }
        )

    return {"loss_by_k": loss_by_k, "ppl_by_k": ppl_by_k, "diagnostics": diagnostics}


@torch.no_grad()
def evaluate_generation_accuracy(
    model: LoopedCausalLM,
    tokenizer,
    rows: List[Dict[str, str]],
    k: int,
    max_new_tokens: int,
    device: torch.device,
    batch_size: int = 16,
) -> Dict[str, Any]:
    correct = 0
    sample_outputs = []

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        num_batches = (len(rows) + batch_size - 1) // batch_size
        for b_idx in tqdm(range(num_batches), desc=f"GSM8K Gen (K={k})", leave=False):
            batch_rows = rows[b_idx * batch_size : (b_idx + 1) * batch_size]
            prompts = [
                format_gsm8k_prompt(r["question"], tokenizer=tokenizer)
                for r in batch_rows
            ]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(device)
            prompt_len = enc["input_ids"].shape[1]

            gen_ids = model.generate_looped(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                num_loops=k,
                max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
            )

            for i, row in enumerate(batch_rows):
                completion = tokenizer.decode(
                    gen_ids[i, prompt_len:], skip_special_tokens=True
                )
                ok = is_correct_answer(completion, row["answer"])
                correct += int(ok)

                global_idx = b_idx * batch_size + i
                if global_idx < 5:
                    sample_outputs.append(
                        {
                            "question": row["question"],
                            "gold": extract_gsm8k_gold(row["answer"]),
                            "pred": extract_predicted_answer(completion),
                            "correct": ok,
                            "completion_preview": completion[:300],
                        }
                    )
    finally:
        tokenizer.padding_side = orig_padding_side

    acc = correct / max(1, len(rows))
    return {
        "k": k,
        "correct": correct,
        "total": len(rows),
        "accuracy": round(acc, 4),
        "samples": sample_outputs,
    }


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    if args.checkpoint:
        print(f"[Eval] Loading trained looped checkpoint from {args.checkpoint}")
        tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
        model = LoopedCausalLM.from_pretrained(args.checkpoint, torch_dtype=dtype).to(device)
        source_label = args.checkpoint
    else:
        print(f"[Eval] Loading pretrained base model {args.model_name} (gate={args.gate_type})")
        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_name, torch_dtype=dtype
        ).to(device)
        loop_cfg = LoopConfig(
            base_model_name=args.model_name,
            prelude_layers=args.prelude_layers,
            coda_layers=args.coda_layers,
            gate_type=args.gate_type,
            use_step_embed=False,
        )
        model = LoopedCausalLM(base_model, loop_cfg).to(device)
        source_label = f"{args.model_name} (zero-shot, gate={args.gate_type})"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.eval()

    raw = load_dataset("openai/gsm8k", "main", split="test")
    if args.max_samples is not None and args.max_samples < len(raw):
        raw = raw.select(range(args.max_samples))
    rows = [dict(r) for r in raw]
    print(f"[Eval] Evaluating {len(rows)} GSM8K test problems across K={args.ks}")

    ppl_diag = evaluate_perplexity_and_diagnostics(
        model=model,
        tokenizer=tokenizer,
        rows=rows,
        ks=args.ks,
        max_seq_len=args.max_seq_len,
        device=device,
    )

    gen_results = {}
    if not args.skip_generation:
        for k in args.ks:
            res_k = evaluate_generation_accuracy(
                model=model,
                tokenizer=tokenizer,
                rows=rows,
                k=k,
                max_new_tokens=args.max_new_tokens,
                device=device,
                batch_size=args.eval_batch_size,
            )
            gen_results[str(k)] = res_k
            print(
                f"  K={k}: Accuracy={res_k['accuracy']*100:.2f}% ({res_k['correct']}/{res_k['total']}) "
                f"| Answer PPL={ppl_diag['ppl_by_k'][str(k)]:.3f}"
            )
    else:
        for k in args.ks:
            print(f"  K={k}: Answer PPL={ppl_diag['ppl_by_k'][str(k)]:.3f}")

    payload = {
        "source": source_label,
        "num_samples": len(rows),
        "ks": args.ks,
        "loss_by_k": ppl_diag["loss_by_k"],
        "ppl_by_k": ppl_diag["ppl_by_k"],
        "diagnostics": ppl_diag["diagnostics"],
        "generation_by_k": gen_results,
    }

    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[Eval] Saved evaluation report to {args.output_json}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Looped LLM across loop depths K on GSM8K.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to trained LoopedCausalLM checkpoint.")
    parser.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--prelude-layers", type=int, default=6)
    parser.add_argument("--coda-layers", type=int, default=6)
    parser.add_argument("--gate-type", type=str, default="none", choices=["none", "scalar", "selective"])
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4])
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--skip-generation", action="store_true", help="Only compute PPL and hidden-state drift.")
    parser.add_argument("--output-json", type=str, default="results/eval.json")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
