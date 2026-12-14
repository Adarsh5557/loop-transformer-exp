"""Head-to-head Pointer Chasing baselines on the exact same 600 test problems as v2b.

Evaluates:
  1. Matched Plain Non-Looped SFT Control (Qwen2.5-0.5B, K=1, 24L, Zero-CoT)
  2. Base Qwen2.5-0.5B-Instruct (Zero-CoT & Explicit CoT)
  3. Base Qwen2.5-1.5B-Instruct (Zero-CoT & Explicit CoT)
  4. Base Qwen2.5-3B-Instruct   (Zero-CoT & Explicit CoT)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
from typing import Any, Dict, List, Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.latent_data import (
    POINTER_CHASING_SYSTEM,
    build_pointer_chasing_split,
    extract_latent_answer,
)
from src.model import LoopedCausalLM

POINTER_COT_SYSTEM = (
    "Follow the directed pointer map step by step for the exact number of hops. "
    "Write out each hop clearly (e.g., Step 1: A -> B), and end your response with:\n"
    "Final answer: <LETTER>"
)


def format_pointer_prompt(question: str, tokenizer, cot: bool = False) -> str:
    sys_msg = POINTER_COT_SYSTEM if cot else POINTER_CHASING_SYSTEM
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": question.strip()},
        ]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return f"{sys_msg}\n\n{question.strip()}\nAnswer: "


def extract_cot_pointer_answer(text: str) -> Optional[str]:
    upper = text.strip().upper()
    # 1. Explicit "Final answer: X" or "Final node is X" (take last match)
    matches = re.findall(
        r"(?:FINAL\s*(?:ANSWER|NODE))\s*(?:IS)?\s*[:=\-]*\s*\*?\*?([A-P])\*?\*?(?=\s|$|[.,;!?)])",
        upper,
    )
    if matches:
        return matches[-1]
    # 1b. "Answer: X" (only when followed directly by a single letter A..P)
    ans_matches = re.findall(
        r"\bANSWER\s*[:=\-]+\s*\*?\*?([A-P])\*?\*?(?=\s|$|[.,;!?)])",
        upper,
    )
    if ans_matches:
        return ans_matches[-1]
    # 2. LaTeX \boxed{X}
    boxed = re.findall(r"\\BOXED\{\s*([A-P])\s*\}", upper)
    if boxed:
        return boxed[-1]
    # 3. Bolded single letter near end e.g. **G**
    bold = re.findall(r"\*\*([A-P])\*\*", upper)
    if bold:
        return bold[-1]
    # 4. Arrow chain end e.g. "-> G" on last matching line
    arrows = re.findall(r"(?:->|→)\s*([A-P])\b", upper)
    if arrows:
        return arrows[-1]
    # 5. Fallback: last standalone capital letter A..P
    standalone = re.findall(r"\b([A-P])\b", upper)
    if standalone:
        return standalone[-1]
    return None


@torch.no_grad()
def eval_hf_model(
    model_id: str,
    rows: List[Dict[str, Any]],
    cot: bool,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device,
    dtype: torch.dtype,
    is_looped_checkpoint: bool = False,
) -> Dict[str, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if is_looped_checkpoint:
        model = LoopedCausalLM.from_pretrained(model_id, torch_dtype=dtype).to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()

    correct = 0
    total_gen_tokens = 0
    by_step: Dict[int, List[int]] = {}
    samples: List[Dict[str, Any]] = []

    mode_name = "CoT" if cot else "Zero-CoT"
    num_batches = (len(rows) + batch_size - 1) // batch_size

    for b_idx in tqdm(range(num_batches), desc=f"{os.path.basename(model_id)} ({mode_name})", leave=False):
        batch_rows = rows[b_idx * batch_size : (b_idx + 1) * batch_size]
        prompts = [format_pointer_prompt(r["question"], tokenizer, cot=cot) for r in batch_rows]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        prompt_len = enc["input_ids"].shape[1]

        if is_looped_checkpoint:
            gen_ids = model.generate_looped(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                num_loops=1,
                max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
            )
        else:
            gen_ids = model.generate(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for i, row in enumerate(batch_rows):
            comp_ids = gen_ids[i, prompt_len:]
            # Count non-pad generated tokens
            non_pad = int((comp_ids != tokenizer.pad_token_id).sum().item())
            total_gen_tokens += non_pad

            text = tokenizer.decode(comp_ids, skip_special_tokens=True)
            pred = extract_cot_pointer_answer(text) if cot else extract_latent_answer(text, task="pointer_chasing")
            ok = int(pred is not None and pred == row["gold"])
            correct += ok
            st = int(row["num_steps"])
            by_step.setdefault(st, []).append(ok)

            if len(samples) < 6:
                samples.append(
                    {
                        "hops": st,
                        "gold": row["gold"],
                        "pred": pred,
                        "correct": bool(ok),
                        "gen_tokens": non_pad,
                        "completion": text[:300],
                    }
                )

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    step_accs = {
        str(st): round(sum(vals) / max(1, len(vals)), 4)
        for st, vals in sorted(by_step.items())
    }
    seen_vals = [v for st, vals in by_step.items() if st <= 6 for v in vals]
    seen_acc = round(sum(seen_vals) / max(1, len(seen_vals)), 4)

    return {
        "model": model_id,
        "mode": mode_name,
        "correct": correct,
        "total": len(rows),
        "overall_accuracy": round(correct / max(1, len(rows)), 4),
        "seen_1_to_6_accuracy": seen_acc,
        "avg_gen_tokens": round(total_gen_tokens / max(1, len(rows)), 1),
        "accuracy_by_hops": step_accs,
        "samples": samples,
    }


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    # EXACT same 600 test problems as src/eval_latent.py (seed = 42 + 50_000)
    rows = build_pointer_chasing_split(
        hop_counts=args.eval_step_counts,
        samples_per_hop=args.samples_per_step,
        seed=args.seed + 50_000,
    )
    print(f"[Baselines] Evaluating on exact same {len(rows)} Pointer Chasing test problems (hops={args.eval_step_counts})")

    results: Dict[str, Any] = {}

    if args.sft_checkpoint and os.path.exists(args.sft_checkpoint):
        res = eval_hf_model(
            model_id=args.sft_checkpoint,
            rows=rows,
            cot=False,
            batch_size=args.batch_size,
            max_new_tokens=8,
            device=device,
            dtype=dtype,
            is_looped_checkpoint=True,
        )
        results["plain_sft_0.5b_k1_zerocot"] = res
        print(
            f"  Plain SFT 0.5B (K=1, Zero-CoT): seen1-6={res['seen_1_to_6_accuracy']*100:.2f}% | "
            f"overall={res['overall_accuracy']*100:.2f}% | by_hops={res['accuracy_by_hops']}"
        )

    for model_id in args.base_models:
        short = model_id.split("/")[-1].lower().replace("-", "_").replace(".", "_")
        for cot, max_tok in [(False, 8), (True, args.cot_max_tokens)]:
            key = f"{short}_{'cot' if cot else 'zerocot'}"
            res = eval_hf_model(
                model_id=model_id,
                rows=rows,
                cot=cot,
                batch_size=args.cot_batch_size if cot else args.batch_size,
                max_new_tokens=max_tok,
                device=device,
                dtype=dtype,
                is_looped_checkpoint=False,
            )
            results[key] = res
            print(
                f"  {model_id} ({'CoT' if cot else 'Zero-CoT'}, avg_tok={res['avg_gen_tokens']}): "
                f"seen1-6={res['seen_1_to_6_accuracy']*100:.2f}% | "
                f"overall={res['overall_accuracy']*100:.2f}% | by_hops={res['accuracy_by_hops']}"
            )

    payload = {
        "task": "pointer_chasing",
        "seed": args.seed + 50_000,
        "eval_step_counts": args.eval_step_counts,
        "samples_per_step": args.samples_per_step,
        "results": results,
    }
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"[Baselines] Saved results to {args.output_json}")

    if args.hub_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.hub_repo, exist_ok=True)
        api.upload_folder(
            folder_path=os.path.dirname(args.output_json) or "results_pointer_baselines",
            path_in_repo="results",
            repo_id=args.hub_repo,
        )
        print(f"[Baselines] Uploaded results to https://huggingface.co/{args.hub_repo}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Pointer Chasing baselines (Plain SFT + Base Qwen 0.5B/1.5B/3B Zero-CoT & CoT).")
    p.add_argument("--sft-checkpoint", type=str, default="checkpoints/pointer_sft_control")
    p.add_argument(
        "--base-models",
        type=str,
        nargs="+",
        default=[
            "Qwen/Qwen2.5-0.5B-Instruct",
            "Qwen/Qwen2.5-1.5B-Instruct",
            "Qwen/Qwen2.5-3B-Instruct",
        ],
    )
    p.add_argument("--eval-step-counts", type=int, nargs="+", default=[1, 2, 4, 6, 8, 10])
    p.add_argument("--samples-per-step", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--cot-batch-size", type=int, default=64)
    p.add_argument("--cot-max-tokens", type=int, default=192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", type=str, default="results_pointer_baselines/pointer_baselines.json")
    p.add_argument("--hub-repo", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
