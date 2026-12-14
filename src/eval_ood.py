"""Out-of-distribution (SVAMP) and full GSM8K (1,319 test) evaluation for Looped Qwen.

Compares:
  1. Untouched pretrained base model (K=1)
  2. Uptrained Looped Qwen checkpoint loaded directly from HF Hub across K=1..8
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import (
    extract_gsm8k_gold,
    extract_predicted_answer,
    format_gsm8k_prompt,
    normalize_number,
)
from src.model import LoopConfig, LoopedCausalLM


def load_svamp_rows(max_samples: Optional[int] = None) -> List[Dict[str, str]]:
    """Loads ChilleD/SVAMP test split into unified {question, gold} dicts."""
    ds = load_dataset("ChilleD/SVAMP", split="test")
    if max_samples is not None and max_samples < len(ds):
        ds = ds.select(range(max_samples))

    rows: List[Dict[str, str]] = []
    for r in ds:
        if "question_concat" in r and r["question_concat"]:
            q = str(r["question_concat"]).strip()
        else:
            body = str(r.get("Body", "")).strip()
            ques = str(r.get("Question", "")).strip()
            q = f"{body} {ques}".strip()
        gold = normalize_number(str(r.get("Answer", "")))
        rows.append({"question": q, "gold": gold})
    return rows


def load_gsm8k_test_rows(max_samples: Optional[int] = None) -> List[Dict[str, str]]:
    """Loads full openai/gsm8k test split (1,319 problems) into {question, gold} dicts."""
    ds = load_dataset("openai/gsm8k", "main", split="test")
    if max_samples is not None and max_samples < len(ds):
        ds = ds.select(range(max_samples))

    rows: List[Dict[str, str]] = []
    for r in ds:
        rows.append(
            {
                "question": str(r["question"]).strip(),
                "gold": extract_gsm8k_gold(str(r["answer"])) or "",
            }
        )
    return rows


@torch.no_grad()
def eval_benchmark(
    model: LoopedCausalLM,
    tokenizer,
    rows: List[Dict[str, str]],
    k: int,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device,
    desc: str,
) -> Dict[str, Any]:
    correct = 0
    samples = []
    orig_pad = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        num_batches = (len(rows) + batch_size - 1) // batch_size
        for b_idx in tqdm(range(num_batches), desc=desc, leave=False):
            batch_rows = rows[b_idx * batch_size : (b_idx + 1) * batch_size]
            prompts = [
                format_gsm8k_prompt(r["question"], tokenizer=tokenizer)
                for r in batch_rows
            ]
            enc = tokenizer(
                prompts, return_tensors="pt", padding=True, truncation=True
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
                pred = extract_predicted_answer(completion)
                ok = pred is not None and pred == row["gold"]
                correct += int(ok)
                if b_idx == 0 and i < 5:
                    samples.append(
                        {
                            "question": row["question"],
                            "gold": row["gold"],
                            "pred": pred,
                            "correct": ok,
                            "completion_preview": completion[:240],
                        }
                    )
    finally:
        tokenizer.padding_side = orig_pad

    acc = correct / max(1, len(rows))
    return {
        "k": k,
        "correct": correct,
        "total": len(rows),
        "accuracy": round(acc, 4),
        "samples": samples,
    }


def make_ood_plot(svamp_res: Dict[str, Any], gsm8k_res: Dict[str, Any], out_png: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for ax, res, title in [
        (axes[0], svamp_res, "OOD Zero-Shot: SVAMP (300 test)"),
        (axes[1], gsm8k_res, f"Full GSM8K Test ({gsm8k_res['num_samples']} problems)"),
    ]:
        base_acc = res["base_k1"]["accuracy"] * 100
        ks = [int(k) for k in res["looped_by_k"]]
        accs = [res["looped_by_k"][str(k)]["accuracy"] * 100 for k in ks]

        ax.axhline(base_acc, color="#c62828", linestyle="--", linewidth=1.8, label=f"Pretrained Qwen K=1 ({base_acc:.1f}%)")
        ax.plot(ks, accs, marker="s", linewidth=2.3, color="#1565c0", label="Uptrained Looped Qwen")
        ax.axvline(4, color="gray", linestyle=":", label="K_train=4")
        for k_val, a_val in zip(ks, accs):
            ax.annotate(f"{a_val:.1f}%", (k_val, a_val), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
        ax.set_title(title)
        ax.set_xlabel("Loop Depth K")
        ax.set_ylabel("Exact-Match Accuracy (%)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=180)
    print(f"[Plot] Saved OOD & Full GSM8K plot to {out_png}")


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    svamp_rows = load_svamp_rows(max_samples=args.svamp_max_samples)
    gsm8k_rows = load_gsm8k_test_rows(max_samples=args.gsm8k_max_samples)
    print(f"[OOD Eval] Loaded SVAMP ({len(svamp_rows)}) & GSM8K ({len(gsm8k_rows)}) test sets.")

    # 1. Pretrained Base Qwen (K=1 reference) — optional if already measured
    svamp_base = None
    gsm8k_base = None
    if not args.skip_base:
        print(f"[OOD Eval] Evaluating untouched pretrained base model: {args.base_model}")
        base_tok = AutoTokenizer.from_pretrained(args.base_model)
        if base_tok.pad_token_id is None:
            base_tok.pad_token = base_tok.eos_token
        base_raw = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
        base_loop = LoopedCausalLM(
            base_raw,
            LoopConfig(base_model_name=args.base_model, prelude_layers=6, coda_layers=6, gate_type="none", use_step_embed=False),
        ).to(device)
        base_loop.eval()

        svamp_base = eval_benchmark(
            base_loop, base_tok, svamp_rows, k=1, batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens, device=device, desc="Base SVAMP (K=1)"
        )
        print(f"  [Base K=1] SVAMP: {svamp_base['accuracy']*100:.2f}% ({svamp_base['correct']}/{svamp_base['total']})")

        gsm8k_base = eval_benchmark(
            base_loop, base_tok, gsm8k_rows, k=1, batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens, device=device, desc="Base GSM8K (K=1)"
        )
        print(f"  [Base K=1] Full GSM8K: {gsm8k_base['accuracy']*100:.2f}% ({gsm8k_base['correct']}/{gsm8k_base['total']})")

        del base_loop, base_raw
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # 2. Uptrained Looped Qwen Checkpoint (from HF Hub or local dir)
    print(f"[OOD Eval] Loading uptrained looped checkpoint: {args.checkpoint}")
    tok = AutoTokenizer.from_pretrained(args.checkpoint)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    looped = LoopedCausalLM.from_pretrained(args.checkpoint, torch_dtype=dtype).to(device)
    looped.eval()

    svamp_looped: Dict[str, Any] = {}
    for k in args.svamp_ks:
        res_k = eval_benchmark(
            looped, tok, svamp_rows, k=k, batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens, device=device, desc=f"Looped SVAMP (K={k})"
        )
        svamp_looped[str(k)] = res_k
        print(f"  [Looped K={k}] SVAMP: {res_k['accuracy']*100:.2f}% ({res_k['correct']}/{res_k['total']})")

    gsm8k_looped: Dict[str, Any] = {}
    for k in args.gsm8k_ks:
        res_k = eval_benchmark(
            looped, tok, gsm8k_rows, k=k, batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens, device=device, desc=f"Looped GSM8K (K={k})"
        )
        gsm8k_looped[str(k)] = res_k
        print(f"  [Looped K={k}] Full GSM8K: {res_k['accuracy']*100:.2f}% ({res_k['correct']}/{res_k['total']})")

    os.makedirs(args.output_dir, exist_ok=True)
    svamp_payload = {
        "benchmark": "ChilleD/SVAMP",
        "num_samples": len(svamp_rows),
        "base_model": args.base_model,
        "checkpoint": args.checkpoint,
        "base_k1": svamp_base,
        "looped_by_k": svamp_looped,
    }
    gsm8k_payload = {
        "benchmark": "openai/gsm8k (full test)",
        "num_samples": len(gsm8k_rows),
        "base_model": args.base_model,
        "checkpoint": args.checkpoint,
        "base_k1": gsm8k_base,
        "looped_by_k": gsm8k_looped,
    }

    prefix = f"{args.output_prefix}_" if args.output_prefix else ""
    with open(os.path.join(args.output_dir, f"{prefix}ood_svamp.json"), "w", encoding="utf-8") as f:
        json.dump(svamp_payload, f, indent=2)
    with open(os.path.join(args.output_dir, f"{prefix}full_gsm8k_1319.json"), "w", encoding="utf-8") as f:
        json.dump(gsm8k_payload, f, indent=2)

    if not args.skip_base:
        make_ood_plot(svamp_payload, gsm8k_payload, os.path.join(args.output_dir, f"{prefix}ood_comparison.png"))

    if args.hub_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(
            folder_path=args.output_dir,
            path_in_repo="results",
            repo_id=args.hub_repo,
        )
        print(f"[OOD Eval] Uploaded results/ to https://huggingface.co/{args.hub_repo}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="OOD (SVAMP) + Full GSM8K evaluation for Looped Qwen.")
    p.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--checkpoint", type=str, default="Adarshraj31415/qwen25-05b-looped-gsm8k")
    p.add_argument("--svamp-ks", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8])
    p.add_argument("--gsm8k-ks", type=int, nargs="+", default=[1, 2, 4, 6])
    p.add_argument("--svamp-max-samples", type=int, default=None)
    p.add_argument("--gsm8k-max-samples", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--output-dir", type=str, default="results")
    p.add_argument("--output-prefix", type=str, default="")
    p.add_argument("--skip-base", action="store_true")
    p.add_argument("--hub-repo", type=str, default="Adarshraj31415/qwen25-05b-looped-gsm8k")
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
