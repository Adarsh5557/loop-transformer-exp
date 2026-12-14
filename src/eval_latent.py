"""Evaluate Experiment v2 (Latent-Only No-CoT Looped Qwen) across K=1..12 and plot depth heatmap."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from src.data import extract_gsm8k_gold
from src.latent_data import (
    build_pointer_chasing_split,
    build_state_tracking_split,
    extract_latent_answer,
    format_latent_prompt,
)
from src.model import LoopedCausalLM


@torch.no_grad()
def eval_rows_at_k(
    model: LoopedCausalLM,
    tokenizer,
    rows: List[Dict[str, Any]],
    task: str,
    k: int,
    batch_size: int,
    max_new_tokens: int,
    device: torch.device,
) -> Dict[str, Any]:
    correct = 0
    by_step: Dict[int, List[int]] = {}

    orig_pad = tokenizer.padding_side
    tokenizer.padding_side = "left"
    try:
        num_batches = (len(rows) + batch_size - 1) // batch_size
        for b_idx in tqdm(range(num_batches), desc=f"Latent Eval (K={k})", leave=False):
            batch_rows = rows[b_idx * batch_size : (b_idx + 1) * batch_size]
            prompts = [
                format_latent_prompt(r["question"], task=task, tokenizer=tokenizer)
                for r in batch_rows
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
            prompt_len = enc["input_ids"].shape[1]

            gen_ids = model.generate_looped(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                num_loops=k,
                max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
            )

            for i, row in enumerate(batch_rows):
                text = tokenizer.decode(gen_ids[i, prompt_len:], skip_special_tokens=True)
                pred = extract_latent_answer(text, task=task)
                ok = int(pred is not None and pred == row["gold"])
                correct += ok
                st = int(row.get("num_steps", 0))
                by_step.setdefault(st, []).append(ok)
    finally:
        tokenizer.padding_side = orig_pad

    step_accs = {
        str(st): round(sum(vals) / max(1, len(vals)), 4)
        for st, vals in sorted(by_step.items())
    }
    return {
        "k": k,
        "correct": correct,
        "total": len(rows),
        "accuracy": round(correct / max(1, len(rows)), 4),
        "accuracy_by_problem_steps": step_accs,
    }


def plot_latent_scaling(payload: Dict[str, Any], out_png: str) -> None:
    ks = payload["ks"]
    task = payload["task"]
    by_k = payload["results_by_k"]
    k_train = payload.get("k_train", 6)

    if task in ("state_tracking", "pointer_chasing"):
        step_keys = sorted(
            [int(s) for s in by_k[str(ks[0])]["accuracy_by_problem_steps"].keys()]
        )
        max_train_depth = payload.get("max_train_depth", 6 if task == "pointer_chasing" else 8)
        unit = "hops" if task == "pointer_chasing" else "steps"
        title_prefix = "Multi-Hop Pointer Chasing" if task == "pointer_chasing" else "Latent-Only State Tracking"
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))

        # Panel 1: Accuracy vs K curves per problem depth
        ax = axes[0]
        cmap = plt.get_cmap("viridis")
        for idx, s in enumerate(step_keys):
            accs = [by_k[str(k)]["accuracy_by_problem_steps"][str(s)] * 100 for k in ks]
            ls = "--" if s > max_train_depth else "-"
            label = f"{s} {unit}" + (" (OOD)" if s > max_train_depth else "")
            ax.plot(
                ks, accs, marker="o", linestyle=ls, linewidth=2.0,
                color=cmap(idx / max(1, len(step_keys) - 1)), label=label
            )
        ax.axvline(k_train, color="gray", linestyle=":", label=f"K_train={k_train}")
        ax.set_title(f"{title_prefix}: Accuracy vs. Loop Depth K")
        ax.set_xlabel("Loop Depth K")
        ax.set_ylabel("Exact-Match Accuracy (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8.5, ncol=2)

        # Panel 2: Heatmap (Problem Depth x Loop Depth K)
        ax = axes[1]
        mat = np.array(
            [
                [by_k[str(k)]["accuracy_by_problem_steps"][str(s)] * 100 for k in ks]
                for s in step_keys
            ]
        )
        im = ax.imshow(mat, aspect="auto", cmap="YlGnBu", vmin=0, vmax=100)
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels([f"K={k}" for k in ks])
        ax.set_yticks(range(len(step_keys)))
        ax.set_yticklabels([f"{s} {unit}" for s in step_keys])
        ax.set_title(f"{title_prefix} Heatmap (%) — Depth vs. Loop K")
        ax.set_xlabel("Test-Time Loop Depth K")
        ax.set_ylabel(f"Sequential Problem Depth ({unit})")
        for r in range(len(step_keys)):
            for c in range(len(ks)):
                val = mat[r, c]
                ax.text(
                    c, r, f"{val:.0f}%",
                    ha="center", va="center",
                    color="white" if val > 55 else "black",
                    fontsize=8.5, fontweight="bold",
                )
        fig.colorbar(im, ax=ax, label="Accuracy (%)")
    else:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        accs = [by_k[str(k)]["accuracy"] * 100 for k in ks]
        ax.plot(ks, accs, marker="s", linewidth=2.3, color="#1565c0", label="Latent-Only (No-CoT) Looped Qwen")
        ax.axvline(k_train, color="gray", linestyle=":", label=f"K_train={k_train}")
        ax.set_title("GSM8K Direct-Answer (No-CoT): Accuracy vs. Loop Depth K")
        ax.set_xlabel("Loop Depth K")
        ax.set_ylabel("Exact-Match Accuracy (%)")
        ax.grid(True, alpha=0.3)
        ax.legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
    plt.savefig(out_png, dpi=180)
    print(f"[v2 Plot] Saved figure to {out_png}")


def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = LoopedCausalLM.from_pretrained(args.checkpoint, torch_dtype=dtype).to(device)
    model.eval()

    if args.task == "state_tracking":
        rows = build_state_tracking_split(
            step_counts=args.eval_step_counts,
            samples_per_step=args.samples_per_step,
            seed=args.seed + 50_000,
        )
    elif args.task == "pointer_chasing":
        rows = build_pointer_chasing_split(
            hop_counts=args.eval_step_counts,
            samples_per_hop=args.samples_per_step,
            seed=args.seed + 50_000,
        )
    else:
        ds = load_dataset("openai/gsm8k", "main", split="test")
        if args.max_samples and args.max_samples < len(ds):
            ds = ds.select(range(args.max_samples))
        rows = [
            {"question": str(r["question"]).strip(), "gold": extract_gsm8k_gold(str(r["answer"])) or "", "num_steps": 0}
            for r in ds
        ]

    print(f"[v2 Eval] Evaluating {len(rows)} problems ({args.task}) across K={args.ks}")
    results_by_k: Dict[str, Any] = {}
    for k in args.ks:
        res_k = eval_rows_at_k(
            model=model,
            tokenizer=tokenizer,
            rows=rows,
            task=args.task,
            k=k,
            batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
            device=device,
        )
        results_by_k[str(k)] = res_k
        print(
            f"  K={k:2d}: Overall={res_k['accuracy']*100:5.2f}% ({res_k['correct']}/{res_k['total']}) "
            f"| By steps={res_k['accuracy_by_problem_steps']}"
        )

    payload = {
        "checkpoint": args.checkpoint,
        "task": args.task,
        "k_train": args.k_train,
        "ks": args.ks,
        "num_samples": len(rows),
        "results_by_k": results_by_k,
    }
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plot_latent_scaling(payload, args.output_png)

    if args.hub_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.upload_folder(
            folder_path=os.path.dirname(args.output_json) or "results_v2",
            path_in_repo="results",
            repo_id=args.hub_repo,
        )
        print(f"[v2 Eval] Uploaded results to https://huggingface.co/{args.hub_repo}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate v2 Latent-Only Looped Qwen across loop depths.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--task", type=str, default="state_tracking", choices=["state_tracking", "pointer_chasing", "gsm8k_direct"])
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 6, 8, 12])
    p.add_argument("--eval-step-counts", type=int, nargs="+", default=[2, 4, 6, 8, 10, 12])
    p.add_argument("--samples-per-step", type=int, default=100)
    p.add_argument("--max-samples", type=int, default=500)
    p.add_argument("--k-train", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-json", type=str, default="results_v2/latent_eval.json")
    p.add_argument("--output-png", type=str, default="results_v2/latent_scaling_heatmap.png")
    p.add_argument("--hub-repo", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    main(parse_args())
