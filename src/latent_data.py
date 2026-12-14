"""Latent-only (No-CoT) datasets that require genuine multi-step depth inside loops.

Tasks:
  1. `state_tracking`: Sequential modular arithmetic / variable state updates
     (e.g., 2..12 sequential operations mod 97). Output is ONLY the final integer.
  2. `gsm8k_direct`: GSM8K word problems stripped of CoT — output is ONLY `#### <number>`.
"""

from __future__ import annotations

import random
import re
from typing import Any, Dict, List, Optional, Sequence

import torch
from datasets import load_dataset
from torch.utils.data import Dataset

from src.data import extract_gsm8k_gold, normalize_number

LATENT_STATE_SYSTEM = (
    "Compute the final value of x (mod 97) in your head. "
    "Output ONLY the final integer with no explanation."
)

GSM8K_DIRECT_SYSTEM = (
    "Solve the math problem internally without showing steps. "
    "Output ONLY the final numeric answer in the format: #### <number>"
)


def generate_state_tracking_example(
    num_steps: int, rng: random.Random, mod: int = 97
) -> Dict[str, Any]:
    """Generates a sequential modular state-tracking problem of exact depth `num_steps`."""
    x = rng.randint(1, mod - 1)
    lines = [f"x = {x}"]
    ops = ["+", "-", "*"]

    for step_idx in range(1, num_steps + 1):
        op = rng.choice(ops)
        if op == "*":
            val = rng.choice([2, 3, 4, 5, 7])
            x = (x * val) % mod
        elif op == "+":
            val = rng.randint(1, 49)
            x = (x + val) % mod
        else:
            val = rng.randint(1, 49)
            x = (x - val) % mod
        lines.append(f"Step {step_idx}: x = (x {op} {val}) mod {mod}")

    question = "\n".join(lines) + "\nWhat is the final value of x?"
    return {
        "question": question,
        "gold": str(x),
        "num_steps": num_steps,
    }


def build_state_tracking_split(
    step_counts: Sequence[int],
    samples_per_step: int,
    seed: int = 42,
    mod: int = 97,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for s in step_counts:
        for _ in range(samples_per_step):
            rows.append(generate_state_tracking_example(num_steps=s, rng=rng, mod=mod))
    rng.shuffle(rows)
    return rows


def format_latent_prompt(question: str, task: str, tokenizer=None) -> str:
    sys_msg = LATENT_STATE_SYSTEM if task == "state_tracking" else GSM8K_DIRECT_SYSTEM
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": question.strip()},
        ]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return f"{sys_msg}\n\n{question.strip()}\nAnswer: "


def extract_latent_answer(text: str, task: str) -> Optional[str]:
    if task == "gsm8k_direct":
        m = re.search(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", text)
        if m:
            return normalize_number(m.group(1))
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", text)
    if nums:
        return normalize_number(nums[0])
    return None


class LatentReasoningDataset(Dataset):
    """Tokenized No-CoT dataset (prompt tokens masked to -100, answer is ONLY the final number)."""

    def __init__(
        self,
        tokenizer,
        task: str = "state_tracking",
        split: str = "train",
        step_counts: Sequence[int] = (2, 3, 4, 5, 6, 7, 8),
        samples_per_step: int = 2500,
        max_seq_len: int = 384,
        seed: int = 42,
    ) -> None:
        self.task = task
        eos_id = tokenizer.eos_token_id

        if task == "state_tracking":
            raw_rows = build_state_tracking_split(
                step_counts=step_counts,
                samples_per_step=samples_per_step,
                seed=seed if split == "train" else seed + 10_000,
            )
        elif task == "gsm8k_direct":
            ds = load_dataset("openai/gsm8k", "main", split=split)
            raw_rows = []
            for r in ds:
                g = extract_gsm8k_gold(str(r["answer"]))
                if g is not None:
                    raw_rows.append({"question": str(r["question"]).strip(), "gold": g, "num_steps": 0})
        else:
            raise ValueError(f"Unknown task: {task!r}")

        self.examples: List[Dict[str, Any]] = []
        for row in raw_rows:
            prompt = format_latent_prompt(row["question"], task=task, tokenizer=tokenizer)
            target = f"#### {row['gold']}" if task == "gsm8k_direct" else str(row["gold"])

            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            target_ids = tokenizer.encode(target, add_special_tokens=False)
            if eos_id is not None:
                target_ids = target_ids + [eos_id]

            input_ids = (prompt_ids + target_ids)[:max_seq_len]
            labels = ([-100] * len(prompt_ids) + target_ids)[:max_seq_len]
            if all(lbl == -100 for lbl in labels):
                continue

            self.examples.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                    "num_steps": row.get("num_steps", 0),
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.examples[idx]
