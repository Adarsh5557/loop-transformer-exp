"""GSM8K data loading, formatting, tokenization, and answer extraction utilities."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

import torch
from datasets import load_dataset
from torch.utils.data import Dataset

SYSTEM_PROMPT = (
    "You are a careful math tutor. Solve the problem step by step, "
    "and write the final numeric answer on the last line in the format: #### <number>"
)


def format_gsm8k_prompt(question: str, tokenizer=None) -> str:
    """Formats a GSM8K question using the model's chat template if available."""
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question.strip()},
        ]
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return f"Question: {question.strip()}\nAnswer:\n"


def extract_gsm8k_gold(answer_text: str) -> Optional[str]:
    """Extracts the canonical numeric answer after '####' in GSM8K ground truth."""
    match = re.search(r"####\s*([-+]?[\d,]+(?:\.\d+)?)", answer_text)
    if match:
        return normalize_number(match.group(1))
    return None


def extract_predicted_answer(prediction_text: str) -> Optional[str]:
    """Extracts the final numeric answer from a model's generated solution."""
    # 1. Prefer explicit '#### <num>'
    match = re.search(r"####\s*\$?\s*([-+]?[\d,]+(?:\.\d+)?)", prediction_text)
    if match:
        return normalize_number(match.group(1))

    # 2. Check LaTeX \boxed{<num>}
    boxed = re.findall(r"\\boxed\{([^}]+)\}", prediction_text)
    if boxed:
        nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", boxed[-1])
        if nums:
            return normalize_number(nums[-1])

    # 3. Fallback: last number in the response
    nums = re.findall(r"[-+]?[\d,]+(?:\.\d+)?", prediction_text)
    if nums:
        return normalize_number(nums[-1])
    return None


def normalize_number(num_str: str) -> str:
    cleaned = num_str.replace(",", "").strip()
    try:
        val = float(cleaned)
        if val.is_integer():
            return str(int(val))
        return f"{val:g}"
    except ValueError:
        return cleaned


def is_correct_answer(pred_text: str, gold_text: str) -> bool:
    pred = extract_predicted_answer(pred_text)
    gold = extract_gsm8k_gold(gold_text)
    if pred is None or gold is None:
        return False
    return pred == gold


class GSM8KTrainDataset(Dataset):
    """Tokenized GSM8K dataset with prompt tokens masked to -100 in labels."""

    def __init__(
        self,
        tokenizer,
        split: str = "train",
        max_seq_len: int = 512,
        max_samples: Optional[int] = None,
        dataset_name: str = "openai/gsm8k",
        dataset_config: str = "main",
    ) -> None:
        raw = load_dataset(dataset_name, dataset_config, split=split)
        if max_samples is not None and max_samples < len(raw):
            raw = raw.select(range(max_samples))

        self.examples: List[Dict[str, List[int]]] = []
        eos_id = tokenizer.eos_token_id

        for row in raw:
            prompt = format_gsm8k_prompt(row["question"], tokenizer=tokenizer)
            answer = row["answer"].strip()

            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            answer_ids = tokenizer.encode(answer, add_special_tokens=False)
            if eos_id is not None:
                answer_ids = answer_ids + [eos_id]

            input_ids = (prompt_ids + answer_ids)[:max_seq_len]
            labels = ([-100] * len(prompt_ids) + answer_ids)[:max_seq_len]

            # Skip if truncated before any answer tokens remain
            if all(lbl == -100 for lbl in labels):
                continue

            self.examples.append({"input_ids": input_ids, "labels": labels})

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.examples[idx]


def collate_padded(batch: List[Dict[str, List[int]]], pad_token_id: int) -> Dict[str, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for x in batch:
        pad_len = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_token_id] * pad_len)
        attention_mask.append([1] * len(x["input_ids"]) + [0] * pad_len)
        labels.append(x["labels"] + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }
