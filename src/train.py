"""Uptrain a pretrained Qwen/Llama Causal LM into a Looped Transformer on GSM8K.

Supports:
  - Deep supervision across all loop depths t = 1..K_train
  - Optional frozen teacher KL divergence regularization
  - Truncated BPTT (optional) & bf16 mixed precision
  - Separate LR for pretrained backbone vs. newly initialized gate/step embeddings
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from functools import partial
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from src.data import GSM8KTrainDataset, collate_padded
from src.model import LoopConfig, LoopedCausalLM


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_shifted_ce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def compute_teacher_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Computes token-level KL(teacher || student) over non-masked answer tokens."""
    mask = labels[:, 1:] != -100
    if mask.sum() == 0:
        return torch.tensor(0.0, device=student_logits.device)

    # Index with mask BEFORE casting to float32 to avoid allocating full (B, T, V) fp32 tensors
    s_logits = student_logits[:, :-1, :][mask].float()
    t_logits = teacher_logits[:, :-1, :][mask].float()

    s_log_probs = F.log_softmax(s_logits, dim=-1)
    t_probs = F.softmax(t_logits, dim=-1)
    return F.kl_div(s_log_probs, t_probs, reduction="batchmean")


def get_step_weights(num_loops: int, mode: str) -> List[float]:
    if mode == "uniform":
        raw = [1.0] * num_loops
    elif mode == "linear":
        raw = [float(i + 1) for i in range(num_loops)]
    elif mode == "last_only":
        raw = [0.0] * (num_loops - 1) + [1.0]
    else:
        raise ValueError(f"Unknown deep_supervision_weighting: {mode!r}")
    total = sum(raw)
    return [w / total for w in raw]


def load_config(args: argparse.Namespace) -> Dict:
    cfg: Dict = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    # CLI overrides (only override if explicitly passed)
    overrides = {
        "model_name": args.model_name,
        "prelude_layers": args.prelude_layers,
        "coda_layers": args.coda_layers,
        "gate_type": args.gate_type,
        "k_train": args.k_train,
        "teacher_kl_weight": args.teacher_kl_weight,
        "bptt_detach_steps": args.bptt_detach_steps,
        "max_seq_len": args.max_seq_len,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "epochs": args.epochs,
        "lr": args.lr,
        "gate_lr": args.gate_lr,
        "max_train_samples": args.max_train_samples,
        "seed": args.seed,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v

    if getattr(args, "no_step_embed", False):
        cfg["use_step_embed"] = False

    defaults = {
        "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "dataset_name": "openai/gsm8k",
        "dataset_config": "main",
        "prelude_layers": 6,
        "coda_layers": 6,
        "gate_type": "selective",
        "use_step_embed": True,
        "max_steps": 16,
        "k_train": 4,
        "deep_supervision_weighting": "linear",
        "teacher_kl_weight": 0.1,
        "bptt_detach_steps": 0,
        "max_seq_len": 512,
        "batch_size": 4,
        "grad_accum_steps": 8,
        "epochs": 3,
        "lr": 3e-5,
        "gate_lr": 3e-4,
        "weight_decay": 0.01,
        "warmup_ratio": 0.05,
        "max_train_samples": None,
        "seed": 42,
    }
    for k, v in defaults.items():
        cfg.setdefault(k, v)
    return cfg


def train(args: argparse.Namespace) -> None:
    cfg = load_config(args)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    print(f"[Train] Device: {device} | Dtype: {dtype} | Model: {cfg['model_name']}")
    print(f"[Train] Split: prelude={cfg['prelude_layers']}, coda={cfg['coda_layers']}, K_train={cfg['k_train']}")

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        cfg["model_name"],
        torch_dtype=dtype,
    ).to(device)
    base_model.config.use_cache = False

    loop_cfg = LoopConfig(
        base_model_name=cfg["model_name"],
        prelude_layers=cfg["prelude_layers"],
        coda_layers=cfg["coda_layers"],
        gate_type=cfg["gate_type"],
        use_step_embed=cfg["use_step_embed"],
        max_steps=cfg["max_steps"],
    )
    model = LoopedCausalLM(base_model, loop_cfg).to(device)

    teacher_model = None
    if cfg["teacher_kl_weight"] > 0:
        print(f"[Train] Loading frozen teacher for KL regularization (weight={cfg['teacher_kl_weight']})")
        teacher_model = AutoModelForCausalLM.from_pretrained(
            cfg["model_name"],
            torch_dtype=dtype,
        ).to(device)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)

    dataset = GSM8KTrainDataset(
        tokenizer=tokenizer,
        split="train",
        max_seq_len=cfg["max_seq_len"],
        max_samples=cfg["max_train_samples"],
        dataset_name=cfg["dataset_name"],
        dataset_config=cfg["dataset_config"],
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=partial(collate_padded, pad_token_id=tokenizer.pad_token_id),
    )
    print(f"[Train] Loaded {len(dataset)} GSM8K training examples.")

    # Separate param groups: backbone vs. newly added gate/step_embeddings
    new_param_ids = {id(p) for p in model.gate.parameters()}
    if model.step_embeddings is not None:
        new_param_ids |= {id(p) for p in model.step_embeddings.parameters()}

    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in new_param_ids]
    new_params = [p for p in model.parameters() if p.requires_grad and id(p) in new_param_ids]

    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": cfg["lr"]},
            {"params": new_params, "lr": cfg["gate_lr"]},
        ],
        weight_decay=cfg["weight_decay"],
    )

    total_opt_steps = max(
        1, math.ceil(len(loader) / cfg["grad_accum_steps"]) * cfg["epochs"]
    )
    warmup_steps = int(total_opt_steps * cfg["warmup_ratio"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps
    )

    step_weights = get_step_weights(cfg["k_train"], cfg["deep_supervision_weighting"])
    print(f"[Train] Step weights (K={cfg['k_train']}): {[round(w, 3) for w in step_weights]}")

    history = []
    global_step = 0
    start_time = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        running_step_losses = [0.0] * cfg["k_train"]
        num_batches = 0

        pbar = tqdm(loader, desc=f"Epoch {epoch}/{cfg['epochs']}")
        for batch_idx, batch in enumerate(pbar, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            out = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                num_loops=cfg["k_train"],
                return_all_steps=True,
                bptt_detach_steps=cfg["bptt_detach_steps"],
            )
            all_logits = out["all_logits"]

            ce_loss = torch.tensor(0.0, device=device)
            for t_idx, (w_t, logits_t) in enumerate(zip(step_weights, all_logits)):
                loss_t = compute_shifted_ce(logits_t, labels)
                ce_loss = ce_loss + w_t * loss_t
                running_step_losses[t_idx] += loss_t.item()

            total_loss = ce_loss
            if teacher_model is not None:
                with torch.no_grad():
                    teacher_logits = teacher_model(
                        input_ids=input_ids, attention_mask=attention_mask
                    ).logits
                # Regularize step 1 (and final step) against teacher to preserve fluency
                kl_loss = compute_teacher_kl(all_logits[0], teacher_logits, labels)
                total_loss = total_loss + cfg["teacher_kl_weight"] * kl_loss

            (total_loss / cfg["grad_accum_steps"]).backward()
            running_loss += total_loss.item()
            num_batches += 1

            if batch_idx % cfg["grad_accum_steps"] == 0 or batch_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                pbar.set_postfix(
                    loss=f"{running_loss / num_batches:.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )

        epoch_record = {
            "epoch": epoch,
            "avg_loss": running_loss / max(1, num_batches),
            "per_step_ce": [s / max(1, num_batches) for s in running_step_losses],
            "elapsed_sec": round(time.time() - start_time, 1),
        }
        history.append(epoch_record)
        print(
            f"[Epoch {epoch}] avg_loss={epoch_record['avg_loss']:.4f} | "
            f"per_step_ce={[round(x, 4) for x in epoch_record['per_step_ce']]}"
        )

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    with open(os.path.join(args.output_dir, "train_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "history": history}, f, indent=2)

    print(f"[Train] Saved looped checkpoint and metrics to {args.output_dir}")

    if args.hub_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.hub_repo, exist_ok=True)
        api.upload_folder(folder_path=args.output_dir, repo_id=args.hub_repo)
        print(f"[Train] Pushed checkpoint to https://huggingface.co/{args.hub_repo}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Uptrain a pretrained LLM into a Looped Transformer.")
    parser.add_argument("--config", type=str, default="configs/qwen25_05b_gsm8k.json")
    parser.add_argument("--output-dir", type=str, default="checkpoints/qwen25_05b_looped")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--prelude-layers", type=int, default=None)
    parser.add_argument("--coda-layers", type=int, default=None)
    parser.add_argument("--gate-type", type=str, default=None, choices=["none", "scalar", "selective"])
    parser.add_argument("--no-step-embed", action="store_true", help="Disable step embeddings (pure SFT control).")
    parser.add_argument("--k-train", type=int, default=None)
    parser.add_argument("--teacher-kl-weight", type=float, default=None)
    parser.add_argument("--bptt-detach-steps", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--gate-lr", type=float, default=None)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--hub-repo", type=str, default=None, help="Optional HF Hub repo to upload checkpoint.")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
