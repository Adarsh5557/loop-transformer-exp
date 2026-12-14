"""Train Experiment v2: Latent-Only (No-CoT) Looped Qwen with Deep Supervision.

Forces the model to perform multi-step computation internally across K=1..K_train loops
without relying on verbose Chain-of-Thought tokens.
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

from src.data import collate_padded
from src.latent_data import LatentReasoningDataset
from src.model import LoopConfig, LoopedCausalLM
from src.train import compute_shifted_ce, set_seed


def get_progressive_weights(num_loops: int, mode: str) -> List[float]:
    if mode == "quadratic":
        raw = [float((i + 1) ** 2) for i in range(num_loops)]
    elif mode == "linear":
        raw = [float(i + 1) for i in range(num_loops)]
    elif mode == "uniform":
        raw = [1.0] * num_loops
    elif mode == "last_only":
        raw = [0.0] * (num_loops - 1) + [1.0]
    else:
        raise ValueError(f"Unknown weighting mode: {mode!r}")
    s = sum(raw)
    return [w / s for w in raw]


def load_config(args: argparse.Namespace) -> Dict:
    cfg: Dict = {}
    if args.config and os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = json.load(f)

    defaults = {
        "model_name": "Qwen/Qwen2.5-0.5B-Instruct",
        "task": "state_tracking",
        "train_step_counts": [2, 3, 4, 5, 6, 7, 8],
        "samples_per_step": 2500,
        "prelude_layers": 6,
        "coda_layers": 6,
        "gate_type": "selective",
        "use_step_embed": True,
        "max_steps": 16,
        "k_train": 6,
        "deep_supervision_weighting": "quadratic",
        "bptt_detach_steps": 0,
        "max_seq_len": 384,
        "batch_size": 4,
        "grad_accum_steps": 8,
        "epochs": 4,
        "lr": 5e-5,
        "gate_lr": 5e-4,
        "weight_decay": 0.01,
        "warmup_ratio": 0.05,
        "seed": 42,
    }
    for k, v in defaults.items():
        cfg.setdefault(k, v)

    for key in ["model_name", "task", "k_train", "epochs", "batch_size", "grad_accum_steps", "lr", "gate_lr", "gate_type"]:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    if getattr(args, "no_step_embed", False):
        cfg["use_step_embed"] = False
    return cfg


def train_latent(args: argparse.Namespace) -> None:
    cfg = load_config(args)
    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    print(
        f"[v2 Latent Train] Device={device} | Dtype={dtype} | Task={cfg['task']} | "
        f"Model={cfg['model_name']} | K_train={cfg['k_train']} ({cfg['deep_supervision_weighting']})"
    )

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"])
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(cfg["model_name"], dtype=dtype).to(device)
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

    dataset = LatentReasoningDataset(
        tokenizer=tokenizer,
        task=cfg["task"],
        split="train",
        step_counts=cfg["train_step_counts"],
        samples_per_step=cfg["samples_per_step"],
        max_seq_len=cfg["max_seq_len"],
        seed=cfg["seed"],
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg["batch_size"],
        shuffle=True,
        collate_fn=partial(collate_padded, pad_token_id=tokenizer.pad_token_id),
    )
    print(f"[v2 Latent Train] Loaded {len(dataset)} No-CoT training examples.")

    new_param_ids = {id(p) for p in model.gate.parameters()}
    if model.step_embeddings is not None:
        new_param_ids |= {id(p) for p in model.step_embeddings.parameters()}

    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in new_param_ids]
    new_params = [p for p in model.parameters() if p.requires_grad and id(p) in new_param_ids]

    param_groups = [{"params": backbone_params, "lr": cfg["lr"]}]
    if new_params:
        param_groups.append({"params": new_params, "lr": cfg["gate_lr"]})
    optimizer = torch.optim.AdamW(
        param_groups,
        weight_decay=cfg["weight_decay"],
    )

    total_opt_steps = max(1, math.ceil(len(loader) / cfg["grad_accum_steps"]) * cfg["epochs"])
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_opt_steps * cfg["warmup_ratio"]),
        num_training_steps=total_opt_steps,
    )

    step_weights = get_progressive_weights(cfg["k_train"], cfg["deep_supervision_weighting"])
    print(f"[v2 Latent Train] Step weights (K={cfg['k_train']}): {[round(w, 3) for w in step_weights]}")

    history = []
    start_time = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        optimizer.zero_grad()
        running_loss = 0.0
        running_step_ce = [0.0] * cfg["k_train"]
        num_batches = 0

        pbar = tqdm(loader, desc=f"v2 Epoch {epoch}/{cfg['epochs']}")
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

            total_loss = torch.tensor(0.0, device=device)
            for t_idx, (w_t, logits_t) in enumerate(zip(step_weights, out["all_logits"])):
                loss_t = compute_shifted_ce(logits_t, labels)
                total_loss = total_loss + w_t * loss_t
                running_step_ce[t_idx] += loss_t.item()

            (total_loss / cfg["grad_accum_steps"]).backward()
            running_loss += total_loss.item()
            num_batches += 1

            if batch_idx % cfg["grad_accum_steps"] == 0 or batch_idx == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                pbar.set_postfix(
                    loss=f"{running_loss / num_batches:.4f}",
                    lr=f"{scheduler.get_last_lr()[0]:.2e}",
                )

        per_step = [round(s / max(1, num_batches), 4) for s in running_step_ce]
        rec = {
            "epoch": epoch,
            "avg_loss": round(running_loss / max(1, num_batches), 4),
            "per_step_ce": per_step,
            "elapsed_sec": round(time.time() - start_time, 1),
        }
        history.append(rec)
        print(f"[v2 Epoch {epoch}] avg_loss={rec['avg_loss']:.4f} | per_step_ce={per_step}")

    os.makedirs(args.output_dir, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "train_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "history": history}, f, indent=2)
    print(f"[v2 Latent Train] Saved checkpoint to {args.output_dir}")

    if args.hub_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.hub_repo, exist_ok=True)
        api.upload_folder(folder_path=args.output_dir, repo_id=args.hub_repo)
        print(f"[v2 Latent Train] Pushed checkpoint to https://huggingface.co/{args.hub_repo}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment v2: Latent-only (No-CoT) Looped Qwen training.")
    p.add_argument("--config", type=str, default="configs/v2_latent_state.json")
    p.add_argument("--output-dir", type=str, default="checkpoints/qwen25_05b_latent_v2")
    p.add_argument("--model-name", type=str, default=None)
    p.add_argument("--task", type=str, default=None, choices=["state_tracking", "pointer_chasing", "gsm8k_direct"])
    p.add_argument("--k-train", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum-steps", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--gate-lr", type=float, default=None)
    p.add_argument("--gate-type", type=str, default=None, choices=["none", "scalar", "selective"])
    p.add_argument("--no-step-embed", action="store_true")
    p.add_argument("--hub-repo", type=str, default=None)
    return p.parse_args()


if __name__ == "__main__":
    train_latent(parse_args())
