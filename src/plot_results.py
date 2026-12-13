"""Plot Before (Zero-Shot Naive Loop) vs. After (Uptrained Looped Qwen) scaling curves."""

from __future__ import annotations

import argparse
import json
import os

import matplotlib.pyplot as plt


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main(args: argparse.Namespace) -> None:
    zs = load_json(args.zeroshot_json) if args.zeroshot_json and os.path.exists(args.zeroshot_json) else None
    tr = load_json(args.trained_json) if args.trained_json and os.path.exists(args.trained_json) else None

    if zs is None and tr is None:
        raise FileNotFoundError("Provide at least one existing JSON file (--zeroshot-json or --trained-json).")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # Panel 1: GSM8K Accuracy vs K
    ax = axes[0]
    if zs and zs.get("generation_by_k"):
        ks = [int(k) for k in zs["generation_by_k"]]
        accs = [zs["generation_by_k"][str(k)]["accuracy"] * 100 for k in ks]
        ax.plot(ks, accs, marker="o", linestyle="--", color="#c62828", label="Zero-Shot Naive Loop")
    if tr and tr.get("generation_by_k"):
        ks = [int(k) for k in tr["generation_by_k"]]
        accs = [tr["generation_by_k"][str(k)]["accuracy"] * 100 for k in ks]
        ax.plot(ks, accs, marker="s", linewidth=2.2, color="#1565c0", label="Uptrained Looped Qwen")
    if args.k_train:
        ax.axvline(args.k_train, color="gray", linestyle=":", label=f"K_train={args.k_train}")
    ax.set_title("GSM8K Accuracy vs. Loop Depth K")
    ax.set_xlabel("Loop Depth K")
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel 2: Answer Perplexity vs K (log scale if it blows up)
    ax = axes[1]
    if zs and zs.get("ppl_by_k"):
        ks = [int(k) for k in zs["ppl_by_k"]]
        ppls = [zs["ppl_by_k"][str(k)] for k in ks]
        ax.plot(ks, ppls, marker="o", linestyle="--", color="#c62828", label="Zero-Shot Naive Loop")
    if tr and tr.get("ppl_by_k"):
        ks = [int(k) for k in tr["ppl_by_k"]]
        ppls = [tr["ppl_by_k"][str(k)] for k in ks]
        ax.plot(ks, ppls, marker="s", linewidth=2.2, color="#1565c0", label="Uptrained Looped Qwen")
    if args.k_train:
        ax.axvline(args.k_train, color="gray", linestyle=":")
    ax.set_yscale("log")
    ax.set_title("Answer Perplexity vs. Loop Depth K")
    ax.set_xlabel("Loop Depth K")
    ax.set_ylabel("Perplexity (log scale)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # Panel 3: Hidden-State Cosine Similarity to h0 (Drift Check)
    ax = axes[2]
    if zs and zs.get("diagnostics"):
        steps = [d["step"] for d in zs["diagnostics"]]
        cos = [d["cos_sim_to_h0"] for d in zs["diagnostics"]]
        ax.plot(steps, cos, marker="o", linestyle="--", color="#c62828", label="Zero-Shot (Drift)")
    if tr and tr.get("diagnostics"):
        steps = [d["step"] for d in tr["diagnostics"]]
        cos = [d["cos_sim_to_h0"] for d in tr["diagnostics"]]
        ax.plot(steps, cos, marker="s", linewidth=2.2, color="#1565c0", label="Uptrained (Gated)")
    ax.set_title("Hidden-State Stability (Cosine Sim to h₀)")
    ax.set_xlabel("Loop Step t")
    ax.set_ylabel("cos(h_t, h_0)")
    ax.grid(True, alpha=0.3)
    ax.legend()

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.output_png) or ".", exist_ok=True)
    plt.savefig(args.output_png, dpi=180)
    print(f"[Plot] Saved figure to {args.output_png}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot looped transformer scaling results.")
    parser.add_argument("--zeroshot-json", type=str, default="results/phase1_zeroshot.json")
    parser.add_argument("--trained-json", type=str, default="results/phase3_trained.json")
    parser.add_argument("--k-train", type=int, default=4)
    parser.add_argument("--output-png", type=str, default="results/scaling_comparison.png")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
