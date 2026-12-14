"""Plot head-to-head Pointer Chasing comparison: Zero-CoT Looped Qwen vs. Plain SFT & Qwen 0.5B/1.5B/3B (Zero-CoT & CoT)."""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt
import numpy as np


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    os.makedirs("assets", exist_ok=True)
    loop_data = load_json("results_v2b/results/pointer_eval.json")
    base_data = load_json("results_pointer_baselines/results/pointer_baselines.json")["results"]

    hops_seen = [1, 2, 4, 6]
    hops_all = [1, 2, 4, 6, 8, 10]

    def get_loop(k: int, hops):
        d = loop_data["results_by_k"][str(k)]["accuracy_by_problem_steps"]
        return [d[str(h)] * 100 for h in hops]

    def get_base(key: str, hops):
        d = base_data[key]["accuracy_by_hops"]
        return [d[str(h)] * 100 for h in hops]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    # --- Panel A: Pure Zero-CoT Comparison (Seen Horizons 1..6 hops, 1-token output) ---
    ax = axes[0]
    x = np.arange(len(hops_seen))
    width = 0.145
    series = [
        ("Base 0.5B (Zero-CoT)", get_base("qwen2_5_0_5b_instruct_zerocot", hops_seen), "#bdbdbd"),
        ("Base 3B (Zero-CoT, 6x)", get_base("qwen2_5_3b_instruct_zerocot", hops_seen), "#90a4ae"),
        ("Matched Plain SFT 0.5B (K=1)", get_base("plain_sft_0.5b_k1_zerocot", hops_seen), "#e65100"),
        ("Looped 0.5B @ K=1 (24L)", get_loop(1, hops_seen), "#42a5f5"),
        ("Looped 0.5B @ K=6 (84L)", get_loop(6, hops_seen), "#0d47a1"),
    ]

    offsets = np.linspace(-2 * width, 2 * width, len(series))
    for (label, vals, color), off in zip(series, offsets):
        bars = ax.bar(x + off, vals, width=width, label=label, color=color, edgecolor="white", linewidth=0.6)
        if "K=6" in label or "Plain SFT" in label:
            for bar, v in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    v + 1.8,
                    f"{v:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#0d47a1" if "K=6" in label else "#bf360c",
                )

    ax.axhline(100 / 12, color="#757575", linestyle=":", linewidth=1.3, label="Random Chance (8.3%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h} hop{'s' if h > 1 else ''}" for h in hops_seen], fontsize=10)
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_ylim(0, 134)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("A. Zero-CoT Arena (1 Output Token, Seen Hops 1–6)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, framealpha=0.95)

    # --- Panel B: Zero-CoT Looped 0.5B vs. Explicit CoT (~48 tokens) Across All 1..10 Hops ---
    ax = axes[1]
    ax.plot(hops_all, get_loop(6, hops_all), marker="s", markersize=7.5, linewidth=2.8, color="#0d47a1", label="Looped 0.5B Zero-CoT (K=6, 2 tok)")
    ax.plot(hops_all, get_base("qwen2_5_0_5b_instruct_cot", hops_all), marker="o", markersize=6, linewidth=2.0, linestyle="--", color="#e65100", label="Base 0.5B + CoT (47 tok)")
    ax.plot(hops_all, get_base("qwen2_5_1_5b_instruct_cot", hops_all), marker="^", markersize=6, linewidth=2.0, linestyle="-.", color="#2e7d32", label="Base 1.5B + CoT (3x, 48 tok)")
    ax.plot(hops_all, get_base("qwen2_5_3b_instruct_cot", hops_all), marker="D", markersize=5.5, linewidth=2.0, linestyle=":", color="#6a1b9a", label="Base 3B + CoT (6x, 49 tok)")

    ax.axvline(6, color="#757575", linestyle="--", alpha=0.55)
    ax.text(7.3, 62, "OOD Horizon\n(unseen in training)", fontsize=8.4, color="#555555", style="italic", ha="left")

    # Annotate key points on Looped K=6 curve
    l6 = get_loop(6, hops_all)
    ax.annotate(f"{l6[2]:.0f}%", (4, l6[2]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#0d47a1")
    ax.annotate(f"{l6[3]:.0f}%", (6, l6[3]), textcoords="offset points", xytext=(-20, -4), ha="center", fontsize=8.5, fontweight="bold", color="#0d47a1")

    ax.set_xticks(hops_all)
    ax.set_xticklabels([f"{h}" for h in hops_all])
    ax.set_xlabel("Sequential Pointer Hops")
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_xlim(0.5, 10.6)
    ax.set_ylim(-5, 134)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title("B. Zero-CoT Looped 0.5B vs. Explicit Chain-of-Thought", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper center", ncol=2, fontsize=8.0, framealpha=0.95)

    plt.suptitle("Multi-Hop Pointer Chasing (n=600): Zero-CoT Looped Qwen 0.5B vs. Baselines", fontsize=12.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path = "assets/pointer_baselines_comparison.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"[Plot] Saved {out_path}")


if __name__ == "__main__":
    main()
