"""Generate the final 3-way comparison figure (Pretrained Base vs. Plain SFT vs. Looped Qwen)."""

from __future__ import annotations

import json
import os

import matplotlib.pyplot as plt


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    os.makedirs("assets", exist_ok=True)

    gsm8k_loop = load_json("results/full_gsm8k_1319.json")
    svamp_loop = load_json("results/ood_svamp.json")
    gsm8k_sft = load_json("results_sft/results/sft_control_full_gsm8k_1319.json")
    svamp_sft = load_json("results_sft/results/sft_control_ood_svamp.json")
    p1 = load_json("results/phase1_zeroshot.json")
    p3 = load_json("results/phase3_trained.json")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))

    # --- Panel 1: Full GSM8K (all 1,319 test problems) ---
    ax = axes[0]
    base_gsm = gsm8k_loop["base_k1"]["accuracy"] * 100
    sft_gsm = gsm8k_sft["looped_by_k"]["1"]["accuracy"] * 100
    ks_gsm = sorted(int(k) for k in gsm8k_loop["looped_by_k"])
    accs_gsm = [gsm8k_loop["looped_by_k"][str(k)]["accuracy"] * 100 for k in ks_gsm]

    ax.axhline(base_gsm, color="#757575", linestyle=":", linewidth=1.8, label=f"Pretrained Base ({base_gsm:.2f}%)")
    ax.axhline(sft_gsm, color="#e65100", linestyle="--", linewidth=2.0, label=f"Plain SFT Control ({sft_gsm:.2f}%)")
    ax.plot(ks_gsm, accs_gsm, marker="s", markersize=7, linewidth=2.5, color="#1565c0", label="Looped Qwen (Selective Gate)")
    ax.axvline(4, color="#9e9e9e", linestyle="-.", alpha=0.6, label="K_train = 4")
    for k, acc in zip(ks_gsm, accs_gsm):
        ax.annotate(f"{acc:.2f}%", (k, acc), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#0d47a1")
    ax.set_title("In-Distribution: Full GSM8K (n=1,319)", fontweight="bold")
    ax.set_xlabel("Test-Time Loop Depth K")
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_xlim(0.5, 6.6)
    ax.set_ylim(25.5, 42.0)
    ax.set_xticks(ks_gsm)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.3, framealpha=0.95)

    # --- Panel 2: OOD SVAMP (all 300 test problems) ---
    ax = axes[1]
    base_sv = svamp_loop["base_k1"]["accuracy"] * 100
    sft_sv = svamp_sft["looped_by_k"]["1"]["accuracy"] * 100
    ks_sv = sorted(int(k) for k in svamp_loop["looped_by_k"])
    accs_sv = [svamp_loop["looped_by_k"][str(k)]["accuracy"] * 100 for k in ks_sv]

    ax.axhline(base_sv, color="#757575", linestyle=":", linewidth=1.8, label=f"Pretrained Base ({base_sv:.1f}%)")
    ax.axhline(sft_sv, color="#e65100", linestyle="--", linewidth=2.0, label=f"Plain SFT Control ({sft_sv:.1f}%)")
    ax.plot(ks_sv, accs_sv, marker="s", markersize=7, linewidth=2.5, color="#2e7d32", label="Looped Qwen (Selective Gate)")
    ax.axvline(4, color="#9e9e9e", linestyle="-.", alpha=0.6, label="K_train = 4")
    for k, acc in zip(ks_sv, accs_sv):
        ax.annotate(f"{acc:.1f}%", (k, acc), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.2, fontweight="bold", color="#1b5e20")
    ax.set_title("OOD Generalization: SVAMP (n=300)", fontweight="bold")
    ax.set_xlabel("Test-Time Loop Depth K")
    ax.set_ylabel("Exact-Match Accuracy (%)")
    ax.set_xlim(0.4, 8.7)
    ax.set_ylim(37.5, 58.5)
    ax.set_xticks(ks_sv)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.3, framealpha=0.95)

    # --- Panel 3: Hidden-State L2 Norm Stability (Fixed-Point Convergence) ---
    ax = axes[2]
    p1_steps = [d["step"] for d in p1["diagnostics"]]
    p1_norm = [d["l2_norm"] for d in p1["diagnostics"]]
    p3_steps = [d["step"] for d in p3["diagnostics"]]
    p3_norm = [d["l2_norm"] for d in p3["diagnostics"]]

    ax.plot(p1_steps, p1_norm, marker="o", linestyle="--", linewidth=2.2, color="#c62828", label="Zero-Shot Naive Loop (Diverges)")
    ax.plot(p3_steps, p3_norm, marker="s", linewidth=2.5, color="#1565c0", label="Uptrained Looped Qwen (Fixed-Point)")
    ax.axvline(4, color="#9e9e9e", linestyle="-.", alpha=0.6, label="K_train = 4")
    for idx, (s, n) in enumerate(zip(p1_steps, p1_norm)):
        offset = (10, -14) if idx == 0 else (-2, 8)
        ax.annotate(f"{n:.1f}", (s, n), textcoords="offset points", xytext=offset, ha="center", fontsize=8.3, fontweight="bold", color="#b71c1c")
    ax.annotate(f"{p3_norm[0]:.1f}", (p3_steps[0], p3_norm[0]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.3, fontweight="bold", color="#0d47a1")
    ax.annotate(f"{p3_norm[-1]:.1f}", (p3_steps[-1], p3_norm[-1]), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=8.3, fontweight="bold", color="#0d47a1")
    ax.set_title("Hidden-State L2 Norm Across Loop Steps", fontweight="bold")
    ax.set_xlabel("Loop Step t")
    ax.set_ylabel(r"Mean $\|h_t\|_2$")
    ax.set_xlim(0.5, 8.6)
    ax.set_ylim(30, 67)
    ax.set_xticks(p3_steps)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="center right", fontsize=8.3, framealpha=0.95)

    plt.suptitle("Retrofitting Qwen2.5-0.5B-Instruct into a Looped Transformer: Controlled Comparison", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_path = "assets/gsm8k_svamp_3way.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"[Plot] Saved {out_path}")


if __name__ == "__main__":
    main()
