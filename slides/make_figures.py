"""Generate the three figures used in the 12-minute presentation."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(OUT, exist_ok=True)

PRIMARY = "#1F4E79"
ACCENT = "#C44E52"
GRAY = "#7F7F7F"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def neural_cleanse_bars():
    labels = ["Official\nMNIST", "Official\nCIFAR-10", "Ours\nCIFAR-10", "No-noise\nCIFAR-10"]
    values = [1.99, 0.89, 2.40, 5.14]
    colors = [PRIMARY, PRIMARY, ACCENT, ACCENT]
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    bars = ax.bar(labels, values, color=colors, width=0.62)
    ax.axhline(2.0, color="#333333", linestyle="--", linewidth=1.0)
    ax.text(3.42, 2.12, "threshold = 2", ha="right", va="bottom", fontsize=8, color="#333333")
    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.12,
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylabel("Anomaly Index (lower = stealthier)")
    ax.set_ylim(0, 6.1)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "nc_bars.png"), dpi=220)
    plt.close(fig)


def budget_curves():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))

    rho = [0.10, 0.05, 0.02, 0.01]
    asr_rho = [99.53, 98.56, 96.23, 84.57]
    axes[0].plot(rho, asr_rho, "o-", color=PRIMARY, linewidth=2, markersize=5)
    axes[0].set_xscale("log")
    axes[0].invert_xaxis()
    axes[0].set_xlabel(r"poisoning rate $\rho_a$")
    axes[0].set_ylabel("ASR (%)")
    axes[0].set_ylim(75, 102)
    axes[0].grid(alpha=0.3)
    for x, y in zip(rho, asr_rho):
        axes[0].annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

    s = [0.50, 0.35, 0.25]
    asr_s = [99.53, 97.53, 85.45]
    axes[1].plot(s, asr_s, "s-", color=ACCENT, linewidth=2, markersize=5)
    axes[1].invert_xaxis()
    axes[1].set_xlabel("warp strength $s$")
    axes[1].set_ylabel("ASR (%)")
    axes[1].set_ylim(75, 102)
    axes[1].grid(alpha=0.3)
    for x, y in zip(s, asr_s):
        axes[1].annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "v2_budget.png"), dpi=220)
    plt.close(fig)


def realworld_bars():
    conditions = ["Identity", "Screenshot", "JPEG-75", "JPEG-50", "Blur"]
    cifar = [99.48, 60.94, 21.22, 14.98, 100.00]
    gtsrb = [98.94, 29.18, 6.68, 4.80, 99.98]
    x = np.arange(len(conditions))
    width = 0.36

    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    bars1 = ax.bar(x - width / 2, cifar, width, label="CIFAR-10", color=PRIMARY)
    bars2 = ax.bar(x + width / 2, gtsrb, width, label="GTSRB", color=ACCENT)
    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + 1.5,
                f"{height:.1f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(conditions)
    ax.set_ylabel("ASR (%)")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "realworld_asr.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    neural_cleanse_bars()
    budget_curves()
    realworld_bars()
    print("Wrote figures to", OUT)
