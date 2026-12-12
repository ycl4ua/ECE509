"""Draw the threat-model figure for the report."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "threat_model.png"

NAVY = "#1F3A5F"
BOX = "#EAF0F6"
BORDER = "#8FA8BF"
GRAY = "#555555"

plt.rcParams.update({"font.family": "DejaVu Sans"})


def box(ax, x, y, w, h, title, body):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.012",
        facecolor=BOX,
        edgecolor=BORDER,
        linewidth=1.0,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h - 0.055, title, ha="center", va="top", fontsize=8.2, fontweight="bold", color=NAVY)
    ax.text(x + w / 2, y + h / 2 - 0.045, body, ha="center", va="center", fontsize=7.0, color="#1A1A1A", linespacing=1.25)


def arrow(ax, x1, y1, x2, y2):
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=11,
            linewidth=1.2,
            color=GRAY,
            zorder=3,
        )
    )


def main():
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    box(ax, 0.015, 0.40, 0.205, 0.42, "Attacker", "training supply chain\n\ncontrols data + training\nchooses M and target ŷ")
    box(ax, 0.275, 0.40, 0.255, 0.42, "Training", "clean (x, y)\npoisoned (B(x), ŷ)\nnoise-mode (W(x, M+ε), y)")
    box(ax, 0.585, 0.49, 0.125, 0.23, "Weights", "backdoored\nmodel")

    # Trust boundary.
    ax.plot([0.745, 0.745], [0.24, 0.93], color=GRAY, linestyle=(0, (4, 3)), linewidth=1.0, zorder=1)
    ax.text(0.745, 0.955, "trust boundary", ha="center", va="bottom", fontsize=6.8, color=GRAY)

    box(ax, 0.775, 0.28, 0.21, 0.58, "Victim", "deployment + inference\n\nclean x → f(x) = y\ntriggered B(x) → f(B(x)) = ŷ\n\nvalidates clean inputs only")

    arrow(ax, 0.220, 0.61, 0.273, 0.61)
    arrow(ax, 0.530, 0.61, 0.583, 0.61)
    arrow(ax, 0.710, 0.61, 0.773, 0.61)

    ax.text(
        0.5,
        0.12,
        "Assets: model integrity, clean utility, and the privacy of the victim's validation set.",
        ha="center",
        va="center",
        fontsize=6.8,
        color=GRAY,
    )
    ax.text(
        0.5,
        0.035,
        "Adversary goal: high ASR while clean accuracy stays near a benign baseline; the trigger is applied digitally at inference.",
        ha="center",
        va="center",
        fontsize=6.8,
        color=GRAY,
    )

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
