"""Regenerate the report/slide defense figures from the official defense outputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
OFFICIAL = ROOT / "third_party" / "wanet_official" / "defenses"

PRIMARY = "#1F4E79"
ACCENT = "#C44E52"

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


def strip_figure() -> None:
    path = OFFICIAL / "STRIP" / "_strip_results" / "cifar10" / "all2one" / "cifar10_all2one_output.txt"
    if not path.exists():
        print("STRIP CIFAR results not ready; skipped.")
        return
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    backdoor = np.array([float(x) for x in lines[0].split()])
    clean = np.array([float(x) for x in lines[1].split()])

    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    bins = np.linspace(
        min(clean.min(), backdoor.min()) - 0.05,
        max(clean.max(), backdoor.max()) + 0.05,
        30,
    )
    ax.hist(clean, bins=bins, density=True, alpha=0.55, color="#7FA8D0", label="Clean")
    ax.hist(backdoor, bins=bins, density=True, alpha=0.55, color=ACCENT, label="Backdoor")
    ax.set_xlabel("STRIP entropy")
    ax.set_ylabel("Density")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "strip_cifar10.png", dpi=220)
    plt.close(fig)
    print("Wrote", FIG / "strip_cifar10.png")


def fine_pruning_figure() -> None:
    path = OFFICIAL / "fine_pruning" / "cifar10_results.txt"
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) == 3:
                rows.append(tuple(float(x) for x in parts))
    if not rows:
        print("Fine-Pruning CIFAR results not ready; skipped.")
        return

    rows = np.array(rows)
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(rows[:, 0], rows[:, 1], color=PRIMARY, marker=".", markersize=2, label="Clean")
    ax.plot(rows[:, 0], rows[:, 2], color=ACCENT, marker=".", markersize=2, label="Attack (ASR)")
    ax.set_xlabel("Filters pruned")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "fine_pruning_cifar10.png", dpi=220)
    plt.close(fig)
    print("Wrote", FIG / "fine_pruning_cifar10.png")


if __name__ == "__main__":
    strip_figure()
    fine_pruning_figure()
