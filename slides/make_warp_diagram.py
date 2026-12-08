"""Generate the control-grid -> warping-field schematic for the seminar slides.

Run with the GPU environment, which has torch and torchvision:

    C:\\workplace\\_gpu_env\\Scripts\\python.exe slides\\make_warp_diagram.py
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wanet_repro.warp import make_warp_field  # noqa: E402

OUT = ROOT / "slides" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#4E81BD"
LINE = "#C9D3E3"
ARROW = "#7F7F7F"
TEXT = "#1A1A1A"
GRAY = "#666666"
CARD = "#E4E7EB"

plt.rcParams.update({"font.family": "DejaVu Sans"})


def draw_sticks(ax, xs, ys, us, vs, scale, lw=2.4, dot=55):
    """Draw a dot at each grid point and a short stick along its displacement."""
    for x, y, u, v in zip(xs.ravel(), ys.ravel(), us.ravel(), vs.ravel()):
        ax.plot(
            [x, x + u * scale],
            [y, y + v * scale],
            color=BLUE,
            linewidth=lw,
            solid_capstyle="round",
            zorder=2,
        )
        ax.scatter([x], [y], s=dot, color=BLUE, edgecolors="none", zorder=3)


def main():
    k, size = 4, 32
    generator = torch.Generator().manual_seed(0)
    control = torch.rand(1, 2, k, k, generator=generator) * 2.0 - 1.0
    control = control[0].numpy()  # (2, k, k), x/y displacement in [-1, 1]
    field = make_warp_field(k, size, seed=0)[0].numpy()  # (H, W, 2)

    fig = plt.figure(figsize=(11.6, 3.35), facecolor="white")
    card = FancyBboxPatch(
        (0.006, 0.012),
        0.988,
        0.976,
        boxstyle="round,pad=0.004,rounding_size=0.02",
        transform=fig.transFigure,
        facecolor="white",
        edgecolor=CARD,
        linewidth=1.2,
        zorder=-1,
    )
    fig.patches.append(card)

    # Left: sparse control grid.
    ax = fig.add_axes([0.055, 0.28, 0.30, 0.58])
    pos = np.linspace(0.0, 1.0, k)
    for value in pos:
        ax.plot([value, value], [0, 1], color=LINE, linewidth=1.6, solid_capstyle="round", zorder=1)
        ax.plot([0, 1], [value, value], color=LINE, linewidth=1.6, solid_capstyle="round", zorder=1)
    gx, gy = np.meshgrid(pos, pos)
    draw_sticks(ax, gx, gy, control[0], control[1], scale=0.085, lw=2.2, dot=45)
    ax.set_xlim(-0.12, 1.12)
    ax.set_ylim(1.12, -0.12)
    ax.set_aspect("equal")
    ax.axis("off")

    # Middle: interpolation arrow.
    ax = fig.add_axes([0.385, 0.28, 0.21, 0.58])
    ax.axis("off")
    ax.add_patch(
        FancyArrowPatch(
            (0.04, 0.44),
            (0.96, 0.44),
            transform=ax.transAxes,
            arrowstyle="-|>",
            mutation_scale=32,
            linewidth=2.8,
            color=ARROW,
        )
    )
    ax.text(0.5, 0.55, "interpolate", transform=ax.transAxes, ha="center", va="bottom", fontsize=15, color=TEXT)

    # Right: dense warping field.
    ax = fig.add_axes([0.625, 0.28, 0.30, 0.58])
    n = 16
    idx = np.linspace(0, size - 1, n).round().astype(int)
    sub = field[np.ix_(idx, idx)]
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n))
    draw_sticks(ax, gx, gy, sub[..., 0], sub[..., 1], scale=0.09 / np.abs(sub).max(), lw=2.0, dot=18)
    ax.set_xlim(-0.08, 1.08)
    ax.set_ylim(1.08, -0.08)
    ax.set_aspect("equal")
    ax.axis("off")

    # Labels and caption.
    fig.text(0.205, 0.235, "Sparse control grid", ha="center", va="top", fontsize=15.5, color=TEXT)
    fig.text(0.205, 0.172, "k × k × 2", ha="center", va="top", fontsize=14, color=TEXT)
    fig.text(0.775, 0.235, "Dense warping field", ha="center", va="top", fontsize=15.5, color=TEXT)
    fig.text(0.775, 0.172, "H × W × 2", ha="center", va="top", fontsize=14, color=TEXT)
    fig.text(
        0.5,
        0.045,
        "Coarse control points set the global deformation; the dense field gives each pixel its local shift.",
        ha="center",
        va="center",
        fontsize=10.5,
        color=GRAY,
    )

    fig.savefig(OUT / "warp_field_diagram.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", OUT / "warp_field_diagram.png")


if __name__ == "__main__":
    main()
