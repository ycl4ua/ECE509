"""Generate the control-grid -> warping-field diagram for the seminar slides.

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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from wanet_repro.warp import make_warp_field  # noqa: E402

OUT = ROOT / "slides" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

NAVY = "#1F3A5F"
ACCENT = "#C44E52"
GRAY = "#666666"
LIGHT = "#CCCCCC"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "mathtext.fontset": "dejavusans",
    }
)


def load_cifar_image(index=8877):
    from torchvision.datasets import CIFAR10

    dataset = CIFAR10(root=str(ROOT / "data"), train=False, download=False)
    image, _ = dataset[index]
    return np.asarray(image).astype(np.float32) / 255.0


def main():
    k, size, s = 4, 32, 0.5
    generator = torch.Generator().manual_seed(0)
    control_raw = torch.rand(1, 2, k, k, generator=generator) * 2.0 - 1.0
    control = control_raw[0].numpy()  # (2, k, k), uniform in [-1, 1]

    field = make_warp_field(k, size, seed=0)[0].numpy()  # (H, W, 2), x/y displacement
    # grid_sample's normalized displacement s*M/H moves a pixel by s*M/2 pixels.
    disp_px = s * field / 2.0

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.25), gridspec_kw={"wspace": 0.14})

    # (a) sparse control grid -------------------------------------------------
    ax = axes[0]
    pos = np.linspace(0.0, 1.0, k)
    gx, gy = np.meshgrid(pos, pos)
    ux, uy = control[0], control[1]
    scale = 0.11
    for value in pos:
        ax.axvline(value, color=LIGHT, linewidth=0.8, zorder=0)
        ax.axhline(value, color=LIGHT, linewidth=0.8, zorder=0)
    ax.quiver(
        gx,
        gy,
        ux * scale,
        uy * scale,
        angles="xy",
        scale_units="xy",
        scale=1,
        color=NAVY,
        width=0.012,
        headwidth=4.0,
        headlength=5.0,
        zorder=2,
    )
    ax.scatter(gx, gy, s=14, color=NAVY, zorder=3)
    ax.set_xlim(-0.16, 1.16)
    ax.set_ylim(-0.16, 1.16)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("1. Sample a $k\\times k$ control grid", fontsize=11, color=NAVY, pad=6)
    ax.text(
        0.5,
        -0.10,
        r"$P \sim \mathcal{U}[-1,1]^{k\times k\times 2}$",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=GRAY,
    )

    # (b) dense field after normalization and bicubic upsampling --------------
    ax = axes[1]
    magnitude = np.linalg.norm(field, axis=-1)
    ax.imshow(magnitude, cmap="Blues", origin="upper", extent=[0, size, size, 0])
    step = 4
    rows, cols = np.mgrid[step // 2 : size : step, step // 2 : size : step]
    ax.quiver(
        cols + 0.5,
        rows + 0.5,
        field[rows, cols, 0],
        field[rows, cols, 1],
        angles="xy",
        scale_units="xy",
        scale=1,
        color=NAVY,
        width=0.006,
        headwidth=3.5,
        headlength=4.5,
    )
    ax.set_xlim(0, size)
    ax.set_ylim(size, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("2. Normalize and upsample: field $M$", fontsize=11, color=NAVY, pad=6)
    ax.text(
        0.5,
        -0.10,
        r"$M = \uparrow\left(P / \mathrm{mean}|P|\right)$",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=GRAY,
    )

    # (c) sampling positions on a zoomed image patch --------------------------
    ax = axes[2]
    image = load_cifar_image()
    top, left, patch = 8, 8, 16
    crop = image[top : top + patch, left : left + patch]
    ax.imshow(crop, extent=[0, patch, patch, 0], interpolation="nearest")
    for value in range(patch + 1):
        ax.axvline(value, color="white", linewidth=0.5, alpha=0.35)
        ax.axhline(value, color="white", linewidth=0.5, alpha=0.35)

    rows, cols = np.mgrid[0:patch:2, 0:patch:2]
    xs = cols + 0.5
    ys = rows + 0.5
    dx = disp_px[top + rows, left + cols, 0]
    dy = disp_px[top + rows, left + cols, 1]
    ax.scatter(xs, ys, s=8, color="white", edgecolor=GRAY, linewidth=0.4, zorder=3)
    ax.quiver(
        xs,
        ys,
        dx,
        dy,
        angles="xy",
        scale_units="xy",
        scale=1,
        color=ACCENT,
        width=0.014,
        headwidth=4.0,
        headlength=5.0,
        zorder=4,
    )
    ax.set_xlim(0, patch)
    ax.set_ylim(patch, 0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("3. Warp: read at the shifted position", fontsize=11, color=NAVY, pad=6)
    ax.text(
        0.5,
        -0.10,
        r"$B(x)[p] = x\left(p + s\,M(p)/H\right)$",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        color=GRAY,
    )

    fig.savefig(OUT / "warp_field_diagram.png", dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Wrote", OUT / "warp_field_diagram.png")


if __name__ == "__main__":
    main()
