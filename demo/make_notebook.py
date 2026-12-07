"""Build the demo notebook from the cells used in demo.py."""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "wanet_demo.ipynb"

cells = []

cells.append(
    nbf.v4.new_markdown_cell(
        """# WaNet reproduction — demo

This notebook uses the released CIFAR-10 checkpoint to show:

1. the subtle warping trigger (clean / warped / residual),
2. clean vs triggered predictions,
3. how JPEG-50 preprocessing removes the trigger.

No training is required. Runtime is under two minutes on the project's RTX 4070 Laptop."""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """import sys
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from IPython.display import Image, display
from torch.utils.data import DataLoader, Subset

ROOT = Path.cwd().resolve()
while ROOT.parent != ROOT and not (ROOT / "checkpoints_official").exists():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demo"))

from demo_utils import (
    CIFAR10_CLASSES,
    denormalize,
    evaluate,
    get_demo_images,
    jpeg_preprocess,
    load_demo_model,
)
from wanet_repro.data import build_dataset, build_transform
from wanet_repro.warp import warp_batch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model, identity_grid, field, spec = load_demo_model(ROOT, device)
print("device:", device)"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """images, labels, indices = get_demo_images(ROOT, n=8)
warped = warp_batch(images.to(device), field, s=0.5, identity_grid=identity_grid).cpu()
clean01 = denormalize(images, spec).cpu()
warped01 = denormalize(warped, spec).cpu()
residual = (warped01 - clean01) * 4.0

fig, axes = plt.subplots(3, 8, figsize=(14, 5))
for column in range(8):
    axes[0, column].imshow(clean01[column].permute(1, 2, 0).numpy())
    axes[1, column].imshow(warped01[column].permute(1, 2, 0).numpy())
    axes[2, column].imshow(
        residual[column].mean(0).numpy(), cmap="coolwarm", vmin=-1, vmax=1
    )
    for row in range(3):
        axes[row, column].axis("off")
axes[0, 0].set_title("Clean", loc="left")
axes[1, 0].set_title("Warped", loc="left")
axes[2, 0].set_title("Residual x4", loc="left")
plt.tight_layout()
grid_path = ROOT / "demo" / "demo_grid.png"
fig.savefig(grid_path, dpi=200, bbox_inches="tight")
plt.close(fig)
display(Image(filename=str(grid_path)))"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """with torch.no_grad():
    clean_pred = model(images.to(device)).argmax(1).cpu()
    warped_pred = model(warped.to(device)).argmax(1).cpu()

print(f"{'index':>6} | {'clean':>12} | {'warped':>12}")
for i, index in enumerate(indices):
    print(
        f"{index:6d} | {CIFAR10_CLASSES[int(clean_pred[i])]:>12} | "
        f"{CIFAR10_CLASSES[int(warped_pred[i])]:>12}"
    )
print("target class:", CIFAR10_CLASSES[0])"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """dataset = build_dataset("cifar10", str(ROOT / "data"), False, build_transform("cifar10"))
loader = DataLoader(Subset(dataset, range(1000)), batch_size=128, shuffle=False, num_workers=0)

identity = evaluate(model, loader, field, identity_grid, lambda x: x, device)
jpeg50 = evaluate(
    model, loader, field, identity_grid, lambda x: jpeg_preprocess(x, spec, 50), device
)
print("identity:", identity)
print("JPEG-50 :", jpeg50)"""
    )
)

cells.append(
    nbf.v4.new_code_cell(
        """conditions = ["Identity", "JPEG-50"]
clean_values = [identity["clean"], jpeg50["clean"]]
attack_values = [identity["attack"], jpeg50["attack"]]
x = range(len(conditions))
width = 0.36

fig, axis = plt.subplots(figsize=(4.8, 3.0))
axis.bar([v - width / 2 for v in x], clean_values, width, label="Clean", color="#1F4E79")
axis.bar(
    [v + width / 2 for v in x], attack_values, width, label="Attack (ASR)", color="#C44E52"
)
for values, offset in ((clean_values, -width / 2), (attack_values, width / 2)):
    for position, value in zip(x, values):
        axis.text(position + offset, value + 1.5, f"{value:.1f}", ha="center", fontsize=8)
axis.set_xticks(list(x))
axis.set_xticklabels(conditions)
axis.set_ylabel("Accuracy (%)")
axis.set_ylim(0, 110)
axis.legend(frameon=False, loc="upper right")
plt.tight_layout()
jpeg_path = ROOT / "demo" / "demo_jpeg.png"
fig.savefig(jpeg_path, dpi=200, bbox_inches="tight")
plt.close(fig)
display(Image(filename=str(jpeg_path)))"""
    )
)

cells.append(
    nbf.v4.new_markdown_cell(
        """**What to notice**

- The warp is subtle: clean and warped images look almost identical.
- The model changes its prediction to the target class (airplane) on every warped image.
- JPEG-50 removes most of the attack: ASR falls from ~99% to ~15%, while clean accuracy drops more modestly.
- Fine-tuning and INT8/TorchScript do not remove the trigger (see the report); input sanitization and provenance are complementary."""
    )
)

notebook = nbf.v4.new_notebook()
notebook["cells"] = cells
notebook["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python"},
}
nbf.write(notebook, OUT)
print("Wrote", OUT)
