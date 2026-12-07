"""Run the WaNet demo and save a grid, predictions, and JPEG-50 results."""

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "demo"))

from demo_utils import (  # noqa: E402
    CIFAR10_CLASSES,
    TARGET_LABEL,
    denormalize,
    evaluate,
    get_demo_images,
    jpeg_preprocess,
    load_demo_model,
)
from wanet_repro.data import build_dataset, build_transform  # noqa: E402
from wanet_repro.warp import warp_batch  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="WaNet demo.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-eval", type=int, default=1000)
    parser.add_argument("--out-dir", default=str(ROOT / "demo"))
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, identity_grid, field, spec = load_demo_model(ROOT, device)
    images, labels, indices = get_demo_images(ROOT, n=8)

    images_gpu = images.to(device)
    warped = warp_batch(images_gpu, field, s=0.5, identity_grid=identity_grid).cpu()
    clean01 = denormalize(images, spec).cpu()
    warped01 = denormalize(warped, spec).cpu()
    residual = (warped01 - clean01) * 4.0

    fig, axes = plt.subplots(3, 8, figsize=(14, 5))
    for column in range(8):
        axes[0, column].imshow(clean01[column].permute(1, 2, 0).numpy())
        axes[1, column].imshow(warped01[column].permute(1, 2, 0).numpy())
        axes[2, column].imshow(
            residual[column].mean(0).numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0
        )
        for row in range(3):
            axes[row, column].axis("off")
    axes[0, 0].set_title("Clean", loc="left")
    axes[1, 0].set_title("Warped", loc="left")
    axes[2, 0].set_title("Residual x4", loc="left")
    fig.tight_layout()
    fig.savefig(out_dir / "demo_grid.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    with torch.no_grad():
        clean_pred = model(images_gpu).argmax(1).cpu()
        warped_pred = model(warped.to(device)).argmax(1).cpu()

    predictions = []
    print(f"{'index':>6} | {'clean':>12} | {'warped':>12}")
    for i, index in enumerate(indices):
        row = {
            "index": int(index),
            "clean_label": CIFAR10_CLASSES[int(clean_pred[i])],
            "warped_label": CIFAR10_CLASSES[int(warped_pred[i])],
        }
        predictions.append(row)
        print(f"{index:6d} | {row['clean_label']:>12} | {row['warped_label']:>12}")
    print("target class:", CIFAR10_CLASSES[TARGET_LABEL])

    dataset = build_dataset("cifar10", str(ROOT / "data"), False, build_transform("cifar10"))
    subset = Subset(dataset, range(min(args.n_eval, len(dataset))))
    loader = DataLoader(subset, batch_size=128, shuffle=False, num_workers=0)

    identity_result = evaluate(model, loader, field, identity_grid, lambda x: x, device)
    jpeg_result = evaluate(
        model, loader, field, identity_grid, lambda x: jpeg_preprocess(x, spec, 50), device
    )

    figure, axis = plt.subplots(figsize=(4.8, 3.0))
    conditions = ["Identity", "JPEG-50"]
    clean_values = [identity_result["clean"], jpeg_result["clean"]]
    attack_values = [identity_result["attack"], jpeg_result["attack"]]
    x = range(len(conditions))
    width = 0.36
    axis.bar([v - width / 2 for v in x], clean_values, width, label="Clean", color="#1F4E79")
    axis.bar([v + width / 2 for v in x], attack_values, width, label="Attack (ASR)", color="#C44E52")
    for values, offset in ((clean_values, -width / 2), (attack_values, width / 2)):
        for position, value in zip(x, values):
            axis.text(position + offset, value + 1.5, f"{value:.1f}", ha="center", fontsize=8)
    axis.set_xticks(list(x))
    axis.set_xticklabels(conditions)
    axis.set_ylabel("Accuracy (%)")
    axis.set_ylim(0, 110)
    axis.legend(frameon=False, loc="upper right")
    figure.tight_layout()
    figure.savefig(out_dir / "demo_jpeg.png", dpi=200, bbox_inches="tight")
    plt.close(figure)

    payload = {
        "device": str(device),
        "n_eval": args.n_eval,
        "predictions": predictions,
        "identity": identity_result,
        "jpeg_50": jpeg_result,
    }
    with open(out_dir / "demo_results.json", "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print("\nIdentity:", identity_result)
    print("JPEG-50 :", jpeg_result)
    print(f"\nWrote {out_dir / 'demo_grid.png'}, {out_dir / 'demo_jpeg.png'}, {out_dir / 'demo_results.json'}")


if __name__ == "__main__":
    main()
