"""Shared helpers for the WaNet demo notebook and script."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from torchvision.io import decode_jpeg, encode_jpeg

from wanet_repro.data import build_dataset, build_transform, get_spec
from wanet_repro.models import build_model
from wanet_repro.warp import warp_batch

CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
TARGET_LABEL = 0


def resolve_root(start: Path | None = None) -> Path:
    root = (start or Path.cwd()).resolve()
    while root.parent != root and not (root / "checkpoints_official").exists():
        root = root.parent
    return root


def load_demo_model(root: Path, device: torch.device):
    spec = get_spec("cifar10")
    checkpoint = torch.load(
        root / "checkpoints_official" / "checkpoints" / "cifar10_all2one_morph.pth.tar",
        map_location="cpu",
        weights_only=False,
    )
    model = build_model("preact18", num_classes=spec.num_classes, input_channels=spec.channels)
    model.load_state_dict(checkpoint["netC"])
    model.to(device).eval()
    return model, checkpoint["identity_grid"].to(device), checkpoint["noise_grid"].to(device), spec


def denormalize(x: torch.Tensor, spec) -> torch.Tensor:
    mean = torch.tensor(spec.mean, device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(spec.std, device=x.device).view(1, -1, 1, 1)
    return (x * std + mean).clamp(0.0, 1.0)


def normalize(x: torch.Tensor, spec) -> torch.Tensor:
    mean = torch.tensor(spec.mean, device=x.device).view(1, -1, 1, 1)
    std = torch.tensor(spec.std, device=x.device).view(1, -1, 1, 1)
    return (x - mean) / std


def jpeg_preprocess(x: torch.Tensor, spec, quality: int = 50) -> torch.Tensor:
    y = denormalize(x, spec)
    decoded = []
    for index in range(y.shape[0]):
        image = (y[index] * 255.0).round().to(torch.uint8).cpu()
        buffer = encode_jpeg(image, quality=quality)
        decoded.append(decode_jpeg(buffer))
    y = torch.stack(decoded).to(x.device).float() / 255.0
    return normalize(y, spec)


def get_demo_images(root: Path, n: int = 8, target: int = TARGET_LABEL):
    dataset = build_dataset("cifar10", str(root / "data"), False, build_transform("cifar10"))
    indices = []
    labels = []
    for index in range(len(dataset)):
        _, label = dataset[index]
        if label != target:
            indices.append(index)
            labels.append(label)
            if len(indices) == n:
                break
    images = torch.stack([dataset[index][0] for index in indices])
    return images, torch.tensor(labels), indices


def evaluate(
    model: torch.nn.Module,
    loader,
    field: torch.Tensor,
    identity_grid: torch.Tensor,
    preprocess: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    target: int = TARGET_LABEL,
):
    total = clean_correct = attack_correct = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            attacked = warp_batch(inputs, field, s=0.5, identity_grid=identity_grid)

            clean_logits = model(preprocess(inputs))
            clean_correct += (clean_logits.argmax(1) == targets).sum().item()

            attack_logits = model(preprocess(attacked))
            attack_targets = torch.full_like(targets, target)
            attack_correct += (attack_logits.argmax(1) == attack_targets).sum().item()

            total += inputs.shape[0]
    return {
        "clean": 100.0 * clean_correct / total,
        "attack": 100.0 * attack_correct / total,
        "n": total,
    }
