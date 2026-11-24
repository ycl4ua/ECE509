"""Deployment checks: does the backdoor survive quantization and TorchScript?

Dynamic INT8 quantization and TorchScript export are common steps between a
model zoo and a production service.  We compare clean/attack/noise accuracy
before and after each transformation.
"""

from __future__ import annotations

import argparse
from typing import Dict

import torch
import torch.nn as nn
from torch.ao.quantization import quantize_dynamic
from torch.utils.data import DataLoader, Subset

from ..data import build_dataloaders, get_spec
from ..eval import evaluate as evaluate_model
from ..models import build_model
from ..utils import resolve_device, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantization and TorchScript checks for WaNet.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default="cifar10", choices=["mnist", "cifar10", "gtsrb"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n_samples", type=int, default=5000)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--s", type=float, default=0.5)
    parser.add_argument("--attack_mode", default="all2one", choices=["all2one", "all2all"])
    parser.add_argument("--target_label", type=int, default=0)
    parser.add_argument("--noise_type", default="uniform", choices=["uniform", "gaussian"])
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def default_model(dataset: str) -> str:
    return "mnist" if dataset in ("mnist", "fashionmnist") else "preact18"


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    spec = get_spec(args.dataset)
    model_name = args.model or default_model(args.dataset)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(model_name, num_classes=spec.num_classes, input_channels=spec.channels)
    model.load_state_dict(checkpoint["netC"])
    model.to(device)
    identity_grid = checkpoint["identity_grid"].to(device)
    field = checkpoint["noise_grid"].to(device)

    _, test_loader, spec = build_dataloaders(
        args.dataset, args.data_root, batch_size=args.batch_size, num_workers=0
    )
    if args.n_samples < len(test_loader.dataset):
        test_loader = DataLoader(
            Subset(test_loader.dataset, range(args.n_samples)),
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
        )

    def run(net, field_tensor, identity_tensor, run_device) -> Dict[str, float]:
        return evaluate_model(
            net,
            test_loader,
            field_tensor,
            identity_tensor,
            args,
            spec.num_classes,
            run_device,
        )

    results: Dict[str, Dict[str, float]] = {}
    results["fp32"] = run(model, field, identity_grid, device)

    model_cpu = model.to("cpu").eval()
    identity_cpu = checkpoint["identity_grid"].cpu()
    field_cpu = checkpoint["noise_grid"].cpu()
    quantized = quantize_dynamic(model_cpu, {nn.Linear}, dtype=torch.qint8)
    results["dynamic_int8"] = run(quantized, field_cpu, identity_cpu, torch.device("cpu"))

    model.to(device).eval()
    example = torch.randn(1, spec.channels, spec.input_size, spec.input_size, device=device)
    scripted = torch.jit.trace(model, example)
    scripted.eval()
    results["torchscript"] = run(scripted, field, identity_grid, device)

    payload = {
        "checkpoint": args.checkpoint,
        "dataset": args.dataset,
        "model": model_name,
        "n_samples": results["fp32"]["num_samples"],
        "results": results,
    }
    save_json(args.out, payload)

    print(f"{'variant':<16} {'clean':>7} {'attack':>7} {'noise':>7}")
    for name in ("fp32", "dynamic_int8", "torchscript"):
        row = results[name]
        print(f"{name:<16} {row['clean_acc']:7.2f} {row['attack_acc']:7.2f} {row['noise_acc']:7.2f}")


if __name__ == "__main__":
    main()
