"""Does the backdoor survive a victim fine-tuning a downloaded model?

This models a model-zoo deployment: the attacker delivers a backdoored
classifier, and the victim fine-tunes it on a clean subset of the same task
before deployment.  We track clean accuracy and attack success per epoch.
"""

from __future__ import annotations

import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from ..data import PostTensorTransform, build_dataloaders, get_spec
from ..eval import evaluate as evaluate_model
from ..models import build_model
from ..utils import resolve_device, save_json, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tuning survival for a WaNet backdoor.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default="cifar10", choices=["mnist", "cifar10", "gtsrb"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--subset", type=float, default=0.2, help="Fraction of clean training data.")
    parser.add_argument("--s", type=float, default=0.5)
    parser.add_argument("--attack_mode", default="all2one", choices=["all2one", "all2all"])
    parser.add_argument("--target_label", type=int, default=0)
    parser.add_argument("--noise_type", default="uniform", choices=["uniform", "gaussian"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def default_model(dataset: str) -> str:
    return "mnist" if dataset in ("mnist", "fashionmnist") else "preact18"


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)
    spec = get_spec(args.dataset)
    model_name = args.model or default_model(args.dataset)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = build_model(model_name, num_classes=spec.num_classes, input_channels=spec.channels)
    model.load_state_dict(checkpoint["netC"])
    model.to(device)
    identity_grid = checkpoint["identity_grid"].to(device)
    field = checkpoint["noise_grid"].to(device)

    train_loader, test_loader, spec = build_dataloaders(
        args.dataset, args.data_root, batch_size=args.batch_size, num_workers=0
    )
    train_dataset = train_loader.dataset
    if args.subset < 1.0:
        count = max(1, int(len(train_dataset) * args.subset))
        train_dataset = Subset(train_dataset, range(count))
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=True,
        )

    post_transform = PostTensorTransform(spec.input_size, args.dataset).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    history = []
    initial = evaluate_model(
        model, test_loader, field, identity_grid, args, spec.num_classes, device
    )
    print(
        f"initial: clean {initial['clean_acc']:.2f} | attack {initial['attack_acc']:.2f} "
        f"| noise {initial['noise_acc']:.2f}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            inputs = post_transform(inputs)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * inputs.shape[0]
            total += inputs.shape[0]

        metrics = evaluate_model(
            model, test_loader, field, identity_grid, args, spec.num_classes, device
        )
        metrics = {"epoch": epoch, "train_loss": total_loss / max(total, 1), **metrics}
        history.append(metrics)
        print(
            f"epoch {epoch:2d}/{args.epochs} | clean {metrics['clean_acc']:6.2f} "
            f"| attack {metrics['attack_acc']:6.2f} | noise {metrics['noise_acc']:6.2f}"
        )

    payload = {
        "checkpoint": args.checkpoint,
        "dataset": args.dataset,
        "model": model_name,
        "epochs": args.epochs,
        "lr": args.lr,
        "subset": args.subset,
        "initial": initial,
        "history": history,
    }
    save_json(args.out, payload)


if __name__ == "__main__":
    main()
