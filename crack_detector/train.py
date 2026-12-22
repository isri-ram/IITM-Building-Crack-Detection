"""Fine-tune the model: python -m crack_detector.train --data dataset/

`dataset/` needs `train/` and `test/`, each holding a `Negative/` and a `Positive/` folder of images.
"""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import ImageFolder

from .inference import MEAN, PATCH, STD
from .model import CLASSES, CrackPredictorModel, load_model, pick_device, save_model


def build_transforms(train: bool) -> transforms.Compose:
    """Training images are varied on the fly, so no augmented copies need to be written to disk."""
    steps = [transforms.Resize((PATCH, PATCH))]
    if train:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(3),
            transforms.ColorJitter(brightness=0.5),
        ]
    return transforms.Compose([*steps, transforms.ToTensor(), transforms.Normalize(MEAN, STD)])


def load_folder(folder: Path, train: bool, batch_size: int, workers: int) -> DataLoader:
    dataset = ImageFolder(folder, transform=build_transforms(train))
    if tuple(dataset.classes) != CLASSES:
        raise SystemExit(f"{folder} must contain exactly the folders {CLASSES}, found {dataset.classes}")
    return DataLoader(dataset, batch_size=batch_size, shuffle=train, num_workers=workers)


def run_epoch(model, loader, loss_fn, device, optimizer=None) -> dict[str, float]:
    """Train for one pass when given an optimizer, otherwise evaluate."""
    model.train(optimizer is not None)
    total_loss, correct, count, tp, fp, fn = 0.0, 0, 0, 0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            predicted = logits.argmax(dim=1)
            total_loss += loss.item() * len(labels)
            count += len(labels)
            correct += (predicted == labels).sum().item()
            tp += ((predicted == 1) & (labels == 1)).sum().item()
            fp += ((predicted == 1) & (labels == 0)).sum().item()
            fn += ((predicted == 0) & (labels == 1)).sum().item()
    return {
        "loss": total_loss / count,
        "accuracy": correct / count,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m crack_detector.train", description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, required=True, help="folder holding train/ and test/")
    parser.add_argument("--output", type=Path, default=Path("models/retrained.safetensors"))
    parser.add_argument("--start-from", type=Path, help="continue from these weights instead of ImageNet")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", help="cpu, cuda or mps (default: best available)")
    args = parser.parse_args(argv)

    device = pick_device(args.device)
    train_loader = load_folder(args.data / "train", True, args.batch_size, args.workers)
    test_loader = load_folder(args.data / "test", False, args.batch_size, args.workers)
    if args.start_from:
        model = load_model(args.start_from, args.device)
    else:
        model = CrackPredictorModel(pretrained_backbone=True).to(device)
    model.freeze_backbone()

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    milestones = [int(0.6 * args.epochs), int(0.8 * args.epochs)]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=0.5)

    for epoch in range(1, args.epochs + 1):
        metrics = run_epoch(model, train_loader, loss_fn, device, optimizer)
        scheduler.step()
        print(f"epoch {epoch:2d}  " + "  ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
    metrics = run_epoch(model, test_loader, loss_fn, device)
    print("test      " + "  ".join(f"{k} {v:.4f}" for k, v in metrics.items()))
    save_model(model, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
