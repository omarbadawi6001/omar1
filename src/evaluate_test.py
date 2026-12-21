"""Evaluate validation-selected checkpoints once on the official CIFAR-10 test split.

Run only after experiment settings and checkpoint selection are frozen.
This script does not use test metrics for model selection.
"""
import argparse
import csv
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from models import build_model

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
FIELDS = ["experiment", "model", "seed", "selected_epoch", "val_loss",
          "test_loss", "test_accuracy", "checkpoint"]


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    root = Path(args.results_dir)
    metrics_path = root / "metrics.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Training metrics not found: {metrics_path}")
    metrics = pd.read_csv(metrics_path)
    required = {"experiment", "model", "seed", "epoch", "val_loss"}
    if required - set(metrics.columns):
        raise ValueError(f"metrics.csv must contain: {sorted(required)}")

    # One validation-loss-selected epoch for each independent run.
    selected = metrics.loc[metrics.groupby(
        ["experiment", "model", "seed"]
    )["val_loss"].idxmin()].sort_values(["model", "experiment", "seed"])

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    test_set = datasets.CIFAR10(
        root=args.data_dir, train=False, download=True, transform=transform
    )
    test_loader = DataLoader(
        test_set, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=torch.cuda.is_available()
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    criterion = nn.CrossEntropyLoss()
    rows = []

    for row in selected.itertuples(index=False):
        experiment, model_name, seed = row.experiment, row.model, int(row.seed)
        checkpoint = root / "checkpoints" / f"{model_name}_{experiment}_seed{seed}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing selected checkpoint: {checkpoint}")
        dropout = 0.3 if experiment == "dropout" else 0.0
        model = build_model(model_name, dropout=dropout).to(device)
        saved = torch.load(checkpoint, map_location=device)
        model.load_state_dict(saved["model_state"])
        test_loss, test_accuracy = evaluate(model, test_loader, criterion, device)
        rows.append({
            "experiment": experiment,
            "model": model_name,
            "seed": seed,
            "selected_epoch": int(row.epoch),
            "val_loss": float(row.val_loss),
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "checkpoint": str(checkpoint),
        })
        print(
            f"{model_name}/{experiment} seed={seed}: "
            f"test_accuracy={test_accuracy:.4f}, test_loss={test_loss:.4f}"
        )

    output_path = root / "test_metrics.csv"
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = pd.DataFrame(rows).groupby(
        ["experiment", "model"]
    )[["test_loss", "test_accuracy"]].agg(["mean", "std"])
    summary.to_csv(root / "test_summary.csv")
    summary.to_markdown(root / "test_summary.md")
    print(f"Saved test metrics to {output_path}")


if __name__ == "__main__":
    main()
