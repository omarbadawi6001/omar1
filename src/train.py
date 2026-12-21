"""Train one CIFAR-10 experiment and append epoch metrics to CSV."""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from models import build_model

EXPERIMENTS = ("baseline", "l2", "dropout", "early_stopping", "mixup")
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
FIELDS = ["experiment", "model", "seed", "split_seed", "epoch", "train_loss",
          "train_accuracy", "val_loss", "val_accuracy", "generalization_gap",
          "lr", "is_best"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_loaders(data_dir, batch_size, seed, split_seed, workers):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    dataset = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=transform)
    split_generator = torch.Generator().manual_seed(split_seed)
    train_set, val_set = random_split(dataset, [45000, 5000], generator=split_generator)
    generator = torch.Generator().manual_seed(seed)
    common = dict(num_workers=workers, pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, generator=generator, **common)
    train_eval_loader = DataLoader(train_set, batch_size=batch_size, shuffle=False, **common)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **common)
    return train_loader, train_eval_loader, val_loader


def make_optimizer(model, lr, experiment):
    wd = 1e-4 if experiment == "l2" else 0.0
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith(".bias") or "bn" in name.lower():
            no_decay.append(parameter)
        else:
            decay.append(parameter)
    return torch.optim.SGD(
        [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, momentum=0.9, nesterov=True
    )


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def train_epoch(model, loader, optimizer, criterion, device, use_mixup, alpha):
    model.train()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        if use_mixup:
            lam = float(np.random.beta(alpha, alpha))
            indices = torch.randperm(images.size(0), device=device)
            logits = model(lam * images + (1.0 - lam) * images[indices])
            loss = lam * criterion(logits, labels) + (1.0 - lam) * criterion(logits, labels[indices])
        else:
            loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    parser.add_argument("--model", choices=("resnet18", "simplecnn"), default="resnet18")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--min-delta", type=float, default=0.001)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--overwrite-run", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, train_eval_loader, val_loader = make_loaders(
        args.data_dir, args.batch_size, args.seed, args.split_seed, args.workers
    )
    dropout = 0.3 if args.experiment == "dropout" else 0.0
    model = build_model(args.model, dropout=dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = make_optimizer(model, args.lr, args.experiment)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    output = Path(args.results_dir)
    (output / "checkpoints").mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.csv"
    if metrics_path.exists():
        with metrics_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        matching = [r for r in rows if r["experiment"] == args.experiment and r["model"] == args.model and int(r["seed"]) == args.seed]
        if matching and not args.overwrite_run:
            raise RuntimeError("Run already exists in metrics.csv; use --overwrite-run to replace it.")
        if matching:
            rows = [r for r in rows if not (r["experiment"] == args.experiment and r["model"] == args.model and int(r["seed"]) == args.seed)]
            with metrics_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)

    write_header = not metrics_path.exists() or metrics_path.stat().st_size == 0
    checkpoint = output / "checkpoints" / f"{args.model}_{args.experiment}_seed{args.seed}.pt"
    best_checkpoint_loss, best_epoch = float("inf"), 0
    best_early_stop_loss, stale = float("inf"), 0
    with metrics_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            current_lr = optimizer.param_groups[0]["lr"]
            train_epoch(model, train_loader, optimizer, criterion, device, args.experiment == "mixup", args.mixup_alpha)
            train_loss, train_acc = evaluate(model, train_eval_loader, criterion, device)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            # Always save the true minimum-validation-loss checkpoint.
            is_best = val_loss < best_checkpoint_loss
            if is_best:
                best_checkpoint_loss, best_epoch = val_loss, epoch
                torch.save({"model_state": model.state_dict(), "epoch": epoch, "val_loss": val_loss, "args": vars(args)}, checkpoint)

            # Early stopping uses its own min_delta threshold.
            if val_loss < best_early_stop_loss - args.min_delta:
                best_early_stop_loss, stale = val_loss, 0
            else:
                stale += 1
            writer.writerow({
                "experiment": args.experiment, "model": args.model, "seed": args.seed,
                "split_seed": args.split_seed, "epoch": epoch, "train_loss": train_loss,
                "train_accuracy": train_acc, "val_loss": val_loss, "val_accuracy": val_acc,
                "generalization_gap": train_acc - val_acc, "lr": current_lr, "is_best": int(is_best)
            })
            handle.flush()
            print(f"{args.experiment}/{args.model} seed={args.seed} epoch={epoch}/{args.epochs} train_acc={train_acc:.4f} val_acc={val_acc:.4f} val_loss={val_loss:.4f}")
            scheduler.step()
            if args.experiment == "early_stopping" and stale >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}")
                break


if __name__ == "__main__":
    main()
