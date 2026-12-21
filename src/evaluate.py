"""Aggregate real metrics.csv runs and export summary tables and figures."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

REQUIRED = {"experiment", "model", "seed", "split_seed", "epoch", "train_loss",
            "train_accuracy", "val_loss", "val_accuracy", "generalization_gap", "lr", "is_best"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", default="results/metrics.csv")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    path = Path(args.metrics)
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")
    df = pd.read_csv(path)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"metrics.csv is missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("metrics.csv contains no experiment rows.")
    keys = ["experiment", "model", "seed"]
    if df.duplicated(keys + ["epoch"]).any():
        raise ValueError("Duplicate experiment/model/seed/epoch rows detected.")

    out = Path(args.out_dir)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    best = df.sort_values("val_loss").groupby(keys, as_index=False).first()
    metrics = ["train_loss", "train_accuracy", "val_loss", "val_accuracy", "generalization_gap", "epoch"]
    summary = best.groupby(["experiment", "model"])[metrics].agg(["mean", "std"])
    summary.to_csv(out / "summary.csv")
    summary.to_markdown(out / "summary.md")

    curves = df.groupby(["experiment", "model", "epoch"], as_index=False).agg(
        train_accuracy=("train_accuracy", "mean"),
        val_accuracy=("val_accuracy", "mean"),
        train_loss=("train_loss", "mean"),
        val_loss=("val_loss", "mean"),
        generalization_gap=("generalization_gap", "mean"),
    )
    specs = [
        ("train_accuracy", "Training accuracy", "accuracy"),
        ("val_accuracy", "Validation accuracy", "val_accuracy"),
        ("train_loss", "Training cross-entropy loss", "loss"),
        ("val_loss", "Validation cross-entropy loss", "val_loss"),
        ("generalization_gap", "Train accuracy − validation accuracy", "gap"),
    ]
    for model_name in sorted(curves["model"].unique()):
        subset = curves[curves["model"] == model_name]
        for metric, ylabel, suffix in specs:
            fig, ax = plt.subplots()
            for experiment in sorted(subset["experiment"].unique()):
                line = subset[subset["experiment"] == experiment]
                ax.plot(line["epoch"], line[metric], label=experiment)
            ax.set_xlabel("Epoch")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{model_name}: {ylabel}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(figures / f"{model_name}_{suffix}.png", dpi=160)
            plt.close(fig)


if __name__ == "__main__":
    main()
