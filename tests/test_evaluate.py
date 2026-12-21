import csv
import subprocess
import sys
from pathlib import Path


def test_evaluator_writes_summary_and_figures(tmp_path):
    metrics = tmp_path / "metrics.csv"
    fields = [
        "experiment", "model", "seed", "split_seed", "epoch", "train_loss",
        "train_accuracy", "val_loss", "val_accuracy", "generalization_gap",
        "lr", "is_best",
    ]
    rows = [
        ["baseline", "resnet18", 42, 42, 1, 1.2, 0.60, 1.3, 0.55, 0.05, 0.1, 0],
        ["baseline", "resnet18", 42, 42, 2, 0.9, 0.70, 1.0, 0.65, 0.05, 0.08, 1],
        ["baseline", "resnet18", 43, 42, 1, 1.1, 0.62, 1.2, 0.57, 0.05, 0.1, 0],
        ["baseline", "resnet18", 43, 42, 2, 0.8, 0.72, 0.9, 0.67, 0.05, 0.08, 1],
    ]
    with metrics.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)

    project_root = Path(__file__).resolve().parents[1]
    subprocess.run(
        [sys.executable, str(project_root / "src" / "evaluate.py"),
         "--metrics", str(metrics), "--out-dir", str(tmp_path / "out")],
        check=True,
    )
    output = tmp_path / "out"
    assert (output / "summary.csv").exists()
    assert (output / "summary.md").exists()
    assert (output / "figures" / "resnet18_accuracy.png").exists()
    assert (output / "figures" / "resnet18_gap.png").exists()


def test_evaluator_rejects_duplicate_epoch_rows(tmp_path):
    metrics = tmp_path / "metrics.csv"
    metrics.write_text(
        "experiment,model,seed,split_seed,epoch,train_loss,train_accuracy,val_loss,val_accuracy,generalization_gap,lr,is_best\n"
        "baseline,resnet18,42,42,1,1.0,0.5,1.1,0.4,0.1,0.1,1\n"
        "baseline,resnet18,42,42,1,1.0,0.5,1.1,0.4,0.1,0.1,1\n",
        encoding="utf-8",
    )
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [sys.executable, str(project_root / "src" / "evaluate.py"),
         "--metrics", str(metrics), "--out-dir", str(tmp_path / "out")],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "Duplicate" in result.stderr
