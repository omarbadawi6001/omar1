# Исследовательская работа: регуляризация и обобщающая способность CNN

Тема: «Влияние методов регуляризации на обобщающую способность сверточных нейронных сетей при классификации изображений».

## Состав проекта
- `src/models.py` — CIFAR-adapted ResNet-18 и Simple CNN.
- `src/train.py` — детерминированное обучение, checkpointing и CSV-логирование.
- `src/evaluate.py` — агрегация mean/std и построение графиков из реальных CSV.
- `notebooks/colab_runner.ipynb` — последовательность запуска в Google Colab GPU.
- `docs/methods.md` — раздел Methods с TODO_REAL_RUN.
- `docs/results_template.md` — таблицы и шаблон интерпретации Results.

## Environment setup (English)
Use Python 3.10+ and CUDA-enabled PyTorch for full runs.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\\Scripts\\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## Smoke test (English)
```bash
python src/train.py --experiment baseline --model resnet18 --seed 42 --epochs 2 --batch-size 128
python src/evaluate.py
```
Check that `results/metrics.csv`, checkpoints, summary files and figures are created. Repeat short smoke tests for all five conditions before full training.

## Full ResNet-18 matrix (English)
```bash
for exp in baseline l2 dropout early_stopping mixup; do
  for seed in 42 43 44; do
    python src/train.py --experiment "$exp" --model resnet18 --seed "$seed" --epochs 50 --batch-size 128
  done
done
python src/evaluate.py
```

PowerShell:
```powershell
$experiments = @("baseline", "l2", "dropout", "early_stopping", "mixup")
$seeds = @(42, 43, 44)
foreach ($exp in $experiments) {
  foreach ($seed in $seeds) {
    python src/train.py --experiment $exp --model resnet18 --seed $seed --epochs 50 --batch-size 128
  }
}
python src/evaluate.py
```

Additional Simple CNN baseline:
```bash
for seed in 42 43 44; do
  python src/train.py --experiment baseline --model simplecnn --seed "$seed" --epochs 50 --batch-size 128
done
python src/evaluate.py
```

## Reproducibility safeguards
- The train/validation split is fixed with `--split-seed 42` for all runs.
- Training seeds control initialization, data-loader shuffling and stochastic operations.
- Train metrics are evaluated on original, unmixed training examples in eval mode, including for Mixup.
- Validation data is used for model selection and early stopping; the official CIFAR-10 test split must remain untouched until the protocol is frozen.
- The evaluator rejects duplicate epoch records for the same experiment/model/seed.
- Use `--overwrite-run` only when intentionally replacing an existing run.
- No numerical results or plots are reported until generated from actual `metrics.csv` data.
- Record Python/PyTorch/torchvision versions, GPU model, run durations and any protocol deviations in Methods.

## Completion checklist
- [ ] GPU runtime enabled and smoke tests pass for all conditions.
- [ ] Disk and session time budget checked.
- [ ] All 15 ResNet-18 runs (5 conditions × 3 seeds) completed or exceptions documented.
- [ ] Three Simple CNN baseline runs completed.
- [ ] Checkpoints, summary files and figures generated.
- [ ] Results text uses only outputs from actual runs.

A separate test-set evaluation command is not yet implemented; add it only after the validation protocol is frozen.