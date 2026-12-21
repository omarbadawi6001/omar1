# Результаты (Results)

> Заполнять только после выполнения экспериментов. Источник чисел — `results/metrics.csv` и автоматически сформированные `results/summary.csv` / `results/summary.md`. Не использовать графики-заглушки или значения из черновиков.

## Полнота эксперимента

| Модель | Условие | Запланировано запусков | Завершено запусков | Seeds |
|---|---|---:|---:|---|
| ResNet-18 | Baseline | 3 | TODO_REAL_RUN | TODO_REAL_RUN |
| ResNet-18 | L2 | 3 | TODO_REAL_RUN | TODO_REAL_RUN |
| ResNet-18 | Dropout | 3 | TODO_REAL_RUN | TODO_REAL_RUN |
| ResNet-18 | Early Stopping | 3 | TODO_REAL_RUN | TODO_REAL_RUN |
| ResNet-18 | Mixup | 3 | TODO_REAL_RUN | TODO_REAL_RUN |
| Simple CNN | Baseline | 3 | TODO_REAL_RUN | TODO_REAL_RUN |

## Сводные результаты

| Модель | Условие | Train Accuracy mean ± std | Validation Accuracy mean ± std | Validation Loss mean ± std | Generalization Gap mean ± std | Best epoch mean ± std |
|---|---|---:|---:|---:|---:|---:|
| ResNet-18 | Baseline | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN |
| ResNet-18 | L2 | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN |
| ResNet-18 | Dropout | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN |
| ResNet-18 | Early Stopping | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN |
| ResNet-18 | Mixup | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN |
| Simple CNN | Baseline | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN |

## Графики
- `results/figures/resnet18_accuracy.png` — TODO_REAL_RUN: описать train accuracy.
- `results/figures/resnet18_val_accuracy.png` — TODO_REAL_RUN: описать validation accuracy.
- `results/figures/resnet18_loss.png` — TODO_REAL_RUN: описать train loss.
- `results/figures/resnet18_val_loss.png` — TODO_REAL_RUN: описать validation loss.
- `results/figures/resnet18_gap.png` — TODO_REAL_RUN: описать динамику generalization gap.

## Интерпретация
**TODO_REAL_RUN:** сравнить условия по validation accuracy, validation loss и generalization gap; сообщить разброс по seeds; обсудить случаи, когда улучшение одного показателя сопровождается ухудшением другого. Не делать выводов о причинности за пределами данного экспериментального дизайна.

## Ограничения
**TODO_REAL_RUN:** описать ограничения, связанные с CIFAR-10, выбранными архитектурами, тремя seeds, фиксированными гиперпараметрами и доступным вычислительным оборудованием.

## Оценка на официальной тестовой выборке
**TODO_REAL_RUN:** добавлять только после фиксации протокола и выбора конфигурации по validation set. Тестовая выборка не должна использоваться для подбора параметров.
