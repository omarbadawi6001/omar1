# План эксперимента (Experiment Vision)

## Цель
Сравнить влияние L2 weight decay, Dropout, Early Stopping и Mixup на обобщающую способность сверточной сети при классификации CIFAR-10.

## Данные
CIFAR-10 содержит 60 000 цветных изображений 32×32 десяти классов. Из официальных 50 000 обучающих изображений детерминированно выделяются 45 000 для обучения и 5 000 для валидации. Официальная тестовая часть из 10 000 изображений не используется при подборе параметров и применяется только для финальной оценки после фиксации протокола. Нормализация: mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616). Дополнительные аугментации не применяются.

## Архитектуры
Основная архитектура — ResNet-18, адаптированная к CIFAR-10: первый convolution заменяется на 3×3, stride=1, padding=1; начальный MaxPool удаляется; выходной слой имеет 10 классов. Это сохраняет пространственное разрешение входа 32×32 без агрессивного начального downsampling. Simple CNN используется как дополнительная архитектурная контрольная точка; полная матрица абляций выполняется на ResNet-18.

## Матрица абляций
| ID | Условие | Параметр |
|---|---|---|
| A | Baseline, без дополнительной регуляризации | weight_decay=0, dropout=0, mixup off |
| B | L2 weight decay | 1e-4 |
| C | Dropout в классификационной голове | p=0.3 |
| D | Early Stopping по validation loss | patience=7, min_delta=0.001 |
| E | Mixup | alpha=0.2 |

## Общие параметры
| Параметр | Значение |
|---|---|
| Seeds | 42, 43, 44 |
| Максимум эпох | 50 |
| Batch size | 128 |
| Optimizer | SGD |
| Momentum | 0.9 |
| Nesterov | True |
| Initial learning rate | 0.1 |
| Scheduler | CosineAnnealingLR, T_max=50 |
| Loss | CrossEntropyLoss |
| Checkpoint | лучший по validation loss |

Все конфигурации используют одинаковые разбиения, seeds и параметры оптимизации. Early Stopping может завершить обучение раньше 50 эпох; фактическая эпоха остановки фиксируется в журнале.

## Определения метрик
- Train Accuracy — доля правильных предсказаний на 45 000 обучающих примерах в режиме eval(), без Mixup.
- Validation Accuracy — доля правильных предсказаний на фиксированных 5 000 валидационных примерах.
- Train Loss и Validation Loss — средняя CrossEntropy на соответствующих исходных примерах.
- Generalization Gap = Train Accuracy − Validation Accuracy, в процентных пунктах.

Для Mixup оптимизация выполняется на смешанных примерах и метках, но метрики train loss/accuracy вычисляются отдельно на исходных примерах для сопоставимости.

## Порядок выполнения
1. Smoke test каждой конфигурации на 1–2 эпохах.
2. Проверка CSV, checkpoint и корректности метрик.
3. Полная матрица ResNet-18: 5 условий × 3 seed.
4. Simple CNN baseline на тех же трёх seeds.
5. Расчёт mean/std и построение графиков из реальных CSV.
6. Финальная оценка на test split после фиксации настроек.

## Пустые таблицы для заполнения после реальных запусков
| Условие | Best Val Accuracy mean ± std | Best Val Loss mean ± std | Train Accuracy mean ± std | Generalization Gap mean ± std | Best epoch mean ± std |
|---|---:|---:|---:|---:|---:|
| Baseline | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN |
| L2 (1e-4) | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN |
| Dropout (0.3) | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN |
| Early Stopping | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN |
| Mixup (0.2) | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN | TODO_REAL_RUN |

## Ограничения
Выводы будут относиться только к CIFAR-10, указанным архитектурам и фиксированным гиперпараметрам. Adversarial robustness и robustness к повреждениям изображений в этом MVP не измеряются.
