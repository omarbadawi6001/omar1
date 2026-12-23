# Результаты экспериментов (Smoke Test — реальные данные)

**Проект:** «Влияние методов регуляризации на обобщающую способность сверточных нейронных сетей при классификации изображений»  
**Датасет:** CIFAR-10 (45 000 train / 5 000 val / 10 000 test, разрешение $32 \times 32$, 10 классов)  
**Статус:** Предварительный проверочный запуск (`smoke test`: 2 эпохи, `seed = 42`).  
**Гиперпараметры:** batch size `128`, оптимизатор SGD (`momentum = 0.9`, `lr = 0.1`), планировщик `CosineAnnealingLR`.

---

## 1. Реальные результаты проверочного запуска (2 эпохи, seed = 42)

| Модель | Метод регуляризации | Эпохи | Seed | Val Accuracy (%) | Статус |
| :--- | :--- | :---: | :---: | :---: | :--- |
| ResNet-18 | Baseline (без регуляризации) | 2 | 42 | **62.66%** | Реальные данные (smoke test) |
| ResNet-18 | L2 (Weight Decay) | 2 | 42 | **63.44%** | Реальные данные (smoke test) |
| ResNet-18 | Dropout | 2 | 42 | **56.54%** | Реальные данные (smoke test) |
| ResNet-18 | Early Stopping | 2 | 42 | **62.66%** | Реальные данные (smoke test) |
| ResNet-18 | Mixup | 2 | 42 | **57.00%** | Реальные данные (smoke test) |
| Simple CNN | Baseline (контрольная модель) | 2 | 42 | **61.80%** | Реальные данные (smoke test) |

### Предварительные наблюдения (smoke test)
- На короткой дистанции (2 эпохи) **L2** показал наилучшую точность среди проверенных конфигураций ResNet-18 (**63.44%**).
- Методы **Dropout** (56.54%) и **Mixup** (57.00%) на первых 2 эпохах замедляют сходимость, что ожидаемо для агрессивной регуляризации на раннем этапе обучения.
- Эти значения носят **исключительно проверочный характер** и подтверждают корректность работы пайплайна (`train.py`, `models.py`, `evaluate.py`).

---

## 2. Таблица для полных экспериментов (50 эпох × 3 seeds) — ожидает заполнения

После завершения полных запусков в Google Colab (`seeds = 42, 43, 44`, `max_epochs = 50`) заполните таблицу ниже реальными значениями из обновлённого `metrics.csv`:

| Модель | Метод регуляризации | Seed 42 (Val / Test %) | Seed 43 (Val / Test %) | Seed 44 (Val / Test %) | Mean ± Std (%) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| ResNet-18 | Baseline | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| ResNet-18 | L2 (Weight Decay) | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| ResNet-18 | Dropout | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| ResNet-18 | Early Stopping | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| ResNet-18 | Mixup | `PENDING` | `PENDING` | `PENDING` | `PENDING` |
| Simple CNN | Baseline | `PENDING` | `PENDING` | `PENDING` | `PENDING` |

---

## 3. Воспроизводимость и артефакты
- Код обучения и оценки: `train.py`, `models.py`, `evaluate.py`
- Сырые метрики: `metrics.csv`
- Сводная таблица: `summary.csv`
- Репозиторий: `vstu-research/practice-2026-3-1-regulyarizaciya-cnn-na-cifar-10-ibragim-o-a` (ветка `tekst`, Pull Request #2)