# Отчёт по HW-3 — Трекинг экспериментов с MLflow

## Что сделано

Создан локальный MLflow Tracking с SQLite и локальным хранилищем artifacts.
Один запуск `python HW-3/run_experiments.py` обучает три модели на одинаковых
`train.csv` и `val.csv` из **DVC `data-v2`**. В каждом run записаны
конфигурация и параметры модели, метрики, SHA256 всех выборок,
Git commit и модель (native MLflow model + `model/model.joblib` в artifacts).

Варианты:

1. `01_baseline_logreg` — линейная логистическая регрессия из ДЗ1.
2. `02_histgb_hw1` — градиентный бустинг с параметрами ДЗ1, добавляет нелинейность.
3. `03_histgb_regularized` — бустинг с меньшими деревьями и более сильной регуляризацией.

## Данные и сравнимость

- Источник: UCI Adult, подготовка из `HW-2`.
- Git-тег версии данных: **`data-v2`**.
- Размеры: train **24 420**, validation **8 141**, официальный test **16 281**.
- Random state: **42**, один и тот же split и одинаковая предобработка для всех runs.
- SHA256 train: `8f1fefcf0595dd363b0b4a89ae373f76cbe20eb7839827e87378fb8fcc11b9d2`.
- SHA256 validation: `daeb0e671f2fe64ff17458badcae3b21a905565229117e823bf34da115934a0b`.
- SHA256 test: `e4a952e47649bf8dffaee6d6250d7f99d70a987a4533681ef191794208805ae1`.
- Git commit запуска: `6c56bd64e6a8156a9208fdb82dd8865f578958ba`.

## Результаты экспериментов (validation)

| Run | Модель | Val ROC-AUC | Val F1 | Val Accuracy |
|---|---|---:|---:|---:|
| `01_baseline_logreg` | `logistic_regression` | 0.9072 | 0.6711 | 0.8547 |
| `02_histgb_hw1` | `hist_gradient_boosting` | 0.9287 | 0.7195 | 0.8743 |
| `03_histgb_regularized` | `hist_gradient_boosting` | 0.9290 | 0.7178 | 0.8738 |

Победитель выбран **по validation ROC-AUC**, test не использовался при выборе.

## Выбор модели и вывод

Выбранный вариант: **`03_histgb_regularized`** (`hist_gradient_boosting`).
Его преимущество относительно линейного baseline по ROC-AUC:
**+2.18 процентного пункта** на validation.

В отличие от baseline, бустинг способен учитывать нелинейные зависимости и
взаимодействия признаков. Более регуляризованная конфигурация проверяет,
помогают ли меньшие деревья и более сильный штраф; вывод о её полезности
делается по метрикам выше.

**Финальная проверка только выбранной модели на официальном test:** ROC-AUC = **0.9254**, F1 = **0.7025**, Accuracy = **0.8705**.


## Скриншоты MLflow


1. Таблица запусков:
![alt text](HW-3_screenshots/table.png)

2. Параметры, теги и метрики лучшего запуска:
![alt text](HW-3_screenshots/info_tags.png)
![alt text](HW-3_screenshots/metrics.png)
![alt text](HW-3_screenshots/parametrs.png)


3. Вкладка Artifacts с `model/model.joblib` и native MLflow model:
![alt text](HW-3_screenshots/model_joblib.png)

4. Сравнение трёх запусков по val ROC-AUC и другим метрикам:
![alt text](HW-3_screenshots/compare_runs.png)


## Как повторить

Из корня репозитория:

```bash
uv lock --project HW-3
uv sync --project HW-3 --locked
# Восстановить данные data-v2 (на машине с доступным DVC remote):
dvc pull
uv run --project HW-3 --locked python HW-3/run_experiments.py
uv run --project HW-3 --locked python HW-3/show_ui.py
```

Локальная MLflow-база лежит в `HW-3/.mlflow/` и не коммитится в Git.
Скриншоты показывают фактические результаты локального запуска.
