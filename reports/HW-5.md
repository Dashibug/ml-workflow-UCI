# Отчёт HW-5 - CI для ML-проекта

## 1. Данные и конфигурация

UCI Adult, data-v2, seed=42, validation=25%. Train — 24420 строк, validation — 8141. Official test не использовали при выборе модели. Конфигурация: `HW-5/configs/model.yaml`. Локально и в CI одинаковый `uv.lock` и команды Ruff, pytest, подготовки данных и обучения.

## 2. Pipeline и quality gate

Jobs: lint, test, smoke-train. Обучение зависит от обеих проверок.

- Ошибка Ruff: ![alt text](HW-5_screenshots/ruff_error.png)
- Ошибка pytest: ![alt text](HW-5_screenshots/pytest_error.png)
- После исправления успешный пайплайн: ![alt text](HW-5_screenshots/pipeline_success.png)

## 3. GitLab Model experiments

Эксперимент `hw5-uci-adult`. Логируются гиперпараметры, метрики, SHA коммита, данные и связь с CI job.

| Модель | Validation ROC-AUC | F1 |
|---|---:|---:|
| Logistic Regression | 0.907218 | 0.671115 |
| HistGradientBoosting | 0.928818 | 0.716015 |

По результатам сравнения лучшей моделью выбран HistGradientBoosting. Прирост ROC-AUC относительно Logistic Regression составил 2,16 п.п., а F1 — 4,49 п.п.

Результаты обучения соответствуют результатам предыдущих домашних заданий, что подтверждает воспроизводимость ML-пайплайна в GitLab CI.

Лучшая модель зарегистрирована в GitLab Model Registry под именем uci-adult-hw5 с версией 0.1.0.

![alt text](HW-5_screenshots/run_metrics_hist_gradient_boosting.png)

![alt text](HW-5_screenshots/run_metrics_logistic_regression.png)

## 4. Model Registry и CI artifacts

Registry `uci-adult-hw5`, версия `0.1.0`. 

В Model Registry сохранены:
- model.joblib — обученная модель;
- metrics.json — метрики качества;
- dataset.json — описание и контрольные суммы данных.

[Опубликованная версия 0.1.0](https://gitlab.com/Dashibug/ml-workflow-uci/-/ml/models/3009430/versions/3028517#/artifacts)

![alt text](HW-5_screenshots/metrics_json.png)

## 5. Вывод

В рамках работы настроен автоматизированный CI-пайплайн в GitLab, который выполняет проверку качества кода, тестирование данных и обучение моделей. При возникновении ошибок Ruff или Pytest пайплайн завершается с ошибкой, блокируя дальнейшее обучение.

Для воспроизводимости локально и в CI используются одинаковые команды и зафиксированные версии зависимостей в uv.lock.

В GitLab Model Experiments сохраняются гиперпараметры, метрики, артефакты моделей и связь с CI job. По результатам сравнения лучшей моделью выбран HistGradientBoosting с ROC-AUC 0.928818 и F1 0.716015. Модель зарегистрирована в GitLab Model Registry с версией 0.1.0 вместе с метриками и описанием датасета.

Таким образом, использование GitLab CI позволяет автоматизировать основные этапы ML-проекта, своевременно обнаруживать ошибки, обеспечивать воспроизводимость экспериментов и централизованно хранить результаты обучения.
