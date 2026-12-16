# Отчёт HW-5 — CI для ML-проекта

## 1. Данные и конфигурация

UCI Adult, data-v2, seed=42, validation=25%. Train — 24420 строк, validation — 8141. Official test не использовали при выборе модели. Конфигурация: `HW-5/configs/model.yaml`. Локально и в CI одинаковый `uv.lock` и команды Ruff, pytest, подготовки данных и обучения.

## 2. Pipeline и quality gate

Jobs: lint, test, smoke-train. Обучение зависит от обеих проверок.

- Успешный pipeline: TODO (прямая ссылка).
- Ошибка Ruff: TODO (ссылка и скриншот).
- Ошибка pytest: TODO (ссылка и скриншот).
- После исправления: TODO (скриншот).

## 3. GitLab Model experiments

Эксперимент `hw5-uci-adult`. Логируются гиперпараметры, метрики, SHA коммита, данные и связь с CI job.

| Модель | Validation ROC-AUC | F1 | Run ID |
|---|---:|---:|---|
| Logistic Regression | TODO | TODO | TODO |
| HistGradientBoosting | TODO | TODO | TODO |

TODO: добавить ссылки и скриншоты run, параметров, метрик и файлов. Выбрать победителя по фактическому ROC-AUC.

## 4. Model Registry и CI artifacts

Registry `uci-adult-hw5`, версия `0.1.0`. TODO: ссылка на опубликованную версию, фактическое имя лучшей модели, метрики, описание датасета, скриншот файлов версии. TODO: показать `metrics.json` из CI artifacts.

## 5. Вывод

TODO: сформулировать по фактическим результатам CI и quality gate, не по ожидаемым результатам.
