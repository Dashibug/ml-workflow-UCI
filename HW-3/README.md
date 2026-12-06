# HW-3 - Трекинг экспериментов в MLflow

Три эксперимента с моделями для UCI Adult. Используется **одна и та же** подготовленная версия из ДЗ2 (`data-v2`, `val_size=0.25`). Данные не копируются в Git.

## Что сравниваем

| Эксперимент | Гипотеза |
|---|---|
| `01_baseline_logreg` | Линейный baseline из ДЗ1 |
| `02_histgb_hw1` | Нелинейный HistGradientBoosting с параметрами ДЗ1 повысит ROC-AUC |
| `03_histgb_regularized` | Меньшие деревья + более сильная регуляризация улучшат обобщение и уменьшат переобучение |

**Все три эксперимента получают одни и те же train (24 420) и validation (8 141)**. В коде проверяются SHA256 входных CSV (первые значения зафиксированы в `experiments.yaml`).

## Установка

Из **корня `ml-workflow-UCI`**, не из `HW-3`:

```bash
# Одноразово: если нет uv и dvc, установите их в своё окружение
uv lock --project HW-3
uv sync --project HW-3 --locked

# Восстановить подготовленные данные data-v2 из DVC
# Требуется рабочий DVC remote на текущем компьютере
dvc pull
```

Если локальный remote настроен только на исходном Mac, `dvc pull` в другом окружении не сработает — тогда используйте `dvc repro` с доступом к UCI. Не переключайте Git на `data-v2`, если в `main` уже находятся изменения ДЗ3: используйте `dvc pull` по текущему `dvc.lock`.

## Одной командой запускаем три runs

```bash
uv run --project HW-3 --locked python HW-3/run_experiments.py
```

Скрипт без ручной работы в UI:

- Проверяет `HW-2/data/processed/{train,val,test}.csv` по SHA256 версии `data-v2`.
- Обучает три модели, выбирает лучшую по validation ROC-AUC.
- Для каждого run сохраняет **params, val metrics, tags** (data version, Git commit, SHA256), **`model/model.joblib` в artifacts** и полноценную MLflow-модель `sklearn_pipeline`.
- После выбора оценивает только победителя на независимом test и записывает test-метрики в тот же run.
- Записывает отчёт с реальными числами в `reports/hw-3.md` (перезаписывает при повторном запуске).

Повторный запуск создаёт **новые три runs** в том же эксперименте: для скриншотов можно отфильтровать последние три.

## UI MLflow

В другом окне терминала:

```bash
uv run --project HW-3 --locked python HW-3/show_ui.py
```

Открой `http://127.0.0.1:5000` → эксперимент `uci-adult-hw3`. Посмотри таблицу runs, детали лучшего run, вкладку Artifacts/Models, Compare. Сделай 4 скриншота в `reports/screenshots/hw-3/`:

- `01-runs.png`
- `02-params-metrics.png`
- `03-model-artifacts.png`
- `04-compare.png`

Локальные данные MLflow лежат в `HW-3/.mlflow/`, **не добавляйте их в Git**. Тесты:

```bash
uv run --project HW-3 --locked python -m pytest -q HW-3/tests
```

## Git и сдача

Скрипт записывает SHA256 и commit в tags, а `reports/hw-3.md` содержит итоги и изображения. Перед финальным запуском желательно закоммитить исходный код, чтобы `git_dirty=false`, затем добавить отчёт и скриншоты и создать Git-тег `hw-3`. Детали выполнения — в `reports/hw-3.md`.
