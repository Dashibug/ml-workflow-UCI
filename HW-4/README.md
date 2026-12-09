# HW-4 — Автоматизация ML-пайплайна

**Датасет:** UCI Adult. **Инструмент:** DVC Pipeline. **Цель:** связать загрузку, подготовку, обучение и оценку в один DAG, чтобы пересчитывались только затронутые этапы.

## Структура и источники

В ДЗ2 уже реализованы `get_data` и `prepare_data`, а исходные и обработанные файлы находятся в `HW-2/data/`. Для ДЗ4 добавлены два новых этапа:

```text
get_data  -->  prepare_data  -->  train_hw4  -->  evaluate_hw4
(UCI)         (train/val/test)     (model.joblib)     (metrics.json)
```

Скрипты `HW-4/src/train.py` и `HW-4/src/evaluate.py` переиспользуют `HW-2/src/modeling.py` и `HW-2/src/metrics.py`. Так мы сохраняем одинаковую схему признаков и предобработку без дублирования кода.

Обучение идёт **только на train**, а `evaluate_hw4` считает метрики **только на validation**. Официальный test не используем при переборе гиперпараметров.

## 1. Установка

Команды выполняются в **корне** репозитория `ml-workflow-UCI`:

```bash
source .venv/bin/activate
python -m pip install -r HW-4/requirements-dev.txt
```

Если базовое окружение уже содержит DVC, pandas, scikit-learn и pytest после ДЗ2, повторная установка не нужна.

## 2. Подключение новых этапов к DVC

```bash
python HW-4/install_pipeline.py
# Повторный запуск install_pipeline.py безопасен: он не дублирует этапы.
dvc dag
dvc status
```

`install_pipeline.py` добавляет `train_hw4` и `evaluate_hw4` в **корневой** `dvc.yaml`, сохраняя исходные этапы ДЗ2. Файл `HW-4/dvc_stages.yaml` содержит именно добавляемые определения.

## 3. Первый запуск

```bash
dvc repro
dvc metrics show
cat HW-4/metrics.json
```

Первые два этапа могут быть пропущены, если данные ДЗ2 уже подготовлены: это корректно. **На первом запуске ДЗ4** должны исполниться `train_hw4` и `evaluate_hw4`, создав:

```text
HW-4/artifacts/train/model.joblib
HW-4/artifacts/train/train_info.json
HW-4/metrics.json
```

В `HW-4/configs/model.yaml` зафиксированы `random_state=42` и гиперпараметры `HistGradientBoostingClassifier`. `HW-4/metrics.json` — маленький человекочитаемый файл с validation ROC-AUC, F1 и другими метриками; он хранится в Git. Бинарная модель хранится в DVC-кеше и может быть опубликована через `dvc push`.

## 4. Повторный запуск без изменений

```bash
dvc repro
dvc status
```

Ожидаем `Data and pipelines are up to date` или сообщения `Stage ... didn't change, skipping`. **Ни одно обучение не должно стартовать повторно.** Это поведение DVC — проверка зависимостей и контрольных сумм.

## 5. Проверка выборочного пересчёта

Открой `HW-4/configs/model.yaml` и измени одно значение:

```yaml
model:
  name: hist_gradient_boosting
  params:
    max_iter: 150
    learning_rate: 0.08
    max_leaf_nodes: 15  # было 31
    l2_regularization: 0.1
```

После изменения выполни:

```bash
dvc status
dvc repro
dvc status
```

Должны заново выполниться **только** `train_hw4` и `evaluate_hw4`. `get_data` и `prepare_data` должны быть пропущены: их входы не менялись.

Параметры отслеживаются DVC через секцию `params` в корневом `dvc.yaml`, поэтому изменение `max_leaf_nodes` действительно инвалидирует обучение, а не просто обновляет текст конфигурации.

## 6. Проверка обработки ошибки (дополнительное доказательство)

В `HW-4/configs/model.yaml` временно поставь `max_leaf_nodes: 1` (недопустимо для `HistGradientBoostingClassifier`) и выполни:

```bash
dvc repro
```

Ожидается ошибка на этапе `train_hw4` и сообщение DVC о неуспешном воспроизведении. **`evaluate_hw4` не должен выполняться после ошибки обучения**. Верни корректное значение (`15` или `31`) и снова запусти `dvc repro`.

Не используй `dvc repro --force` для демонстрации кеширования: флаг намеренно заставляет пересчитать этапы, даже если входы не изменились.

## 7. Проверка тестов

```bash
python -m pytest -q HW-4/tests
```

## 8. Сохранение и сдача

```bash
dvc push
# Проверить отслеживаемые файлы перед коммитом
git status --short
git ls-files HW-4/artifacts

git add dvc.yaml dvc.lock HW-4 reports/hw-4.md reports/screenshots/hw-4
git commit -m "HW4: automated DVC ML pipeline"
git push origin main
git tag hw-4
git push origin hw-4
```

**Важно:** `HW-4/artifacts/` не добавляется в Git, а `HW-4/metrics.json` — добавляется. В отчёте `reports/hw-4.md` приложи скриншоты DAG, первого запуска, повторного запуска без пересчёта и пересчёта после изменения параметра.
