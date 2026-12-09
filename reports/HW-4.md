# Отчёт по HW-4 - Автоматизация ML-пайплайна

## Задача

Объединить получение данных, подготовку, обучение и оценку модели UCI Adult в один воспроизводимый DVC Pipeline. Проверить правильный порядок этапов, пропуск неизменённых этапов и выборочный пересчёт после изменения гиперпараметра.

## Архитектура

```text
get_data -> prepare_data -> train_hw4 -> evaluate_hw4
```
![alt text](HW-4_screenshots/dvc_dag.png)

- **get_data** — скачивание и проверка UCI Adult (реализация HW-2).
- **prepare_data** — train/validation и неизменённый официальный test (реализация HW-2).
- **train_hw4** — обучение HistGradientBoosting по `HW-4/configs/model.yaml`; результат — `HW-4/artifacts/train/model.joblib`.
- **evaluate_hw4** — оценка на validation; результат — `HW-4/metrics.json`.

## Данные и конфигурация

Используется подготовленная версия данных ДЗ2, `data-v2`: train — **24 420**, validation — **8 141**, test — **16 281** строк. Параметры модели вынесены в `HW-4/configs/model.yaml`, включая `max_iter`, `learning_rate`, `max_leaf_nodes` и `l2_regularization`.

## Демонстрация первого запуска

Команда: `dvc repro`. Этапы `train_hw4` и `evaluate_hw4` создали модель и метрики.

![alt text](HW-4_screenshots/first_run.png)

## Повторный запуск без изменений

Команда: `dvc repro`. **Зафиксировать реальный вывод** о том, что этапы пропущены, и модель не переобучалась.

![alt text](HW-4_screenshots/cache.png)

## Изменение параметра и выборочный пересчёт

Изменён только `model.params.max_leaf_nodes`: **31 → 15**. После `dvc repro` должны выполняться `train_hw4` и `evaluate_hw4`; `get_data` и `prepare_data` не должны повторяться. Зафиксировать фактический вывод и новые метрики.

![alt text](HW-4_screenshots/param_change.png)

## Обработка ошибок

При недопустимом параметре обучения (`max_leaf_nodes: 1`) этап `train_hw4` падает, и DVC не запускает зависимый `evaluate_hw4`. 

![alt text](HW-4_screenshots/errors.png)

![alt text](HW-4_screenshots/fix_errors.png)


## Вывод

С помощью DVC не повторяем неизменённые этапы и автоматически пересчитываем зависимые этапы при изменении модели или данных. Граф зависимостей и параметры хранятся в Git, бинарная модель - в DVC cache/remote. Для выбора гиперпараметров используется validation; официальный test не применяется при каждом эксперименте.
