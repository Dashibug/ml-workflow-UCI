# HW-5 — CI для ML-проекта

Датасет UCI Adult (Census Income), версия data-v2: seed=42, validation=25%, train=24420, validation=8141. Официальный test не используется для выбора модели. Подготовка данных, признаки и метрики переиспользованы из HW-2. Сравниваем Logistic Regression и HistGradientBoosting; выбираем по validation ROC-AUC.

## Локальный запуск из корня репозитория

Python 3.11.8. Один раз сформируйте и закоммитьте `HW-5/uv.lock`:

```bash
uv lock --project HW-5 --python 3.11.8
uv sync --project HW-5 --locked
uv run --project HW-5 --locked ruff check HW-5 --fix
uv run --project HW-5 --locked ruff format HW-5
```

Проверки и обучение — те же команды, что и в GitLab CI:

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
uv run --project HW-5 --locked ruff check HW-5
uv run --project HW-5 --locked ruff format --check HW-5
uv run --project HW-5 --locked python HW-5/prepare.py
uv run --project HW-5 --locked python -m pytest -q HW-5/tests
uv run --project HW-5 --locked python HW-5/train.py
```

По умолчанию локальный MLflow сохраняется в `HW-5/.mlflow`, результаты — в `HW-5/metrics.json`, модели — в `HW-5/artifacts/`. Не коммитить их. Для обращения к GitLab задаются переменные `MLFLOW_TRACKING_URI` и `MLFLOW_TRACKING_TOKEN`. Без них локальный запуск не требует токена. В GitLab CI отсутствие переменных считается ошибкой.

## GitLab CI

В корне `.gitlab-ci.yml`. Jobs `lint` и `test` выполняются параллельно; `smoke-train` запускается на основной ветке после обеих проверок. Merge requests запускают проверки, но не публикуют модели. В CI применяется тот же lock-файл. Данные загружаются с UCI через код HW-2 (локальный DVC remote недоступен runner). 

В Settings → CI/CD → Variables должны быть `MLFLOW_TRACKING_URI` (URL проекта MLflow) и `MLFLOW_TRACKING_TOKEN` (masked, API access). Для protected variables основная ветка должна быть protected.

Эксперимент `hw5-uci-adult` содержит два run. В каждом: гиперпараметры, метрики, `model.joblib`, `metrics.json`, `dataset.json`, git commit и `gitlab.CI_JOB_ID`. `joblib` загружать только из доверенного источника.

Registry `uci-adult-hw5`, версия `0.1.0`: публикуется победитель первого успешного релиза. GitLab создаёт отдельный run для версии, куда загружаются модель, метрики, описание датасета и ссылка на исходный run. Повторный запуск не перезаписывает существующий полный релиз. Если изменили обучение, новая модель требует новой SemVer-версии; для ДЗ сохраняем 0.1.0. Если создание версии прервалось, проверяем её в UI; неполный учебный релиз можно удалить вручную после проверки, затем повторить job.

CI сохраняет итоговый `HW-5/metrics.json` как artifact. Модельный файл содержит весь sklearn Pipeline с preprocessing.

## Проверка quality gate

После первого успешного pipeline временно добавьте в `HW-5/train.py` неиспользуемый импорт `import random` и запушьте изменение в main. Lint должен упасть, smoke-train не должен стартовать. Удалите импорт, затем временно измените проверку размера train в тесте с 24420 на 24421 (в тесте, не в данных). Новый pipeline должен упасть в test. Верните 24420, запустите проверки и запушьте. Сохраните скриншоты двух падений и успешного pipeline. Не используйте allow_failure.

## Ссылки

- [Pipelines](https://gitlab.com/Dashibug/ml-workflow-UCI/-/pipelines) — после проверки добавьте в корневой README прямую ссылку на успешный pipeline.
- [Model experiments](https://gitlab.com/Dashibug/ml-workflow-UCI/-/ml/experiments)
- [Model registry](https://gitlab.com/Dashibug/ml-workflow-UCI/-/ml/models)
- [GitLab MLflow compatibility](https://docs.gitlab.com/user/project/ml/experiment_tracking/mlflow_client/)
- [Отчёт](../reports/hw-5.md)
