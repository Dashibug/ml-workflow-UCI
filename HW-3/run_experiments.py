"""Run three comparable UCI Adult experiments and log everything to local MLflow.

Usage from repository root:
    uv run --project HW-3 --locked python HW-3/run_experiments.py
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
import yaml
from mlflow.models import infer_signature

# Reuse EXACTLY the HW-2 preprocessing and scoring, without duplicating ML logic.
ROOT = Path(__file__).resolve().parents[1]
HW3 = ROOT / "HW-3"
HW2 = ROOT / "HW-2"
sys.path.insert(0, str(HW2))

from src.common import file_sha256  # noqa: E402
from src.metrics import calculate_metrics  # noqa: E402
from src.modeling import make_pipeline, split_xy  # noqa: E402

DATA_DIR = HW2 / "data" / "processed"
CONFIG_PATH = HW3 / "experiments.yaml"
MLFLOW_DIR = HW3 / ".mlflow"
REPORT_PATH = ROOT / "reports" / "hw-3.md"


def git_rev(revision: str = "HEAD") -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--verify", revision],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def git_is_dirty() -> bool:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
        text=True,
        capture_output=True,
        check=False,
    )
    return bool(result.stdout.strip()) if result.returncode == 0 else True


def load_experiment_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid configuration: {path}")
    runs = config.get("runs")
    if not isinstance(runs, list) or len(runs) != 3:
        raise ValueError("Exactly three experiments must be defined in runs")
    names = [entry.get("name") for entry in runs]
    if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != 3:
        raise ValueError("Each run must have a unique, nonempty name")
    if config.get("data_version") != "data-v2":
        raise ValueError("HW-3 is explicitly evaluated on DVC data-v2")
    return config


def verify_data(config: dict, data_dir: Path = DATA_DIR) -> tuple[dict, dict]:
    """Fail rather than silently compare models on the wrong DVC split."""
    info_path = data_dir / "data_info.json"
    if not info_path.exists():
        raise FileNotFoundError(
            "No HW-2 data found. From repository root run: dvc pull "
            "(or dvc repro if your local remote is unavailable)."
        )
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if info.get("seed") != 42 or float(
        info.get("validation_fraction_of_original_training", -1)
    ) != 0.25:
        raise ValueError("Expected data-v2: seed=42, val_size=0.25. Run dvc pull on main.")

    expected = config["expected_data"]
    frames: dict[str, pd.DataFrame] = {}
    actual_hashes: dict[str, str] = {}
    for split in ("train", "val", "test"):
        path = data_dir / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run dvc pull from repository root.")
        digest = file_sha256(path)
        if digest != expected[f"{split}_sha256"]:
            raise ValueError(
                f"Wrong {split} split SHA256 ({digest}). Expected DVC data-v2. "
                "Restore data-v2 with dvc pull or dvc checkout."
            )
        frames[split] = pd.read_csv(path)
        actual_hashes[split] = digest
        if len(frames[split]) != int(info["counts"][split]):
            raise ValueError(f"Count mismatch for {split}")
    return frames, actual_hashes


def setup_mlflow(experiment_name: str) -> str:
    MLFLOW_DIR.mkdir(parents=True, exist_ok=True)
    database = MLFLOW_DIR / "mlflow.db"
    artifact_store = MLFLOW_DIR / "artifacts"
    artifact_store.mkdir(exist_ok=True)
    tracking_uri = f"sqlite:///{database.resolve()}"
    mlflow.set_tracking_uri(tracking_uri)
    existing = mlflow.get_experiment_by_name(experiment_name)
    if existing is None:
        mlflow.create_experiment(
            experiment_name,
            artifact_location=artifact_store.resolve().as_uri(),
        )
    mlflow.set_experiment(experiment_name)
    return tracking_uri


def render_report(results: list[dict], data_hashes: dict, config: dict, git_commit: str) -> str:
    """Create a report containing only actually measured metrics, never invented values."""
    ranked = sorted(results, key=lambda row: row["val_roc_auc"], reverse=True)
    best = ranked[0]
    baseline = next(row for row in results if row["name"] == "01_baseline_logreg")
    delta_pp = 100 * (best["val_roc_auc"] - baseline["val_roc_auc"])
    rows = [
        "| Run | Модель | Val ROC-AUC | Val F1 | Val Accuracy |",
        "|---|---|---:|---:|---:|",
    ]
    for result in results:
        rows.append(
            f"| `{result['name']}` | `{result['model_name']}` | "
            f"{result['val_roc_auc']:.4f} | {result['val_f1']:.4f} | "
            f"{result['val_accuracy']:.4f} |"
        )
    test_text = (
        f"ROC-AUC = **{best['test_roc_auc']:.4f}**, "
        f"F1 = **{best['test_f1']:.4f}**, "
        f"Accuracy = **{best['test_accuracy']:.4f}**."
    )
    return f"""# ДЗ3 — трекинг экспериментов с MLflow

## Что сделано

Создан локальный MLflow Tracking с SQLite и локальным хранилищем artifacts.
Один запуск `python HW-3/run_experiments.py` обучает три модели на одинаковых
`train.csv` и `val.csv` из **DVC `{config['data_version']}`**. В каждом run записаны
конфигурация и параметры модели, метрики, SHA256 всех выборок,
Git commit и модель (native MLflow model + `model/model.joblib` в artifacts).

Варианты:

1. `01_baseline_logreg` — линейная логистическая регрессия из ДЗ1.
2. `02_histgb_hw1` — градиентный бустинг с параметрами ДЗ1, добавляет нелинейность.
3. `03_histgb_regularized` — бустинг с меньшими деревьями и более сильной регуляризацией.

## Данные и сравнимость

- Источник: UCI Adult, подготовка из `HW-2`.
- Git-тег версии данных: **`{config['data_version']}`**.
- Размеры: train **24 420**, validation **8 141**, официальный test **16 281**.
- Random state: **42**, один и тот же split и одинаковая предобработка для всех runs.
- SHA256 train: `{data_hashes['train']}`.
- SHA256 validation: `{data_hashes['val']}`.
- SHA256 test: `{data_hashes['test']}`.
- Git commit запуска: `{git_commit}`.

## Результаты экспериментов (validation)

{chr(10).join(rows)}

Победитель выбран **по validation ROC-AUC**, test не использовался при выборе.

## Выбор модели и вывод

Выбранный вариант: **`{best['name']}`** (`{best['model_name']}`).
Его преимущество относительно линейного baseline по ROC-AUC:
**{delta_pp:+.2f} процентного пункта** на validation.

В отличие от baseline, бустинг способен учитывать нелинейные зависимости и
взаимодействия признаков. Более регуляризованная конфигурация проверяет,
помогают ли меньшие деревья и более сильный штраф; вывод о её полезности
делается по метрикам выше, а не только по количеству запусков.

**Финальная проверка только выбранной модели на официальном test:** {test_text}

**Ограничения:** сравнение проведено на одном фиксированном разбиении;
отдельная проверка стабильности на других периодах/выборках не выполнялась.
На тестовую выборку не опирались при выборе модели и гиперпараметров.
На UCI Adult присутствуют социально-демографические признаки; высокое качество
классификации само по себе не доказывает справедливость решений для разных групп.

## Скриншоты MLflow (добавить вручную)

Добавь в `reports/screenshots/hw-3/` четыре изображения с этими именами,
чтобы следующие ссылки отображались в GitHub:

1. Таблица из трёх runs:

![MLflow: runs](screenshots/hw-3/01-runs.png)

2. Параметры, теги и метрики лучшего run:

![MLflow: parameters and metrics](screenshots/hw-3/02-params-metrics.png)

3. Вкладка Artifacts с `model/model.joblib` и native MLflow model:

![MLflow: model artifacts](screenshots/hw-3/03-model-artifacts.png)

4. Compare трёх runs по val ROC-AUC и другим метрикам:

![MLflow: experiment comparison](screenshots/hw-3/04-compare.png)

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
"""


def run_all(config_path: Path = CONFIG_PATH, write_report: bool = True) -> list[dict]:
    config = load_experiment_config(config_path)
    frames, hashes = verify_data(config)
    x_train, y_train = split_xy(frames["train"])
    x_val, y_val = split_xy(frames["val"])
    git_commit = git_rev()
    data_commit = git_rev("data-v2^{commit}")
    print(f"Tracking URI: {setup_mlflow(config['experiment_name'])}")
    print(f"Dataset: {config['data_version']} | train={len(y_train)} | val={len(y_val)}")
    if git_is_dirty():
        print("WARNING: tracked Git files have uncommitted changes. Commit before final screenshots.")

    results: list[dict] = []
    trained_models = {}
    for entry in config["runs"]:
        name = entry["name"]
        model_cfg = {"model": entry["model"], "random_state": config["random_state"]}
        with mlflow.start_run(run_name=name) as run:
            mlflow.set_tags(
                {
                    "hw": "hw-3",
                    "data_version": config["data_version"],
                    "data_git_tag_commit": data_commit,
                    "git_commit": git_commit,
                    "git_dirty": str(git_is_dirty()).lower(),
                    "train_sha256": hashes["train"],
                    "val_sha256": hashes["val"],
                    "test_sha256": hashes["test"],
                    "change_description": entry["description"],
                }
            )
            params = {
                "algorithm": entry["model"]["name"],
                "random_state": config["random_state"],
                "data_version": config["data_version"],
                "n_train": len(y_train),
                "n_val": len(y_val),
                **{f"model__{key}": value for key, value in entry["model"]["params"].items()},
            }
            mlflow.log_params(params)
            pipeline = make_pipeline(model_cfg)
            pipeline.fit(x_train, y_train)
            val_metrics = calculate_metrics(pipeline, x_val, y_val)
            mlflow.log_metrics(
                {f"val_{key}": float(val_metrics[key]) for key in (
                    "roc_auc", "f1", "accuracy", "precision", "recall", "log_loss"
                )}
            )
            mlflow.log_dict(val_metrics, "evaluation/validation_metrics.json")
            mlflow.log_dict(entry, "configuration/experiment.json")
            with tempfile.TemporaryDirectory(prefix="uci_hw3_") as tmp:
                saved_model = Path(tmp) / "model.joblib"
                joblib.dump(pipeline, saved_model)
                mlflow.log_artifact(str(saved_model), artifact_path="model")
            # Native MLflow model can also be opened or loaded from the UI.
            example = x_val.iloc[:5].copy()
            signature = infer_signature(example, pipeline.predict(example))
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="sklearn_pipeline",
                signature=signature,
                input_example=example,
                skops_trusted_types=["numpy.dtype", "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
                pip_requirements=[
                    "numpy==2.3.5", "pandas==2.2.3", "scikit-learn==1.8.0",
                    "scipy==1.17.0", "joblib==1.5.3",
                ],
            )
            summary = {
                "name": name,
                "model_name": entry["model"]["name"],
                "run_id": run.info.run_id,
                "val_roc_auc": val_metrics["roc_auc"],
                "val_f1": val_metrics["f1"],
                "val_accuracy": val_metrics["accuracy"],
            }
            results.append(summary)
            trained_models[name] = pipeline
            print(
                f"{name:27s} ROC-AUC={summary['val_roc_auc']:.4f} "
                f"F1={summary['val_f1']:.4f} run_id={summary['run_id']}"
            )

    best = max(results, key=lambda result: result["val_roc_auc"])
    x_test, y_test = split_xy(frames["test"])
    test_metrics = calculate_metrics(trained_models[best["name"]], x_test, y_test)
    # Resume the same run rather than creating a fourth experiment.
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.log_metrics(
            {f"test_{key}": float(test_metrics[key]) for key in (
                "roc_auc", "f1", "accuracy", "precision", "recall", "log_loss"
            )}
        )
        mlflow.log_dict(test_metrics, "evaluation/test_metrics.json")
        mlflow.set_tag("selected_best_by_val_roc_auc", "true")
    best.update(
        {
            "test_roc_auc": test_metrics["roc_auc"],
            "test_f1": test_metrics["f1"],
            "test_accuracy": test_metrics["accuracy"],
        }
    )
    print(f"Best by validation ROC-AUC: {best['name']}")
    print(f"Official test ROC-AUC={best['test_roc_auc']:.4f} F1={best['test_f1']:.4f}")

    if write_report:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(render_report(results, hashes, config, git_commit), encoding="utf-8")
        print(f"Report: {REPORT_PATH}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--no-report", action="store_true", help="Do not overwrite reports/hw-3.md")
    args = parser.parse_args()
    run_all(args.config, write_report=not args.no_report)


if __name__ == "__main__":
    main()
