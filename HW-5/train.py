"""Train comparable candidates, log runs and publish the selected release."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

HW5 = Path(__file__).resolve().parent
ROOT = HW5.parent
HW2 = ROOT / "HW-2"
sys.path.insert(0, str(HW2))

from src.common import PROCESSED_DIR, file_sha256  # noqa: E402
from src.metrics import calculate_metrics  # noqa: E402
from src.modeling import make_pipeline, split_xy  # noqa: E402

CONFIG = HW5 / "configs/model.yaml"
ARTIFACTS = HW5 / "artifacts"


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def git_commit():
    if os.getenv("CI_COMMIT_SHA"):
        return os.environ["CI_COMMIT_SHA"]
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def tags():
    result = {"git_commit": git_commit(), "data_version": "data-v2"}
    if os.getenv("GITLAB_CI"):
        result["gitlab.CI_JOB_ID"] = os.environ["CI_JOB_ID"]
        result["ci_pipeline_id"] = os.environ["CI_PIPELINE_ID"]
    return result


def load_data():
    config = yaml.safe_load((HW2 / "configs/data.yaml").read_text())
    if config["seed"] != 42 or config["val_size"] != 0.25:
        raise ValueError("HW-5 requires HW-2 data-v2: seed=42, val_size=0.25")
    train_path = PROCESSED_DIR / "train.csv"
    val_path = PROCESSED_DIR / "val.csv"
    train, val = pd.read_csv(train_path), pd.read_csv(val_path)
    x_train, y_train = split_xy(train)
    x_val, y_val = split_xy(val)
    if (len(train), len(val)) != (24420, 8141):
        raise ValueError("Unexpected split sizes for data-v2")
    if set(y_train) != {0, 1} or set(y_val) != {0, 1}:
        raise ValueError("Both target classes must be present in each split")
    metadata = {
        "dataset": "UCI Adult (Census Income)",
        "source": "https://doi.org/10.24432/C5XW20",
        "version": "data-v2",
        "seed": 42,
        "val_size": 0.25,
        "n_train": len(train),
        "n_val": len(val),
        "train_sha256": file_sha256(train_path),
        "val_sha256": file_sha256(val_path),
        "test_used": False,
    }
    return x_train, y_train, x_val, y_val, metadata


def log_candidate(config, candidate, data):
    x_train, y_train, x_val, y_val, metadata = data
    name = candidate["name"]
    folder = ARTIFACTS / name
    folder.mkdir(parents=True, exist_ok=True)
    params = {
        "model": name,
        "random_state": config["random_state"],
        "data_version": metadata["version"],
        "n_train": metadata["n_train"],
        "n_val": metadata["n_val"],
        **candidate["params"],
    }
    with mlflow.start_run(run_name=name) as run:
        for key, value in tags().items():
            mlflow.set_tag(key, value)
        mlflow.log_params(params)
        model = make_pipeline({"random_state": config["random_state"], "model": candidate})
        model.fit(x_train, y_train)
        raw = calculate_metrics(model, x_val, y_val)
        metrics = {
            f"val_{key}": float(value)
            for key, value in raw.items()
            if isinstance(value, (int, float)) and key != "n_rows"
        }
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError("Non-finite validation metric")
        mlflow.log_metrics(metrics)
        joblib.dump(model, folder / "model.joblib")
        write_json(folder / "metrics.json", metrics)
        write_json(folder / "dataset.json", metadata)
        for path in (folder / "model.joblib", folder / "metrics.json", folder / "dataset.json"):
            mlflow.log_artifact(str(path))
        print(f"{name}: {metrics}; run_id={run.info.run_id}", flush=True)
        return {
            "name": name,
            "run_id": run.info.run_id,
            "params": params,
            "metrics": metrics,
        }


def missing(exc):
    return exc.error_code in {"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND"} or (
        exc.get_http_status_code() == 404
    )


def register_release(config, best, metadata):
    client = MlflowClient()
    name, version = config["registry_name"], config["registry_version"]
    try:
        client.get_registered_model(name)
    except MlflowException as exc:
        if not missing(exc):
            raise
        client.create_registered_model(name, description="UCI Adult income classification")
    try:
        existing = client.get_model_version(name, version)
    except MlflowException as exc:
        if not missing(exc):
            raise
    else:
        # Never overwrite an already released semantic version.
        previous = client.get_run(existing.run_id)
        files = {item.path for item in client.list_artifacts(existing.run_id)}
        required = {"model.joblib", "metrics.json", "dataset.json"}
        if not required <= files or "val_roc_auc" not in previous.data.metrics:
            raise RuntimeError(f"Registry {name}:{version} is incomplete; inspect it in GitLab")
        print(f"Registry {name}:{version} already exists; keeping original release")
        return {"name": name, "version": version, "run_id": existing.run_id, "created": False}
    description = (
        f"UCI Adult, data-v2, seed=42, train={metadata['n_train']}, "
        f"validation={metadata['n_val']}; best by validation ROC-AUC: {best['name']}. "
        f"Source experiment run: {best['run_id']}. Dataset: {metadata['source']}"
    )
    release = client.create_model_version(
        name, source="", description=description, tags={"gitlab.version": version}
    )
    run_id = release.run_id
    for key, value in best["params"].items():
        client.log_param(run_id, key, value)
    for key, value in best["metrics"].items():
        client.log_metric(run_id, key, value)
    for key, value in {**tags(), "source_run_id": best["run_id"]}.items():
        client.set_tag(run_id, key, value)
    for filename in ("model.joblib", "metrics.json", "dataset.json"):
        client.log_artifact(run_id, str(ARTIFACTS / best["name"] / filename))
    print(f"Registered {name}:{version}; run_id={run_id}")
    return {"name": name, "version": version, "run_id": run_id, "created": True}


def main():
    config = yaml.safe_load(CONFIG.read_text())
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    if os.getenv("GITLAB_CI") and not all(
        os.getenv(key) for key in ("MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_TOKEN")
    ):
        raise RuntimeError("Set MLFLOW_TRACKING_URI and MLFLOW_TRACKING_TOKEN in GitLab CI")
    if not os.getenv("MLFLOW_TRACKING_URI"):
        local = HW5 / ".mlflow"
        local.mkdir(exist_ok=True)
        mlflow.set_tracking_uri(local.as_uri())
    data = load_data()
    mlflow.set_experiment(config["experiment_name"])
    results = [log_candidate(config, candidate, data) for candidate in config["models"]]
    best = max(results, key=lambda item: item["metrics"]["val_roc_auc"])
    summary = {"dataset": data[-1], "candidates": results, "best": best, "tags": tags()}
    write_json(HW5 / "metrics.json", summary)
    if os.getenv("GITLAB_CI"):
        summary["registry"] = register_release(config, best, data[-1])
        write_json(HW5 / "metrics.json", summary)
    print(f"Best: {best['name']}; ROC-AUC={best['metrics']['val_roc_auc']}")


if __name__ == "__main__":
    main()
