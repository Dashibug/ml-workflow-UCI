"""Train stage of HW-4. Run from repository root via ``dvc repro``."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
# Reuse the same feature schema and preprocessing as HW-2 rather than copy ML code.
sys.path.insert(0, str(ROOT / "HW-2"))

from src.common import file_sha256, write_json  # noqa: E402
from src.modeling import make_pipeline, split_xy  # noqa: E402

CONFIG_PATH = ROOT / "HW-4/configs/model.yaml"
TRAIN_PATH = ROOT / "HW-2/data/processed/train.csv"
OUTPUT_DIR = ROOT / "HW-4/artifacts/train"


def load_model_config(path: Path = CONFIG_PATH) -> dict:
    """Validate the experiment config before starting a potentially long run."""
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping: {path}")
    if not isinstance(config.get("experiment_name"), str) or not config["experiment_name"]:
        raise ValueError("Missing experiment_name")
    if not isinstance(config.get("random_state"), int):
        raise ValueError("random_state must be an integer")
    model = config.get("model")
    if not isinstance(model, dict) or model.get("name") not in {
        "hist_gradient_boosting",
        "logistic_regression",
    }:
        raise ValueError("model.name must be hist_gradient_boosting or logistic_regression")
    if not isinstance(model.get("params"), dict):
        raise ValueError("model.params must be a mapping")
    return config


def run_train(
    config_path: Path = CONFIG_PATH,
    train_path: Path = TRAIN_PATH,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    """Fit on train only; write the cached model and deterministic provenance."""
    config = load_model_config(config_path)
    if not train_path.is_file():
        raise FileNotFoundError(f"Missing {train_path}. Run 'dvc repro' from the repository root.")
    frame = pd.read_csv(train_path)
    features, target = split_xy(frame)
    model = make_pipeline(config)
    print(
        f"[train_hw4] algorithm={config['model']['name']}; "
        f"n_train={len(frame)}; params={config['model']['params']}",
        flush=True,
    )
    model.fit(features, target)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_file = output_dir / "model.joblib"
    joblib.dump(model, model_file)
    write_json(
        {
            "experiment_name": config["experiment_name"],
            "model": config["model"],
            "random_state": config["random_state"],
            "n_train": len(frame),
            "positive_rate_train": round(float(target.mean()), 6),
            "train_sha256": file_sha256(train_path),
        },
        output_dir / "train_info.json",
    )
    print(f"[train_hw4] Model saved: {model_file}", flush=True)
    return model_file


if __name__ == "__main__":
    run_train()
