"""Evaluate stage of HW-4: measure validation metrics using the trained model."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "HW-2"))

from src.common import file_sha256, read_json, write_json  # noqa: E402
from src.metrics import calculate_metrics  # noqa: E402
from src.modeling import split_xy  # noqa: E402

MODEL_FILE = ROOT / "HW-4/artifacts/train/model.joblib"
TRAIN_INFO_FILE = ROOT / "HW-4/artifacts/train/train_info.json"
VALIDATION_FILE = ROOT / "HW-2/data/processed/val.csv"
OUTPUT_FILE = ROOT / "HW-4/metrics.json"


def run_evaluate(
    model_file: Path = MODEL_FILE,
    train_info_file: Path = TRAIN_INFO_FILE,
    validation_file: Path = VALIDATION_FILE,
    output_file: Path = OUTPUT_FILE,
) -> dict:
    """Write stable validation metrics without touching the official test split."""
    for path in (model_file, train_info_file, validation_file):
        if not path.is_file():
            raise FileNotFoundError(f"Required input is missing: {path}")
    model = joblib.load(model_file)  # Only load locally trained, trusted joblib files.
    frame = pd.read_csv(validation_file)
    x_val, y_val = split_xy(frame)
    scored = calculate_metrics(model, x_val, y_val)
    train_info = read_json(train_info_file)
    result = {
        "val_roc_auc": scored["roc_auc"],
        "val_f1": scored["f1"],
        "val_accuracy": scored["accuracy"],
        "val_precision": scored["precision"],
        "val_recall": scored["recall"],
        "val_log_loss": scored["log_loss"],
        "n_train": train_info["n_train"],
        "n_val": scored["n_rows"],
    }
    write_json(result, output_file)
    print(
        f"[evaluate_hw4] val ROC-AUC={result['val_roc_auc']:.4f}; "
        f"F1={result['val_f1']:.4f}; val_sha256={file_sha256(validation_file)}",
        flush=True,
    )
    print(f"[evaluate_hw4] Metrics saved: {output_file}", flush=True)
    return result


if __name__ == "__main__":
    run_evaluate()
