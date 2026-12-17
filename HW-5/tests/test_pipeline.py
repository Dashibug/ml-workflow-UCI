"""Quality gate: validate actual prepared data and train a real small model."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HW2 = Path(__file__).resolve().parents[2] / "HW-2"
sys.path.insert(0, str(HW2))

from src.common import FEATURE_COLUMNS, PROCESSED_DIR, TARGET  # noqa: E402
from src.modeling import make_pipeline, split_xy  # noqa: E402


def test_data_schema_and_target():
    for filename, size in [("train.csv", 24420), ("val.csv", 8141)]:
        frame = pd.read_csv(PROCESSED_DIR / filename)
        assert len(frame) == size
        assert set(FEATURE_COLUMNS + [TARGET]) <= set(frame.columns)
        assert frame[TARGET].notna().all()
        assert set(frame[TARGET]) == {0, 1}
        assert 0.20 < frame[TARGET].mean() < 0.30
        x, y = split_xy(frame)
        assert list(x.columns) == FEATURE_COLUMNS
        assert len(x) == len(y)


def test_model_training_and_probabilities():
    train = pd.read_csv(PROCESSED_DIR / "train.csv").sample(n=1200, random_state=42)
    val = pd.read_csv(PROCESSED_DIR / "val.csv").sample(n=400, random_state=42)
    x_train, y_train = split_xy(train)
    x_val, y_val = split_xy(val)
    model = make_pipeline(
        {
            "random_state": 42,
            "model": {"name": "hist_gradient_boosting", "params": {"max_iter": 20}},
        }
    )
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_val)
    assert probabilities.shape == (len(val), 2)
    assert np.isfinite(probabilities).all()
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    assert roc_auc_score(y_val, probabilities[:, 1]) > 0.5
    #assert roc_auc_score(y_val, probabilities[:, 1]) > 1.0
