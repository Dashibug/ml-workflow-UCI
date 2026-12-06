"""Small checks that prevent invalid experimental comparisons."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_experiments import load_experiment_config  # noqa: E402


def test_exactly_three_unique_runs() -> None:
    path = Path(__file__).resolve().parents[1] / "experiments.yaml"
    config = load_experiment_config(path)
    assert len({run["name"] for run in config["runs"]}) == 3
    assert config["data_version"] == "data-v2"


def test_reject_bad_data_version(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[1] / "experiments.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["data_version"] = "data-v1"
    changed = tmp_path / "wrong.yaml"
    changed.write_text(yaml.safe_dump(config), encoding="utf-8")
    with pytest.raises(ValueError, match="data-v2"):
        load_experiment_config(changed)
