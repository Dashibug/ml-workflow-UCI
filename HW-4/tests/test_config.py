"""Fast, offline checks for the HW-4 configuration and DVC stage installer."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_script(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_model_config_has_valid_hyperparameters():
    module = load_script("hw4_train", ROOT / "HW-4/src/train.py")
    config = module.load_model_config()
    assert config["random_state"] == 42
    assert config["model"]["name"] == "hist_gradient_boosting"
    assert config["model"]["params"]["max_leaf_nodes"] >= 2


def test_model_config_fails_on_invalid_name(tmp_path: Path):
    module = load_script("hw4_train_invalid", ROOT / "HW-4/src/train.py")
    invalid = tmp_path / "invalid.yaml"
    invalid.write_text("experiment_name: example\nrandom_state: 42\nmodel:\n  name: invalid\n  params: {}\n")
    with pytest.raises(ValueError, match="model.name"):
        module.load_model_config(invalid)


def test_dvc_stages_and_dependencies():
    data = yaml.safe_load((ROOT / "HW-4/dvc_stages.yaml").read_text())
    train = data["stages"]["train_hw4"]
    evaluate = data["stages"]["evaluate_hw4"]
    assert "HW-2/data/processed" in train["deps"]
    assert "HW-4/artifacts/train" in evaluate["deps"]
    assert "HW-4/metrics.json" in evaluate["metrics"][0]


def test_installer_preserves_existing_stages(tmp_path: Path):
    module = load_script("hw4_install", ROOT / "HW-4/install_pipeline.py")
    base_file = tmp_path / "dvc.yaml"
    base_file.write_text(
        yaml.safe_dump({"stages": {"get_data": {"cmd": "echo raw"}, "prepare_data": {"cmd": "echo prep"}}})
    )
    addition_file = ROOT / "HW-4/dvc_stages.yaml"
    stages = module.install(base_file, addition_file)
    assert stages == ["get_data", "prepare_data", "train_hw4", "evaluate_hw4"]
    assert module.install(base_file, addition_file) == stages
    merged = yaml.safe_load(base_file.read_text())
    assert merged["stages"]["get_data"] == {"cmd": "echo raw"}
