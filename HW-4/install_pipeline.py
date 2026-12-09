"""Add HW-4 stages to the existing root dvc.yaml without replacing HW-2 stages."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BASE_FILE = ROOT / "dvc.yaml"
ADDITION_FILE = ROOT / "HW-4/dvc_stages.yaml"


def install(base_file: Path = BASE_FILE, addition_file: Path = ADDITION_FILE) -> list[str]:
    if not base_file.is_file():
        raise FileNotFoundError(f"Missing {base_file}; run inside the original DVC repository")
    base = yaml.safe_load(base_file.read_text(encoding="utf-8")) or {}
    addition = yaml.safe_load(addition_file.read_text(encoding="utf-8")) or {}
    if not isinstance(base.get("stages"), dict) or not isinstance(addition.get("stages"), dict):
        raise ValueError("Both YAML files must contain a 'stages' mapping")
    if not {"get_data", "prepare_data"}.issubset(base["stages"]):
        raise ValueError("Root dvc.yaml must retain the existing HW-2 get_data/prepare_data stages")
    for name, stage in addition["stages"].items():
        if name in base["stages"] and base["stages"][name] != stage:
            raise ValueError(f"Existing stage {name!r} differs; refusing to overwrite it")
        base["stages"][name] = stage
    base_file.write_text(
        yaml.safe_dump(base, allow_unicode=True, sort_keys=False, width=110),
        encoding="utf-8",
    )
    return list(base["stages"])


if __name__ == "__main__":
    stages = install()
    print("DVC stages installed: " + " -> ".join(stages))
    print("Run 'dvc dag' and 'dvc repro' from the repository root.")
