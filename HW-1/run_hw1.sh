#!/usr/bin/env bash
set -euo pipefail

# Start from the HW-1 directory regardless of the caller's current directory.
cd "$(dirname "$0")"

uv sync --locked --group dev
uv run --locked python -m pytest -q
uv run --locked python -m src.prepare_data
uv run --locked python -m src.train --config configs/baseline.yaml
uv run --locked python -m src.train --config configs/experiment.yaml
uv run --locked python -m src.compare
uv run --locked python -m src.evaluate --config configs/experiment.yaml
