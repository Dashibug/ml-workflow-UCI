"""Open the local MLflow server (available at http://127.0.0.1:5000)."""

from __future__ import annotations

import subprocess
from pathlib import Path

HW3 = Path(__file__).resolve().parent
DB = HW3 / ".mlflow" / "mlflow.db"


def main() -> None:
    if not DB.exists():
        raise FileNotFoundError("No MLflow database. First run HW-3/run_experiments.py")
    uri = f"sqlite:///{DB.resolve()}"
    print("MLflow UI: http://127.0.0.1:5000")
    subprocess.run(
        [
            "mlflow", "server", "--backend-store-uri", uri,
            "--host", "127.0.0.1", "--port", "5000",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
