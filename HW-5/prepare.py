"""Run the existing HW-2 data preparation with the HW-5 environment."""

import subprocess
import sys
import time
from pathlib import Path

HW2 = Path(__file__).resolve().parents[1] / "HW-2"


def main():
    for attempt in range(3):
        try:
            subprocess.run([sys.executable, "-m", "src.get_data"], cwd=HW2, check=True)
            break
        except subprocess.CalledProcessError:
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))
    subprocess.run([sys.executable, "-m", "src.prepare_configured"], cwd=HW2, check=True)


if __name__ == "__main__":
    main()
