
"""DVC stage: download and verify UCI Adult data."""

from __future__ import annotations

import time

from src.common import RAW_DIR, file_sha256
from src.prepare_data import SOURCES, download_if_needed


def main() -> None:
    for attempt in range(1, 4):
        try:
            download_if_needed(RAW_DIR)
            break
        except RuntimeError:
            if attempt == 3:
                raise
            print(f"Download failed, retry {attempt}/3")
            time.sleep(2**attempt)

    for filename in SOURCES:
        path = RAW_DIR / filename
        print(f"{path}: sha256={file_sha256(path)}")

    print("get_data finished")


if __name__ == "__main__":
    main()
