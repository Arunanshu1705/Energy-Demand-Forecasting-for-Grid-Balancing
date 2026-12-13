"""Check that the local hackathon dataset has the files needed by the pipelines."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config  # noqa: E402


def main() -> int:
    config = load_config()
    required_dirs = (config.train_dir, config.val_dir, config.test_dir, config.reference_file.parent)
    required_files = (
        config.reference_file,
        config.train_dir / "2025-09.parquet",
        config.val_aug_path,
        config.val_sep_path,
        config.test_path,
    )

    missing_dirs = [path for path in required_dirs if not path.is_dir()]
    missing_files = [path for path in required_files if not path.is_file()]
    if missing_dirs or missing_files:
        print("Local hackathon dataset is incomplete.")
        for path in missing_dirs:
            print(f"Missing directory: {path.relative_to(config.repo_root)}")
        for path in missing_files:
            print(f"Missing file: {path.relative_to(config.repo_root)}")
        print("Obtain the dataset through the authorized hackathon download process and place it under GRIDPULSE_DATA_ROOT.")
        return 1

    print(f"Dataset structure looks complete under {config.data_root.relative_to(config.repo_root)}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
