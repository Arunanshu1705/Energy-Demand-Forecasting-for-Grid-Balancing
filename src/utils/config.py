"""Centralized configuration loader for GridPulse AI."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


def find_repo_root(start: Path | None = None) -> Path:
    """Locate repository root by finding configs/pipeline.yaml or pyproject.toml."""
    current = (start or Path(__file__)).resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "configs" / "pipeline.yaml").exists() or (candidate / "pyproject.toml").exists():
            return candidate
    return Path.cwd().resolve()


@dataclass(frozen=True)
class PipelineConfig:
    """Typed pipeline configuration backed by YAML and environment overrides."""

    repo_root: Path
    data_root: Path
    train_dir: Path
    val_dir: Path
    test_dir: Path
    reference_file: Path
    artifacts_dir: Path
    outputs_dir: Path
    target_column: str
    key_columns: tuple[str, str]
    interval_minutes: int
    apply_multiplying_factor: bool
    expected_test_rows: int
    lag_steps_15m: tuple[int, ...]
    rolling_windows_15m: tuple[int, ...]
    categorical_columns: tuple[str, ...]
    cold_start_hierarchy: tuple[tuple[str, ...], ...]
    val_aug_file: str
    val_sep_file: str
    test_file: str
    duckdb_threads: int
    random_seed: int
    team_id: str
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def val_aug_path(self) -> Path:
        return self.val_dir / self.val_aug_file

    @property
    def val_sep_path(self) -> Path:
        return self.val_dir / self.val_sep_file

    @property
    def test_path(self) -> Path:
        return self.test_dir / self.test_file


def _resolve_path(repo_root: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (repo_root / p).resolve()


def load_config(config_path: Path | str | None = None) -> PipelineConfig:
    """Load YAML configuration and apply environment variable overrides."""
    repo_root = find_repo_root()
    load_dotenv(repo_root / ".env", override=False)

    cfg_file = Path(config_path) if config_path else (repo_root / "configs" / "pipeline.yaml")
    with cfg_file.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    paths_cfg = raw["paths"]
    proj_cfg = raw["project"]
    splits_cfg = raw["splits"]
    val_cfg = raw["validation"]
    feat_cfg = raw["features"]

    data_root_str = os.getenv("GRIDPULSE_DATA_ROOT", paths_cfg["data_root"])
    data_root = _resolve_path(repo_root, data_root_str)
    artifacts_dir = _resolve_path(repo_root, os.getenv("GRIDPULSE_ARTIFACTS_DIR", paths_cfg["artifacts_dir"]))
    outputs_dir = _resolve_path(repo_root, os.getenv("GRIDPULSE_OUTPUTS_DIR", paths_cfg["outputs_dir"]))

    if proj_cfg.get("apply_multiplying_factor", False):
        raise ValueError("apply_multiplying_factor must remain false to preserve Int-kWh-I scale.")

    return PipelineConfig(
        repo_root=repo_root,
        data_root=data_root,
        train_dir=data_root / paths_cfg["train_subdir"],
        val_dir=data_root / paths_cfg["val_subdir"],
        test_dir=data_root / paths_cfg["test_subdir"],
        reference_file=data_root / paths_cfg["reference_file"],
        artifacts_dir=artifacts_dir,
        outputs_dir=outputs_dir,
        target_column=proj_cfg["target_column"],
        key_columns=(proj_cfg["key_columns"][0], proj_cfg["key_columns"][1]),
        interval_minutes=int(proj_cfg["interval_minutes"]),
        apply_multiplying_factor=bool(proj_cfg["apply_multiplying_factor"]),
        expected_test_rows=int(val_cfg["expected_test_rows"]),
        lag_steps_15m=tuple(int(x) for x in feat_cfg["lag_steps_15m"]),
        rolling_windows_15m=tuple(int(x) for x in feat_cfg["rolling_windows_15m"]),
        categorical_columns=tuple(feat_cfg["categorical_columns"]),
        cold_start_hierarchy=tuple(tuple(grp) for grp in feat_cfg["cold_start_hierarchy"]),
        val_aug_file=splits_cfg["val_aug_file"],
        val_sep_file=splits_cfg["val_sep_file"],
        test_file=splits_cfg["test_file"],
        duckdb_threads=int(os.getenv("DUCKDB_THREADS", "4")),
        random_seed=int(os.getenv("RANDOM_SEED", "42")),
        team_id=os.getenv("GRIDPULSE_TEAM_ID", "TEAM_GRIDPULSE"),
        raw=raw,
    )
