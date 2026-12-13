"""Centralized project paths and generated-directory management."""

from __future__ import annotations

from pathlib import Path


def find_project_root(start: Path | None = None) -> Path:
    """Find the repository root from this module or a supplied path."""
    current = (start or Path(__file__)).resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        if (candidate / "configs" / "pipeline.yaml").is_file() or (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate project root starting from {current}")


PROJECT_ROOT = find_project_root()
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

OUTPUT_DIRS = {
    "phase2": OUTPUTS_DIR / "phase2",
    "phase3": OUTPUTS_DIR / "phase3",
    "phase4": OUTPUTS_DIR / "phase4",
    "phase5": OUTPUTS_DIR / "phase5",
    "predictions": OUTPUTS_DIR / "predictions",
    "evaluation": OUTPUTS_DIR / "evaluation",
    "reports": OUTPUTS_DIR / "reports",
    "logs": OUTPUTS_DIR / "logs",
}
ARTIFACT_DIRS = {
    "phase4": ARTIFACTS_DIR / "phase4",
    "phase5": ARTIFACTS_DIR / "phase5",
    "models": ARTIFACTS_DIR / "models",
}


def ensure_dir(path: Path | str) -> Path:
    """Create a directory and its parents if needed; preserve existing contents."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def ensure_output_dir(name: str) -> Path:
    """Create and return a named output directory."""
    try:
        path = OUTPUT_DIRS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown output directory: {name}") from exc
    return ensure_dir(path)


def ensure_artifact_dir(name: str) -> Path:
    """Create and return a named artifact directory."""
    try:
        path = ARTIFACT_DIRS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown artifact directory: {name}") from exc
    return ensure_dir(path)


def ensure_parent_dir(path: Path | str) -> Path:
    """Create the parent directory for a file path and return that parent."""
    return ensure_dir(Path(path).parent)
