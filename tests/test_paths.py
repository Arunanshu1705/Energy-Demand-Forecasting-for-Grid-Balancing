"""Tests for centralized project paths and generated directory creation."""

from __future__ import annotations

from pathlib import Path

from src.utils import paths


def test_ensure_dir_creates_missing_directory_and_nested_parents(tmp_path: Path) -> None:
    target = tmp_path / "outputs" / "phaseX" / "reports"
    assert paths.ensure_dir(target) == target
    assert target.is_dir()


def test_ensure_dir_preserves_existing_contents(tmp_path: Path) -> None:
    target = tmp_path / "existing"
    target.mkdir()
    marker = target / "keep.txt"
    marker.write_text("keep", encoding="utf-8")

    assert paths.ensure_dir(target) == target
    assert marker.read_text(encoding="utf-8") == "keep"


def test_project_paths_do_not_depend_on_current_working_directory(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert paths.find_project_root() == paths.PROJECT_ROOT
    assert paths.OUTPUTS_DIR == paths.PROJECT_ROOT / "outputs"
    assert paths.ARTIFACTS_DIR == paths.PROJECT_ROOT / "artifacts"


def test_file_can_be_written_after_parent_creation(tmp_path: Path) -> None:
    output = tmp_path / "nested" / "report" / "result.json"
    assert paths.ensure_parent_dir(output) == output.parent
    output.write_text('{"ok": true}', encoding="utf-8")
    assert output.read_text(encoding="utf-8") == '{"ok": true}'


def test_path_module_contains_no_machine_specific_absolute_path() -> None:
    source = Path(paths.__file__).read_text(encoding="utf-8")
    assert "D:\\Energy Demand Forecasting for Grid Balancing" not in source
    assert "C:\\Users\\" not in source
