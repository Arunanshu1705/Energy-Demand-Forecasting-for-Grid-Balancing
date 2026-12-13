"""Tests for Phase 3 EDA, distribution-shift, baseline error, and feature diagnostic modules."""

from __future__ import annotations

from src.evaluation.baseline_error_analysis import analyze_phase2_per_feeder_errors
from src.features.diagnostics import build_feature_catalog
from src.features.pipeline import WITHHELD_TEST_MEASUREMENT_COLUMNS
from src.utils.config import load_config


def test_feature_catalog_covers_withheld_exclusions_and_cold_start() -> None:
    catalog = build_feature_catalog()
    groups = {entry["feature_group"]: entry for entry in catalog}
    assert "Contemporaneous Meter Readings (EXCLUDED)" in groups
    excluded = set(groups["Contemporaneous Meter Readings (EXCLUDED)"]["features"])
    assert "IR" in excluded and "VB" in excluded and "Int-kVAh-I" in excluded
    assert excluded.issubset(WITHHELD_TEST_MEASUREMENT_COLUMNS)

    assert groups["Calendar & Cyclical"]["available_for_cold_start"] is True
    assert groups["Static Asset Metadata"]["available_for_cold_start"] is True


def test_phase2_per_feeder_error_analysis_reads_cleanly() -> None:
    cfg = load_config()
    phase2_dir = cfg.outputs_dir / "phase2"
    if not phase2_dir.exists():
        return
    res = analyze_phase2_per_feeder_errors(cfg)
    assert len(res["feeder_wape_quantiles"]) >= 4
    assert "prev_week_same_interval_val_aug" in res["load_tier_breakdown"]
