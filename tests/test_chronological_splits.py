"""Tests for chronological validation boundaries."""

from __future__ import annotations

from datetime import datetime

import polars as pl
import pytest

from src.evaluation.splits import verify_chronological_split


def test_chronological_split_passes_when_strictly_ordered() -> None:
    train_ts = pl.Series([datetime(2026, 7, 31, 23, 45), datetime(2026, 8, 1, 0, 0)])
    val_ts = pl.Series([datetime(2026, 8, 1, 0, 15), datetime(2026, 8, 31, 23, 45)])
    check = verify_chronological_split(train_ts, val_ts)
    assert check.passed is True


def test_chronological_split_fails_on_overlap() -> None:
    train_ts = pl.Series([datetime(2026, 8, 1, 0, 15)])
    val_ts = pl.Series([datetime(2026, 8, 1, 0, 15)])
    check = verify_chronological_split(train_ts, val_ts)
    assert check.passed is False
    assert "leakage" in check.message.lower()


def test_chronological_split_rejects_empty() -> None:
    with pytest.raises(ValueError):
        verify_chronological_split(pl.Series([], dtype=pl.Datetime), pl.Series([datetime(2026, 8, 1, 0, 15)]))
