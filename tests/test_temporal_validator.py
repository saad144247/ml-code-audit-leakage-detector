"""Unit tests for TemporalOrderingValidator."""

import pandas as pd
import pytest

from ml_audit.temporal_validator import TemporalOrderingValidator


def test_detects_out_of_order_timestamps_and_split_overlap() -> None:
    validator = TemporalOrderingValidator()
    timestamps = pd.to_datetime(
        [
            "2025-01-01",
            "2025-01-05",
            "2025-01-03",  # out-of-order
            "2025-01-10",
            "2025-01-12",
            "2025-01-15",
        ]
    )
    # Test set includes index 1 (2025-01-05), while train max is 2025-01-15
    train_mask = [True, False, True, True, False, True]
    test_mask = [False, True, False, False, True, False]

    findings = validator.validate_series(timestamps, train_mask=train_mask, test_mask=test_mask)
    rule_ids = {f.rule_id for f in findings}

    assert "TEMP-002" in rule_ids
    assert "TEMP-003" in rule_ids


def test_strict_chronological_split_has_no_findings() -> None:
    validator = TemporalOrderingValidator()
    timestamps = pd.date_range("2025-01-01", periods=10, freq="D")
    train_mask = [i < 7 for i in range(10)]
    test_mask = [i >= 7 for i in range(10)]

    findings = validator.validate_series(timestamps, train_mask=train_mask, test_mask=test_mask)
    assert findings == []


def test_mismatched_mask_length_raises_value_error() -> None:
    validator = TemporalOrderingValidator()
    timestamps = pd.date_range("2025-01-01", periods=5, freq="D")
    with pytest.raises(ValueError, match="must match"):
        validator.validate_series(timestamps, train_mask=[True, False], test_mask=[False, True])