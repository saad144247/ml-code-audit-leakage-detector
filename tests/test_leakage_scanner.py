"""Unit tests for TargetLeakageScanner."""

import numpy as np
import pandas as pd
import pytest

from ml_audit.leakage_scanner import TargetLeakageScanner


def test_detects_high_correlation_and_high_cardinality_id(leaky_tabular_df: pd.DataFrame) -> None:
    scanner = TargetLeakageScanner()
    findings = scanner.scan(leaky_tabular_df, target_col="target")

    rule_ids = {f.rule_id for f in findings}
    symbols = {f.symbol_name for f in findings}

    assert "LEAK-001" in rule_ids
    assert "LEAK-003" in rule_ids
    assert "leaked_target_proxy" in symbols
    assert "row_uuid" in symbols
    assert "normal_feature" not in symbols


def test_clean_uncorrelated_dataset_passes_scanner() -> None:
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, size=150),
            "f2": rng.normal(10.0, 3.0, size=150),
            "category": rng.choice(["A", "B", "C"], size=150),
            "target": rng.integers(0, 2, size=150),
        }
    )
    scanner = TargetLeakageScanner()
    findings = scanner.scan(df, target_col="target")
    assert findings == []


def test_missing_target_column_raises_value_error(leaky_tabular_df: pd.DataFrame) -> None:
    scanner = TargetLeakageScanner()
    with pytest.raises(ValueError, match="not found"):
        scanner.scan(leaky_tabular_df, target_col="nonexistent_target")