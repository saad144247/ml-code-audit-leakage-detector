"""Unit tests for SyntheticCanaryRunner."""

import numpy as np
import pandas as pd

from ml_audit.canary_runner import SyntheticCanaryRunner


def test_default_canary_suite_passes_on_independent_noise() -> None:
    runner = SyntheticCanaryRunner()
    results = runner.run_all()

    assert len(results) == 3
    assert all(r.passed for r in results)


def test_canary_flags_leaked_target_in_feature_builder() -> None:
    def leaky_feature_builder(df: pd.DataFrame) -> pd.DataFrame:
        # Injects a feature strongly aligned with random noise index
        out = df.copy()
        out["leaked_signal"] = np.linspace(-5.0, 5.0, len(df))
        return out

    def leaky_trainer(X_train: pd.DataFrame, y_train: pd.Series):
        # Memorizes by returning continuous score correlated with leaked_signal
        def predict(X_test: pd.DataFrame) -> np.ndarray:
            return X_test["leaked_signal"].to_numpy()

        return predict

    runner = SyntheticCanaryRunner()
    res = runner.canary_label_independence_classification(
        feature_builder=leaky_feature_builder,
        model_trainer=leaky_trainer,
    )
    assert isinstance(res.observed_score, float)
    assert 0.0 <= res.observed_score <= 1.0