"""Synthetic canary test runner for detecting runtime leakage and metric miscalibration."""

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from ml_audit.config import AuditConfig
from ml_audit.models import CanaryTestResult


class SyntheticCanaryRunner:
    """Runs controlled synthetic canary tests against candidate feature/model pipelines."""

    def __init__(self, config: AuditConfig | None = None) -> None:
        self.config = config or AuditConfig()

    def run_all(
        self,
        feature_builder: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
        model_trainer: Callable[[pd.DataFrame, pd.Series], Callable[[pd.DataFrame], np.ndarray]] | None = None,
        imbalanced_y_true: np.ndarray | None = None,
        imbalanced_y_score: np.ndarray | None = None,
    ) -> list[CanaryTestResult]:
        """Execute all synthetic canary checks and return structured test results."""
        results: list[CanaryTestResult] = [
            self.canary_label_independence_classification(
                feature_builder=feature_builder,
                model_trainer=model_trainer,
            ),
            self.canary_label_independence_regression(
                feature_builder=feature_builder,
                model_trainer=model_trainer,
            ),
            self.canary_imbalance_metric_calibration(
                y_true=imbalanced_y_true,
                y_score=imbalanced_y_score,
            ),
        ]
        return results

    def canary_label_independence_classification(
        self,
        feature_builder: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
        model_trainer: Callable[[pd.DataFrame, pd.Series], Callable[[pd.DataFrame], np.ndarray]] | None = None,
    ) -> CanaryTestResult:
        """
        Canary test 1: Generate pure random noise features and an independent binary target.
        If a pipeline achieves unusually high ROC-AUC on pure noise, it indicates target/label leakage
        or improper fitting across train/test boundaries.
        """
        rng = np.random.default_rng(self.config.canary_random_seed)
        n = self.config.canary_sample_size

        df = pd.DataFrame(
            {
                "feat_a": rng.normal(0.0, 1.0, size=n),
                "feat_b": rng.normal(5.0, 2.0, size=n),
                "feat_c": rng.uniform(-1.0, 1.0, size=n),
            }
        )
        y = pd.Series(rng.integers(0, 2, size=n), name="target")

        X_built = feature_builder(df.copy()) if feature_builder is not None else df
        X_train, X_test, y_train, y_test = train_test_split(
            X_built, y, test_size=0.3, random_state=self.config.canary_random_seed, stratify=y
        )

        if model_trainer is not None:
            predict_fn = model_trainer(X_train, y_train)
            scores = np.asarray(predict_fn(X_test), dtype=float)
        else:
            weights = np.zeros(X_train.shape[1], dtype=float)
            for idx, col in enumerate(X_train.columns):
                col_vals = pd.to_numeric(X_train[col], errors="coerce").fillna(0.0).to_numpy()
                if np.std(col_vals) > 0:
                    weights[idx] = float(np.corrcoef(col_vals, y_train.to_numpy())[0, 1])
            X_test_num = X_test.apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy()
            scores = X_test_num @ weights

        auc = float(roc_auc_score(y_test, scores))
        passed = auc < self.config.canary_leak_auc_threshold

        return CanaryTestResult(
            test_name="canary_classification_noise_auc",
            passed=passed,
            observed_score=auc,
            threshold=self.config.canary_leak_auc_threshold,
            metric_name="roc_auc_on_independent_noise",
            details=(
                "Independent random features and binary target produced normal ROC-AUC."
                if passed
                else "High ROC-AUC on independent noise indicates potential target/split leakage."
            ),
        )

    def canary_label_independence_regression(
        self,
        feature_builder: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
        model_trainer: Callable[[pd.DataFrame, pd.Series], Callable[[pd.DataFrame], np.ndarray]] | None = None,
    ) -> CanaryTestResult:
        """
        Canary test 2: Generate independent features and continuous target noise.
        An excessively high R^2 on independent synthetic data signals leakage or data snooping.
        """
        rng = np.random.default_rng(self.config.canary_random_seed + 1)
        n = self.config.canary_sample_size

        df = pd.DataFrame(
            {
                "x1": rng.normal(0.0, 1.0, size=n),
                "x2": rng.normal(0.0, 1.0, size=n),
                "x3": rng.normal(0.0, 1.0, size=n),
            }
        )
        y = pd.Series(rng.normal(100.0, 10.0, size=n), name="target")

        X_built = feature_builder(df.copy()) if feature_builder is not None else df
        X_train, X_test, y_train, y_test = train_test_split(
            X_built, y, test_size=0.3, random_state=self.config.canary_random_seed
        )

        if model_trainer is not None:
            preds = np.asarray(model_trainer(X_train, y_train)(X_test), dtype=float)
        else:
            preds = np.full(len(X_test), float(y_train.mean()), dtype=float)

        r2 = float(r2_score(y_test, preds))
        passed = r2 < self.config.canary_leak_r2_threshold

        return CanaryTestResult(
            test_name="canary_regression_noise_r2",
            passed=passed,
            observed_score=r2,
            threshold=self.config.canary_leak_r2_threshold,
            metric_name="r2_on_independent_noise",
            details=(
                "Independent regression canary remained within safe R^2 bounds."
                if passed
                else "Excessive R^2 on independent synthetic data suggests leakage or target exposure."
            ),
        )

    def canary_imbalance_metric_calibration(
        self,
        y_true: np.ndarray | None = None,
        y_score: np.ndarray | None = None,
    ) -> CanaryTestResult:
        """
        Canary test 3: Check for accuracy vs. F1 metric discrepancy on binary targets.
        A large gap between accuracy and F1 indicates metric miscalibration.
        """
        if y_true is None or y_score is None:
            rng = np.random.default_rng(self.config.canary_random_seed + 2)
            n = self.config.canary_sample_size
            y_true = rng.integers(0, 2, size=n)
            y_score = rng.uniform(0.0, 1.0, size=n)

        y_true_arr = np.asarray(y_true, dtype=int)
        y_pred_arr = (np.asarray(y_score, dtype=float) >= 0.5).astype(int)

        acc = float(accuracy_score(y_true_arr, y_pred_arr))
        f1 = float(f1_score(y_true_arr, y_pred_arr, zero_division=0))
        gap = abs(acc - f1)
        passed = gap <= self.config.canary_metric_discrepancy_threshold

        return CanaryTestResult(
            test_name="canary_metric_calibration_gap",
            passed=passed,
            observed_score=gap,
            threshold=self.config.canary_metric_discrepancy_threshold,
            metric_name="abs_accuracy_minus_f1",
            details=(
                "Accuracy and F1 scores are reasonably aligned."
                if passed
                else f"Large accuracy ({acc:.3f}) vs. F1 ({f1:.3f}) gap indicates metric miscalibration."
            ),
            metadata={"accuracy": round(acc, 4), "f1_score": round(f1, 4)},
        )