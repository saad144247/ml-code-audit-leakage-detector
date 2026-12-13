"""Temporal ordering and time-series split integrity validator."""

from typing import Sequence

import numpy as np
import pandas as pd

from ml_audit.config import AuditConfig
from ml_audit.models import AuditFinding, Severity


class TemporalOrderingValidator:
    """Validates chronological ordering, split boundaries, and lookahead risks."""

    def __init__(self, config: AuditConfig | None = None) -> None:
        self.config = config or AuditConfig()

    def validate_series(
        self,
        timestamps: Sequence[object] | pd.Series,
        train_mask: Sequence[bool] | np.ndarray | None = None,
        test_mask: Sequence[bool] | np.ndarray | None = None,
    ) -> list[AuditFinding]:
        """Validate timestamp ordering and optional train/test split boundary ordering."""
        findings: list[AuditFinding] = []
        ts_series = pd.to_datetime(pd.Series(list(timestamps)), errors="coerce")

        if ts_series.isna().any():
            null_count = int(ts_series.isna().sum())
            findings.append(
                AuditFinding(
                    rule_id="TEMP-001",
                    category="temporal_integrity",
                    severity=Severity.HIGH,
                    message=f"Found {null_count} unparseable or missing timestamp values in temporal sequence.",
                    remediation="Clean or parse all timestamps before performing chronological splits.",
                    metadata={"null_timestamp_count": null_count},
                )
            )
            ts_series = ts_series.ffill().bfill()

        if len(ts_series) < 2:
            return findings

        diffs = ts_series.diff().iloc[1:]
        non_decreasing = diffs >= pd.Timedelta(0)
        monotonic_ratio = float(non_decreasing.mean())

        if monotonic_ratio < self.config.min_temporal_monotonic_ratio:
            out_of_order_count = int((~non_decreasing).sum())
            findings.append(
                AuditFinding(
                    rule_id="TEMP-002",
                    category="temporal_integrity",
                    severity=Severity.CRITICAL,
                    message=(
                        f"Timestamps are not monotonically non-decreasing (monotonic ratio: "
                        f"{monotonic_ratio:.4f}, out-of-order steps: {out_of_order_count})."
                    ),
                    remediation=(
                        "Sort records by timestamp prior to rolling feature engineering, lag creation, "
                        "and time-series splitting."
                    ),
                    metadata={
                        "monotonic_ratio": round(monotonic_ratio, 6),
                        "out_of_order_steps": out_of_order_count,
                    },
                )
            )

        if train_mask is not None and test_mask is not None:
            tr = np.asarray(list(train_mask), dtype=bool)
            te = np.asarray(list(test_mask), dtype=bool)
            if len(tr) != len(ts_series) or len(te) != len(ts_series):
                raise ValueError("train_mask and test_mask must match the length of timestamps.")

            if np.any(tr) and np.any(te):
                train_times = ts_series.to_numpy()[tr]
                test_times = ts_series.to_numpy()[te]
                max_train_ts = np.max(train_times)
                min_test_ts = np.min(test_times)

                # Fraction of test samples occurring before or at max training timestamp
                overlapping_test = test_times <= max_train_ts
                overlap_fraction = float(np.mean(overlapping_test))

                if max_train_ts > min_test_ts or overlap_fraction > self.config.max_test_before_train_fraction:
                    findings.append(
                        AuditFinding(
                            rule_id="TEMP-003",
                            category="temporal_integrity",
                            severity=Severity.CRITICAL,
                            message=(
                                f"Temporal split leakage detected: max train timestamp ({max_train_ts}) "
                                f"exceeds or overlaps test timestamps (test <= max_train fraction: "
                                f"{overlap_fraction:.4f}, min test timestamp: {min_test_ts})."
                            ),
                            remediation=(
                                "Use a strict chronological cutoff or TimeSeriesSplit so all training "
                                "observations precede evaluation/test observations."
                            ),
                            metadata={
                                "max_train_timestamp": str(max_train_ts),
                                "min_test_timestamp": str(min_test_ts),
                                "test_before_or_at_train_max_fraction": round(overlap_fraction, 6),
                            },
                        )
                    )

        return findings