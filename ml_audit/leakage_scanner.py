"""Target-correlation and feature leakage scanner for tabular datasets."""

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

from ml_audit.config import AuditConfig
from ml_audit.models import AuditFinding, Severity


class TargetLeakageScanner:
    """Detects target leakage via statistical association, mutual information, and ID/proxy checks."""

    def __init__(self, config: AuditConfig | None = None) -> None:
        self.config = config or AuditConfig()

    def scan(self, df: pd.DataFrame, target_col: str) -> list[AuditFinding]:
        """Scan a DataFrame for features exhibiting suspiciously strong association with `target_col`."""
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in DataFrame.")

        findings: list[AuditFinding] = []
        y_raw = df[target_col]
        feature_cols = [c for c in df.columns if c != target_col]
        n_rows = len(df)

        if n_rows < 5:
            return findings

        is_numeric_target = pd.api.types.is_numeric_dtype(y_raw)
        y_numeric = (
            pd.to_numeric(y_raw, errors="coerce")
            if is_numeric_target
            else pd.Series(pd.factorize(y_raw)[0], index=df.index)
        )

        mi_features: list[str] = []
        mi_matrix_cols: list[np.ndarray] = []

        for col in feature_cols:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                s_num = pd.to_numeric(s, errors="coerce")
                filled = s_num.fillna(s_num.median() if not s_num.dropna().empty else 0.0)
                mi_features.append(col)
                mi_matrix_cols.append(filled.to_numpy(dtype=float))

                valid_mask = y_numeric.notna() & s_num.notna()
                if valid_mask.sum() >= 5 and s_num[valid_mask].std() > 0 and y_numeric[valid_mask].std() > 0:
                    pearson_r = float(np.corrcoef(s_num[valid_mask], y_numeric[valid_mask])[0, 1])
                    spearman_r = float(
                        s_num[valid_mask].corr(y_numeric[valid_mask], method="spearman") or 0.0
                    )

                    if abs(pearson_r) >= self.config.max_abs_pearson_corr:
                        findings.append(
                            AuditFinding(
                                rule_id="LEAK-001",
                                category="target_leakage",
                                severity=Severity.CRITICAL,
                                message=(
                                    f"Feature '{col}' has extreme Pearson correlation ({pearson_r:.4f}) "
                                    f"with target '{target_col}' (threshold: {self.config.max_abs_pearson_corr})."
                                ),
                                symbol_name=col,
                                remediation=(
                                    f"Inspect '{col}' for post-outcome data, target encoding leakage, "
                                    f"or direct target copies before training."
                                ),
                                metadata={"pearson_r": round(pearson_r, 6)},
                            )
                        )
                    elif abs(spearman_r) >= self.config.max_abs_spearman_corr:
                        findings.append(
                            AuditFinding(
                                rule_id="LEAK-002",
                                category="target_leakage",
                                severity=Severity.HIGH,
                                message=(
                                    f"Feature '{col}' has extreme rank correlation ({spearman_r:.4f}) "
                                    f"with target '{target_col}' (threshold: {self.config.max_abs_spearman_corr})."
                                ),
                                symbol_name=col,
                                remediation=(
                                    f"Verify whether '{col}' is a monotonic proxy or derived target "
                                    f"transformation unavailable at inference time."
                                ),
                                metadata={"spearman_r": round(spearman_r, 6)},
                            )
                        )
            else:
                encoded = pd.Series(pd.factorize(s.astype(str))[0], index=df.index, dtype=float)
                mi_features.append(col)
                mi_matrix_cols.append(encoded.to_numpy(dtype=float))

            unique_ratio = float(s.nunique(dropna=True)) / float(n_rows)
            lower_col = col.lower()
            is_id_like = lower_col == "id" or lower_col.endswith("_id") or "uuid" in lower_col
            if unique_ratio >= self.config.high_cardinality_unique_ratio and (
                is_id_like or pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
            ):
                findings.append(
                    AuditFinding(
                        rule_id="LEAK-003",
                        category="target_leakage",
                        severity=Severity.HIGH,
                        message=(
                            f"Feature '{col}' has near-unique cardinality ({unique_ratio:.4f}) "
                            f"and may act as a row identifier or memorization leakage vector."
                        ),
                        symbol_name=col,
                        remediation=f"Drop identifier/high-cardinality column '{col}' or aggregate properly.",
                        metadata={"unique_ratio": round(unique_ratio, 6)},
                    )
                )

        if mi_matrix_cols:
            X_mi = np.column_stack(mi_matrix_cols)
            y_valid = y_numeric.fillna(0.0).to_numpy()
            if is_numeric_target and y_raw.nunique(dropna=True) > 10:
                mi_scores = mutual_info_regression(X_mi, y_valid, random_state=self.config.canary_random_seed)
            else:
                discrete_mask = [not pd.api.types.is_numeric_dtype(df[c]) for c in mi_features]
                mi_scores = mutual_info_classif(
                    X_mi,
                    y_valid.astype(int),
                    discrete_features=discrete_mask,
                    random_state=self.config.canary_random_seed,
                )

            for feat_name, mi_val in zip(mi_features, mi_scores):
                score_float = float(mi_val)
                if score_float >= self.config.max_mutual_info_score:
                    findings.append(
                        AuditFinding(
                            rule_id="LEAK-004",
                            category="target_leakage",
                            severity=Severity.HIGH,
                            message=(
                                f"Feature '{feat_name}' exhibits high mutual information ({score_float:.4f}) "
                                f"with target '{target_col}' (threshold: {self.config.max_mutual_info_score})."
                            ),
                            symbol_name=feat_name,
                            remediation=(
                                f"Audit how '{feat_name}' is computed and ensure no future or target-derived "
                                f"signal leaks into feature engineering."
                            ),
                            metadata={"mutual_information": round(score_float, 6)},
                        )
                    )

        return findings