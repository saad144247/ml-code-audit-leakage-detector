"""Configuration thresholds and default weights for ML code auditing."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AuditConfig:
    """Immutable configuration parameters for static and canary leakage checks."""

    # Target-correlation leakage thresholds
    max_abs_pearson_corr: float = 0.92
    max_abs_spearman_corr: float = 0.94
    max_mutual_info_score: float = 0.85
    high_cardinality_unique_ratio: float = 0.95

    # Temporal ordering thresholds
    min_temporal_monotonic_ratio: float = 0.999
    max_test_before_train_fraction: float = 0.0

    # Synthetic canary test parameters
    canary_sample_size: int = 600
    canary_random_seed: int = 42
    canary_leak_auc_threshold: float = 0.92
    canary_leak_r2_threshold: float = 0.85
    canary_metric_discrepancy_threshold: float = 0.25

    # Rubric category weights (must sum to 1.0)
    category_weights: dict[str, float] = field(
        default_factory=lambda: {
            "preprocessing_ast": 0.25,
            "target_leakage": 0.25,
            "temporal_integrity": 0.25,
            "canary_and_metrics": 0.25,
        }
    )

    def validate(self) -> None:
        """Validate configuration invariants."""
        weight_sum = sum(self.category_weights.values())
        if abs(weight_sum - 1.0) > 1e-6:
            raise ValueError(f"category_weights must sum to 1.0, got {weight_sum:.6f}")
        if self.canary_sample_size < 50:
            raise ValueError("canary_sample_size must be at least 50")