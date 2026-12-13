"""Automated rubric grading engine for ML audit findings and canary test outcomes."""

from ml_audit.config import AuditConfig
from ml_audit.models import (
    AuditFinding,
    CanaryTestResult,
    RubricCategoryScore,
    Severity,
)

SEVERITY_PENALTIES: dict[Severity, float] = {
    Severity.CRITICAL: 45.0,
    Severity.HIGH: 25.0,
    Severity.MEDIUM: 12.0,
    Severity.LOW: 5.0,
    Severity.INFO: 0.0,
}


class RubricGrader:
    """Computes category scores, overall quality score (0-100), and letter grade."""

    def __init__(self, config: AuditConfig | None = None) -> None:
        self.config = config or AuditConfig()
        self.config.validate()

    @staticmethod
    def letter_grade(score: float) -> str:
        """Map numeric score (0-100) to a letter grade."""
        if score >= 90.0:
            return "A"
        if score >= 80.0:
            return "B"
        if score >= 70.0:
            return "C"
        if score >= 60.0:
            return "D"
        return "F"

    def grade(
        self,
        findings: list[AuditFinding],
        canary_results: list[CanaryTestResult],
    ) -> tuple[float, str, bool, list[RubricCategoryScore]]:
        """Compute overall score, letter grade, gate pass status, and per-category scores."""
        categories = list(self.config.category_weights.keys())
        category_scores: list[RubricCategoryScore] = []
        weighted_total = 0.0

        for cat in categories:
            weight = self.config.category_weights[cat]
            cat_findings = [f for f in findings if f.category == cat]
            penalty = sum(SEVERITY_PENALTIES.get(f.severity, 0.0) for f in cat_findings)

            if cat == "canary_and_metrics":
                failed_canaries = [c for c in canary_results if not c.passed]
                penalty += 30.0 * len(failed_canaries)
                total_items = len(cat_findings) + len(failed_canaries)
            else:
                total_items = len(cat_findings)

            score = max(0.0, 100.0 - penalty)
            weighted_score = score * weight
            weighted_total += weighted_score

            summary = (
                "No leakage or calibration issues detected."
                if total_items == 0
                else f"Detected {total_items} issue(s) reducing category score to {score:.1f}/100."
            )

            category_scores.append(
                RubricCategoryScore(
                    category=cat,
                    score=score,
                    weight=weight,
                    weighted_score=weighted_score,
                    finding_count=total_items,
                    summary=summary,
                )
            )

        overall_score = round(min(100.0, max(0.0, weighted_total)), 2)
        grade = self.letter_grade(overall_score)

        has_critical = any(f.severity == Severity.CRITICAL for f in findings)
        all_canaries_passed = all(c.passed for c in canary_results)
        passed_gate = (not has_critical) and all_canaries_passed and overall_score >= 70.0

        return overall_score, grade, passed_gate, category_scores