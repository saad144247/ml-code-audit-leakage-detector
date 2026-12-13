"""Core data models for audit findings, canary test outputs, and grading reports."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Severity(str, Enum):
    """Severity level for an identified ML engineering or leakage issue."""

    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"
    INFO = "INFO"


@dataclass
class AuditFinding:
    """Single static, statistical, or runtime audit finding."""

    rule_id: str
    category: str
    severity: Severity
    message: str
    file_path: str = "<memory>"
    line_number: int | None = None
    symbol_name: str | None = None
    remediation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding to a JSON-compatible dictionary."""
        return {
            "rule_id": self.rule_id,
            "category": self.category,
            "severity": self.severity.value,
            "message": self.message,
            "file_path": self.file_path,
            "line_number": self.line_number,
            "symbol_name": self.symbol_name,
            "remediation": self.remediation,
            "metadata": self.metadata,
        }


@dataclass
class CanaryTestResult:
    """Result from executing a synthetic canary test."""

    test_name: str
    passed: bool
    observed_score: float
    threshold: float
    metric_name: str
    details: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize canary test result to a JSON-compatible dictionary."""
        return {
            "test_name": self.test_name,
            "passed": self.passed,
            "observed_score": round(float(self.observed_score), 6),
            "threshold": round(float(self.threshold), 6),
            "metric_name": self.metric_name,
            "details": self.details,
            "metadata": self.metadata,
        }


@dataclass
class RubricCategoryScore:
    """Score breakdown for a single grading rubric category."""

    category: str
    score: float
    weight: float
    weighted_score: float
    finding_count: int
    summary: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize category score to a JSON-compatible dictionary."""
        return {
            "category": self.category,
            "score": round(float(self.score), 2),
            "weight": round(float(self.weight), 4),
            "weighted_score": round(float(self.weighted_score), 2),
            "finding_count": self.finding_count,
            "summary": self.summary,
        }


@dataclass
class AuditReport:
    """Complete audit report combining static findings, canary results, and rubric grade."""

    target_path: str
    overall_score: float
    grade: str
    passed_gate: bool
    category_scores: list[RubricCategoryScore]
    findings: list[AuditFinding]
    canary_results: list[CanaryTestResult]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete audit report to a JSON-compatible dictionary."""
        return {
            "target_path": self.target_path,
            "overall_score": round(float(self.overall_score), 2),
            "grade": self.grade,
            "passed_gate": self.passed_gate,
            "category_scores": [c.to_dict() for c in self.category_scores],
            "findings": [f.to_dict() for f in self.findings],
            "canary_results": [c.to_dict() for c in self.canary_results],
            "summary": self.summary,
        }