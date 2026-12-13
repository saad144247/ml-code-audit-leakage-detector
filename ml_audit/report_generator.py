"""Orchestrates static AST checks, dataset/temporal checks, canary tests, and report rendering."""

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ml_audit.ast_analyzer import ASTLeakageAnalyzer, extract_code_from_source
from ml_audit.canary_runner import SyntheticCanaryRunner
from ml_audit.config import AuditConfig
from ml_audit.leakage_scanner import TargetLeakageScanner
from ml_audit.models import AuditFinding, AuditReport, CanaryTestResult
from ml_audit.rubric_grader import RubricGrader
from ml_audit.temporal_validator import TemporalOrderingValidator


def generate_audit_report(
    target_path: str | Path,
    source_code: str | None = None,
    is_notebook: bool = False,
    dataset: pd.DataFrame | None = None,
    target_col: str | None = None,
    timestamps: list[object] | pd.Series | None = None,
    train_mask: list[bool] | np.ndarray | None = None,
    test_mask: list[bool] | np.ndarray | None = None,
    feature_builder: Callable[[pd.DataFrame], pd.DataFrame] | None = None,
    model_trainer: Callable[[pd.DataFrame, pd.Series], Callable[[pd.DataFrame], np.ndarray]] | None = None,
    config: AuditConfig | None = None,
) -> AuditReport:
    """Run static AST analysis, statistical leakage checks, temporal checks, canary tests, and grading."""
    cfg = config or AuditConfig()
    cfg.validate()

    findings: list[AuditFinding] = []
    target_str = str(target_path)

    ast_analyzer = ASTLeakageAnalyzer()
    if source_code is not None:
        executable_code = extract_code_from_source(source_code, is_notebook=is_notebook)
        findings.extend(ast_analyzer.analyze_source(executable_code, file_path=target_str))
    else:
        p = Path(target_path)
        if p.exists() and p.is_file():
            findings.extend(ast_analyzer.analyze_file(p))

    if dataset is not None and target_col is not None and target_col in dataset.columns:
        scanner = TargetLeakageScanner(config=cfg)
        findings.extend(scanner.scan(dataset, target_col=target_col))

    if timestamps is not None:
        temporal_validator = TemporalOrderingValidator(config=cfg)
        findings.extend(
            temporal_validator.validate_series(
                timestamps=timestamps,
                train_mask=train_mask,
                test_mask=test_mask,
            )
        )

    canary_runner = SyntheticCanaryRunner(config=cfg)
    canary_results: list[CanaryTestResult] = canary_runner.run_all(
        feature_builder=feature_builder,
        model_trainer=model_trainer,
    )

    grader = RubricGrader(config=cfg)
    overall_score, grade, passed_gate, category_scores = grader.grade(
        findings=findings,
        canary_results=canary_results,
    )

    severity_counts = {
        "CRITICAL": sum(1 for f in findings if f.severity.value == "CRITICAL"),
        "HIGH": sum(1 for f in findings if f.severity.value == "HIGH"),
        "MEDIUM": sum(1 for f in findings if f.severity.value == "MEDIUM"),
        "LOW": sum(1 for f in findings if f.severity.value == "LOW"),
        "INFO": sum(1 for f in findings if f.severity.value == "INFO"),
    }

    summary = {
        "total_findings": len(findings),
        "severity_counts": severity_counts,
        "canary_tests_total": len(canary_results),
        "canary_tests_passed": sum(1 for c in canary_results if c.passed),
    }

    return AuditReport(
        target_path=target_str,
        overall_score=overall_score,
        grade=grade,
        passed_gate=passed_gate,
        category_scores=category_scores,
        findings=findings,
        canary_results=canary_results,
        summary=summary,
    )


def render_json_report(report: AuditReport, indent: int = 2) -> str:
    """Render an AuditReport as a formatted JSON string."""
    return json.dumps(report.to_dict(), indent=indent)


def render_markdown_report(report: AuditReport) -> str:
    """Render an AuditReport as a human-readable Markdown grading report."""
    gate_label = "PASSED" if report.passed_gate else "FAILED"
    lines: list[str] = [
        f"# ML Code Audit & Leakage Report: `{report.target_path}`",
        "",
        "## Executive Rubric Grade",
        "",
        f"- **Overall Score:** `{report.overall_score:.2f} / 100`",
        f"- **Letter Grade:** `{report.grade}`",
        f"- **Quality Gate Status:** `{gate_label}`",
        f"- **Total Findings:** `{report.summary.get('total_findings', len(report.findings))}`",
        f"- **Canary Tests Passed:** `{report.summary.get('canary_tests_passed', 0)} / {report.summary.get('canary_tests_total', len(report.canary_results))}`",
        "",
        "## Category Breakdown",
        "",
        "| Category | Score (/100) | Weight | Weighted Score | Issues | Summary |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]

    for cat in report.category_scores:
        lines.append(
            f"| `{cat.category}` | {cat.score:.2f} | {cat.weight:.2f} | "
            f"{cat.weighted_score:.2f} | {cat.finding_count} | {cat.summary} |"
        )

    lines.extend(["", "## Detected Audit Findings", ""])
    if not report.findings:
        lines.append("No static or statistical leakage findings detected.")
    else:
        for idx, f in enumerate(report.findings, start=1):
            loc = f"{f.file_path}:{f.line_number}" if f.line_number is not None else f.file_path
            sym = f" (`{f.symbol_name}`)" if f.symbol_name else ""
            lines.extend(
                [
                    f"### {idx}. [{f.severity.value}] `{f.rule_id}` — {f.category}{sym}",
                    f"- **Location:** `{loc}`",
                    f"- **Finding:** {f.message}",
                    f"- **Remediation:** {f.remediation or 'Review pipeline implementation.'}",
                    "",
                ]
            )

    lines.extend(["## Synthetic Canary Test Results", ""])
    for c in report.canary_results:
        status = "PASS" if c.passed else "FAIL"
        lines.append(
            f"- **[{status}] `{c.test_name}`**: `{c.metric_name}` = `{c.observed_score:.4f}` "
            f"(threshold: `{c.threshold:.4f}`) — {c.details}"
        )

    return "\n".join(lines)