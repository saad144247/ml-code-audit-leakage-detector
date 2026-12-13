"""Unit tests for RubricGrader, report rendering, and CLI execution."""

import json
from pathlib import Path

from ml_audit.cli import main
from ml_audit.report_generator import (
    generate_audit_report,
    render_json_report,
    render_markdown_report,
)


def test_report_generation_and_rendering(tmp_path: Path, leaky_code_snippet: str) -> None:
    script_path = tmp_path / "model.py"
    script_path.write_text(leaky_code_snippet, encoding="utf-8")

    report = generate_audit_report(target_path=script_path)
    assert report.passed_gate is False
    assert report.grade == "B"
    assert len(report.category_scores) == 4

    md = render_markdown_report(report)
    assert "# ML Code Audit & Leakage Report:" in md
    assert "## Executive Rubric Grade" in md
    assert "## Synthetic Canary Test Results" in md

    parsed_json = json.loads(render_json_report(report))
    assert parsed_json["passed_gate"] is False
    assert parsed_json["grade"] == "B"


def test_cli_outputs_files_and_respects_fail_on_gate(tmp_path: Path, leaky_code_snippet: str) -> None:
    script_path = tmp_path / "leaky_pipeline.py"
    script_path.write_text(leaky_code_snippet, encoding="utf-8")
    md_out = tmp_path / "report.md"
    json_out = tmp_path / "report.json"

    exit_code = main(
        [
            str(script_path),
            "--markdown-out",
            str(md_out),
            "--json-out",
            str(json_out),
            "--fail-on-gate",
        ]
    )

    assert exit_code == 1
    assert md_out.exists()
    assert json_out.exists()
    loaded = json.loads(json_out.read_text(encoding="utf-8"))
    assert "overall_score" in loaded
    assert "canary_results" in loaded