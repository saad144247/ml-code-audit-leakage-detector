"""Unit tests for ASTLeakageAnalyzer and notebook extraction."""

import json
from pathlib import Path

from ml_audit.ast_analyzer import ASTLeakageAnalyzer
from ml_audit.models import Severity


def test_detects_fit_before_split_and_accuracy_only(leaky_code_snippet: str) -> None:
    analyzer = ASTLeakageAnalyzer()
    findings = analyzer.analyze_source(leaky_code_snippet, file_path="train.py")

    rule_ids = {f.rule_id for f in findings}
    assert "AST-001" in rule_ids
    assert "AST-004" in rule_ids

    ast001 = next(f for f in findings if f.rule_id == "AST-001")
    assert ast001.severity == Severity.CRITICAL
    assert ast001.symbol_name == "scaler"


def test_clean_pipeline_has_no_preprocessing_leakage(clean_code_snippet: str) -> None:
    analyzer = ASTLeakageAnalyzer()
    findings = analyzer.analyze_source(clean_code_snippet, file_path="clean_train.py")

    prep_findings = [f for f in findings if f.category == "preprocessing_ast"]
    assert prep_findings == []
    assert all(f.rule_id != "AST-004" for f in findings)


def test_analyzes_jupyter_notebook_file(tmp_path: Path, leaky_code_snippet: str) -> None:
    nb_payload = {
        "cells": [
            {
                "cell_type": "markdown",
                "source": ["# Exploratory Notebook"],
            },
            {
                "cell_type": "code",
                "source": ["%matplotlib inline\n"] + [line + "\n" for line in leaky_code_snippet.splitlines()],
            },
        ],
        "metadata": {},
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    nb_path = tmp_path / "audit_test.ipynb"
    nb_path.write_text(json.dumps(nb_payload), encoding="utf-8")

    analyzer = ASTLeakageAnalyzer()
    findings = analyzer.analyze_file(nb_path)
    assert any(f.rule_id == "AST-001" for f in findings)