"""Command-line interface for ML Code Audit & Data Leakage Detection Framework."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from ml_audit.config import AuditConfig
from ml_audit.report_generator import (
    generate_audit_report,
    render_json_report,
    render_markdown_report,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="ml-audit",
        description="Audit ML scripts, notebooks, and datasets for data leakage and metric flaws.",
    )
    parser.add_argument(
        "target",
        help="Path to target Python script (.py) or Jupyter notebook (.ipynb) to audit.",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional path to a CSV dataset for target-correlation and temporal checks.",
    )
    parser.add_argument(
        "--target-col",
        default=None,
        help="Target column name inside --dataset.",
    )
    parser.add_argument(
        "--timestamp-col",
        default=None,
        help="Optional timestamp column name inside --dataset for chronological validation.",
    )
    parser.add_argument(
        "--format",
        choices=["markdown", "json", "both"],
        default="both",
        help="Output format for the grading report (default: both).",
    )
    parser.add_argument(
        "--markdown-out",
        default=None,
        help="Optional file path to write the Markdown rubric report.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional file path to write the JSON rubric report.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for synthetic canary tests (default: 42).",
    )
    parser.add_argument(
        "--fail-on-gate",
        action="store_true",
        help="Exit with status code 1 if the quality gate fails.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    target_file = Path(args.target)
    if not target_file.exists():
        print(f"Error: target file not found: {target_file}", file=sys.stderr)
        return 2

    df: pd.DataFrame | None = None
    timestamps = None
    if args.dataset:
        ds_path = Path(args.dataset)
        if not ds_path.exists():
            print(f"Error: dataset file not found: {ds_path}", file=sys.stderr)
            return 2
        df = pd.read_csv(ds_path)
        if args.timestamp_col and args.timestamp_col in df.columns:
            timestamps = df[args.timestamp_col]

    config = AuditConfig(canary_random_seed=args.seed)
    report = generate_audit_report(
        target_path=target_file,
        dataset=df,
        target_col=args.target_col,
        timestamps=timestamps,
        config=config,
    )

    md_text = render_markdown_report(report)
    json_text = render_json_report(report)

    if args.markdown_out:
        Path(args.markdown_out).write_text(md_text, encoding="utf-8")
    if args.json_out:
        Path(args.json_out).write_text(json_text, encoding="utf-8")

    if args.format in {"markdown", "both"} and not args.markdown_out:
        print(md_text)
    if args.format in {"json", "both"} and not args.json_out:
        print(json_text)

    if args.fail_on_gate and not report.passed_gate:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())