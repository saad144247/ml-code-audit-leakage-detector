# ML Code Audit & Data Leakage Detection Framework (`ml-code-audit`)

An automated static and statistical auditing framework for detecting **data leakage**, **preprocessing order bugs**, **target/temporal leakage**, and **metric calibration blind spots** in Python machine learning pipelines.

## Key Capabilities

- **AST Static Analysis (`ml_audit/ast_analyzer.py`):** Parses ML scripts with Python's `ast` module to catch pre-split `fit` / `fit_transform` leakage (`AST-001`), missing imbalance/ranking metrics alongside accuracy (`AST-004`), and pipeline hygiene issues.
- **Target & Feature Leakage Scanner (`ml_audit/leakage_scanner.py`):** Evaluates feature-target statistical relationships (such as extreme Pearson correlation `LEAK-001`) against configurable thresholds.
- **Temporal Integrity Validation (`ml_audit/temporal_validator.py`):** Checks timestamp ordering and chronological split integrity to prevent future-to-past leakage.
- **Synthetic Canary Testing (`ml_audit/canary_runner.py`):** Runs controlled synthetic benchmarks (classification noise ROC-AUC, regression noise R², and metric calibration gap) to verify evaluation sanity.
- **Weighted Rubric & Report Generator (`ml_audit/rubric_grader.py`, `ml_audit/report_generator.py`):** Computes category scores (`preprocessing_ast`, `target_leakage`, `temporal_integrity`, `canary_and_metrics`), letter grades, quality gate pass/fail status, and exports both **Markdown** and **JSON** reports.
- **CLI & Local Browser Runner (`ml_audit/cli.py`, `web_ui.py`):** Supports command-line execution as well as an interactive browser UI (`http://127.0.0.1:8050`) with clean/leaky code presets and optional CSV dataset upload.

## Project Structure

```text
ml_code_audit/
├── ml_audit/
│   ├── __init__.py
│   ├── ast_analyzer.py
│   ├── canary_runner.py
│   ├── cli.py
│   ├── leakage_scanner.py
│   ├── report_generator.py
│   ├── rubric_grader.py
│   └── temporal_validator.py
├── tests/
├── pyproject.toml
├── README.md
└── web_ui.py
```

Quick Start (Windows / PowerShell & CMD)
Install dependencies and editable package:

pip install -e .

(If offline or using pre-installed wheels: pip install --no-build-isolation --no-deps -e .)

Run the unit test suite:

python -m pytest

Launch the interactive browser UI:

python web_ui.py

Open http://127.0.0.1:8050 in your browser, test the Leaky and Clean code presets (with built-in synthetic data or your own CSV), and inspect the generated Markdown and JSON rubric reports.

