"""Python AST analyzer for detecting preprocessing leakage and split/metric anti-patterns."""

import ast
import json
from dataclasses import dataclass
from pathlib import Path

from ml_audit.models import AuditFinding, Severity


PREPROCESSOR_CLASSES: set[str] = {
    "StandardScaler",
    "MinMaxScaler",
    "RobustScaler",
    "MaxAbsScaler",
    "PowerTransformer",
    "QuantileTransformer",
    "Normalizer",
    "OneHotEncoder",
    "OrdinalEncoder",
    "LabelEncoder",
    "TargetEncoder",
    "SimpleImputer",
    "KNNImputer",
    "IterativeImputer",
    "TfidfVectorizer",
    "CountVectorizer",
    "PCA",
    "TruncatedSVD",
    "SelectKBest",
    "RFE",
}

SPLIT_FUNCTIONS: set[str] = {
    "train_test_split",
    "TimeSeriesSplit",
    "KFold",
    "StratifiedKFold",
    "GroupKFold",
}

IMBALANCED_METRICS: set[str] = {
    "accuracy_score",
}

PREFERRED_IMBALANCE_METRICS: set[str] = {
    "f1_score",
    "precision_score",
    "recall_score",
    "roc_auc_score",
    "average_precision_score",
    "balanced_accuracy_score",
}


@dataclass
class _StatementEvent:
    """Internal representation of an AST statement event in source order."""

    lineno: int
    kind: str
    target_names: list[str]
    obj_name: str | None = None
    call_name: str | None = None
    arg_names: list[str] | None = None


def _extract_call_name(node: ast.AST) -> str:
    """Extract a readable dotted or simple name from a Call expression."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _extract_call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return ""


def _extract_names(node: ast.AST) -> list[str]:
    """Extract variable and attribute root names referenced within an AST node."""
    names: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.append(sub.id)
        elif isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name):
            names.append(f"{sub.value.id}.{sub.attr}")
    return names


def extract_code_from_source(source_text: str, is_notebook: bool = False) -> str:
    """Extract executable Python code from a `.py` string or `.ipynb` JSON string."""
    if not is_notebook:
        return source_text

    notebook_obj = json.loads(source_text)
    cells = notebook_obj.get("cells", [])
    extracted_blocks: list[str] = []

    for idx, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        raw_lines = cell.get("source", [])
        cell_code = "".join(raw_lines) if isinstance(raw_lines, list) else str(raw_lines)
        cleaned_lines: list[str] = []
        for line in cell_code.splitlines():
            stripped = line.lstrip()
            if stripped.startswith("%") or stripped.startswith("!"):
                cleaned_lines.append(f"# {line}")
            else:
                cleaned_lines.append(line)
        extracted_blocks.append(f"# --- Notebook Cell {idx} ---\n" + "\n".join(cleaned_lines))

    return "\n\n".join(extracted_blocks)


class ASTLeakageAnalyzer:
    """Static AST analyzer for ML pipelines."""

    def analyze_source(self, source_code: str, file_path: str = "<memory>") -> list[AuditFinding]:
        """Analyze Python source code and return detected AST audit findings."""
        tree = ast.parse(source_code, filename=file_path)
        findings: list[AuditFinding] = []

        preprocessor_vars: dict[str, str] = {}
        split_lines: list[int] = []
        events: list[_StatementEvent] = []

        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
                call_expr = node.value
                call_name = _extract_call_name(call_expr.func)
                base_cls = call_name.split(".")[-1]
                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]

                if base_cls in PREPROCESSOR_CLASSES:
                    for tgt in targets:
                        preprocessor_vars[tgt] = base_cls

                if base_cls in SPLIT_FUNCTIONS or call_name.endswith("train_test_split"):
                    split_lines.append(node.lineno)
                    events.append(
                        _StatementEvent(
                            lineno=node.lineno,
                            kind="split",
                            target_names=targets,
                            call_name=call_name,
                        )
                    )

                if isinstance(call_expr.func, ast.Attribute) and call_expr.func.attr in {
                    "fit_transform",
                    "transform",
                }:
                    obj_name = (
                        call_expr.func.value.id
                        if isinstance(call_expr.func.value, ast.Name)
                        else _extract_call_name(call_expr.func.value)
                    )
                    arg_names = _extract_names(call_expr)
                    events.append(
                        _StatementEvent(
                            lineno=node.lineno,
                            kind=f"assign_{call_expr.func.attr}",
                            target_names=targets,
                            obj_name=obj_name,
                            call_name=call_expr.func.attr,
                            arg_names=arg_names,
                        )
                    )

            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call_expr = node.value
                if isinstance(call_expr.func, ast.Attribute) and call_expr.func.attr in {
                    "fit",
                    "fit_transform",
                }:
                    obj_name = (
                        call_expr.func.value.id
                        if isinstance(call_expr.func.value, ast.Name)
                        else _extract_call_name(call_expr.func.value)
                    )
                    arg_names = _extract_names(call_expr)
                    events.append(
                        _StatementEvent(
                            lineno=node.lineno,
                            kind=f"call_{call_expr.func.attr}",
                            target_names=[],
                            obj_name=obj_name,
                            call_name=call_expr.func.attr,
                            arg_names=arg_names,
                        )
                    )

        first_split_line = min(split_lines) if split_lines else None
        full_dataset_tokens = {"X", "df", "data", "dataset", "features", "X_raw", "raw_df"}
        test_tokens = {"X_test", "x_test", "test_df", "val_df", "X_val", "x_val"}

        for ev in events:
            is_known_prep = ev.obj_name in preprocessor_vars or (
                ev.obj_name is not None
                and any(tok in ev.obj_name.lower() for tok in ("scaler", "encoder", "imputer", "vectorizer", "pca"))
            )
            if not is_known_prep:
                continue

            args_set = set(ev.arg_names or [])
            touches_full_data = any(tok in args_set for tok in full_dataset_tokens)
            touches_test_data = any(tok in args_set for tok in test_tokens)

            if ev.kind in {"call_fit", "call_fit_transform", "assign_fit_transform"}:
                if first_split_line is not None and ev.lineno < first_split_line:
                    findings.append(
                        AuditFinding(
                            rule_id="AST-001",
                            category="preprocessing_ast",
                            severity=Severity.CRITICAL,
                            message=(
                                f"Preprocessor '{ev.obj_name}' fits on line {ev.lineno} before "
                                f"data split at line {first_split_line}."
                            ),
                            file_path=file_path,
                            line_number=ev.lineno,
                            symbol_name=ev.obj_name,
                            remediation=(
                                "Split data first (e.g., train_test_split), fit the preprocessor "
                                "exclusively on training features (X_train), and transform validation/test sets."
                            ),
                            metadata={"split_line": first_split_line, "method": ev.call_name},
                        )
                    )
                elif first_split_line is None and touches_full_data:
                    findings.append(
                        AuditFinding(
                            rule_id="AST-002",
                            category="preprocessing_ast",
                            severity=Severity.HIGH,
                            message=(
                                f"Preprocessor '{ev.obj_name}' is fitted on full dataset "
                                f"({sorted(args_set & full_dataset_tokens)}) without an observed train/test split."
                            ),
                            file_path=file_path,
                            line_number=ev.lineno,
                            symbol_name=ev.obj_name,
                            remediation=(
                                "Use a scikit-learn Pipeline fit on X_train only, or perform an explicit "
                                "train/validation/test split prior to fitting transformers."
                            ),
                            metadata={"args": sorted(args_set)},
                        )
                    )

            if ev.kind in {"call_fit", "call_fit_transform", "assign_fit_transform"} and touches_test_data:
                findings.append(
                    AuditFinding(
                        rule_id="AST-003",
                        category="preprocessing_ast",
                        severity=Severity.CRITICAL,
                        message=(
                            f"Preprocessor '{ev.obj_name}' fits directly on validation/test-like data "
                            f"({sorted(args_set & test_tokens)}) at line {ev.lineno}."
                        ),
                        file_path=file_path,
                        line_number=ev.lineno,
                        symbol_name=ev.obj_name,
                        remediation="Never fit scalers, encoders, or imputers on validation or test data.",
                    )
                )

        used_calls: set[str] = set()
        call_lines: dict[str, int] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                cname = _extract_call_name(node.func).split(".")[-1]
                used_calls.add(cname)
                call_lines.setdefault(cname, node.lineno)

        if used_calls & IMBALANCED_METRICS and not (used_calls & PREFERRED_IMBALANCE_METRICS):
            acc_line = call_lines.get("accuracy_score", 1)
            findings.append(
                AuditFinding(
                    rule_id="AST-004",
                    category="canary_and_metrics",
                    severity=Severity.MEDIUM,
                    message=(
                        "Model evaluation relies on 'accuracy_score' without complementary "
                        "imbalance/ranking metrics (e.g., f1_score, roc_auc_score, average_precision_score)."
                    ),
                    file_path=file_path,
                    line_number=acc_line,
                    symbol_name="accuracy_score",
                    remediation=(
                        "Evaluate classification models with precision, recall, F1, ROC-AUC, or PR-AUC "
                        "alongside accuracy, especially under class imbalance."
                    ),
                )
            )

        return findings

    def analyze_file(self, path: str | Path) -> list[AuditFinding]:
        """Analyze a `.py` or `.ipynb` file on disk."""
        file_path = Path(path)
        raw_text = file_path.read_text(encoding="utf-8")
        is_nb = file_path.suffix.lower() == ".ipynb"
        code = extract_code_from_source(raw_text, is_notebook=is_nb)
        return self.analyze_source(code, file_path=str(file_path))