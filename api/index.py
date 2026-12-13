"""Vercel Python serverless entrypoint for ML Code Audit & Data Leakage UI."""

import ast
import html
import json
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs

DEFAULT_SNIPPET = """import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("data.csv")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[["f1", "f2"]])
X_train, X_test, y_train, y_test = train_test_split(X_scaled, df["target"], test_size=0.2)
acc = accuracy_score(y_test, [0] * len(y_test))
""".strip()

CLEAN_SNIPPET = """import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

df = pd.read_csv("data.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df[["f1", "f2"]], df["target"], test_size=0.2, random_state=42
)
scaler = StandardScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
f1 = f1_score(y_test, [0] * len(y_test), zero_division=0)
auc = roc_auc_score(y_test, [0.5] * len(y_test))
acc = accuracy_score(y_test, [0] * len(y_test))
""".strip()


def _audit_snippet(code_text: str) -> dict:
    findings = []
    fit_lines: list[tuple[int, str]] = []
    split_lines: list[int] = []
    metrics_used: set[str] = set()

    try:
        tree = ast.parse(code_text)
    except SyntaxError as exc:
        return {
            "target_path": "snippet.py",
            "overall_score": 0.0,
            "grade": "F",
            "passed_gate": False,
            "error": f"SyntaxError on line {exc.lineno}: {exc.msg}",
            "findings": [],
        }

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
                if func_name in ("fit_transform", "fit"):
                    obj_name = node.func.value.id if isinstance(node.func.value, ast.Name) else "preprocessor"
                    fit_lines.append((node.lineno, obj_name))
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id
                if func_name == "train_test_split":
                    split_lines.append(node.lineno)
                if func_name in (
                    "accuracy_score",
                    "f1_score",
                    "roc_auc_score",
                    "average_precision_score",
                    "precision_score",
                    "recall_score",
                ):
                    metrics_used.add(func_name)

    score = 100.0
    if fit_lines and split_lines:
        first_split = min(split_lines)
        for line_no, obj_name in fit_lines:
            if line_no < first_split:
                score -= 30.0
                findings.append(
                    {
                        "rule_id": "AST-001",
                        "severity": "CRITICAL",
                        "line_number": line_no,
                        "symbol": obj_name,
                        "message": f"Preprocessor '{obj_name}' fits on line {line_no} before split at line {first_split}.",
                        "remediation": "Split data first, fit preprocessor only on training data, and transform test/val separately.",
                    }
                )

    if "accuracy_score" in metrics_used and not (
        metrics_used & {"f1_score", "roc_auc_score", "average_precision_score"}
    ):
        score -= 12.0
        findings.append(
            {
                "rule_id": "AST-004",
                "severity": "MEDIUM",
                "line_number": None,
                "symbol": "accuracy_score",
                "message": "Relies on accuracy_score without complementary imbalance/ranking metrics (f1_score, roc_auc_score, average_precision_score).",
                "remediation": "Add F1, ROC-AUC, or PR-AUC alongside accuracy.",
            }
        )

    score = max(0.0, round(score, 2))
    grade = "A" if score >= 90 else "B" if score >= 80 else "C" if score >= 70 else "D"
    passed_gate = score >= 90 and len(findings) == 0

    return {
        "target_path": "snippet.py",
        "overall_score": score,
        "grade": grade,
        "passed_gate": passed_gate,
        "total_findings": len(findings),
        "findings": findings,
    }


def _build_html(code_text: str, result_obj: dict | None = None) -> bytes:
    safe_code = html.escape(code_text)
    result_html = ""
    if result_obj is not None:
        pretty_json = html.escape(json.dumps(result_obj, indent=2))
        result_html = f"""
        <div class="card">
          <h2>Audit Report (JSON)</h2>
          <pre>{pretty_json}</pre>
        </div>
        """

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ML Code Audit &amp; Data Leakage Detection</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%230f172a'/%3E%3Cpath d='M32 10L50 17v15c0 12.2-7.7 21.6-18 25-10.3-3.4-18-12.8-18-25V17l18-7z' fill='%231d4ed8' stroke='%2360a5fa' stroke-width='2.5'/%3E%3Ccircle cx='32' cy='33' r='7' fill='none' stroke='%2338bdf8' stroke-width='3'/%3E%3Cpath d='M32 22v4M32 40v4M21 33h4M39 33h4' stroke='%2338bdf8' stroke-width='2.5' stroke-linecap='round'/%3E%3C/svg%3E" />
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
    .wrap {{ max-width: 980px; margin: auto; }}
    .card {{ background: #1e293b; padding: 20px; border-radius: 10px; margin-bottom: 18px; }}
    textarea {{ width: 100%; height: 220px; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 8px; padding: 12px; font-family: Consolas, monospace; font-size: 13px; box-sizing: border-box; }}
    button {{ background: #2563eb; color: white; border: none; padding: 10px 18px; border-radius: 8px; cursor: pointer; font-size: 14px; margin-right: 8px; }}
    button:hover {{ background: #1d4ed8; }}
    .sec {{ background: #334155; }}
    .sec:hover {{ background: #475569; }}
    pre {{ white-space: pre-wrap; word-break: break-word; background: #0f172a; padding: 14px; border-radius: 8px; font-size: 13px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>ML Code Audit &amp; Data Leakage Detection Framework</h1>
    <div class="card">
      <div style="margin-bottom: 12px;">
        <button type="button" class="sec" onclick="setPreset('leaky')">Load Leaky Preset</button>
        <button type="button" class="sec" onclick="setPreset('clean')">Load Clean Preset</button>
      </div>
      <form method="POST" action="/">
        <textarea id="code" name="code">{safe_code}</textarea><br /><br />
        <button type="submit">Run Static AST Audit</button>
      </form>
    </div>
    {result_html}
  </div>
  <script>
    const LEAKY = {json.dumps(DEFAULT_SNIPPET)};
    const CLEAN = {json.dumps(CLEAN_SNIPPET)};
    function setPreset(t) {{
      document.getElementById("code").value = t === "clean" ? CLEAN : LEAKY;
    }}
  </script>
</body>
</html>
"""
    return page.encode("utf-8")


class handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = _build_html(DEFAULT_SNIPPET)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length).decode("utf-8", errors="replace")
        params = parse_qs(raw)
        code_text = params.get("code", [DEFAULT_SNIPPET])[0]
        report = _audit_snippet(code_text)
        body = _build_html(code_text, report)
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)