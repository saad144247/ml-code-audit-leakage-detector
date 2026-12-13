import ast
import html
import json
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs

DEFAULT_SNIPPET = """import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("data.csv")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[["f1", "f2"]])
X_train, X_test, y_train, y_test = train_test_split(X_scaled, df["target"], test_size=0.2)
""".strip()


def _audit_code(code_text: str) -> dict:
    findings = []
    score = 100

    try:
        tree = ast.parse(code_text)
    except SyntaxError as exc:
        return {
            "passed_gate": False,
            "score": 0,
            "grade": "F",
            "findings": [
                {
                    "severity": "HIGH",
                    "line": exc.lineno or 1,
                    "rule": "SYNTAX_ERROR",
                    "message": f"Syntax error in code: {exc.msg}",
                }
            ],
        }

    fit_transform_line = None
    split_line = None
    has_random_state = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "fit_transform" and fit_transform_line is None:
                fit_transform_line = node.lineno
            if node.func.attr == "train_test_split" and split_line is None:
                split_line = node.lineno
                for kw in node.keywords:
                    if kw.arg == "random_state":
                        has_random_state = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "train_test_split" and split_line is None:
                split_line = node.lineno
                for kw in node.keywords:
                    if kw.arg == "random_state":
                        has_random_state = True

    if fit_transform_line is not None and (split_line is None or fit_transform_line < split_line):
        findings.append(
            {
                "severity": "HIGH",
                "line": fit_transform_line,
                "rule": "PRE_SPLIT_FIT_TRANSFORM",
                "message": "fit_transform() called before train/test split — potential data leakage.",
            }
        )
        score -= 40

    if split_line is not None and not has_random_state:
        findings.append(
            {
                "severity": "MEDIUM",
                "line": split_line,
                "rule": "MISSING_RANDOM_STATE",
                "message": "train_test_split() is missing explicit random_state for reproducibility.",
            }
        )
        score -= 15

    score = max(0, score)
    if score >= 90:
        grade = "A"
    elif score >= 80:
        grade = "B"
    elif score >= 70:
        grade = "C"
    else:
        grade = "D"

    return {
        "passed_gate": score >= 70,
        "score": score,
        "grade": grade,
        "findings_count": len(findings),
        "findings": findings,
    }


def _render_page(code_text: str, report: dict | None = None) -> bytes:
    safe_code = html.escape(code_text)
    report_html = ""
    if report is not None:
        formatted = html.escape(json.dumps(report, indent=2))
        report_html = f"""
        <div class="card">
          <h2>Audit Report</h2>
          <p><strong>Score:</strong> {report["score"]}/100 | <strong>Grade:</strong> {report["grade"]} | <strong>Gate Passed:</strong> {report["passed_gate"]}</p>
          <pre>{formatted}</pre>
        </div>
        """

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ML Code Audit &amp; Data Leakage Detector</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
    .wrap {{ max-width: 960px; margin: auto; }}
    .card {{ background: #1e293b; padding: 20px; border-radius: 10px; margin-bottom: 18px; }}
    h1 {{ margin-top: 0; color: #38bdf8; }}
    textarea {{ width: 100%; height: 220px; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 8px; padding: 12px; font-family: Consolas, monospace; font-size: 13px; box-sizing: border-box; }}
    button {{ background: #2563eb; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; cursor: pointer; font-size: 14px; margin-top: 12px; }}
    button:hover {{ background: #1d4ed8; }}
    pre {{ white-space: pre-wrap; word-break: break-word; background: #0f172a; padding: 14px; border-radius: 8px; font-size: 13px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>ML Code Audit &amp; Data Leakage Detection Framework</h1>
      <p>Paste Python ML pipeline code below to audit for data leakage and reproducibility issues.</p>
      <form method="POST" action="/">
        <label for="code"><strong>Python ML Code:</strong></label>
        <textarea id="code" name="code">{safe_code}</textarea>
        <button type="submit">Run Audit</button>
      </form>
    </div>
    {report_html}
  </div>
</body>
</html>"""
    return page.encode("utf-8")


class handler(BaseHTTPRequestHandler):
    def _send_html(self, content: bytes, status: int = 200):
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        self._send_html(_render_page(DEFAULT_SNIPPET))

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length > 0 else b""
        parsed = parse_qs(raw.decode("utf-8", errors="replace"))
        code_text = parsed.get("code", [DEFAULT_SNIPPET])[0]
        report = _audit_code(code_text)
        self._send_html(_render_page(code_text, report))