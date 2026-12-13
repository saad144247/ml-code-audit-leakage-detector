"""Lightweight Vercel WSGI entrypoint for ML Code Audit browser UI."""

import email
import html
import json
import sys
from pathlib import Path
from urllib.parse import parse_qs

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml_audit.ast_analyzer import analyze_ast_source
from ml_audit.rubric_grader import grade_audit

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


def _parse_body(environ: dict) -> tuple[str, str]:
    try:
        length = int(environ.get("CONTENT_LENGTH", "0") or "0")
    except ValueError:
        length = 0
    raw = environ["wsgi.input"].read(length) if length > 0 else b""
    ctype = environ.get("CONTENT_TYPE", "")

    if "multipart/form-data" in ctype:
        header = f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
        msg = email.message_from_bytes(header + raw)
        for part in msg.walk():
            if not part.is_multipart() and part.get_param("name", header="Content-Disposition") == "code":
                return (part.get_payload(decode=True) or b"").decode("utf-8", errors="replace"), "uploaded/csv"
        return DEFAULT_SNIPPET, "default_synthetic"

    parsed = parse_qs(raw.decode("utf-8", errors="replace"))
    return parsed.get("code", [DEFAULT_SNIPPET])[0], "default_synthetic"


def _render_html(code_text: str, ds_note: str, result_json: str | None = None) -> bytes:
    safe_code = html.escape(code_text)
    safe_ds = html.escape(ds_note)
    result_block = ""
    if result_json is not None:
        result_block = f"""
        <div class="card">
          <h2>Audit &amp; Rubric Result (Vercel Serverless)</h2>
          <pre>{html.escape(result_json)}</pre>
        </div>
        """

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>ML Code Audit &amp; Data Leakage Detection</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%230f172a'/%3E%3Cpath d='M32 10L50 17v15c0 12.2-7.7 21.6-18 25-10.3-3.4-18-12.8-18-25V17l18-7z' fill='%231d4ed8' stroke='%2360a5fa' stroke-width='2.5'/%3E%3Ccircle cx='32' cy='33' r='7' fill='none' stroke='%2338bdf8' stroke-width='3'/%3E%3Cpath d='M32 22v4M32 40v4M21 33h4M39 33h4' stroke='%2338bdf8' stroke-width='2.5' stroke-linecap='round'/%3E%3C/svg%3E" />
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
    .wrap {{ max-width: 1000px; margin: auto; }}
    .card {{ background: #1e293b; padding: 20px; border-radius: 10px; margin-bottom: 18px; }}
    textarea {{ width: 100%; height: 220px; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 8px; padding: 12px; font-family: Consolas, monospace; font-size: 13px; box-sizing: border-box; }}
    button {{ background: #2563eb; color: white; border: none; padding: 10px 18px; border-radius: 8px; cursor: pointer; font-size: 14px; }}
    button:hover {{ background: #1d4ed8; }}
    pre {{ white-space: pre-wrap; word-break: break-word; background: #0f172a; padding: 14px; border-radius: 8px; font-size: 13px; }}
    .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 12px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>ML Code Audit &amp; Data Leakage Detection Framework</h1>
    <div class="meta">Mode: <strong>{safe_ds}</strong></div>
    <div class="card">
      <form method="POST" action="/">
        <label for="code"><strong>Paste ML Python Code to Audit:</strong></label><br /><br />
        <textarea id="code" name="code">{safe_code}</textarea><br /><br />
        <button type="submit">Run Static AST &amp; Rubric Audit</button>
      </form>
    </div>
    {result_block}
  </div>
</body>
</html>
"""
    return page.encode("utf-8")


def app(environ: dict, start_response):
    method = environ.get("REQUEST_METHOD", "GET").upper()
    if method == "POST":
        code_text, ds_note = _parse_body(environ)
        ast_findings = analyze_ast_source(code_text, file_path="snippet.py")
        rubric = grade_audit(ast_findings=ast_findings, leakage_findings=[], temporal_findings=[], canary_results=[])
        payload = {
            "target_path": "snippet.py",
            "overall_score": rubric.overall_score,
            "grade": rubric.grade,
            "passed_gate": rubric.passed_gate,
            "findings": [f.to_dict() for f in ast_findings],
        }
        body = _render_html(code_text, ds_note, json.dumps(payload, indent=2))
    else:
        body = _render_html(DEFAULT_SNIPPET, "serverless_ast_mode")

    start_response(
        "200 OK",
        [
            ("Content-Type", "text/html; charset=utf-8"),
            ("Content-Length", str(len(body))),
        ],
    )
    return [body]