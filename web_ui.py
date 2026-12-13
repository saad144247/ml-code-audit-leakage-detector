"""Local browser UI for ML Code Audit & Data Leakage Detection Framework."""

import email
import html
import io
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import numpy as np
import pandas as pd

from ml_audit.report_generator import generate_audit_report, render_markdown_report


LEAKY_PRESET_CODE = """import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("data.csv")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[["f1", "f2"]])
X_train, X_test, y_train, y_test = train_test_split(X_scaled, df["target"], test_size=0.2)
acc = accuracy_score(y_test, [0] * len(y_test))
""".strip()

CLEAN_PRESET_CODE = """import pandas as pd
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


def _build_default_dataset() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 150
    y = rng.integers(0, 2, size=n)
    return pd.DataFrame(
        {
            "f1": rng.normal(0.0, 1.0, size=n),
            "f2": rng.normal(2.0, 1.5, size=n),
            "ts": pd.date_range("2025-01-01", periods=n, freq="h"),
            "target": y,
        }
    )


def _parse_multipart(content_type: str, body_bytes: bytes) -> tuple[dict[str, str], bytes | None, str]:
    header_value = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
    msg = email.message_from_bytes(header_value + body_bytes)
    fields: dict[str, str] = {}
    csv_bytes: bytes | None = None
    csv_name = ""

    for part in msg.walk():
        if part.is_multipart():
            continue
        disp = part.get("Content-Disposition", "")
        name = part.get_param("name", header="Content-Disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename:
            csv_bytes = payload
            csv_name = filename
        elif name:
            fields[name] = payload.decode("utf-8", errors="replace")
        elif "name=" in disp:
            fields["raw"] = payload.decode("utf-8", errors="replace")

    return fields, csv_bytes, csv_name


def _render_page(
    code_text: str,
    target_col: str = "target",
    timestamp_col: str = "ts",
    dataset_label: str = "Built-in Synthetic Dataset (150 rows)",
    report_md: str | None = None,
    report_json: str | None = None,
) -> str:
    safe_code = html.escape(code_text)
    safe_target = html.escape(target_col)
    safe_ts = html.escape(timestamp_col)
    safe_ds_label = html.escape(dataset_label)

    result_section = ""
    if report_md is not None and report_json is not None:
        safe_md = html.escape(report_md)
        safe_json = html.escape(report_json)
        result_section = f"""
        <div class="card">
            <h2>Markdown Rubric Report</h2>
            <pre>{safe_md}</pre>
        </div>
        <div class="card">
            <h2>JSON Rubric Report</h2>
            <pre>{safe_json}</pre>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>ML Code Audit &amp; Data Leakage Detection</title>
  <link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E%3Crect width='64' height='64' rx='14' fill='%230f172a'/%3E%3Cpath d='M32 10L50 17v15c0 12.2-7.7 21.6-18 25-10.3-3.4-18-12.8-18-25V17l18-7z' fill='%231d4ed8' stroke='%2360a5fa' stroke-width='2.5'/%3E%3Ccircle cx='32' cy='33' r='7' fill='none' stroke='%2338bdf8' stroke-width='3'/%3E%3Cpath d='M32 22v4M32 40v4M21 33h4M39 33h4' stroke='%2338bdf8' stroke-width='2.5' stroke-linecap='round'/%3E%3C/svg%3E" />
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
    .wrap {{ max-width: 1050px; margin: auto; }}
    .card {{ background: #1e293b; padding: 20px; border-radius: 10px; margin-bottom: 18px; }}
    .row {{ display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 12px; }}
    .field {{ flex: 1; min-width: 200px; }}
    input[type="text"], input[type="file"] {{ width: 100%; padding: 8px; border-radius: 6px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; box-sizing: border-box; }}
    textarea {{ width: 100%; height: 220px; background: #0f172a; color: #f8fafc; border: 1px solid #475569; border-radius: 8px; padding: 12px; font-family: Consolas, monospace; font-size: 13px; box-sizing: border-box; }}
    button {{ background: #2563eb; color: white; border: none; padding: 10px 18px; border-radius: 8px; cursor: pointer; font-size: 14px; margin-right: 8px; }}
    button:hover {{ background: #1d4ed8; }}
    .btn-sec {{ background: #334155; }}
    .btn-sec:hover {{ background: #475569; }}
    pre {{ white-space: pre-wrap; word-break: break-word; background: #0f172a; padding: 14px; border-radius: 8px; overflow-x: auto; font-size: 13px; }}
    .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 12px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>ML Code Audit &amp; Data Leakage Detection Framework</h1>
    <div class="meta">Active Dataset Source: <strong>{safe_ds_label}</strong></div>
    <div class="card">
      <div class="row">
        <button type="button" class="btn-sec" onclick="loadPreset('leaky')">Load Leaky Code Preset</button>
        <button type="button" class="btn-sec" onclick="loadPreset('clean')">Load Clean Code Preset</button>
      </div>
      <form method="POST" action="/" enctype="multipart/form-data">
        <div class="row">
          <div class="field">
            <label for="target_col"><strong>Target Column:</strong></label><br />
            <input id="target_col" name="target_col" type="text" value="{safe_target}" />
          </div>
          <div class="field">
            <label for="timestamp_col"><strong>Timestamp Column (optional):</strong></label><br />
            <input id="timestamp_col" name="timestamp_col" type="text" value="{safe_ts}" />
          </div>
          <div class="field">
            <label for="csv_file"><strong>Upload CSV Dataset (optional):</strong></label><br />
            <input id="csv_file" name="csv_file" type="file" accept=".csv,text/csv" />
          </div>
        </div>
        <label for="code"><strong>ML Python Code to Audit:</strong></label><br /><br />
        <textarea id="code" name="code">{safe_code}</textarea><br /><br />
        <button type="submit">Run Full Audit &amp; Canary Tests</button>
      </form>
    </div>
    {result_section}
  </div>
  <script>
    const LEAKY_CODE = {json.dumps(LEAKY_PRESET_CODE)};
    const CLEAN_CODE = {json.dumps(CLEAN_PRESET_CODE)};
    function loadPreset(kind) {{
      document.getElementById("code").value = kind === "clean" ? CLEAN_CODE : LEAKY_CODE;
    }}
  </script>
</body>
</html>
"""


class AuditUIHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the audit UI and executing audits on uploaded CSV or default data."""

    def do_GET(self) -> None:
        body = _render_page(LEAKY_PRESET_CODE).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        content_len = int(self.headers.get("Content-Length", "0"))
        raw_bytes = self.rfile.read(content_len)
        content_type = self.headers.get("Content-Type", "")

        csv_bytes: bytes | None = None
        csv_name = ""

        if "multipart/form-data" in content_type:
            fields, csv_bytes, csv_name = _parse_multipart(content_type, raw_bytes)
            code_input = fields.get("code", LEAKY_PRESET_CODE)
            target_col = fields.get("target_col", "target").strip() or "target"
            timestamp_col = fields.get("timestamp_col", "").strip()
        else:
            parsed = parse_qs(raw_bytes.decode("utf-8", errors="replace"))
            code_input = parsed.get("code", [LEAKY_PRESET_CODE])[0]
            target_col = parsed.get("target_col", ["target"])[0].strip() or "target"
            timestamp_col = parsed.get("timestamp_col", [""])[0].strip()

        if csv_bytes:
            df = pd.read_csv(io.BytesIO(csv_bytes))
            dataset_label = f"Uploaded CSV: {csv_name} ({len(df)} rows)"
        else:
            df = _build_default_dataset()
            dataset_label = "Built-in Synthetic Dataset (150 rows)"

        valid_target = target_col if target_col in df.columns else None
        timestamps = df[timestamp_col] if (timestamp_col and timestamp_col in df.columns) else None

        report = generate_audit_report(
            target_path="browser_snippet.py",
            source_code=code_input,
            dataset=df,
            target_col=valid_target,
            timestamps=timestamps,
        )
        md_out = render_markdown_report(report)
        json_out = json.dumps(report.to_dict(), indent=2)

        html_out = _render_page(
            code_text=code_input,
            target_col=target_col,
            timestamp_col=timestamp_col,
            dataset_label=dataset_label,
            report_md=md_out,
            report_json=json_out,
        ).encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_out)))
        self.end_headers()
        self.wfile.write(html_out)

    def log_message(self, format: str, *args: object) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8050), AuditUIHandler)
    print("Live browser UI running at: http://127.0.0.1:8050")
    print("Press Ctrl+C in terminal to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()