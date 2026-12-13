import ast
import html
import json
from http.server import BaseHTTPRequestHandler
from urllib.parse import parse_qs

BRAND_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="32" height="32" fill="none">
  <rect width="64" height="64" rx="14" fill="#0f172a" stroke="#1d4ed8" stroke-width="2.5"/>
  <path d="M32 11L48 17.5V31.5C48 42.4 41.2 50.8 32 54C22.8 50.8 16 42.4 16 31.5V17.5L32 11Z" fill="#1d4ed8" stroke="#60a5fa" stroke-width="2.2"/>
  <circle cx="32" cy="32.5" r="7.5" stroke="#e0f2fe" stroke-width="2.6"/>
  <path d="M32 21.5V25M32 40V43.5M21 32.5H24.5M39.5 32.5H43" stroke="#7dd3fc" stroke-width="2.4" stroke-linecap="round"/>
</svg>"""

FAVICON_DATA_URI = (
    "data:image/svg+xml,"
    "%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'%3E"
    "%3Crect width='64' height='64' rx='14' fill='%230f172a'/%3E"
    "%3Cpath d='M32 11L48 17.5V31.5C48 42.4 41.2 50.8 32 54C22.8 50.8 16 42.4 16 31.5V17.5L32 11Z' fill='%231d4ed8' stroke='%2360a5fa' stroke-width='2.4'/%3E"
    "%3Ccircle cx='32' cy='32.5' r='7.5' fill='none' stroke='%23e0f2fe' stroke-width='2.6'/%3E"
    "%3Cpath d='M32 21.5V25M32 40V43.5M21 32.5H24.5M39.5 32.5H43' stroke='%237dd3fc' stroke-width='2.4' stroke-linecap='round'/%3E"
    "%3C/svg%3E"
)

SAMPLES = {
    "leaky": """import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv("data.csv")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[["f1", "f2"]])
X_train, X_test, y_train, y_test = train_test_split(X_scaled, df["target"], test_size=0.2)
""".strip(),
    "timeseries": """import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("sales_2024_2026.csv")
df["timestamp"] = pd.to_datetime(df["date"])
df["lag_1"] = df["revenue"].shift(1)
X = df[["lag_1", "price"]]
y = df["revenue"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=True)
""".strip(),
    "clean": """import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("data.csv")
X = df[["f1", "f2"]]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(random_state=42)),
])
pipeline.fit(X_train, y_train)
""".strip(),
}


def _audit_code(code_text: str) -> dict:
    findings: list[dict] = []
    score = 100

    try:
        tree = ast.parse(code_text)
    except SyntaxError as exc:
        return {
            "passed_gate": False,
            "score": 0,
            "grade": "F",
            "findings_count": 1,
            "findings": [
                {
                    "severity": "HIGH",
                    "line": exc.lineno or 1,
                    "rule": "SYNTAX_ERROR",
                    "message": f"Syntax error in code: {exc.msg}",
                    "fix": "Fix Python syntax before running static audit.",
                }
            ],
        }

    pre_split_fit_lines: list[int] = []
    test_fit_lines: list[int] = []
    split_lines: list[int] = []
    missing_seed_lines: list[int] = []
    shuffle_split_lines: list[int] = []
    has_temporal_signal = False

    temporal_tokens = {"date", "timestamp", "datetime", "shift", "rolling", "lag", "time", "month", "year"}

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr.lower() in temporal_tokens:
            has_temporal_signal = True
        elif isinstance(node, ast.Name) and node.id.lower() in temporal_tokens:
            has_temporal_signal = True
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            if any(tok in low for tok in ("date", "time", "timestamp")):
                has_temporal_signal = True

        if isinstance(node, ast.Call):
            func_name = None
            if isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                func_name = node.func.id

            if func_name in ("fit_transform", "fit"):
                raw_call = ast.unparse(node) if hasattr(ast, "unparse") else ""
                if any(tok in raw_call for tok in ("test", "val", "valid", "X_test", "x_test")):
                    test_fit_lines.append(node.lineno)
                elif func_name == "fit_transform":
                    pre_split_fit_lines.append(node.lineno)

            if func_name == "train_test_split":
                split_lines.append(node.lineno)
                has_random_state = False
                shuffle_true = False
                for kw in node.keywords:
                    if kw.arg == "random_state" and not (
                        isinstance(kw.value, ast.Constant) and kw.value.value is None
                    ):
                        has_random_state = True
                    if kw.arg == "shuffle" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        shuffle_true = True

                if not has_random_state:
                    missing_seed_lines.append(node.lineno)
                if shuffle_true:
                    shuffle_split_lines.append(node.lineno)

    first_split = min(split_lines) if split_lines else None

    for line in pre_split_fit_lines:
        if first_split is None or line < first_split:
            findings.append(
                {
                    "severity": "HIGH",
                    "line": line,
                    "rule": "PRE_SPLIT_FIT_TRANSFORM",
                    "message": "fit_transform() executed before train/test split — test distribution statistics can leak into training.",
                    "fix": "Move preprocessing inside a sklearn Pipeline and fit strictly on X_train.",
                }
            )
            score -= 35

    for line in test_fit_lines:
        findings.append(
            {
                "severity": "HIGH",
                "line": line,
                "rule": "TEST_SET_FIT",
                "message": "fit() or fit_transform() called on validation/test data.",
                "fix": "Use .transform() only on validation/test sets; never re-fit on evaluation data.",
            }
        )
        score -= 35

    if has_temporal_signal and shuffle_split_lines:
        for line in shuffle_split_lines:
            findings.append(
                {
                    "severity": "HIGH",
                    "line": line,
                    "rule": "TEMPORAL_SHUFFLE_LEAKAGE",
                    "message": "Temporal/lag features detected alongside shuffled train_test_split() — future data can leak into past training rows.",
                    "fix": "Use chronological ordering or TimeSeriesSplit with shuffle=False.",
                }
            )
            score -= 30

    for line in missing_seed_lines:
        findings.append(
            {
                "severity": "MEDIUM",
                "line": line,
                "rule": "MISSING_RANDOM_STATE",
                "message": "train_test_split() lacks an explicit integer random_state.",
                "fix": "Pass random_state=42 so dataset splits and benchmark runs are reproducible.",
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


def _render_page(code_text: str, active_preset: str = "leaky", report: dict | None = None) -> bytes:
    safe_code = html.escape(code_text)
    report_html = ""

    if report is not None:
        gate_badge = (
            '<span class="pill pass">GATE PASSED</span>'
            if report["passed_gate"]
            else '<span class="pill fail">GATE FAILED</span>'
        )
        items_html = ""
        if report["findings"]:
            for item in report["findings"]:
                sev_class = "high" if item["severity"] == "HIGH" else "med"
                items_html += f"""
                <div class="finding">
                  <div class="finding-top">
                    <span class="sev {sev_class}">{html.escape(item["severity"])}</span>
                    <strong>{html.escape(item["rule"])}</strong>
                    <span class="line-tag">Line {item["line"]}</span>
                  </div>
                  <p class="msg">{html.escape(item["message"])}</p>
                  <p class="fix"><strong>Recommended fix:</strong> {html.escape(item["fix"])}</p>
                </div>
                """
        else:
            items_html = '<div class="ok-box">No static leakage or reproducibility issues detected in this snippet.</div>'

        formatted_json = html.escape(json.dumps(report, indent=2))
        report_html = f"""
        <div class="card">
          <div class="report-header">
            <div>
              <h2>Audit Report</h2>
              <p class="summary">Score: <strong>{report["score"]}/100</strong> &middot; Grade: <strong>{report["grade"]}</strong> &middot; Findings: <strong>{report["findings_count"]}</strong></p>
            </div>
            <div>{gate_badge}</div>
          </div>
          {items_html}
          <details class="json-box">
            <summary>Raw JSON Output</summary>
            <pre>{formatted_json}</pre>
          </details>
        </div>
        """

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ML Code Audit &amp; Data Leakage Detector</title>
  <link rel="icon" type="image/svg+xml" href="{FAVICON_DATA_URI}" />
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; margin: 24px; background: #0b1120; color: #e2e8f0; }}
    .wrap {{ max-width: 980px; margin: auto; }}
    .card {{ background: #111827; border: 1px solid #1f2937; padding: 22px; border-radius: 12px; margin-bottom: 18px; }}
    .brand-row {{ display: flex; align-items: center; gap: 12px; margin-bottom: 8px; }}
    .brand-logo {{ width: 34px; height: 34px; flex-shrink: 0; display: flex; align-items: center; justify-content: center; }}
    h1 {{ margin: 0; color: #38bdf8; font-size: 24px; }}
    h2 {{ margin: 0 0 4px 0; font-size: 19px; color: #f8fafc; }}
    .sub {{ color: #94a3b8; margin: 0 0 16px 0; font-size: 14px; }}
    .presets {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
    .preset-btn {{ background: #1e293b; color: #cbd5e1; border: 1px solid #334155; padding: 7px 12px; border-radius: 8px; cursor: pointer; font-size: 13px; }}
    .preset-btn:hover, .preset-btn.active {{ background: #1d4ed8; border-color: #3b82f6; color: #ffffff; }}
    textarea {{ width: 100%; height: 230px; background: #090d16; color: #f8fafc; border: 1px solid #334155; border-radius: 10px; padding: 14px; font-family: Consolas, Monaco, monospace; font-size: 13px; line-height: 1.5; box-sizing: border-box; }}
    .actions {{ display: flex; align-items: center; gap: 12px; margin-top: 14px; }}
    .run-btn {{ background: #2563eb; color: #fff; border: none; padding: 10px 20px; border-radius: 8px; cursor: pointer; font-size: 14px; font-weight: 600; }}
    .run-btn:hover {{ background: #1d4ed8; }}
    .report-header {{ display: flex; justify-content: space-between; align-items: center; gap: 12px; margin-bottom: 16px; flex-wrap: wrap; }}
    .summary {{ margin: 4px 0 0 0; color: #cbd5e1; font-size: 14px; }}
    .pill {{ padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 700; letter-spacing: 0.4px; }}
    .pill.pass {{ background: rgba(16, 185, 129, 0.16); color: #34d399; border: 1px solid rgba(16, 185, 129, 0.35); }}
    .pill.fail {{ background: rgba(239, 68, 68, 0.16); color: #f87171; border: 1px solid rgba(239, 68, 68, 0.35); }}
    .finding {{ background: #090d16; border: 1px solid #1e293b; border-radius: 10px; padding: 14px; margin-bottom: 12px; }}
    .finding-top {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    .sev {{ font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 6px; }}
    .sev.high {{ background: rgba(239, 68, 68, 0.2); color: #fca5a5; }}
    .sev.med {{ background: rgba(245, 158, 11, 0.2); color: #fcd34d; }}
    .line-tag {{ margin-left: auto; font-size: 12px; color: #94a3b8; }}
    .msg {{ margin: 8px 0 6px 0; font-size: 14px; color: #e2e8f0; }}
    .fix {{ margin: 0; font-size: 13px; color: #93c5fd; }}
    .ok-box {{ background: rgba(16, 185, 129, 0.12); border: 1px solid rgba(16, 185, 129, 0.3); color: #6ee7b7; padding: 14px; border-radius: 10px; font-size: 14px; }}
    .json-box {{ margin-top: 14px; }}
    summary {{ cursor: pointer; color: #94a3b8; font-size: 13px; }}
    pre {{ white-space: pre-wrap; word-break: break-word; background: #090d16; border: 1px solid #1e293b; padding: 14px; border-radius: 10px; font-size: 12.5px; margin-top: 8px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <div class="brand-row">
        <div class="brand-logo">{BRAND_SVG}</div>
        <h1>ML Code Audit &amp; Data Leakage Detection Framework</h1>
      </div>
      <p class="sub">Static AST &amp; pipeline hygiene scanner for data leakage, temporal split risks, and reproducibility.</p>

      <div class="presets">
        <button type="button" class="preset-btn {"active" if active_preset == "leaky" else ""}" onclick="loadPreset('leaky')">Preset: Pre-Split Leakage</button>
        <button type="button" class="preset-btn {"active" if active_preset == "timeseries" else ""}" onclick="loadPreset('timeseries')">Preset: Time-Series Shuffle</button>
        <button type="button" class="preset-btn {"active" if active_preset == "clean" else ""}" onclick="loadPreset('clean')">Preset: Clean Pipeline</button>
      </div>

      <form method="POST" action="/">
        <input type="hidden" id="preset" name="preset" value="{html.escape(active_preset)}" />
        <textarea id="code" name="code" spellcheck="false">{safe_code}</textarea>
        <div class="actions">
          <button type="submit" class="run-btn">Run Static Audit</button>
        </div>
      </form>
    </div>
    {report_html}
  </div>

  <script>
    const PRESETS = {json.dumps(SAMPLES)};
    function loadPreset(name) {{
      if (!Object.prototype.hasOwnProperty.call(PRESETS, name)) return;
      document.getElementById("code").value = PRESETS[name];
      document.getElementById("preset").value = name;
      document.querySelectorAll(".preset-btn").forEach((btn) => btn.classList.remove("active"));
      const btns = document.querySelectorAll(".preset-btn");
      if (name === "leaky" && btns[0]) btns[0].classList.add("active");
      if (name === "timeseries" && btns[1]) btns[1].classList.add("active");
      if (name === "clean" && btns[2]) btns[2].classList.add("active");
    }}
  </script>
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
        self._send_html(_render_page(SAMPLES["leaky"], "leaky"))

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            length = 0
        raw = self.rfile.read(length) if length > 0 else b""
        parsed = parse_qs(raw.decode("utf-8", errors="replace"))
        code_text = parsed.get("code", [SAMPLES["leaky"]])[0]
        active_preset = parsed.get("preset", ["custom"])[0]
        report = _audit_code(code_text)
        self._send_html(_render_page(code_text, active_preset, report))