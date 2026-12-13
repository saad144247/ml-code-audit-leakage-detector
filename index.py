from http.server import BaseHTTPRequestHandler


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>ML Code Audit &amp; Data Leakage Detection</title>
  <style>
    body { font-family: Arial, sans-serif; margin: 40px; background: #0f172a; color: #e2e8f0; }
    .box { max-width: 760px; margin: auto; background: #1e293b; padding: 24px; border-radius: 10px; }
    h1 { margin-top: 0; color: #38bdf8; }
    code { background: #0f172a; padding: 2px 6px; border-radius: 4px; }
  </style>
</head>
<body>
  <div class="box">
    <h1>ML Code Audit &amp; Data Leakage Detection</h1>
    <p>Vercel Python serverless runtime is up and running cleanly.</p>
    <p>Next step: connect the full audit UI and AST checker.</p>
  </div>
</body>
</html>"""
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)