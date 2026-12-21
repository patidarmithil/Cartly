"""HF Space entry point: run start.sh in the background and serve its log (/) and the result JSON (/result) on 7860."""

import http.server
import subprocess
import threading
from pathlib import Path

LOG = Path("/tmp/bench.log")
RESULT = Path("/app/data/eval/machine/hf-cpu-basic.json")


def run():
    with open(LOG, "w") as fh:
        subprocess.run(["bash", "/app/scripts/bench/space/start.sh"], stdout=fh, stderr=subprocess.STDOUT)


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        path = RESULT if self.path.startswith("/result") else LOG
        body = path.read_bytes() if path.exists() else b"not ready\n"
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)


threading.Thread(target=run, daemon=True).start()
http.server.ThreadingHTTPServer(("0.0.0.0", 7860), Handler).serve_forever()
