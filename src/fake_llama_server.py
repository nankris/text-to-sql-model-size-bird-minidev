"""Fake llama-server for CPU tests of src/colab_pilot_v3.py. It speaks only what the runner uses:
GET /health, POST /apply-template, POST /v1/chat/completions. No model, no GPU.

Behaviour knobs by environment variable (read at start):
FAKE_LOAD_S        seconds before /health answers 200 (default 0.2)
FAKE_NEVER_READY   1: never become healthy, keep running
FAKE_EXIT_RC       exit immediately with this return code (simulates a bind failure or a bad model)
FAKE_DELAY_S       seconds per chat completion (default 0.05)
FAKE_FAIL_QIDS     comma separated 'question_id' substrings: a prompt containing ID<qid> gets HTTP 500
FAKE_LOG_PATH      append one line per request (for assertions)

The test prompts embed a marker 'QID=<id>' so the fake can answer deterministically: it returns a fenced SQL block
that selects the id, with usage and timings shaped like llama.cpp.
"""
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def arg(name, default=None):
    a = sys.argv
    return a[a.index(name) + 1] if name in a else default


PORT = int(arg("--port", "18080"))
LOAD_S = float(os.environ.get("FAKE_LOAD_S", "0.2"))
NEVER = os.environ.get("FAKE_NEVER_READY") == "1"
EXIT_RC = os.environ.get("FAKE_EXIT_RC")
DELAY = float(os.environ.get("FAKE_DELAY_S", "0.05"))
FAIL = [x for x in os.environ.get("FAKE_FAIL_QIDS", "").split(",") if x]
LOGP = os.environ.get("FAKE_LOG_PATH")
T0 = time.time()
LOCK = threading.Lock()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            if NEVER or time.time() - T0 < LOAD_S:
                return self._send(503, {"error": "loading"})
            return self._send(200, {"status": "ok"})
        self._send(404, {})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(n) or b"{}")
        content = body["messages"][0]["content"]
        if self.path == "/apply-template":
            return self._send(200, {"prompt": "<fake-template>" + content})
        m = re.search(r"QID=(\d+)", content)
        qid = m.group(1) if m else "?"
        if LOGP:
            with LOCK, open(LOGP, "a") as f:
                f.write(json.dumps({"qid": qid, "t": time.time(), "port": PORT, "seed": body.get("seed"), "cache_prompt": body.get("cache_prompt"),
                                    "max_tokens": body.get("max_tokens")}) + "\n")
        time.sleep(DELAY)
        if qid in FAIL:
            return self._send(500, {"error": "boom"})
        reply = f"Reasoning for {qid}.\n```sql\nSELECT {qid}\n```\n"
        self._send(200, {"choices": [{"message": {"content": reply}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 1000 + int(qid) % 7, "completion_tokens": 30, "total_tokens": 1030},
                         "timings": {"cache_n": 0, "prompt_n": 1000, "prompt_ms": 10.0, "predicted_n": 30, "predicted_ms": 100.0,
                                     "prompt_per_second": 100000.0, "predicted_per_second": 300.0}})


if __name__ == "__main__":
    if EXIT_RC is not None:
        sys.exit(int(EXIT_RC))
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
