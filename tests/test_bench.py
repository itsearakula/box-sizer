import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("measure", ROOT / "bench" / "measure.py")
measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(measure)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for i in range(5):
            chunk = {"choices": [{"delta": {"content": "x"}}]}
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.flush()
        usage = {"choices": [], "usage": {"prompt_tokens": 1000, "completion_tokens": 5}}
        self.wfile.write(f"data: {json.dumps(usage)}\n\ndata: [DONE]\n\n".encode())


def test_measure_against_fake_server(capsys):
    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        rc = measure.main(["--base-url", f"http://127.0.0.1:{srv.server_port}/v1", "--model", "m",
                           "--concurrency", "1", "2", "--hardware", "fake"])
    finally:
        srv.shutdown()
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert [l["concurrency"] for l in out["levels"]] == [1, 2]
    assert out["levels"][0]["prompt_tokens"] == 1000
    assert out["levels"][1]["median_decode_tok_s_per_request"] > 0
