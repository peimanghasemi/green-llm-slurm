import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from greenllm import bench


class FakeOpenAI(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["messages"][0]["role"] == "user"
        out = json.dumps({"choices": [{"message": {"content": "ok"}}],
                          "usage": {"prompt_tokens": 12, "completion_tokens": 34}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


def test_bench_against_fake_server(tmp_path):
    srv = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        send = bench.make_sender(f"http://127.0.0.1:{srv.server_port}/v1", "m", 64)
        log = tmp_path / "req.jsonl"
        res = bench.run(["a", "b"], n_requests=5, concurrency=2, log_path=log, send=send)
    finally:
        srv.shutdown()
    assert all(r["ok"] for r in res)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(lines) == 5 and sum(x["completion_tokens"] for x in lines) == 170


def test_bench_logs_failures(tmp_path):
    send = bench.make_sender("http://127.0.0.1:9/v1", "m", 8, timeout=1)
    res = bench.run(["x"], n_requests=2, concurrency=1, log_path=tmp_path / "r.jsonl", send=send)
    assert not any(r["ok"] for r in res)
    assert all("error" in r for r in res)
