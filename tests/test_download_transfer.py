"""Downloads against a small server on this device: refused, busy, cut and complete transfers."""
import hashlib
import http.server
import json
import threading

import pytest

from amv_llamacpp import downloader
from amv_llamacpp.exceptions import TermuxLlamaError

BODY = b"GGUF" + bytes(range(256)) * 9000


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        step = self.server.steps.pop(0) if self.server.steps else "ok"
        start = int((self.headers.get("Range") or "bytes=0-")[6:].rstrip("-"))
        self.server.starts.append(start)
        if isinstance(step, int):
            self.send_response(step)
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"no")
            return
        rest = BODY[start:]
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(rest)))
        self.send_header("ETag", '"one"')
        self.end_headers()
        self.wfile.write(rest[:1500000] if step == "cut" else rest)


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda seconds: None)
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.steps, httpd.starts = [], []
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    httpd.url = f"http://127.0.0.1:{httpd.server_address[1]}/x.gguf"
    yield httpd
    httpd.shutdown()
    httpd.server_close()


def test_cut_and_busy_transfers_go_on_where_they_stopped(server, tmp_path):
    server.steps = ["cut", 503, 429, "ok"]
    path = downloader.ModelManager(tmp_path).download(server.url)
    assert path.read_bytes() == BODY
    # Kept in pieces of 1 MB.
    assert server.starts == [0, 1048576, 1048576, 1048576]
    record = json.loads((tmp_path / "x.gguf.manifest.json").read_text())
    assert record["sha256"] == hashlib.sha256(BODY).hexdigest()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.gguf", "x.gguf.manifest.json"]


@pytest.mark.parametrize("status, words", [(403, "license"), (401, "login"), (404, "not found")])
def test_refused_downloads_say_why_and_are_not_repeated(server, tmp_path, status, words):
    server.steps = [status] * 9
    with pytest.raises(TermuxLlamaError, match=words):
        downloader.ModelManager(tmp_path).download(server.url)
    assert len(server.starts) == 1


def test_a_server_that_stays_busy_ends_in_an_error(server, tmp_path):
    server.steps = [503] * 9
    with pytest.raises(TermuxLlamaError, match="HTTP 503"):
        downloader.ModelManager(tmp_path).download(server.url)
    assert not (tmp_path / "x.gguf").exists()


def test_a_partial_file_that_is_too_long_is_replaced(server, tmp_path):
    (tmp_path / "x.part").write_bytes(b"0" * (len(BODY) + 5))
    (tmp_path / "x.part.meta.json").write_text(json.dumps({"url": server.url, "etag": '"one"', "expected_size": len(BODY)}))
    server.steps = [416, "ok"]
    assert downloader.ModelManager(tmp_path).download(server.url).read_bytes() == BODY
