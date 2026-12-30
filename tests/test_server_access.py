"""The options of --network, --api-key and so on reach the real server of this package."""

import http.client
import json
import threading
import time
from http.server import BaseHTTPRequestHandler

import pytest

from amv_llamacpp import server as module
from amv_llamacpp._serverkit import KitHTTPServer, ServerOptions


class Engine(BaseHTTPRequestHandler):
    """Writes three short events, as llama-server does while it generates."""

    protocol_version = "HTTP/1.1"
    seen = []

    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        Engine.seen.append(self.headers.get("Authorization"))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for i in range(3):
            self.wfile.write(b"9\r\ndata: %d\n\n\r\n" % i)
            time.sleep(0.3)
        self.wfile.write(b"0\r\n\r\n")


@pytest.fixture
def port(tmp_path):
    engine = KitHTTPServer(("127.0.0.1", 0), Engine)
    kit = module.server_kit(ServerOptions(api_key="secret", log_dir=str(tmp_path)))
    proxy = KitHTTPServer(("127.0.0.1", 0), kit.attach(module.ReverseProxyHTTPHandler))
    proxy.runtime_state = module.RuntimeState("m", "m.gguf", "0", "http://127.0.0.1:%d" % engine.server_address[1])
    proxy.runtime_state.is_ready = True
    for s in (engine, proxy):
        threading.Thread(target=s.serve_forever, daemon=True).start()
    yield proxy.server_address[1]
    for s in (proxy, engine):
        s.shutdown()
        s.server_close()
    kit.close()


def test_key_live_answer_and_records(port, tmp_path, capsys):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/health")
    assert c.getresponse().status == 200  # programs that wait for the server need no key
    c.close()
    c.request("POST", "/v1/chat/completions", b"{}")
    assert c.getresponse().status == 401
    c.close()
    started = time.monotonic()
    c.request("POST", "/v1/chat/completions", b"{}", {"Authorization": "Bearer secret"})
    r = c.getresponse()
    first, first_after = r.read1(100), time.monotonic() - started
    assert first + r.read() == b"data: 0\n\ndata: 1\n\ndata: 2\n\n"
    assert first_after < 0.6 < time.monotonic() - started  # the tokens come while they are made
    assert Engine.seen == [None]  # the key of the server is not for the engine
    threading.Event().wait(0.2)
    assert "chat" in capsys.readouterr().out
    records = [json.loads(line) for line in next(tmp_path.glob("access-*.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in records if r["event"] in ("request", "refused")] == [401, 200]


def test_a_browser_with_the_key_arrives_at_the_models(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    path, cookie = "/?key=secret", {}
    for _ in range(3):
        c.request("GET", path, headers=cookie)
        r = c.getresponse()
        r.read()
        if r.getheader("Set-Cookie"):
            cookie = {"Cookie": r.getheader("Set-Cookie").split(";")[0]}
        if not r.getheader("Location"):
            break
        path = r.getheader("Location")
    assert (r.status, path) == (200, "/v1/models")


def test_pages_on_this_device_may_send_either_form_of_the_key(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("OPTIONS", "/v1/models", headers={"Origin": "http://localhost:3000"})
    assert {"Authorization", "X-API-Key"} <= set(c.getresponse().getheader("Access-Control-Allow-Headers").split(", "))


def test_the_network_is_open_only_when_asked_for(tmp_path):
    manager = module.ServerManager(run_dir=tmp_path / "run", log_dir=tmp_path / "log", allow_mock_lock=True)
    with pytest.raises(module.ServerStartupError, match="loopback"):
        manager.serve(tmp_path / "missing.gguf", public_host="0.0.0.0", server_kit=module.server_kit(ServerOptions(log_dir="none")))
    with pytest.raises(module.ServerStartupError, match="does not exist"):  # it gets as far as the model
        manager.serve(tmp_path / "missing.gguf", public_host="0.0.0.0", server_kit=module.server_kit(ServerOptions(network="on", log_dir="none")))


def test_new_access_options_do_not_join_a_running_server():
    from amv_llamacpp.server import ServerConflictError, refuse_other_access
    refuse_other_access(ServerOptions(), "http://127.0.0.1:8080")  # nothing special asked for: joining is fine
    with pytest.raises(ServerConflictError, match="--api-key"):
        refuse_other_access(ServerOptions(api_key="k"), "http://127.0.0.1:8080")
