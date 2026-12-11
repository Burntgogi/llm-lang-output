"""Integration tests for the proxy's client and upstream security boundaries."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from http.client import HTTPConnection, HTTPResponse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import threading
import time

import pytest

from llm_lang_output import OperatorTableRegistry, VocabPack, compile_profile_bundle
from llm_lang_output import cli
from llm_lang_output.proxy import ProxyConfig, create_proxy_server
from llm_lang_output.tokenizers import QualifiedVocab


_MODELS = "/v1/models"
_CHAT = "/v1/chat/completions"
_LOOPBACK = "127.0.0.1"


@contextmanager
def _running(server):
    with server:
        thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


@pytest.fixture(scope="module")
def registry(tmp_path_factory):
    directory = tmp_path_factory.mktemp("proxy-security-tables")
    vocab = VocabPack.from_raw([b"<eos>", b"ok"], [3, 1], [0], {0: "<eos>"})
    qv = QualifiedVocab(vocab, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, None, None, "0" * 64)
    compile_profile_bundle(qv, directory, ("en",))
    return OperatorTableRegistry(directory)


@pytest.fixture
def network(registry):
    with ExitStack() as stack:
        def upstream(callback=None):
            hits = []

            class Handler(BaseHTTPRequestHandler):
                def log_message(self, *args):
                    pass

                def do_GET(self):
                    body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    hits.append((self.path, self.headers.get("Authorization"), body))
                    status, headers = callback(self) if callback else (200, {})
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", "2")
                    for key, value in headers.items():
                        self.send_header(key, value)
                    self.end_headers()
                    self.wfile.write(b"{}")

                do_POST = do_GET

            port = stack.enter_context(_running(ThreadingHTTPServer((_LOOPBACK, 0), Handler)))
            return port, hits

        def proxy(upstream_port, **settings):
            cfg = ProxyConfig("llama_cpp", f"http://{_LOOPBACK}:{upstream_port}", registry, **settings)
            return stack.enter_context(_running(create_proxy_server(_LOOPBACK, 0, cfg)))

        yield upstream, proxy


def _request(port, method, path, body=None, headers=None):
    connection = HTTPConnection(_LOOPBACK, port, timeout=3)
    try:
        connection.request(method, path, body=body, headers={"Connection": "close", **(headers or {})})
        with connection.getresponse() as response:
            return response.status, response.headers, response.read()
    finally:
        connection.close()


def _raw_response(port, data, *, end_input=False):
    with socket.create_connection((_LOOPBACK, port), timeout=3) as connection:
        connection.sendall(data)
        if end_input:
            connection.shutdown(socket.SHUT_WR)
        with HTTPResponse(connection) as response:
            response.begin()
            return response.status, response.headers, response.read()


def _raw_post(port, raw):
    return _raw_response(port, b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n" + raw)


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "127.0.0.2", ""])
def test_non_loopback_requires_client_key(registry, host):
    cfg = ProxyConfig("llama_cpp", "http://127.0.0.1:1", registry, api_key="upstream-key")
    with pytest.raises(ValueError, match="client_api_key"):
        create_proxy_server(host, 0, cfg)


def test_non_loopback_accepts_configured_client_key(registry):
    cfg = ProxyConfig("llama_cpp", "http://127.0.0.1:1", registry, client_api_key="client-key")
    with create_proxy_server("0.0.0.0", 0, cfg) as server:
        assert server.server_address[0] == "0.0.0.0"


@pytest.mark.parametrize(("method", "path", "body"), [("GET", _MODELS, None), ("POST", _CHAT, b"{}")])
def test_bearer_authentication_and_key_separation(network, method, path, body):
    upstream, proxy = network
    upstream_port, hits = upstream()
    port = proxy(upstream_port, client_api_key="client-key", api_key="upstream-key")

    for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": "Basic client-key"},
                    {"Authorization": "Bearer clïent-key"}):
        status, response_headers, _ = _request(port, method, path, body=body, headers=headers)
        assert status == 401
        assert response_headers["WWW-Authenticate"] == "Bearer"
    assert hits == []

    assert _request(port, method, path, body=body, headers={"Authorization": "bearer client-key"})[0] == 200
    assert hits == [(path, "Bearer upstream-key", body or b"")]
    assert _request(port, "GET", "/health")[0] == 200


@pytest.mark.parametrize(("framing", "status"), [
    (b"Content-Length: -1\r\n", 400),
    (b"Content-Length: abc\r\n", 400),
    (b"Content-Length: 2\r\nContent-Length: 2\r\n", 400),
    (b"Transfer-Encoding: chunked\r\nContent-Length: 2\r\n", 400),
    (b"Content-Length: 9\r\n", 413),
    pytest.param(b"Content-Length: " + b"9" * 4500 + b"\r\n", 413, id="huge-content-length"),
])
def test_rejects_invalid_or_oversized_body_headers_before_continue(network, framing, status):
    upstream, proxy = network
    upstream_port, hits = upstream()
    port = proxy(upstream_port, max_request_bytes=8)

    actual, headers, _ = _raw_post(port, framing + b"Expect: 100-continue\r\n\r\n")
    assert actual == status
    assert headers["Connection"] == "close"
    assert hits == []


def test_accepts_fixed_length_body_at_limit(network):
    upstream, proxy = network
    upstream_port, hits = upstream()
    port = proxy(upstream_port, max_request_bytes=2)

    assert _request(port, "POST", _CHAT, body=b"{}")[0] == 200
    assert hits == [(_CHAT, None, b"{}")]


@pytest.mark.parametrize("chunks", [b"9\r\n", b"4\r\n1234\r\n5\r\n56789\r\n0\r\n\r\n"])
def test_rejects_oversized_chunked_bodies_before_upstream(network, chunks):
    upstream, proxy = network
    upstream_port, hits = upstream()
    port = proxy(upstream_port, max_request_bytes=8)

    assert _raw_post(port, b"Transfer-Encoding: chunked\r\n\r\n" + chunks)[0] == 413
    assert hits == []


def test_accepts_chunked_body_at_limit_with_trailer(network):
    upstream, proxy = network
    upstream_port, hits = upstream()
    port = proxy(upstream_port, max_request_bytes=2)

    chunks = b"1\r\n{\r\n1\r\n}\r\n0\r\nX-Trace: example\r\n\r\n"
    assert _raw_post(port, b"Transfer-Encoding: chunked\r\n\r\n" + chunks)[0] == 200
    assert hits == [(_CHAT, None, b"{}")]


def test_rejects_truncated_body_before_upstream(network):
    upstream, proxy = network
    upstream_port, hits = upstream()
    port = proxy(upstream_port)

    raw = b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 3\r\n\r\n{}"
    assert _raw_response(port, raw, end_input=True)[0] == 400
    assert hits == []


@pytest.mark.parametrize("partial", [b"GET /v1", b"GET /v1/models HTTP/1.1\r\nHost: ",
                                      b"POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 5\r\n\r\n{"])
def test_client_read_timeout(network, partial):
    upstream, proxy = network
    upstream_port, hits = upstream()
    port = proxy(upstream_port, request_timeout_s=0.2)

    assert _raw_response(port, partial)[0] == 408
    assert hits == []


def test_concurrency_limit_rejects_saturated_and_recovers(network):
    upstream, proxy = network
    entered = threading.Event()
    release = threading.Event()

    def hold_first_request(_handler):
        entered.set()
        return (200 if release.wait(timeout=3) else 504), {}

    upstream_port, hits = upstream(hold_first_request)
    port = proxy(upstream_port, max_concurrent_requests=1)
    with ThreadPoolExecutor(max_workers=1) as executor:
        first = executor.submit(_request, port, "GET", _MODELS)
        try:
            assert entered.wait(timeout=3)
            assert _request(port, "GET", _MODELS)[0] == 503
            assert hits == [(_MODELS, None, b"")]
        finally:
            release.set()
        assert first.result(timeout=3)[0] == 200

    deadline = time.monotonic() + 3
    status = _request(port, "GET", _MODELS)[0]
    while status == 503 and time.monotonic() < deadline:
        time.sleep(0.01)
        status = _request(port, "GET", _MODELS)[0]
    assert status == 200
    assert hits == [(_MODELS, None, b"")] * 2


@pytest.mark.parametrize("redirect_status", [302, 307])
@pytest.mark.parametrize(("method", "path", "body"), [("GET", _MODELS, None), ("POST", _CHAT, b"{}")])
def test_cross_host_redirect_does_not_forward_upstream_key(network, redirect_status, method, path, body):
    upstream, proxy = network
    destination_port, destination_hits = upstream()
    target = f"http://localhost:{destination_port}/destination"
    upstream_port, upstream_hits = upstream(lambda _: (redirect_status, {"Location": target}))
    port = proxy(upstream_port, api_key="upstream-key")

    status, headers, response = _request(port, method, path, body=body)
    assert status == 502
    assert "Location" not in headers
    assert json.loads(response)["error"]["message"] == "upstream redirect blocked"
    assert upstream_hits == [(path, "Bearer upstream-key", body or b"")]
    assert destination_hits == []


def test_cross_port_redirect_is_blocked_without_upstream_key(network):
    upstream, proxy = network
    destination_port, destination_hits = upstream()
    target = f"http://{_LOOPBACK}:{destination_port}/destination"
    upstream_port, _ = upstream(lambda _: (302, {"Location": target}))
    port = proxy(upstream_port)

    assert _request(port, "GET", _MODELS)[0] == 502
    assert destination_hits == []


@pytest.mark.parametrize(("api_key", "expected_status"), [(None, 200), ("upstream-key", 502)])
def test_same_origin_redirect_only_allowed_without_upstream_key(network, api_key, expected_status):
    upstream, proxy = network

    def redirect(handler):
        return (302, {"Location": "/destination"}) if handler.path == _MODELS else (200, {})

    upstream_port, hits = upstream(redirect)
    port = proxy(upstream_port, api_key=api_key)

    assert _request(port, "GET", _MODELS)[0] == expected_status
    assert [path for path, _, _ in hits] == ([_MODELS, "/destination"] if api_key is None else [_MODELS])


@pytest.mark.parametrize("flag_key", [None, "flag-key"])
def test_cli_configures_security_options(registry, monkeypatch, flag_key):
    monkeypatch.setenv("LLM_LANG_OUTPUT_CLIENT_API_KEY", "env-key")
    monkeypatch.setattr(cli, "OperatorTableRegistry", lambda _: registry)

    class Server:
        def serve_forever(self):
            pass

        def server_close(self):
            pass

    def create_server(host, port, cfg):
        assert host == "0.0.0.0"
        assert cfg.client_api_key == (flag_key or "env-key")
        assert cfg.max_request_bytes == 1024
        assert cfg.request_timeout_s == 1.5
        assert cfg.max_concurrent_requests == 4
        return Server()

    monkeypatch.setattr(cli, "create_proxy_server", create_server)
    args = ["proxy", "--backend", "llama_cpp", "--upstream", "http://127.0.0.1:1", "--tables", "unused",
            "--host", "0.0.0.0", "--max-request-bytes", "1024", "--request-timeout-s", "1.5",
            "--max-concurrent-requests", "4"]
    if flag_key:
        args.extend(["--client-api-key", flag_key])
    assert cli.main(args) == 0
