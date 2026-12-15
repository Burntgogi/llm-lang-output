"""Fail-closed OpenAI-compatible HTTP routing proxy for llama-server, vLLM V1, and SGLang.

Owns:
- Strict public route allowlist (GET /v1/models, /health; POST /v1/chat/completions)
- Script Lattice (Invariant U) routing via `serving.resolve_language_plan` (with `tools_present`)
- Operator manifest/profile registry enforcement (deep-copies & strips untrusted client privilege fields)
- Per-choice multi-line SSE event framing & non-streaming `VisibleStreamGuard` + `sealed` drift verification
- Privacy-safe JSONL telemetry (zero prompt text)
- Engine-specific backend injection (`llama_cpp`, `vllm`, `sglang`)
"""
from __future__ import annotations
import copy
from dataclasses import dataclass
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
import socket
import threading
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
from .engine import VisibleStreamGuard, VisibleStreamViolation
from .manifest import OperatorTableRegistry
from .serving import RequestPolicyPlan, append_routing_telemetry, evaluate_language_drift, resolve_language_plan
from .ucd import reference_allowed_bytes

_ALLOWED_GET_PATHS = frozenset(("/v1/models", "/health"))
_ALLOWED_POST_PATHS = frozenset(("/v1/chat/completions",))
_REDIRECT_STATUSES = frozenset((301, 302, 303, 307, 308))


@dataclass(frozen=True)
class ProxyConfig:
    backend: str                     # "llama_cpp" | "vllm" | "sglang"
    upstream_url: str                # e.g. "http://127.0.0.1:18090"
    registry: OperatorTableRegistry
    default_profile: str | None = None
    mthr_delta: float = 2.0
    mthr_margin: float = 0.5
    telemetry_log: Path | None = None
    sglang_processor_str: str | None = None
    api_key: str | None = None
    think_open_id: int | None = None
    think_close_id: int | None = None
    start_in_think: bool = False
    think_min_vis_reserve: int = 0
    think_allow_tool: bool = False
    think_allow_eos: bool = False
    client_api_key: str | None = None
    max_request_bytes: int = 2 * 1024 * 1024
    request_timeout_s: float = 30.0
    max_concurrent_requests: int = 32
    image_input_certified: bool = False


def _normalize_route(raw_path: str) -> str | None:
    parsed = urllib.parse.urlsplit(raw_path)
    path = parsed.path or "/"
    if ".." in path.split("/") or "//" in path:
        return None
    return path.rstrip("/") or "/"


def _resolve_budget(body: dict[str, Any]) -> int:
    for key in ("max_completion_tokens", "max_tokens", "n_predict"):
        val = body.get(key)
        if val is not None:
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"invalid {key}: must be non-negative integer")
            return val
    return 4096


def _strip_untrusted_backend_fields(body: dict[str, Any]) -> None:
    """Never allow untrusted clients to smuggle custom processors or privileged token allowlists."""
    for key in ("lang_policy", "custom_logit_processor", "custom_params"):
        body.pop(key, None)
    eb = body.get("extra_body")
    if isinstance(eb, dict):
        for key in ("lang_policy", "custom_logit_processor", "custom_params"):
            eb.pop(key, None)
    xargs = body.get("vllm_xargs")
    if isinstance(xargs, dict):
        for key in list(xargs.keys()):
            if str(key).startswith("lang_policy_"):
                xargs.pop(key, None)


def inject_backend_policy(
    body: dict[str, Any],
    plan: RequestPolicyPlan,
    cfg: ProxyConfig,
) -> dict[str, Any]:
    """Return a clean deep copy of the OpenAI request body with engine-specific policy parameters injected."""
    out = copy.deepcopy(body)
    _strip_untrusted_backend_fields(out)
    out.pop("language_policy", None)
    if plan.mode == "off" or not plan.profile:
        return out

    mthr = cfg.mthr_delta if plan.use_mthr else 0.0
    manifest = cfg.registry.manifest
    has_tools = bool(out.get("tools"))
    tool_open = manifest.tool_open_id if has_tools else None
    tool_close = manifest.tool_close_id if has_tools else None
    think_open = cfg.think_open_id if cfg.think_open_id is not None else manifest.think_open_id
    think_close = cfg.think_close_id if cfg.think_close_id is not None else manifest.think_close_id
    max_tokens = _resolve_budget(out)

    fields: dict[str, Any] = {
        "profile": plan.profile,
        "mthr_delta": mthr,
        "mthr_margin": cfg.mthr_margin,
        "max_tokens": max_tokens,
    }
    if tool_open is not None and tool_close is not None:
        fields["tool_open_id"] = int(tool_open)
        fields["tool_close_id"] = int(tool_close)
        if plan.tool_policy == "ascii_plus_target":
            fields["tool_protect_body"] = True
    if plan.allow_thinking and think_open is not None and think_close is not None and think_open != think_close:
        if cfg.think_min_vis_reserve != 0 or cfg.think_allow_tool or cfg.think_allow_eos:
            raise ValueError("retired think options (min_vis_reserve/allow_tool/allow_eos) are unsupported in v0.1")
        fields["think_open_id"] = int(think_open)
        fields["think_close_id"] = int(think_close)
        fields["start_in_think"] = bool(cfg.start_in_think)

    if cfg.backend == "llama_cpp":
        out["lang_policy"] = fields
    elif cfg.backend == "vllm":
        xargs = dict(out.get("vllm_xargs") or {})
        for k, v in fields.items():
            xargs[f"lang_policy_{k}"] = v
        out["vllm_xargs"] = xargs
    elif cfg.backend == "sglang":
        if not cfg.sglang_processor_str:
            raise ValueError("sglang backend requires serialized sglang_processor_str")
        out["custom_logit_processor"] = cfg.sglang_processor_str
        out["custom_params"] = {f"lang_policy_{k}": v for k, v in fields.items()}
    else:
        raise ValueError(f"Unknown backend: {cfg.backend!r}")
    return out


def prepare_request(body: dict[str, Any], cfg: ProxyConfig) -> tuple[RequestPolicyPlan, dict[str, Any]]:
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    if cfg.backend == "sglang" and not cfg.sglang_processor_str:
        raise ValueError("sglang backend requires serialized sglang_processor_str")
    messages = body.get("messages") or []
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("messages must be an array of objects")
    tools = body.get("tools") or []
    tools_present = bool(tools)
    plan = resolve_language_plan(
        dict(body),
        messages,
        operator_enabled=True,
        engine_certified=True,
        tools_present=tools_present,
        default_profile=cfg.default_profile,
        available_profiles=cfg.registry.available_profiles,
        image_input_certified=cfg.image_input_certified,
    )
    if plan.mode == "sealed" and bool(body.get("stream")):
        raise ValueError("sealed mode does not support streaming responses (buffering required)")
    if plan.mode == "sealed" and plan.profile and plan.preserve_literals:
        for lit in plan.preserve_literals:
            if not reference_allowed_bytes(lit.encode("utf-8"), plan.profile):
                raise ValueError(
                    f"sealed preserve literal {lit!r} contains characters forbidden by profile {plan.profile!r} "
                    "and cannot be generated without exact-span decoder support"
                )
    if plan.mode != "off" and plan.profile and plan.profile not in cfg.registry.available_profiles:
        if plan.mode in ("strict", "sealed"):
            raise ValueError(f"Requested profile {plan.profile!r} not compiled in registry")
        plan = RequestPolicyPlan("off", None, None, (), None, True, "profile-unavailable", "off/unavailable")
    forwarded = inject_backend_policy(body, plan, cfg)
    if cfg.telemetry_log is not None:
        append_routing_telemetry(
            plan,
            tools_present=tools_present,
            n_tools=len(tools) if isinstance(tools, list) else 0,
            n_messages=len(messages),
            log_path=str(cfg.telemetry_log),
        )
    return plan, forwarded


def _make_choice_guard(plan: RequestPolicyPlan) -> VisibleStreamGuard:
    assert plan.profile is not None
    return VisibleStreamGuard(
        plan.profile,
        allowed_literals=plan.preserve_literals,
        literal_max_occurrences=tuple(32 for _ in plan.preserve_literals) if plan.preserve_literals else None,
    )


def _extract_visible_text_strict(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("text", "output_text") and isinstance(item.get("text"), str):
                parts.append(item["text"])
            else:
                raise VisibleStreamViolation(f"unsupported visible content part: {type(item).__name__}")
        return "".join(parts)
    raise VisibleStreamViolation(f"unsupported visible content type: {type(content).__name__}")


def validate_nonstream_response(payload: dict[str, Any], plan: RequestPolicyPlan) -> dict[str, Any]:
    """Validate visible text per choice on non-streaming OpenAI chat completion response."""
    if plan.mode == "off" or not plan.profile:
        return payload
    choices = payload.get("choices")
    if not isinstance(choices, list):
        raise VisibleStreamViolation("missing choices array in protected response")
    for choice in choices:
        if not isinstance(choice, dict):
            raise VisibleStreamViolation("malformed choice object")
        msg = choice.get("message")
        if not isinstance(msg, dict):
            raise VisibleStreamViolation("missing message object in choice")
        text = _extract_visible_text_strict(msg.get("content"))
        guard = _make_choice_guard(plan)
        if text:
            guard.feed_typed_visible(text)
            guard.finish_typed_visible()
        if plan.mode == "sealed" and plan.target_language:
            if not guard.emitted_visible.strip():
                raise VisibleStreamViolation("sealed response has empty visible text")
            rem_vis = guard.emitted_visible
            for lit in sorted(plan.preserve_literals, key=len, reverse=True):
                if lit not in rem_vis:
                    raise VisibleStreamViolation(f"sealed preserve literal missing: {lit!r}")
                rem_vis = rem_vis.replace(lit, "\x00", 1)
            verdict = evaluate_language_drift(
                guard.emitted_visible, plan.target_language, protected_literals=plan.preserve_literals,
            )
            if not verdict.passed:
                raise VisibleStreamViolation(f"sealed drift check failed: status={verdict.status}")
    return payload


def _iter_sse_events(stream: Any):
    """Frame complete SSE events per WHATWG EventSource spec (handles LF/CRLF and multi-line data:)."""
    data_lines: list[str] = []
    other_lines: list[bytes] = []
    for raw_line in stream:
        stripped = raw_line.rstrip(b"\r\n")
        if stripped == b"":
            if data_lines or other_lines:
                yield other_lines, "\n".join(data_lines) if data_lines else None
                data_lines.clear()
                other_lines.clear()
            continue
        if stripped.startswith(b"data:"):
            val = stripped[5:]
            if val.startswith(b" "):
                val = val[1:]
            try:
                data_lines.append(val.decode("utf-8", errors="strict"))
            except UnicodeDecodeError as e:
                raise VisibleStreamViolation(f"invalid UTF-8 in SSE data line: {e}") from e
        else:
            other_lines.append(raw_line)
    if data_lines or other_lines:
        yield other_lines, "\n".join(data_lines) if data_lines else None


class _UpstreamRedirectHandler(urllib.request.HTTPRedirectHandler):
    def __init__(self, authenticated: bool) -> None:
        self.authenticated = authenticated

    @staticmethod
    def _origin(url: str) -> tuple[str, str | None, int | None]:
        parsed = urllib.parse.urlsplit(url)
        default_port = {"http": 80, "https": 443}.get(parsed.scheme)
        port = parsed.port
        return parsed.scheme, parsed.hostname, port if port is not None else default_port

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if self.authenticated:
            return None
        try:
            same_origin = self._origin(req.full_url) == self._origin(newurl)
        except ValueError:
            return None
        if not same_origin:
            return None
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _RequestBodyError(ValueError):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def create_proxy_server(host: str, port: int, cfg: ProxyConfig) -> ThreadingHTTPServer:
    client_key = cfg.client_api_key.encode("utf-8") if cfg.client_api_key else b""
    if host not in ("127.0.0.1", "localhost", "::1") and not client_key:
        raise ValueError("client_api_key is required for a non-loopback bind")
    if cfg.max_request_bytes <= 0 or cfg.max_concurrent_requests <= 0:
        raise ValueError("max_request_bytes and max_concurrent_requests must be positive")
    if not math.isfinite(cfg.request_timeout_s) or cfg.request_timeout_s <= 0:
        raise ValueError("request_timeout_s must be positive and finite")

    upstream_base = cfg.upstream_url.rstrip("/")
    opener = urllib.request.build_opener(_UpstreamRedirectHandler(bool(cfg.api_key)))
    slots = threading.BoundedSemaphore(cfg.max_concurrent_requests)

    class ProxyServer(ThreadingHTTPServer):
        address_family = socket.AF_INET6 if ":" in host else socket.AF_INET

        def process_request(self, request, client_address) -> None:
            # Reserve capacity before spawning a worker, including while it reads headers.
            if not slots.acquire(blocking=False):
                try:
                    request.setblocking(False)
                    request.sendall(
                        b"HTTP/1.1 503 Service Unavailable\r\n"
                        b"Connection: close\r\nContent-Length: 0\r\n\r\n"
                    )
                except OSError:
                    pass
                finally:
                    self.shutdown_request(request)
                return
            try:
                super().process_request(request, client_address)
            except BaseException:
                slots.release()
                raise

        def process_request_thread(self, request, client_address) -> None:
            try:
                super().process_request_thread(request, client_address)
            finally:
                slots.release()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self) -> None:
            super().setup()
            self.connection.settimeout(cfg.request_timeout_s)

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def handle_one_request(self) -> None:
            self.requestline = ""
            self.request_version = self.default_request_version
            self.command = None
            try:
                self.raw_requestline = self.rfile.readline(65537)
                if len(self.raw_requestline) > 65536:
                    self.request_version = "HTTP/1.0"
                    self.send_error(414)
                    return
                if not self.raw_requestline:
                    self.close_connection = True
                    return
                if not self.parse_request():
                    return
            except TimeoutError:
                if self.request_version == self.default_request_version:
                    self.request_version = "HTTP/1.0"
                self._reject(408, "request timed out")
                return

            method = getattr(self, "do_" + self.command, None)
            if method is None:
                self.send_error(501, "Unsupported method (%r)" % self.command)
                return
            try:
                method()
                self.wfile.flush()
            except TimeoutError:
                self.close_connection = True

        def handle_expect_100(self) -> bool:
            # Defer the interim response until authentication and framing checks pass.
            return True

        def _send_json(self, code: int, obj: dict[str, Any], headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def _reject(self, code: int, message: str, headers: dict[str, str] | None = None) -> None:
            self.close_connection = True
            self._send_json(code, {"error": {"message": message}}, {"Connection": "close", **(headers or {})})

        def _read_exact(self, length: int) -> bytes:
            data = self.rfile.read(length)
            if len(data) != length:
                raise _RequestBodyError(400, "incomplete request body")
            return data

        def _read_chunked_body(self) -> bytes:
            body = bytearray()
            while True:
                line = self.rfile.readline(8192)
                size = line[:-2].split(b";", 1)[0]
                if not line.endswith(b"\r\n") or not re.fullmatch(rb"[0-9a-fA-F]+", size):
                    raise _RequestBodyError(400, "invalid chunk size")
                length = int(size, 16)
                if length > cfg.max_request_bytes - len(body):
                    raise _RequestBodyError(413, "request body too large")
                if length == 0:
                    break
                body.extend(self._read_exact(length))
                if self._read_exact(2) != b"\r\n":
                    raise _RequestBodyError(400, "invalid chunk terminator")

            # Consume the trailers within a fixed budget before reusing the connection.
            remaining = 8192
            while remaining:
                line = self.rfile.readline(remaining)
                if line == b"\r\n":
                    return bytes(body)
                if not line.endswith(b"\r\n") or b":" not in line:
                    break
                remaining -= len(line)
            raise _RequestBodyError(400, "invalid chunk trailers")

        def _read_body(self) -> bytes:
            encodings = self.headers.get_all("Transfer-Encoding", [])
            lengths = self.headers.get_all("Content-Length", [])
            length = 0
            if encodings:
                if lengths or len(encodings) != 1 or encodings[0].strip().lower() != "chunked":
                    raise _RequestBodyError(400, "invalid request transfer encoding")
                if self.request_version < "HTTP/1.1":
                    raise _RequestBodyError(400, "chunked requests require HTTP/1.1")
            elif lengths:
                value = lengths[0].strip(" \t")
                if len(lengths) != 1 or not re.fullmatch(r"[0-9]+", value):
                    raise _RequestBodyError(400, "invalid Content-Length")
                value = value.lstrip("0") or "0"
                # Bound the integer conversion as well as the subsequent read.
                if len(value) > len(str(cfg.max_request_bytes)):
                    raise _RequestBodyError(413, "request body too large")
                length = int(value)
                if length > cfg.max_request_bytes:
                    raise _RequestBodyError(413, "request body too large")

            if self.request_version >= "HTTP/1.1" and self.headers.get("Expect", "").lower() == "100-continue":
                super().handle_expect_100()
            if encodings:
                return self._read_chunked_body()
            return self._read_exact(length)

        def _admit(self, allowed_routes: frozenset[str]) -> tuple[str, bytes] | None:
            route = _normalize_route(self.path)
            if route is None or route not in allowed_routes:
                self._reject(404, f"route not allowed: {self.path}")
                return None
            if client_key and route != "/health":
                headers = self.headers.get_all("Authorization", [])
                scheme, _, token = headers[0].partition(" ") if len(headers) == 1 else ("", "", "")
                if scheme.lower() != "bearer" or not hmac.compare_digest(token.strip(" \t").encode("utf-8"), client_key):
                    self._reject(401, "invalid or missing bearer token", {"WWW-Authenticate": "Bearer"})
                    return None
            try:
                return route, self._read_body()
            except _RequestBodyError as e:
                self._reject(e.status, str(e))
            except TimeoutError:
                self._reject(408, "request timed out")
            return None

        def _send_upstream_error(self, error: urllib.error.HTTPError, headers: dict[str, str]) -> None:
            with error:
                if error.code in _REDIRECT_STATUSES:
                    self._send_json(502, {"error": {"message": "upstream redirect blocked"}}, headers)
                    return
                data = error.read()
                self.send_response(error.code)
                self.send_header("Content-Type", error.headers.get("Content-Type", "application/json"))
                self.send_header("Content-Length", str(len(data)))
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                self.wfile.write(data)

        def do_GET(self) -> None:
            request = self._admit(_ALLOWED_GET_PATHS)
            if request is None:
                return
            route, _ = request
            req = urllib.request.Request(upstream_base + route, method="GET")
            if cfg.api_key:
                req.add_unredirected_header("Authorization", f"Bearer {cfg.api_key}")
            try:
                with opener.open(req, timeout=30) as resp:
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except urllib.error.HTTPError as e:
                self._send_upstream_error(e, {})

        def do_POST(self) -> None:
            request = self._admit(_ALLOWED_POST_PATHS)
            if request is None:
                return
            route, raw_in = request
            try:
                body = json.loads(raw_in.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"invalid JSON: {e}"}})
                return

            try:
                plan, forwarded = prepare_request(body, cfg)
            except ValueError as e:
                self._send_json(400, {"error": {"message": str(e)}}, {"X-Lang-Policy": "error/admission"})
                return

            stream = bool(forwarded.get("stream"))
            req = urllib.request.Request(
                upstream_base + route,
                data=json.dumps(forwarded, ensure_ascii=False).encode("utf-8"),
                method="POST",
                headers={"Content-Type": "application/json"},
            )
            if cfg.api_key:
                req.add_unredirected_header("Authorization", f"Bearer {cfg.api_key}")

            try:
                resp = opener.open(req, timeout=300)
            except urllib.error.HTTPError as e:
                self._send_upstream_error(e, {"X-Lang-Policy": plan.header_value})
                return

            with resp:
                if not stream:
                    raw_out = resp.read()
                    try:
                        parsed = json.loads(raw_out.decode("utf-8"))
                        validate_nonstream_response(parsed, plan)
                    except (VisibleStreamViolation, UnicodeDecodeError, json.JSONDecodeError) as e:
                        self._send_json(502, {"error": {"message": f"VisibleStreamViolation: {e}"}}, {"X-Lang-Policy": plan.header_value})
                        return
                    self.send_response(resp.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("X-Lang-Policy", plan.header_value)
                    self.send_header("Content-Length", str(len(raw_out)))
                    self.end_headers()
                    self.wfile.write(raw_out)
                    return

                protected = (plan.mode != "off" and bool(plan.profile))
                guards: dict[int, VisibleStreamGuard] = {}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Lang-Policy", plan.header_value)
                self.end_headers()

                def emit_error(msg: str) -> None:
                    err_ev = {"error": {"message": f"VisibleStreamViolation: {msg}"}}
                    self.wfile.write(f"data: {json.dumps(err_ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()

                def flush_choice(cidx: int) -> None:
                    g = guards.get(cidx)
                    if g is None:
                        return
                    tail = g.finish_typed_visible()
                    if tail:
                        flush_ev = {"choices": [{"index": cidx, "delta": {"content": tail}}]}
                        self.wfile.write(f"data: {json.dumps(flush_ev, ensure_ascii=False)}\n\n".encode("utf-8"))

                saw_done = False
                try:
                    for other_lines, payload_s in _iter_sse_events(resp):
                        if payload_s is None:
                            for ol in other_lines:
                                self.wfile.write(ol)
                            self.wfile.write(b"\n")
                            self.wfile.flush()
                            continue
                        if payload_s == "[DONE]":
                            saw_done = True
                            if protected:
                                for cidx in sorted(guards):
                                    flush_choice(cidx)
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                            break
                        if not protected:
                            for ol in other_lines:
                                self.wfile.write(ol)
                            self.wfile.write(f"data: {payload_s}\n\n".encode("utf-8"))
                            self.wfile.flush()
                            continue
                        try:
                            ev = json.loads(payload_s)
                        except json.JSONDecodeError as e:
                            raise VisibleStreamViolation(f"malformed JSON in protected SSE event: {e}") from e
                        if not isinstance(ev, dict):
                            raise VisibleStreamViolation("protected SSE event is not a JSON object")
                        choices = ev.get("choices")
                        if choices is not None:
                            if not isinstance(choices, list):
                                raise VisibleStreamViolation("protected SSE choices is not a list")
                            for ch in choices:
                                if not isinstance(ch, dict):
                                    raise VisibleStreamViolation("malformed choice in SSE event")
                                cidx = int(ch.get("index", 0))
                                delta = ch.get("delta")
                                if delta is not None:
                                    if not isinstance(delta, dict):
                                        raise VisibleStreamViolation("malformed delta in SSE event")
                                    if "content" in delta and delta["content"] is not None:
                                        text = _extract_visible_text_strict(delta["content"])
                                        g = guards.setdefault(cidx, _make_choice_guard(plan))
                                        delta["content"] = g.feed_typed_visible(text) if text else ""
                                if ch.get("finish_reason") is not None and cidx in guards:
                                    tail = guards[cidx].finish_typed_visible()
                                    if tail:
                                        if not isinstance(delta, dict):
                                            delta = {}
                                            ch["delta"] = delta
                                        delta["content"] = (delta.get("content") or "") + tail
                        self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    if protected and not saw_done:
                        for cidx in sorted(guards):
                            flush_choice(cidx)
                        self.wfile.flush()
                except VisibleStreamViolation as e:
                    emit_error(str(e))

    return ProxyServer((host, port), Handler)
