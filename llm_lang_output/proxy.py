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
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
from .engine import VisibleStreamGuard, VisibleStreamViolation
from .manifest import OperatorTableRegistry
from .serving import RequestPolicyPlan, append_routing_telemetry, evaluate_language_drift, resolve_language_plan

_ALLOWED_GET_PATHS = frozenset(("/v1/models", "/health"))
_ALLOWED_POST_PATHS = frozenset(("/v1/chat/completions",))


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
    if plan.allow_thinking and think_open is not None and think_close is not None and think_open != think_close:
        fields["think_open_id"] = int(think_open)
        fields["think_close_id"] = int(think_close)
        fields["start_in_think"] = bool(cfg.start_in_think)
        fields["think_min_vis_reserve"] = max(0, int(cfg.think_min_vis_reserve))
        fields["think_allow_tool"] = bool(cfg.think_allow_tool)
        fields["think_allow_eos"] = bool(cfg.think_allow_eos)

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
    if not isinstance(messages, list):
        raise ValueError("messages must be an array")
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
    )
    if plan.mode == "sealed" and bool(body.get("stream")):
        raise ValueError("sealed mode does not support streaming responses (buffering required)")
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


def create_proxy_server(host: str, port: int, cfg: ProxyConfig) -> ThreadingHTTPServer:
    upstream_base = cfg.upstream_url.rstrip("/")

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any], headers: dict[str, str] | None = None) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            route = _normalize_route(self.path)
            if route not in _ALLOWED_GET_PATHS:
                self._send_json(404, {"error": {"message": f"route not allowed: {self.path}"}})
                return
            req = urllib.request.Request(upstream_base + route, method="GET")
            if cfg.api_key:
                req.add_header("Authorization", f"Bearer {cfg.api_key}")
            try:
                with urllib.request.urlopen(req, timeout=30) as resp:
                    data = resp.read()
                    self.send_response(resp.status)
                    self.send_header("Content-Type", resp.headers.get("Content-Type", "application/json"))
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
            except urllib.error.HTTPError as e:
                err_data = e.read()
                self.send_response(e.code)
                self.send_header("Content-Length", str(len(err_data)))
                self.end_headers()
                self.wfile.write(err_data)

        def do_POST(self) -> None:
            route = _normalize_route(self.path)
            if route not in _ALLOWED_POST_PATHS:
                self._send_json(404, {"error": {"message": f"route not allowed: {self.path}"}})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_in = self.rfile.read(length)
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
                req.add_header("Authorization", f"Bearer {cfg.api_key}")

            try:
                resp = urllib.request.urlopen(req, timeout=300)
            except urllib.error.HTTPError as e:
                err_raw = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
                self.send_header("X-Lang-Policy", plan.header_value)
                self.send_header("Content-Length", str(len(err_raw)))
                self.end_headers()
                self.wfile.write(err_raw)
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

    return ThreadingHTTPServer((host, port), Handler)
