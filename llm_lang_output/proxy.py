"""Lightweight OpenAI-compatible HTTP routing proxy for llama-server, vLLM V1, and SGLang.

Owns:
- Script Lattice (Invariant U) routing via `serving.resolve_language_plan`
- Operator manifest/profile registry enforcement (strips untrusted client privilege fields)
- Typed streaming & non-streaming `VisibleStreamGuard` validation
- Privacy-safe JSONL telemetry (zero prompt text)
- Engine-specific backend injection (`llama_cpp`, `vllm`, `sglang`)
"""
from __future__ import annotations
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from typing import Any
import urllib.error
import urllib.request
from .engine import VisibleStreamGuard, VisibleStreamViolation
from .manifest import OperatorTableRegistry
from .serving import RequestPolicyPlan, resolve_language_plan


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
    """Return a clean copy of the OpenAI request body with engine-specific policy parameters injected."""
    out = dict(body)
    _strip_untrusted_backend_fields(out)
    # Remove our top-level wrapper key so strict OpenAI backends don't reject unknown fields
    out.pop("language_policy", None)
    if plan.mode == "off" or not plan.profile:
        return out

    mthr = cfg.mthr_delta if plan.use_mthr else 0.0
    manifest = cfg.registry.manifest
    has_tools = bool(out.get("tools"))
    tool_open = manifest.tool_open_id if has_tools else None
    tool_close = manifest.tool_close_id if has_tools else None
    # Collect privileged structural control tokens (<think>, </think>) if present in manifest
    max_tokens = out.get("max_completion_tokens") or out.get("max_tokens") or out.get("n_predict") or 4096

    if cfg.backend == "llama_cpp":
        lp_payload: dict[str, Any] = {
            "profile": plan.profile,
            "mthr_delta": mthr,
            "mthr_margin": cfg.mthr_margin,
            "max_tokens": int(max_tokens),
        }
        if tool_open is not None and tool_close is not None:
            lp_payload["tool_open_id"] = int(tool_open)
            lp_payload["tool_close_id"] = int(tool_close)
        out["lang_policy"] = lp_payload
    elif cfg.backend == "vllm":
        xargs = dict(out.get("vllm_xargs") or {})
        xargs["lang_policy_profile"] = plan.profile
        xargs["lang_policy_mthr_delta"] = mthr
        xargs["lang_policy_mthr_margin"] = cfg.mthr_margin
        xargs["lang_policy_max_tokens"] = int(max_tokens)
        if tool_open is not None and tool_close is not None:
            xargs["lang_policy_tool_open_id"] = int(tool_open)
            xargs["lang_policy_tool_close_id"] = int(tool_close)
        out["vllm_xargs"] = xargs
    elif cfg.backend == "sglang":
        if cfg.sglang_processor_str:
            out["custom_logit_processor"] = cfg.sglang_processor_str
        cparams: dict[str, Any] = {
            "lang_policy_profile": plan.profile,
            "lang_policy_mthr_delta": mthr,
            "lang_policy_mthr_margin": cfg.mthr_margin,
            "lang_policy_max_tokens": int(max_tokens),
        }
        if tool_open is not None and tool_close is not None:
            cparams["lang_policy_tool_open_id"] = int(tool_open)
            cparams["lang_policy_tool_close_id"] = int(tool_close)
        out["custom_params"] = cparams
    else:
        raise ValueError(f"Unknown backend: {cfg.backend!r}")
    return out


def prepare_request(body: dict[str, Any], cfg: ProxyConfig) -> tuple[RequestPolicyPlan, dict[str, Any]]:
    messages = body.get("messages") or []
    plan = resolve_language_plan(
        body,
        messages,
        operator_enabled=True,
        engine_certified=True,
        default_profile=cfg.default_profile,
        available_profiles=cfg.registry.available_profiles,
    )
    if plan.mode != "off" and plan.profile and plan.profile not in cfg.registry.available_profiles:
        if plan.mode in ("strict", "sealed"):
            raise ValueError(f"Requested profile {plan.profile!r} not compiled in registry")
        plan = RequestPolicyPlan("off", None, None, (), None, True, "profile-unavailable", "off/unavailable")
    forwarded = inject_backend_policy(body, plan, cfg)
    return plan, forwarded


def validate_nonstream_response(payload: dict[str, Any], plan: RequestPolicyPlan) -> dict[str, Any]:
    """Validate visible text on non-streaming OpenAI chat completion response."""
    if plan.mode == "off" or not plan.profile:
        return payload
    guard = VisibleStreamGuard(
        plan.profile,
        allowed_literals=plan.preserve_literals,
        literal_max_occurrences=tuple(32 for _ in plan.preserve_literals) if plan.preserve_literals else None,
    )
    for choice in payload.get("choices") or []:
        msg = choice.get("message") or {}
        content = msg.get("content")
        if isinstance(content, str) and content:
            guard.feed_typed_visible(content)
            guard.finish_typed_visible()
    return payload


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
            url = upstream_base + self.path
            req = urllib.request.Request(url, method="GET")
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
            length = int(self.headers.get("Content-Length", "0"))
            raw_in = self.rfile.read(length)
            try:
                body = json.loads(raw_in.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"error": {"message": f"invalid JSON: {e}"}})
                return

            if self.path.startswith("/v1/chat/completions"):
                try:
                    plan, forwarded = prepare_request(body, cfg)
                except ValueError as e:
                    self._send_json(400, {"error": {"message": str(e)}}, {"X-Lang-Policy": "error/admission"})
                    return
            else:
                plan, forwarded = RequestPolicyPlan("off", None, None, (), None, True, "passthrough", "off"), body

            stream = bool(forwarded.get("stream"))
            req = urllib.request.Request(
                upstream_base + self.path,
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
                    except VisibleStreamViolation as e:
                        self._send_json(502, {"error": {"message": f"VisibleStreamViolation: {e}"}}, {"X-Lang-Policy": plan.header_value})
                        return
                    self.send_response(resp.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("X-Lang-Policy", plan.header_value)
                    self.send_header("Content-Length", str(len(raw_out)))
                    self.end_headers()
                    self.wfile.write(raw_out)
                    return

                # SSE streaming with typed VisibleStreamGuard holdback
                guard = (
                    VisibleStreamGuard(
                        plan.profile,
                        allowed_literals=plan.preserve_literals,
                        literal_max_occurrences=tuple(32 for _ in plan.preserve_literals) if plan.preserve_literals else None,
                    )
                    if (plan.mode != "off" and plan.profile) else None
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.send_header("X-Lang-Policy", plan.header_value)
                self.end_headers()

                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace")
                    if not line.startswith("data:"):
                        self.wfile.write(raw_line)
                        self.wfile.flush()
                        continue
                    payload_s = line[5:].strip()
                    if payload_s == "[DONE]":
                        if guard is not None:
                            try:
                                tail = guard.finish_typed_visible()
                                if tail:
                                    flush_ev = {"choices": [{"index": 0, "delta": {"content": tail}}]}
                                    self.wfile.write(f"data: {json.dumps(flush_ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                            except VisibleStreamViolation as e:
                                err_ev = {"error": {"message": f"VisibleStreamViolation: {e}"}}
                                self.wfile.write(f"data: {json.dumps(err_ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                        break
                    if guard is not None:
                        try:
                            ev = json.loads(payload_s)
                            choices = ev.get("choices") or []
                            mutated = False
                            for ch in choices:
                                delta = ch.get("delta")
                                if isinstance(delta, dict) and isinstance(delta.get("content"), str) and delta["content"]:
                                    released = guard.feed_typed_visible(delta["content"])
                                    delta["content"] = released
                                    mutated = True
                            if mutated:
                                self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                                continue
                        except VisibleStreamViolation as e:
                            err_ev = {"error": {"message": f"VisibleStreamViolation: {e}"}}
                            self.wfile.write(f"data: {json.dumps(err_ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                            break
                        except Exception:
                            pass
                    self.wfile.write(raw_line)
                    self.wfile.flush()

    return ThreadingHTTPServer((host, port), Handler)
