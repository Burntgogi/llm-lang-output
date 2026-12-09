"""Tests for routing (Script Lattice, ko-cjk, preserve closure), VisibleStreamGuard, and OpenAI proxy."""
from __future__ import annotations
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import urllib.request
import pytest

from llm_lang_output import (
    OperatorTableRegistry,
    VisibleStreamGuard,
    VisibleStreamViolation,
    VocabPack,
    compile_profile_bundle,
    resolve_language_plan,
)
from llm_lang_output.proxy import ProxyConfig, create_proxy_server, prepare_request
from llm_lang_output.tokenizers import QualifiedVocab


def _mini_registry(tmp_path: Path) -> OperatorTableRegistry:
    toks = [b"<|im_end|>", b"<tool_call>", b"</tool_call>", b"ok", "안녕".encode(), "累计".encode()]
    vp = VocabPack.from_raw(toks, [3, 3, 3, 1, 1, 1], [0], {0: "<|im_end|>", 1: "<tool_call>", 2: "</tool_call>"})
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 1, 2, "0" * 64)
    compile_profile_bundle(qv, tmp_path, ("ko", "ko-cjk", "en"))
    return OperatorTableRegistry(tmp_path)


def test_routing_ko_cjk_and_preserve_closure():
    msgs_i18n = [
        {"role": "user", "content": "src/ja.json의 こんにちは 번역을 확인해줘"},
        {"role": "assistant", "content": "확인했습니다."},
        {"role": "user", "content": "이어서 수정해줘"},
    ]
    plan = resolve_language_plan({}, msgs_i18n, operator_enabled=True, engine_certified=True, available_profiles=frozenset(("ko", "ko-cjk")))
    assert plan.profile == "ko-cjk"
    assert plan.header_value == "strict;profile=ko-cjk;tier=open"
    assert plan.use_mthr is False

    # Explicit allow_structured=True must NOT heuristically extract Japanese dialogue quotes
    msgs_json = [{"role": "user", "content": '【KEEP1】 그대로 유지: {"src":"「ただ」"}'}]
    plan_json = resolve_language_plan(
        {"response_format": {"type": "json_object"}, "language_policy": {"mode": "strict", "target": "ko", "allow_structured": True}},
        msgs_json, operator_enabled=True, engine_certified=True, available_profiles=frozenset(("ko",)),
    )
    assert plan_json.profile == "ko"
    assert plan_json.preserve_literals == ()


def test_typed_visible_stream_guard_blocks_leak_and_holds_literal():
    g = VisibleStreamGuard("ko", allowed_literals=("東京",), literal_max_occurrences=(1,))
    assert g.feed_typed_visible("결과: 東") == "결과: "
    assert g.feed_typed_visible("京 완료") == "東京 완료"
    assert g.finish_typed_visible() == ""
    with pytest.raises(VisibleStreamViolation):
        g.feed_typed_visible("東京")  # 2nd occurrence exceeds quota=1!


def test_proxy_strips_untrusted_client_fields_and_guards_sse(tmp_path: Path):
    reg = _mini_registry(tmp_path)
    cfg = ProxyConfig(backend="llama_cpp", upstream_url="http://127.0.0.1:1", registry=reg)

    # Client tries to smuggle privileged lang_policy / custom_logit_processor
    plan, fwd = prepare_request({
        "model": "test",
        "messages": [{"role": "user", "content": "한국어로 답해줘"}],
        "tools": [{"type": "function", "function": {"name": "edit_file"}}],
        "lang_policy": {"profile": "en", "extra_allow": [5]},
        "custom_logit_processor": "evil_dill_payload",
    }, cfg)
    assert plan.profile == "ko"
    assert "custom_logit_processor" not in fwd
    assert fwd["lang_policy"]["profile"] == "ko"
    assert fwd["lang_policy"]["tool_open_id"] == 1
    assert fwd["lang_policy"]["tool_close_id"] == 2

    # End-to-end streaming SSE proxy test with mock upstream
    class MockUpstream(BaseHTTPRequestHandler):
        def log_message(self, *a): return
        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.loads(raw)
            assert body["lang_policy"]["profile"] == "ko"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in ("안녕", "하세요"):
                ev = {"choices": [{"index": 0, "delta": {"content": chunk}}]}
                self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")

    up = ThreadingHTTPServer(("127.0.0.1", 0), MockUpstream)
    up_port = up.server_address[1]
    t_up = threading.Thread(target=up.serve_forever, daemon=True)
    t_up.start()
    prx = create_proxy_server("127.0.0.1", 0, ProxyConfig(backend="llama_cpp", upstream_url=f"http://127.0.0.1:{up_port}", registry=reg))
    prx_port = prx.server_address[1]
    t_prx = threading.Thread(target=prx.serve_forever, daemon=True)
    t_prx.start()
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{prx_port}/v1/chat/completions",
            data=json.dumps({"model": "m", "stream": True, "messages": [{"role": "user", "content": "안녕"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            assert resp.headers.get("X-Lang-Policy") == "strict;profile=ko"
            body_text = resp.read().decode("utf-8")
            assert "안녕" in body_text and "하세요" in body_text and "[DONE]" in body_text
    finally:
        prx.shutdown(); prx.server_close()
        up.shutdown(); up.server_close()
