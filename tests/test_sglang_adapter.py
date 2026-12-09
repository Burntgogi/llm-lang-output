"""Deterministic tests for SGLang CustomLogitProcessor (stateful __req__.output_ids + complete_only fallback)."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import pytest
import torch

from llm_lang_output import OperatorTableRegistry, VocabPack, compile_profile_bundle
from llm_lang_output.adapters.sglang.processor import SGLangLangPolicyProcessor
from llm_lang_output.tokenizers import QualifiedVocab


@dataclass
class _FakeReq:
    output_ids: list[int] = field(default_factory=list)


def _build_registry(tmp_path: Path) -> OperatorTableRegistry:
    toks = [
        b"<|im_end|>",            # 0: EOS
        b"<tool_call>",           # 1: tool open
        b"</tool_call>",          # 2: tool close
        b"total",                 # 3: Latin
        "누적".encode("utf-8"),   # 4: Hangul
        b"\xed\x99",              # 5: Hangul lead bytes ('홉')
        b"\xe4\xb8",              # 6: Han lead bytes ('三')
        b"\x89",                  # 7: shared continuation 0x89
        "累计".encode("utf-8"),   # 8: Han
        "故郷".encode("utf-8"),   # 9: Japanese Han
        "привет".encode("utf-8"), # 10: Cyrillic
    ]
    types = [3, 3, 3] + [1] * (len(toks) - 3)
    ctrl = {0: "<|im_end|>", 1: "<tool_call>", 2: "</tool_call>"}
    vp = VocabPack.from_raw(toks, types, [0], ctrl)
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 1, 2, "0" * 64)
    compile_profile_bundle(qv, tmp_path, ("ko", "ru"))
    return OperatorTableRegistry(tmp_path)


def test_sglang_stateful_interleaved_batch_ch_tool_and_mthr(tmp_path: Path):
    reg = _build_registry(tmp_path)
    proc = SGLangLangPolicyProcessor(registry=reg)

    req_ko = _FakeReq(output_ids=[])
    req_ru = _FakeReq(output_ids=[10])
    params = [
        {"lang_policy_profile": "ko", "lang_policy_max_tokens": 5, "lang_policy_tool_open_id": 1, "lang_policy_tool_close_id": 2, "__req__": req_ko},
        {"lang_policy_profile": "ru", "lang_policy_max_tokens": 5, "lang_policy_mthr_delta": 0.0, "__req__": req_ru},
    ]

    # Step 1: MTHR fires on row 0 (ko), Hangul blocked on row 1 (ru)
    logits = torch.full((2, 11), -5.0, dtype=torch.float32)
    logits[0, 8] = 12.0; logits[0, 3] = 4.2; logits[0, 4] = 3.5
    logits[1, 4] = 9.0; logits[1, 10] = 1.0
    out = proc(logits, params)
    assert torch.isneginf(out[0, 8]) and out[0, 4].item() == pytest.approx(5.5)
    assert torch.isneginf(out[1, 4]) and out[1, 10].item() == pytest.approx(1.0)

    # Step 2: Row 0 emits split UTF-8 lead 5 (ED 99) -> next step ONLY 7 (0x89) allowed!
    req_ko.output_ids.append(5)
    out2 = proc(torch.zeros((2, 11), dtype=torch.float32), params)
    assert torch.isfinite(out2[0, 7]) and torch.isneginf(out2[0, 3]) and torch.isneginf(out2[0, 0])

    # Step 3: Row 0 completes '홉' (7) and opens CH_TOOL (1) -> Japanese Han 9 allowed, EOS 0 blocked
    req_ko.output_ids.extend([7, 1])
    out3 = proc(torch.zeros((2, 11), dtype=torch.float32), params)
    assert torch.isfinite(out3[0, 9]) and torch.isneginf(out3[0, 0]) and torch.isneginf(out3[0, 1])

    # Step 4: Budget=1 remaining inside CH_TOOL -> ONLY </tool_call> (2) allowed!
    req_ko.output_ids.append(9)
    out4 = proc(torch.zeros((2, 11), dtype=torch.float32), params)
    assert torch.isfinite(out4[0, 2]) and torch.isneginf(out4[0, 9])


def test_sglang_complete_token_only_stateless_fallback(tmp_path: Path):
    """When __req__ is unavailable, honest complete-only mode bans partial UTF-8 lead (5) and continuation (7) and Han (8)."""
    reg = _build_registry(tmp_path)
    proc = SGLangLangPolicyProcessor(registry=reg)
    logits = torch.zeros((1, 11), dtype=torch.float32)
    out = proc(logits, [{"lang_policy_profile": "ko"}])  # No __req__ -> automatic complete-only fallback
    assert torch.isfinite(out[0, 0])   # EOS allowed
    assert torch.isfinite(out[0, 3])   # ASCII allowed
    assert torch.isfinite(out[0, 4])   # Complete Hangul '누적' allowed
    assert torch.isneginf(out[0, 5])   # Partial UTF-8 lead EXCLUDED in stateless mode
    assert torch.isneginf(out[0, 7])   # Continuation byte EXCLUDED
    assert torch.isneginf(out[0, 8])   # Han EXCLUDED
