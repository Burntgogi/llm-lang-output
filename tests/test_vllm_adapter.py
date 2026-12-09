"""Deterministic tests for vLLM V1 LangPolicyLogitsProcessor (BatchUpdate, swaps, chunked prefill, MTHR, CH_TOOL, errors)."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
import pytest
import torch

from llm_lang_output import OperatorTableRegistry, VocabPack, compile_profile_bundle
from llm_lang_output.adapters.vllm.processor import LangPolicyLogitsProcessor
from llm_lang_output.tokenizers import QualifiedVocab


class _MoveDir(Enum):
    UNIDIRECTIONAL = 0
    SWAP = 1


@dataclass
class _FakeBatchUpdate:
    added: list = field(default_factory=list)
    removed: list = field(default_factory=list)
    moved: list = field(default_factory=list)


@dataclass
class _FakeParams:
    max_tokens: int = 16
    extra_args: dict = field(default_factory=dict)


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
        "مرحبا".encode("utf-8"),  # 11: Arabic
    ]
    types = [3, 3, 3] + [1] * (len(toks) - 3)
    ctrl = {0: "<|im_end|>", 1: "<tool_call>", 2: "</tool_call>"}
    vp = VocabPack.from_raw(toks, types, [0], ctrl)
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 1, 2, "0" * 64)
    compile_profile_bundle(qv, tmp_path, ("ko", "ru", "ko-cjk"))
    return OperatorTableRegistry(tmp_path)


def test_vllm_mixed_batch_swap_chunked_prefill_mthr_and_ch_tool(tmp_path: Path):
    reg = _build_registry(tmp_path)
    proc = LangPolicyLogitsProcessor(device=torch.device("cpu"), registry=reg)
    assert proc.is_argmax_invariant() is False

    out_ko: list[int] = []
    out_ru: list[int] = []
    p_ko = _FakeParams(max_tokens=5, extra_args={"lang_policy_profile": "ko", "lang_policy_tool_open_id": 1, "lang_policy_tool_close_id": 2})
    p_ru = _FakeParams(max_tokens=5, extra_args={"lang_policy_profile": "ru", "lang_policy_mthr_delta": 0.0})

    # Add row 0 (ko) and row 1 (ru)
    proc.update_state(_FakeBatchUpdate(added=[(0, p_ko, [3], out_ko), (1, p_ru, [3], out_ru)]))

    # Step 1 (also simulates chunked prefill: out_ko/out_ru still empty -> 0 tokens consumed)
    logits = torch.full((2, 12), -5.0, dtype=torch.float32)
    # Row 0 (ko): Han spike 8 ('累计') at 12.0 beats Latin 3 ('total') 4.2 -> MTHR boosts Hangul 4 ('누적') 3.5 -> 5.5
    logits[0, 8] = 12.0
    logits[0, 3] = 4.2
    logits[0, 4] = 3.5
    # Row 1 (ru): Hangul 4 & Han 8 blocked, Cyrillic 10 allowed
    logits[1, 4] = 10.0
    logits[1, 10] = 2.0
    out = proc.apply(logits)
    assert torch.isneginf(out[0, 8])
    assert out[0, 4].item() == pytest.approx(5.5)
    assert torch.isneginf(out[1, 4]) and torch.isneginf(out[1, 8])
    assert out[1, 10].item() == pytest.approx(2.0)

    # Now commit split UTF-8 lead token 5 (ED 99) on row 0, Cyrillic 10 on row 1
    out_ko.append(5)
    out_ru.append(10)
    # Atomic SWAP between row 0 and row 1!
    proc.update_state(_FakeBatchUpdate(moved=[(0, 1, _MoveDir.SWAP)]))

    # After swap: row 1 is ko (mid-Hangul -> ONLY 0x89 (7) allowed!), row 0 is ru!
    logits2 = torch.zeros((2, 12), dtype=torch.float32)
    out2 = proc.apply(logits2)
    assert torch.isfinite(out2[1, 7])
    assert torch.isneginf(out2[1, 3]) and torch.isneginf(out2[1, 0])  # EOS & ASCII blocked mid-UTF-8!
    assert torch.isfinite(out2[0, 10]) and torch.isneginf(out2[0, 4])

    # Complete Hangul '홉' with token 7, then enter CH_TOOL with token 1 (<tool_call>) on row 1 (ko)
    out_ko.append(7)  # rem: 3
    out_ko.append(1)  # rem: 2, now in CHAN_TOOL
    proc.update_state(None)  # No membership change — reconcile MUST still run!
    out3 = proc.apply(torch.zeros((2, 12), dtype=torch.float32))
    assert torch.isfinite(out3[1, 9])  # Japanese Han '故郷' ALLOWED in CH_TOOL!
    assert torch.isneginf(out3[1, 0])  # EOS blocked in CH_TOOL!
    assert torch.isneginf(out3[1, 1])  # Nested <tool_call> blocked in CH_TOOL!

    # Emit 9 inside CH_TOOL -> rem=1 left -> MUST force </tool_call> (2)!
    out_ko.append(9)
    out4 = proc.apply(torch.zeros((2, 12), dtype=torch.float32))
    assert torch.isfinite(out4[1, 2])
    assert torch.isneginf(out4[1, 9]) and torch.isneginf(out4[1, 0])


def test_vllm_fail_closed_nan_and_empty_support(tmp_path: Path):
    reg = _build_registry(tmp_path)
    proc = LangPolicyLogitsProcessor(device=torch.device("cpu"), registry=reg)
    p_ko = _FakeParams(max_tokens=4, extra_args={"lang_policy_profile": "ko"})
    proc.update_state(_FakeBatchUpdate(added=[(0, p_ko, [], [])]))

    bad_nan = torch.zeros((1, 12), dtype=torch.float32)
    bad_nan[0, 3] = float("nan")
    with pytest.raises(RuntimeError, match="non_finite_logit"):
        proc.apply(bad_nan)

    empty = torch.full((1, 12), float("-inf"), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="empty_support"):
        proc.apply(empty)
