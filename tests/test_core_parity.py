"""Phase 1 core tests: Q4LP v4 byte-exact parity with Qwen_lang v0.3.0, UCD 17.0, manifest binding, NativePolicySession."""
from __future__ import annotations
import json
from pathlib import Path
import sys
import numpy as np
import pytest

from llm_lang_output import (
    CHAN_TOOL,
    CHAN_VIS,
    NativePolicySession,
    OperatorTableRegistry,
    PROFILES,
    PolicyEngine,
    STATUS_BUDGET_EXCEEDED,
    STATUS_EMPTY_SUPPORT,
    STATUS_NON_FINITE,
    STATUS_OK,
    STATUS_REJECTED_COMMIT,
    VocabPack,
    compile_profile_bundle,
    reference_allowed_bytes,
)
from llm_lang_output.tokenizers import QualifiedVocab


def _synthetic_vocab() -> VocabPack:
    # Includes ASCII, Hangul, split UTF-8 Hangul ('홉' = ED 99 + 89), Han ('三' = E4 B8 + 89),
    # Japanese kana, Arabic, Cyrillic, EOS, <think>/<\/think>, <tool_call>/<\/tool_call>
    toks = [
        b"<|endoftext|>",         # 0: EOS (control)
        b"<|im_end|>",            # 1: EOS (control)
        b"<think>",               # 2: control
        b"</think>",              # 3: control
        b"<tool_call>",           # 4: tool open (control)
        b"</tool_call>",          # 5: tool close (control)
        b" ",                     # 6: space
        b"hello",                 # 7: ASCII Latin
        b"total",                 # 8: ASCII Latin
        "안녕".encode("utf-8"),   # 9: Hangul
        "누적".encode("utf-8"),   # 10: Hangul
        b"\xed\x99",              # 11: Hangul lead bytes for '홉'
        b"\xe4\xb8",              # 12: Han lead bytes for '三'
        b"\x89",                  # 13: shared continuation byte 0x89
        "累计".encode("utf-8"),   # 14: Han
        "故郷".encode("utf-8"),   # 15: Han (Japanese)
        "かな".encode("utf-8"),   # 16: Hiragana
        "مرحبا".encode("utf-8"),  # 17: Arabic
        "привет".encode("utf-8"), # 18: Cyrillic
    ]
    types = [3, 3, 3, 3, 3, 3] + [1] * (len(toks) - 6)
    ctrl = {0: "<|endoftext|>", 1: "<|im_end|>", 2: "<think>", 3: "</think>", 4: "<tool_call>", 5: "</tool_call>"}
    return VocabPack.from_raw(toks, types, [0, 1], ctrl)


def test_q4lp_v4_byte_exact_parity_with_qwen4_v030():
    """Verify Q4LP v4 wire format is byte-for-byte identical to qwen4-35B-lang-output v0.3.0."""
    qwen_root = Path(r"C:\work\Qwen_lang")
    if not (qwen_root / "qwen4_lang_policy").exists():
        pytest.skip("Qwen_lang checkout not present for cross-repo parity check")
    sys.path.insert(0, str(qwen_root))
    try:
        from qwen4_lang_policy.engine import PolicyEngine as OldEngine, VocabPack as OldVocab
        vp_new = _synthetic_vocab()
        vp_old = OldVocab.from_raw(list(vp_new.tokens), vp_new.token_types, list(vp_new.eos_ids), vp_new.control_schema)
        for prof in ("ko", "ko-cjk", "en", "ru", "ja", "zh-Hans"):
            b_new = PolicyEngine(prof, vp_new).serialize()
            b_old = OldEngine(prof, vp_old).serialize()
            assert b_new[:8] == b"Q4LP\x04\x00\x00\x00"
            assert b_new == b_old, f"Q4LP v4 wire mismatch on profile {prof}"
    finally:
        sys.path.remove(str(qwen_root))


def test_exhaustive_ucd17_and_split_utf8_token():
    vp = _synthetic_vocab()
    assert len(PROFILES) == 16
    assert "ko-cjk" in PROFILES
    eng = PolicyEngine("ko", vp)
    assert eng.verify_all_codepoints() == 0
    assert eng.verify_exhaustive_equivalence() == 0
    # Token 11 (ED 99) -> mid-Hangul -> token 13 (0x89) completes '홉' (ALLOWED)
    assert eng.is_allowed(0, 11, 1)
    assert not eng.is_allowed(0, 11, 0)  # Cannot open 2-token scalar with rem_after=0!
    mid = eng.advance_token(0, 11)
    assert mid >= eng.num_roots
    assert eng.is_allowed(mid, 13, 0)
    # Token 12 (E4 B8, Han lead) blocked at root 0; orphan 13 (0x89) blocked at root 0
    assert not eng.is_allowed(0, 12, 10)
    assert not eng.is_allowed(0, 13, 10)
    # Complete-only stateless mask excludes partial token 11 and continuation 13, includes 9 ('안녕') & EOS
    comp = eng.complete_only_bool_mask()
    assert comp[0] and comp[7] and comp[9]
    assert not comp[11] and not comp[13] and not comp[14]


def test_native_session_ch_tool_mthr_budget_and_clone():
    vp = _synthetic_vocab()
    eng = PolicyEngine("ko", vp)
    sess = NativePolicySession(
        eng,
        max_tokens=5,
        mthr_delta=2.0,
        mthr_margin=0.5,
        tool_open_id=4,
        tool_close_id=5,
        extra_allow=(15,),  # complete UTF-8 NORMAL token ('故郷')
    )
    # Strict extra_allow MUST reject control tokens (2), partial UTF-8 (11), continuation byte (13), and EOS (0)!
    for bad_id in (0, 2, 4, 11, 13):
        with pytest.raises(ValueError):
            NativePolicySession(eng, max_tokens=5, tool_open_id=4, tool_close_id=5, extra_allow=(bad_id,))

    # 1. MTHR fires when forbidden Han (14) leads max valid (8: 'total') by > 0.5, rescuing Hangul (10: '누적')
    logits = np.full(eng.vocab_size, -10.0, dtype=np.float32)
    logits[14] = 12.0   # '累计' (forbidden Han)
    logits[8] = 4.2     # 'total' (Latin valid)
    logits[10] = 3.5    # '누적' (Hangul valid -> boosted to 5.5!)
    st, masked = sess.apply_dense_f32(logits)
    assert st == STATUS_OK
    assert np.isneginf(masked[14])
    assert masked[10] == pytest.approx(5.5)
    assert masked[8] == pytest.approx(4.2)
    assert sess.stats()["forbid_top1_blocked"] == 1
    assert sess.stats()["mthr_triggered"] == 1
    # apply_dense_f32 must NOT mutate committed state (grammar retry safe!)
    assert sess.state() == (0, CHAN_VIS, 5, STATUS_OK)

    # 2. Clone shares policy and isolates mutable state
    cloned = sess.clone()
    assert sess.accept_token(4) == STATUS_OK  # Enter CHAN_TOOL (<tool_call>)
    assert sess.state()[:3] == (0, CHAN_TOOL, 4)
    assert cloned.state()[:3] == (0, CHAN_VIS, 5)

    # 3. Inside CHAN_TOOL: Japanese Han (15) & Kana (16) allowed, EOS (0) & nested open (4) blocked, MTHR suppressed
    t_logits = np.zeros(eng.vocab_size, dtype=np.float32)
    t_logits[15] = 9.0
    st, t_masked = sess.apply_dense_f32(t_logits)
    assert st == STATUS_OK
    assert t_masked[15] == pytest.approx(9.0)
    assert t_masked[16] == pytest.approx(0.0)
    assert np.isneginf(t_masked[0])  # EOS blocked in TOOL
    assert np.isneginf(t_masked[4])  # Nested <tool_call> blocked in TOOL
    assert sess.accept_token(15) == STATUS_OK
    assert sess.accept_token(16) == STATUS_OK
    assert sess.state()[:3] == (0, CHAN_TOOL, 2)
    assert sess.accept_token(15) == STATUS_OK  # rem=1 left!
    # Final budget step (remaining=1 -> rem_after=0): ONLY </tool_call> (5) allowed!
    st, final_masked = sess.apply_dense_f32(np.zeros(eng.vocab_size, dtype=np.float32))
    assert st == STATUS_OK
    assert np.isfinite(final_masked[5])
    assert np.all(np.isneginf(np.delete(final_masked, 5)))
    assert sess.accept_token(15) == STATUS_REJECTED_COMMIT
    assert sess.accept_token(5) == STATUS_OK
    assert sess.state()[:3] == (0, CHAN_VIS, 0)
    # Budget exhausted -> fail closed
    st, _ = sess.apply_dense_f32(np.zeros(eng.vocab_size, dtype=np.float32))
    assert st == STATUS_BUDGET_EXCEEDED

    # 4. NaN and empty support fail closed
    cloned.reset(4)
    nan_logits = np.zeros(eng.vocab_size, dtype=np.float32)
    nan_logits[7] = np.nan
    assert cloned.apply_dense_f32(nan_logits)[0] == STATUS_NON_FINITE
    all_ninf = np.full(eng.vocab_size, -np.inf, dtype=np.float32)
    assert cloned.apply_dense_f32(all_ninf)[0] == STATUS_EMPTY_SUPPORT


def test_trusted_manifest_binds_digest_and_rejects_tampering(tmp_path: Path):
    vp = _synthetic_vocab()
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 4, 5, "0" * 64)
    manifest = compile_profile_bundle(qv, tmp_path, ("ko", "ko-cjk"))
    assert manifest.tool_open_id == 4 and manifest.tool_close_id == 5

    reg = OperatorTableRegistry(tmp_path, expected_pieces_sha256=vp.pieces_sha256, expected_vocab_size=len(vp.tokens))
    assert reg.available_profiles == frozenset(("ko", "ko-cjk"))
    eng = reg.get("ko")
    assert eng.vocab_size == len(vp.tokens)

    # Wrong pieces_sha256 with identical vocab_size MUST be rejected!
    with pytest.raises(ValueError, match="pieces_sha256"):
        OperatorTableRegistry(tmp_path, expected_pieces_sha256="f" * 64, expected_vocab_size=len(vp.tokens))

    # Path traversal in profile name MUST be rejected!
    with pytest.raises(ValueError):
        reg.get("../ko")

    # Corrupted table file MUST fail SHA-256 verification!
    ko_path = tmp_path / "ko.q4lp"
    raw = bytearray(ko_path.read_bytes())
    raw[-1] ^= 0xFF
    ko_path.write_bytes(bytes(raw))
    reg2 = OperatorTableRegistry(tmp_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        reg2.get("ko")
