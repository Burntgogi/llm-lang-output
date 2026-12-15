"""Comprehensive property-based tests & formal invariant verification suite.

Covers every historical bug fixed across qwen4-35B-lang-output & llm-lang-output, plus every
implicit invariant and counterexample surfaced in the GPT-6.2 Astra engineering audit:
1. Native AVX2/bitset PolicySession vs scalar oracle vs vLLM V1 vs SGLang differential parity
2. Q4LP v4 structural deserialization fail-closed checks (valid checksum, adversarial payloads)
3. UTF-8 token-boundary invariance, exhaustive UCD 17.0 codepoints, complete-only closure
4. Exact speculative verification distribution conservation & PolicySession commit atomicity
5. vLLM V1 BatchUpdate stateful scheduler model (removed -> added -> moved, unprotected swaps, rollbacks)
6. SGLang incremental checkpoint parity & cross-registry cache isolation
7. VisibleStreamGuard chunk invariance (including overlapping prefix literals '漢'/'漢字') & fast-path parity
8. Script Lattice routing invariants (wrappers, negations, mentions, media, preserve closure, tools)
9. Proxy trust boundary (route allowlist, multi-line SSE, per-choice guards, sealed, immutability, budget=0)
10. Tokenizer qualification fail-closed & atomic llama.cpp patcher preflight
"""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import struct
import threading
import urllib.error
import urllib.request

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest
import torch

from llm_lang_output import (
    CHAN_THINK,
    CHAN_TOOL,
    CHAN_VIS,
    NativePolicySession,
    OperatorTableRegistry,
    PolicyEngine,
    PolicySession,
    STATUS_BUDGET_EXCEEDED,
    STATUS_EMPTY_SUPPORT,
    STATUS_NON_FINITE,
    STATUS_OK,
    STATUS_REJECTED_COMMIT,
    UnsupportedTokenizerError,
    VisibleStreamGuard,
    VisibleStreamViolation,
    VocabPack,
    compile_profile_bundle,
    load_gguf_tokenizer,
    load_hf_tokenizer,
    reference_allowed_bytes,
    resolve_language_plan,
)
from llm_lang_output.adapters.llama_cpp import patch_llama_cpp_checkout
from llm_lang_output.adapters.sglang.processor import SGLangLangPolicyProcessor
from llm_lang_output.adapters.vllm.processor import LangPolicyLogitsProcessor
from llm_lang_output.proxy import ProxyConfig, create_proxy_server, prepare_request
from llm_lang_output.tokenizers import QualifiedVocab
from llm_lang_output.ucd import build_cp_class_table, step_reference_root


def _rich_vocab(pad_to: int = 16) -> VocabPack:
    """Role-diverse vocab covering EOS, controls, unused, Latin, Hangul, Han, Kana, Cyrillic, split UTF-8."""
    toks = [
        b"<|im_end|>",            # 0: EOS (control)
        b"<tool_call>",           # 1: tool open (control)
        b"</tool_call>",          # 2: tool close (control)
        b"<think>",               # 3: extra_allow control
        b"<unused_0>",            # 4: UNUSED (type 5)
        b"total",                 # 5: ASCII Latin
        "누적".encode("utf-8"),   # 6: Hangul (target script for ko)
        "안녕".encode("utf-8"),   # 7: Hangul
        b"\xed\x99",              # 8: split Hangul lead ('홉')
        b"\xe4\xb8",              # 9: split Han lead ('三')
        b"\x89",                  # 10: continuation byte 0x89 (type 6 BYTE)
        "累计".encode("utf-8"),   # 11: Han
        "故郷".encode("utf-8"),   # 12: Japanese Han
        "かな".encode("utf-8"),   # 13: Hiragana
        "привет".encode("utf-8"), # 14: Cyrillic
        b"a",                     # 15: ASCII
    ]
    types = [3, 3, 3, 3, 5, 1, 1, 1, 1, 1, 6, 1, 1, 1, 1, 1]
    while len(toks) < pad_to:
        i = len(toks)
        toks.append(f"w{i}".encode("ascii") if i % 3 else ("한" if i % 2 else "汉").encode("utf-8"))
        types.append(1)
    ctrl = {0: "<|im_end|>", 1: "<tool_call>", 2: "</tool_call>", 3: "<think>"}
    return VocabPack.from_raw(toks, types, [0], ctrl)


def _scalar_oracle_step(
    eng: PolicyEngine,
    vocab: VocabPack,
    dfa_state: int,
    channel: int,
    remaining: int,
    logits: np.ndarray,
    mthr_delta: float,
    mthr_margin: float,
    t_open: int | None,
    t_close: int | None,
    extra_allow: tuple[int, ...],
) -> tuple[int, np.ndarray | None, bool, bool]:
    """Independent reference scalar oracle for PolicySession::apply_dense_f32."""
    if remaining <= 0:
        return STATUS_BUDGET_EXCEEDED, None, False, False
    rem_after = remaining - 1
    V = eng.vocab_size
    eos_set = set(vocab.eos_ids)
    allowed = np.zeros(V, dtype=bool)
    for t in range(V):
        tt = int(vocab.token_types[t])
        if channel == CHAN_TOOL:
            if t_open is None or t_close is None or t in eos_set or t == t_open:
                allowed[t] = False
            elif rem_after == 0:
                allowed[t] = (t == t_close)
            else:
                allowed[t] = (t == t_close) or (tt in (1, 6))
        else:
            if t_open is not None and t_close is not None and t == t_open:
                allowed[t] = (dfa_state < eng.num_roots) and (rem_after >= 1)
            elif t_open is not None and t_close is not None and t == t_close:
                allowed[t] = False
            elif eng.is_allowed(dfa_state, t, rem_after):
                allowed[t] = True
            else:
                allowed[t] = (dfa_state < eng.num_roots) and (t in extra_allow)

    out = logits.astype(np.float32, copy=True)
    max_v = -np.inf
    max_f = -np.inf
    fin_v = 0
    for t in range(V):
        v = float(out[t])
        if allowed[t]:
            if np.isnan(v) or (np.isinf(v) and v > 0):
                return STATUS_NON_FINITE, None, False, False
            if not np.isinf(v):
                fin_v += 1
                if v > max_v:
                    max_v = v
        else:
            if channel == CHAN_VIS and int(vocab.token_types[t]) in (1, 6) and np.isfinite(v) and v > max_f:
                max_f = v
            out[t] = -np.inf
    if fin_v == 0:
        return STATUS_EMPTY_SUPPORT, None, False, False
    fb = False
    mt = False
    if channel == CHAN_VIS and max_f > max_v:
        fb = True
        if mthr_delta > 0.0 and dfa_state < eng.num_roots and max_f > max_v + mthr_margin:
            mt = True
            ts = eng.target_script_bool_mask()
            rc = eng.valid_bool_mask(dfa_state, 0)
            fmax = np.finfo(np.float32).max
            for t in range(V):
                if allowed[t] and rc[t] and ts[t] and np.isfinite(out[t]):
                    out[t] = np.float32(min(float(out[t]) + float(mthr_delta), float(fmax)))
    return STATUS_OK, out, fb, mt


# ---------------------------------------------------------------------------
# 1. Differential parity: Native AVX2/bitset vs Scalar Oracle vs vLLM vs SGLang
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("vocab_len", [16, 63, 64, 65, 130])
def test_differential_parity_native_oracle_vllm_sglang(tmp_path: Path, vocab_len: int):
    vp = _rich_vocab(pad_to=vocab_len)
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 1, 2, "0" * 64)
    compile_profile_bundle(qv, tmp_path, ("ko",))
    reg = OperatorTableRegistry(tmp_path)
    eng = reg.get("ko")
    rng = np.random.default_rng(1000 + vocab_len)

    for trial in range(15):
        # Random valid token history across root, partial UTF-8, CH_TOOL, extra_allow, budget bounds
        max_toks = int(rng.choice([1, 2, 4, 8]))
        sess = NativePolicySession(eng, max_tokens=max_toks, mthr_delta=2.0, mthr_margin=0.5, tool_open_id=1, tool_close_id=2, extra_allow=(12,))
        hist: list[int] = []
        steps = int(rng.integers(0, max_toks + 1))
        for _ in range(steps):
            st_cur, ch_cur, rem_cur, _ = sess.state()
            if rem_cur == 0:
                break
            cands = [t for t in range(vocab_len) if sess.clone().accept_token(t) == STATUS_OK]
            if not cands:
                break
            tok = int(rng.choice(cands))
            assert sess.accept_token(tok) == STATUS_OK
            hist.append(tok)

        st_cur, ch_cur, rem_cur, _ = sess.state()
        logits = rng.normal(0.0, 4.0, size=vocab_len).astype(np.float32)
        if trial % 4 == 0:
            # High UNUSED (4) & CONTROL (0) logits MUST NOT trigger MTHR!
            logits[4] = 99.0
            logits[0] = 99.0
            logits[11] = -50.0
        elif trial % 4 == 1:
            # Forbidden Han spike triggers MTHR
            logits[11] = 25.0
        elif trial % 4 == 2:
            # Overflow stress near FLT_MAX (must clamp, never produce +inf!)
            logits[6] = np.float32(3.4028234e38)
            logits[11] = np.float32(3.4028234e38)
            logits[5] = -10.0

        o_st, o_out, o_fb, o_mt = _scalar_oracle_step(eng, vp, st_cur, ch_cur, rem_cur, logits, 2.0, 0.5, 1, 2, (12,))
        n_st, n_out = sess.apply_dense_f32(logits)
        assert n_st == o_st
        if o_st == STATUS_OK:
            assert o_out is not None
            assert not np.any(np.isposinf(n_out)), "MTHR boost created +inf!"
            assert np.array_equal(np.isneginf(n_out), np.isneginf(o_out))
            fin = np.isfinite(o_out)
            np.testing.assert_allclose(n_out[fin], o_out[fin], rtol=1e-6, atol=1e-5)

        # Verify vLLM V1 & SGLang adapters match native bit-for-bit (including CHAN_TOOL and MTHR!)
        vllm_proc = LangPolicyLogitsProcessor(device=torch.device("cpu"), registry=reg)
        @dataclass
        class _P:
            max_tokens: int
            extra_args: dict
        @dataclass
        class _BU:
            added: list = field(default_factory=list)
            removed: list = field(default_factory=list)
            moved: list = field(default_factory=list)
        extra = {
            "lang_policy_profile": "ko",
            "lang_policy_max_tokens": max_toks,
            "lang_policy_mthr_delta": 2.0,
            "lang_policy_mthr_margin": 0.5,
            "lang_policy_tool_open_id": 1,
            "lang_policy_tool_close_id": 2,
            "lang_policy_extra_allow": [12],
        }
        vllm_proc.update_state(_BU(added=[(0, _P(max_toks, extra), [], list(hist))]))
        sg_proc = SGLangLangPolicyProcessor(registry=reg)
        @dataclass
        class _Req:
            output_ids: list[int]
        sg_param = dict(extra, __req__=_Req(list(hist)))

        t_v = torch.from_numpy(logits.copy()).unsqueeze(0)
        t_s = torch.from_numpy(logits.copy()).unsqueeze(0)
        if o_st == STATUS_OK:
            res_v = vllm_proc.apply(t_v)[0].numpy()
            res_s = sg_proc(t_s, [sg_param])[0].numpy()
            assert not np.any(np.isposinf(res_v)) and not np.any(np.isposinf(res_s))
            assert np.array_equal(np.isneginf(res_v), np.isneginf(o_out))
            assert np.array_equal(np.isneginf(res_s), np.isneginf(o_out))
            fin = np.isfinite(o_out)
            np.testing.assert_allclose(res_v[fin], o_out[fin], rtol=1e-6, atol=1e-5)
            np.testing.assert_allclose(res_s[fin], o_out[fin], rtol=1e-6, atol=1e-5)
        else:
            with pytest.raises(RuntimeError):
                vllm_proc.apply(t_v)
            with pytest.raises(RuntimeError):
                sg_proc(t_s, [sg_param])


def test_tool_channel_nan_and_empty_support_fail_closed_in_adapters(tmp_path: Path):
    """Regression for Astra P1: both vLLM & SGLang must check NaN/+inf/empty_support in CHAN_TOOL."""
    vp = _rich_vocab(16)
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 1, 2, "0" * 64)
    compile_profile_bundle(qv, tmp_path, ("ko",))
    reg = OperatorTableRegistry(tmp_path)
    extra = {
        "lang_policy_profile": "ko", "lang_policy_max_tokens": 2,
        "lang_policy_tool_open_id": 1, "lang_policy_tool_close_id": 2,
    }
    # History = [1] -> inside CHAN_TOOL with rem=1 -> forced close token 2 ONLY!
    # If token 2 has -inf -> empty_support; if NaN -> non_finite_logit!
    @dataclass
    class _Req:
        output_ids: list[int]
    sg = SGLangLangPolicyProcessor(registry=reg)
    for bad_val, err_pat in ((float("nan"), "non_finite"), (float("-inf"), "empty_support")):
        row = torch.zeros((1, 16), dtype=torch.float32)
        row[0, 2] = bad_val
        with pytest.raises(RuntimeError, match=err_pat):
            sg(row, [dict(extra, __req__=_Req([1]))])


def test_fp16_mthr_boost_clamps_instead_of_creating_posinf(tmp_path: Path):
    """Regression for Astra invariant: fp16 allowed target at 60000 + delta 10000 must NOT become +inf."""
    vp = _rich_vocab(16)
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 1, 2, "0" * 64)
    compile_profile_bundle(qv, tmp_path, ("ko",))
    reg = OperatorTableRegistry(tmp_path)
    @dataclass
    class _Req:
        output_ids: list[int]
    sg = SGLangLangPolicyProcessor(registry=reg)
    logits = torch.full((1, 16), -10.0, dtype=torch.float16)
    logits[0, 6] = 60000.0   # Hangul target
    logits[0, 11] = 64000.0  # Forbidden Han -> triggers MTHR!
    out = sg(logits, [{"lang_policy_profile": "ko", "lang_policy_mthr_delta": 10000.0, "__req__": _Req([])}])
    assert torch.isfinite(out[0, 6]) and not torch.isposinf(out[0, 6])
    assert float(out[0, 6].item()) == float(torch.finfo(torch.float16).max)


def test_native_session_rejects_uint32_aliasing():
    """Regression for Astra invariant: tok = valid_tok + 2^32 must NOT alias valid_tok across ctypes."""
    vp = _rich_vocab(16)
    eng = PolicyEngine("ko", vp)
    sess = NativePolicySession(eng, max_tokens=5)
    assert sess.accept_token(5 + (1 << 32)) == STATUS_REJECTED_COMMIT
    assert sess.state()[:3] == (0, CHAN_VIS, 5)


# ---------------------------------------------------------------------------
# 2. Q4LP v4 deserialization structural validation (valid checksum, bad structure)
# ---------------------------------------------------------------------------

def _rechecksum_q4lp(buf: bytearray) -> bytes:
    csum = 14695981039346656037
    for b in buf[:-8]:
        csum = ((csum ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    buf[-8:] = struct.pack("<Q", csum)
    return bytes(buf)


def test_q4lp_deserializer_rejects_structurally_corrupted_tables():
    """Valid FNV-1a checksum with corrupted DFA transitions, padding bits, unsorted edges, or bad distances."""
    vp = _rich_vocab(16)
    eng = PolicyEngine("ko", vp)
    good = eng.serialize()
    assert PolicyEngine.from_serialized(good, "ko").vocab_size == 16

    # Header layout: magic(8) + hdr32[6](24) + hdr16[4](8) = 40 bytes
    vocab_size, eos_n, rpe_n, me_n, tb_n, _ = struct.unpack_from("<6I", good, 8)
    num_roots, num_states, _, _ = struct.unpack_from("<4H", good, 32)
    off_eos = 40
    off_cd = off_eos + eos_n * 4
    off_rt = off_cd + num_states * 2
    off_mt = off_rt + num_roots * 512
    off_rcb = off_mt + (num_states - num_roots) * 128
    off_tsb = off_rcb + num_roots * eng.bit_words * 8

    # 1. Corrupt root closing_distance[0] = 1
    b1 = bytearray(good)
    struct.pack_into("<H", b1, off_cd, 1)
    with pytest.raises(ValueError):
        PolicyEngine.from_serialized(_rechecksum_q4lp(b1), "ko")

    # 2. Corrupt root_trans destination OOB (num_states, != INVALID_STATE)
    b2 = bytearray(good)
    struct.pack_into("<H", b2, off_rt, num_states)
    with pytest.raises(ValueError):
        PolicyEngine.from_serialized(_rechecksum_q4lp(b2), "ko")

    # 3. Set high padding bit (bit 63) in root_complete_bits[0] past vocab_size=16
    b3 = bytearray(good)
    w0 = struct.unpack_from("<Q", b3, off_rcb)[0]
    struct.pack_into("<Q", b3, off_rcb, w0 | (1 << 63))
    with pytest.raises(ValueError):
        PolicyEngine.from_serialized(_rechecksum_q4lp(b3), "ko")

    # 4. Set high padding bit in target_script_bits
    b4 = bytearray(good)
    tw0 = struct.unpack_from("<Q", b4, off_tsb)[0]
    struct.pack_into("<Q", b4, off_tsb, tw0 | (1 << 62))
    with pytest.raises(ValueError):
        PolicyEngine.from_serialized(_rechecksum_q4lp(b4), "ko")


# ---------------------------------------------------------------------------
# 3. UTF-8 token-boundary invariance, complete-only closure & speculative math
# ---------------------------------------------------------------------------

@given(
    s=st.text(alphabet="abc 한글漢字かなпривет\u0301\u3099\u202e\n ", min_size=1, max_size=24),
    split=st.integers(min_value=0, max_value=48),
)
@settings(max_examples=80, deadline=None)
def test_utf8_byte_dfa_token_boundary_invariance(s: str, split: int):
    raw = s.encode("utf-8")
    cut = split % (len(raw) + 1)
    eng = PolicyEngine("ko", _rich_vocab(16))
    whole = eng.step_bytes(0, raw)
    s1 = eng.step_bytes(0, raw[:cut])
    part = 0xFFFF if s1 == 0xFFFF else eng.step_bytes(s1, raw[cut:])
    assert part == whole
    assert (whole < eng.num_roots) == reference_allowed_bytes(raw, "ko")


@pytest.mark.parametrize("profile", ["ko", "ko-cjk", "en", "ru", "ja", "zh-Hant"])
def test_complete_only_closure_invariant(profile: str):
    """Formal closure invariant: every token in complete_only maps EVERY root r < num_roots to a root < num_roots."""
    eng = PolicyEngine(profile, _rich_vocab(32))
    assert eng.verify_all_codepoints() == 0
    assert eng.verify_exhaustive_equivalence() == 0
    comp = eng.complete_only_bool_mask()
    for t in range(eng.vocab_size):
        if comp[t]:
            for r in range(eng.num_roots):
                nxt = eng.advance_token(r, t)
                assert nxt < eng.num_roots, f"complete_only token {t} left root {r} -> {nxt}"


def test_speculative_verify_prob_exact_distribution_conservation():
    """Formal proof check: exact acceptance + residual mass recovers masked target distribution p."""
    vp = _rich_vocab(16)
    eng = PolicyEngine("ko", vp)
    rng = np.random.default_rng(42)
    valid = eng.valid_bool_mask(0, 5)
    for _ in range(10):
        tl = rng.normal(0.0, 2.0, size=16).astype(np.float32)
        dp_raw = rng.uniform(0.01, 1.0, size=16).astype(np.float64)
        dp = (dp_raw / dp_raw.sum()).astype(np.float32)
        # Exact target distribution p over valid tokens
        v_idx = np.where(valid)[0]
        lv = tl[v_idx].astype(np.float64)
        ex = np.exp(lv - lv.max())
        p = np.zeros(16, dtype=np.float64)
        p[v_idx] = ex / ex.sum()
        # Verify analytical expectation via exact boundary sampling on u_acc / u_res
        res = np.maximum(0.0, p - dp.astype(np.float64))
        res_sum = res.sum()
        # Check every draft token accept/reject threshold matches min(1, p[d]/q[d])
        for d in range(16):
            acc_p = min(1.0, p[d] / float(dp[d])) if (valid[d] and p[d] > 0 and dp[d] > 0) else 0.0
            if acc_p > 1e-6:
                st1, acc1, tok1 = eng.speculative_verify_prob(0, 5, tl, dp, d, max(0.0, acc_p - 1e-7), 0.5)
                assert st1 == STATUS_OK and acc1 is True and tok1 == d
            if acc_p < 1.0 - 1e-6:
                st2, acc2, tok2 = eng.speculative_verify_prob(0, 5, tl, dp, d, min(0.9999999, acc_p + 1e-7), 0.5)
                assert st2 == STATUS_OK and acc2 is False and valid[tok2]
        assert np.isclose(np.minimum(p, dp).sum() + res_sum, 1.0, atol=1e-6)


def test_python_policy_session_commit_atomicity():
    """Regression for Astra invariant: rejected commit MUST NOT clear active_spans or mutate state."""
    vp = _rich_vocab(16)
    eng = PolicyEngine("ko", vp)
    sess = PolicySession(eng, literals=(b"total" + "累计".encode("utf-8"),), max_occurrences=(1,))
    # Token 5 ('total') matches prefix of literal and is base-allowed -> active_spans becomes non-empty
    sc, pub = sess.commit_token(5, remaining_before=5)
    assert sc == STATUS_OK and pub == b"total"
    before_spans = sess.active_spans
    assert before_spans
    # Now attempt forbidden Han token 12 ('故郷', NOT part of literal!) -> MUST fail and preserve active_spans!
    sc_bad, pub_bad = sess.commit_token(12, remaining_before=4)
    assert sc_bad == STATUS_REJECTED_COMMIT and pub_bad == b""
    assert sess.active_spans == before_spans
    assert sess.dfa_state == 1


# ---------------------------------------------------------------------------
# 4. vLLM V1 BatchUpdate stateful model (Astra P0 + same-length suffix replacement + abstract init)
# ---------------------------------------------------------------------------

def test_vllm_abstract_base_init_regression(tmp_path: Path):
    """Historical bug 1cb69cd: subclassing abstract LogitsProcessor whose __init__ raises NotImplementedError."""
    vp = _rich_vocab(16)
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 1, 2, "0" * 64)
    compile_profile_bundle(qv, tmp_path, ("ko",))
    reg = OperatorTableRegistry(tmp_path)

    class _AbstractBase:
        def __init__(self, *a, **kw):
            raise NotImplementedError("abstract upstream __init__")

    class _Sub(LangPolicyLogitsProcessor, _AbstractBase):
        pass

    proc = _Sub(vllm_config=None, device=torch.device("cpu"), is_pin_memory=False, registry=reg)
    assert proc.is_argmax_invariant() is False


def test_vllm_batch_update_state_machine_p0_and_rollback(tmp_path: Path):
    """State-machine property test covering Astra's P0 (same-update add+swap with unprotected row),
    overlapping moves, unprotected overwrites, retractions, and same-length suffix replacements."""
    class _MD(Enum):
        UNIDIRECTIONAL = 0
        SWAP = 1

    @dataclass
    class _BU:
        added: list = field(default_factory=list)
        removed: list = field(default_factory=list)
        moved: list = field(default_factory=list)

    @dataclass
    class _P:
        max_tokens: int
        extra_args: dict

    vp = _rich_vocab(16)
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 1, 2, "0" * 64)
    compile_profile_bundle(qv, tmp_path, ("ko", "ru"))
    reg = OperatorTableRegistry(tmp_path)
    proc = LangPolicyLogitsProcessor(device=torch.device("cpu"), registry=reg)

    # Exact Astra P0 counterexample: add protected ko at row 0 AND swap(0, 1) with unprotected row 1 in SAME update!
    out0: list[int] = []
    out1: list[int] = []
    p_ko = _P(8, {"lang_policy_profile": "ko", "lang_policy_mthr_delta": 0.0})
    p_unprot = _P(8, {})
    proc.update_state(_BU(added=[(1, p_unprot, [], out1)]))
    proc.update_state(_BU(added=[(0, p_ko, [], out0)], moved=[(0, 1, _MD.SWAP)]))

    logits = torch.zeros((2, 16), dtype=torch.float32)
    res = proc.apply(logits)
    # Row 0 MUST now be unprotected (Han token 11 finite), Row 1 MUST be ko (Han token 11 == -inf)!
    assert torch.isfinite(res[0, 11]), "P0 violation: unprotected row 0 was masked!"
    assert torch.isneginf(res[1, 11]), "P0 violation: protected row 1 lost protection!"

    # Same-length suffix replacement rollback test: row 1 had [5] ('total'), then replaced in-place with [8] (ED 99 partial Hangul!)
    out0.append(5)
    proc.apply(torch.zeros((2, 16), dtype=torch.float32))
    out0[0] = 8  # Same length (1 == 1), completely different token -> mid-Hangul!
    res2 = proc.apply(torch.zeros((2, 16), dtype=torch.float32))
    assert torch.isfinite(res2[1, 10]) and torch.isneginf(res2[1, 5]), "Failed to detect same-length suffix replacement!"

    # Randomized 40-step mixed BatchUpdate differential check against ground-truth slot model
    rng = np.random.default_rng(2026)
    proc2 = LangPolicyLogitsProcessor(device=torch.device("cpu"), registry=reg)
    model: dict[int, tuple[str | None, list[int]]] = {}  # row -> (profile_or_None, output_ids)
    N_SLOTS = 6
    for _ in range(40):
        removed, added, moved = [], [], []
        # Random removals
        for r in list(model):
            if rng.random() < 0.25:
                removed.append(r)
                model.pop(r)
        # Random additions
        for r in range(N_SLOTS):
            if r not in model and rng.random() < 0.5:
                prof = rng.choice(["ko", "ru", None])
                oid: list[int] = []
                model[r] = (prof, oid)
                params = _P(16, {"lang_policy_profile": prof, "lang_policy_mthr_delta": 0.0} if prof else {})
                added.append((r, params, [], oid))
        # Random sequential moves (including swaps with unprotected/empty slots!)
        for _ in range(int(rng.integers(0, 4))):
            s, d = int(rng.integers(0, N_SLOTS)), int(rng.integers(0, N_SLOTS))
            if s == d:
                continue
            if rng.random() < 0.5:
                moved.append((s, d, _MD.SWAP))
                sv, dv = model.pop(s, None), model.pop(d, None)
                if sv is not None:
                    model[d] = sv
                if dv is not None:
                    model[s] = dv
            else:
                moved.append((s, d, _MD.UNIDIRECTIONAL))
                sv = model.pop(s, None)
                if sv is not None:
                    model[d] = sv
                else:
                    model.pop(d, None)
        proc2.update_state(_BU(added=added, removed=removed, moved=moved))

        # Mutate random valid tokens or retract on live requests
        for r, (prof, oid) in model.items():
            if prof is not None and len(oid) < 10 and rng.random() < 0.5:
                oid.append(5 if prof == "ko" else 14)
            elif oid and rng.random() < 0.2:
                oid.pop()

        out_l = proc2.apply(torch.zeros((N_SLOTS, 16), dtype=torch.float32))
        for r in range(N_SLOTS):
            entry = model.get(r)
            if entry is None or entry[0] is None:
                assert torch.all(out_l[r] == 0.0), f"Unprotected slot {r} was mutated!"
            else:
                prof = entry[0]
                if prof == "ko":
                    assert torch.isneginf(out_l[r, 11]) and torch.isfinite(out_l[r, 6])
                else:
                    assert torch.isneginf(out_l[r, 6]) and torch.isfinite(out_l[r, 14])


# ---------------------------------------------------------------------------
# 5. SGLang incremental checkpoint parity & cross-registry isolation
# ---------------------------------------------------------------------------

def test_sglang_cross_registry_isolation_and_incremental_checkpoints(tmp_path: Path):
    """Two registries with same profile 'ko' & device 'cpu' but swapped token IDs MUST NEVER collide."""
    @dataclass
    class _Req:
        output_ids: list[int]

    # Registry A: token 1 = Hangul ('안녕'), token 2 = Han ('累计')
    vp_a = VocabPack.from_raw([b"<|im_end|>", "안녕".encode(), "累计".encode()], [3, 1, 1], [0], {0: "<|im_end|>"})
    # Registry B: token 1 = Han ('累计'), token 2 = Hangul ('안녕')
    vp_b = VocabPack.from_raw([b"<|im_end|>", "累计".encode(), "안녕".encode()], [3, 1, 1], [0], {0: "<|im_end|>"})
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    compile_profile_bundle(QualifiedVocab(vp_a, "s", "hf-bytelevel", {}, None, None, "0" * 64), dir_a, ("ko",))
    compile_profile_bundle(QualifiedVocab(vp_b, "s", "hf-bytelevel", {}, None, None, "1" * 64), dir_b, ("ko",))
    proc_a = SGLangLangPolicyProcessor(registry=OperatorTableRegistry(dir_a))
    proc_b = SGLangLangPolicyProcessor(registry=OperatorTableRegistry(dir_b))

    out_a = proc_a(torch.zeros((1, 3)), [{"lang_policy_profile": "ko", "__req__": _Req([])}])
    out_b = proc_b(torch.zeros((1, 3)), [{"lang_policy_profile": "ko", "__req__": _Req([])}])
    assert torch.isfinite(out_a[0, 1]) and torch.isneginf(out_a[0, 2])
    assert torch.isneginf(out_b[0, 1]) and torch.isfinite(out_b[0, 2])

    # Incremental checkpoint handles append -> partial -> retract -> same-length replace identically
    vp_r = _rich_vocab(16)
    dir_r = tmp_path / "r"
    compile_profile_bundle(QualifiedVocab(vp_r, "s", "hf-bytelevel", {}, 1, 2, "2" * 64), dir_r, ("ko",))
    proc_r = SGLangLangPolicyProcessor(registry=OperatorTableRegistry(dir_r))
    req = _Req([])
    param = {"lang_policy_profile": "ko", "lang_policy_max_tokens": 20, "lang_policy_mthr_delta": 0.0, "__req__": req}
    # Append 5, then 8 (mid-Hangul -> only 10 allowed)
    req.output_ids.extend([5, 8])
    o1 = proc_r(torch.zeros((1, 16)), [param])
    assert torch.isfinite(o1[0, 10]) and torch.isneginf(o1[0, 5])
    # Same-length suffix replacement: [5, 8] -> [5, 6] (complete Hangul -> 5 allowed, 10 blocked!)
    req.output_ids[1] = 6
    o2 = proc_r(torch.zeros((1, 16)), [param])
    assert torch.isfinite(o2[0, 5]) and torch.isneginf(o2[0, 10])


# ---------------------------------------------------------------------------
# 6. VisibleStreamGuard chunk invariance (overlapping literals + vectorized parity)
# ---------------------------------------------------------------------------

@given(
    text=st.text(alphabet="ab漢字東京안녕\u0301 ", min_size=1, max_size=12),
    cuts=st.lists(st.integers(min_value=1, max_value=11), max_size=5),
)
@settings(max_examples=100, deadline=None)
def test_visible_stream_guard_chunk_invariance_overlapping_literals(text: str, cuts: list[int]):
    """Regression for Astra counterexample: ('漢', '漢字') must be 100% invariant under any chunk split."""
    lits = ("漢", "漢字", "東京")
    quotas = (2, 2, 2)

    def run_chunks(chunks: list[str]) -> tuple[bool, str]:
        g = VisibleStreamGuard("en", allowed_literals=lits, literal_max_occurrences=quotas)
        try:
            emitted = []
            for ch in chunks:
                emitted.append(g.feed_typed_visible(ch))
            emitted.append(g.finish_typed_visible())
            return True, "".join(emitted)
        except VisibleStreamViolation:
            return False, ""

    ok_whole, out_whole = run_chunks([text])
    pts = sorted({c for c in cuts if 0 < c < len(text)})
    chunks = [text[a:b] for a, b in zip([0] + pts, pts + [len(text)])]
    ok_split, out_split = run_chunks(chunks)
    assert ok_split == ok_whole, f"Chunk invariance broken on {text!r} with chunks {chunks!r}"
    if ok_whole:
        assert out_split == out_whole


@given(text=st.text(alphabet="abc 한글 123\u0301\u3099\u0488\u200d\ufe0f\u202e\u30fc漢字", min_size=1, max_size=30))
@settings(max_examples=80, deadline=None)
def test_visible_stream_guard_fast_path_matches_scalar_oracle(text: str):
    """Formal proof verification: vectorized fast path matches scalar step_reference_root on all strings."""
    cls, nr = build_cp_class_table("ko")
    root: int | None = 0
    for ch in text:
        root = step_reference_root(root, ord(ch), cls, nr)
        if root is None:
            break
    g = VisibleStreamGuard("ko")
    if root is None:
        with pytest.raises(VisibleStreamViolation):
            g.feed_typed_visible(text)
            g.finish_typed_visible()
    else:
        out = g.feed_typed_visible(text) + g.finish_typed_visible()
        assert out == text and g._vis_root == root


# ---------------------------------------------------------------------------
# 7. Routing invariants (Historical bugs 9dcbc3f, 3b446bb, 2ff5cca, e974293)
# ---------------------------------------------------------------------------

def test_routing_invariants_wrappers_negations_media_and_tools():
    # 1. Media in earlier turn abstains in auto and raises in strict
    msgs_media = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}, {"type": "text", "text": "한국어"}]},
        {"role": "user", "content": "이어서 설명해줘"},
    ]
    assert resolve_language_plan({}, msgs_media, operator_enabled=True, engine_certified=True).mode == "off"
    with pytest.raises(ValueError, match="non-text"):
        resolve_language_plan({"language_policy": {"mode": "strict", "target": "ko"}}, msgs_media, operator_enabled=True, engine_certified=True)

    # 2. Negated & attributive directives do NOT select the negated/mentioned language
    msgs_neg = [{"role": "user", "content": "일본어로 작성된 로그를 분석해줘. 중국어로 쓰지 마."}]
    assert resolve_language_plan({}, msgs_neg, operator_enabled=True, engine_certified=True).profile == "ko"

    # 3. Harness wrapper + tools_present NEVER downgrades pure-Latin prompt to Latin-only `en`
    msgs_wrap = [{"role": "user", "content": "<system-reminder>\nYou are an agent.\n</system-reminder>\nfix bug"}]
    assert resolve_language_plan({}, msgs_wrap, operator_enabled=True, engine_certified=True, tools_present=True).mode == "off"

    # 4. Explicit empty preserve=[] prevents heuristic literal widening
    msgs_pres = [{"role": "user", "content": '원문 그대로 유지해줘: "東京"'}]
    plan = resolve_language_plan({"language_policy": {"mode": "auto", "preserve": []}}, msgs_pres, operator_enabled=True, engine_certified=True)
    assert plan.preserve_literals == ()

    # 5. Real-world regression (KSAT chinese1-28 & classical-chinese1-03): unquoted Han (>=4) alongside Hangul -> ko-cjk!
    msgs_zh_exam = [{
        "role": "user",
        "content": "28. 문장 표현이 옳은 것만을 고른 것은?\na. 他一点儿也没喝水。\nb. 我们再等他一点儿吧。\nc. 我一点儿都不讨厌他。\nd. 只有那么一点儿, 够用吗?",
    }]
    p_zh_exam = resolve_language_plan({}, msgs_zh_exam, operator_enabled=True, engine_certified=True, available_profiles=frozenset(("ko", "ko-cjk")))
    assert p_zh_exam.profile == "ko-cjk" and p_zh_exam.use_mthr is False

    # 6. Tool outputs NEVER globally downgrade/relax human Korean protection (Astra/GLM Round 2 consensus):
    #    - `原原原原` or `A=原史 B=原始` in tool output MUST keep `ko` (reasoning protection is via CHAN_THINK, not global ko-cjk!)
    #    - `тест` Cyrillic word in tool output MUST NOT disable Korean protection (`off/multilingual`)!
    for tool_out in ("A=原史\r\nB=原始\r\nC=原源\r\nD=原古\r\n", "原原原原", "ERROR: тест failed"):
        msgs_tool = [
            {"role": "user", "content": "오류를 설명해줘."},
            {"role": "tool", "content": tool_out},
            {"role": "user", "content": "계속 진행해봐."},
        ]
        p_t = resolve_language_plan(
            {}, msgs_tool, operator_enabled=True, engine_certified=True,
            tools_present=True, available_profiles=frozenset(("ko", "ko-cjk")),
        )
        assert p_t.profile == "ko" and p_t.use_mthr is True, f"tool noise relaxed protection for {tool_out!r}: {p_t}"

    # 6b. Repeated single Han char in human turn (`原原原原`, distinct_han=1 < 3) stays `ko`
    p_rep = resolve_language_plan(
        {}, [{"role": "user", "content": "이 오류 로그 원인을 설명해: 原原原原"}],
        operator_enabled=True, engine_certified=True, available_profiles=frozenset(("ko", "ko-cjk")),
    )
    assert p_rep.profile == "ko"

    # 6c. `evaluate_language_drift` normalizes `ko-cjk -> ko` so sealed + ko-cjk passes Korean prose and catches English drift!
    from llm_lang_output.serving import evaluate_language_drift
    v_ok = evaluate_language_drift("한국어 문장으로 자연스럽게 설명하는 답변입니다. 충분한 길이의 한국어 산문이 포함되어 있습니다.", "ko-cjk")
    assert v_ok.passed and v_ok.status == "pass"
    v_en = evaluate_language_drift("This entire answer drifted completely into natural English prose instead of Korean.", "ko-cjk")
    assert not v_en.passed and v_en.status == "drift"

    # 7. Korean + Arabic text abstains (never bans Arabic on an Arabic prompt!)
    msgs_arab = [{"role": "user", "content": "다음 아랍어 문장의 뜻을 설명해줘: هَذَا نَهْرٌ جَمِيلٌ"}]
    p_arab = resolve_language_plan({}, msgs_arab, operator_enabled=True, engine_certified=True, available_profiles=frozenset(("ko", "ko-cjk")))
    assert p_arab.mode == "off" and p_arab.header_value == "off/multilingual"


def test_chan_think_five_invariants_and_all_adapters(tmp_path: Path):
    """Comprehensive Stage 2 verification:
    1. NativePolicySession CHAN_THINK 5 invariants: MTHR suppression, R_min visible reserve,
       -inf </think> -> EMPTY_SUPPORT without mutation, UTF-8 byte boundary guard before </think>,
       template allow_tool round-trip (THINK -> TOOL -> THINK -> VIS), and allow_eos think-only mode.
    2. Proxy injection of think fields across llama_cpp / vllm / sglang.
    3. vLLM V1 & SGLang engine-side `start_in_think` detection from rendered prompt_ids + SGLang complete_only fail-closed.
    """
    toks = [
        b"<|im_end|>", b"<think>", b"</think>", b"<tool_call>", b"</tool_call>",
        b"total", "원시".encode(), "原始".encode(), "原史".encode(),
        bytes([0xE5]), bytes([0x8E]), bytes([0x9F]),  # split UTF-8 bytes for '原' (E5 8E 9F)
    ]
    vp = VocabPack.from_raw(
        toks,
        [3, 3, 3, 3, 3, 1, 1, 1, 1, 6, 6, 6],
        [0],
        {0: "<|im_end|>", 1: "<think>", 2: "</think>", 3: "<tool_call>", 4: "</tool_call>"},
    )
    eng = PolicyEngine("ko", vp)

    # 1a. Simplified CHAN_THINK: retired options fail-closed; MTHR suppressed; UTF-8 boundary + budget only
    for kwargs in (
        {"min_vis_reserve": 1},
        {"allow_tool": True},
        {"allow_eos": True},
    ):
        s_bad = NativePolicySession(eng, max_tokens=5, mthr_delta=2.0, mthr_margin=0.5, tool_open_id=3, tool_close_id=4)
        with pytest.raises(ValueError):
            s_bad.configure_think(1, 2, start_in_think=True, **kwargs)

    sess = NativePolicySession(eng, max_tokens=3, mthr_delta=2.0, mthr_margin=0.5, tool_open_id=3, tool_close_id=4)
    sess.configure_think(1, 2, start_in_think=True)
    assert sess.state()[:3] == (0, CHAN_THINK, 3)

    logits = np.full(eng.vocab_size, -5.0, dtype=np.float32)
    logits[7] = 12.0  # '原始'
    logits[6] = 4.0   # '원시'
    logits[2] = 1.0   # '</think>'
    st, masked = sess.apply_dense_f32(logits)
    assert st == STATUS_OK
    assert masked[7] == pytest.approx(12.0) and masked[6] == pytest.approx(4.0)  # MTHR suppressed
    assert np.isneginf(masked[0]) and np.isneginf(masked[1]) and np.isneginf(masked[3])
    assert sess.accept_token(7) == STATUS_OK  # rem=2
    # rem=2 (rem_after=1): still allows normal tokens (no artificial R_min!) AND </think>(2)
    assert sess.accept_token(7) == STATUS_OK  # rem=1 (rem_after=0)

    # Final budget slot inside THINK (rem=1 -> rem_after=0): allows complete UTF-8 or </think>(2), blocks incomplete lead byte 9 (0xE5)!
    st_f, masked_f = sess.apply_dense_f32(logits)
    assert st_f == STATUS_OK
    assert np.isfinite(masked_f[2]) and np.isfinite(masked_f[7]) and np.isneginf(masked_f[9])

    # If all allowed logits are -inf -> STATUS_EMPTY_SUPPORT and state stays intact!
    lg_ninf = np.full(eng.vocab_size, -np.inf, dtype=np.float32)
    lg_ninf[0] = 10.0  # EOS blocked in THINK
    st_empty, _ = sess.apply_dense_f32(lg_ninf)
    assert st_empty == STATUS_EMPTY_SUPPORT
    assert sess.state()[:3] == (0, CHAN_THINK, 1)

    assert sess.accept_token(2) == STATUS_OK  # </think> -> CHAN_VIS, rem=0
    assert sess.state()[:3] == (0, CHAN_VIS, 0)

    # 1b. UTF-8 byte boundary guard + completion budget inside CHAN_THINK
    sess_u = NativePolicySession(eng, max_tokens=10, mthr_delta=2.0, mthr_margin=0.5, tool_open_id=3, tool_close_id=4)
    sess_u.configure_think(1, 2, start_in_think=True)
    assert sess_u.accept_token(9) == STATUS_OK   # 0xE5
    assert sess_u.accept_token(2) == STATUS_REJECTED_COMMIT  # </think> forbidden mid-UTF-8!
    assert sess_u.accept_token(10) == STATUS_OK  # 0x8E
    assert sess_u.accept_token(2) == STATUS_REJECTED_COMMIT  # still mid-UTF-8!
    assert sess_u.accept_token(11) == STATUS_OK  # 0x9F completes '原'
    assert sess_u.accept_token(2) == STATUS_OK   # </think> now allowed!
    assert sess_u.state()[:3] == (0, CHAN_VIS, 6)
    # VIS after </think>: Han(7) blocked, MTHR boosts '원시'(6)
    logits_v = np.full(eng.vocab_size, -5.0, dtype=np.float32)
    logits_v[7] = 12.0
    logits_v[5] = 4.2
    logits_v[6] = 3.5
    st_v, masked_v = sess_u.apply_dense_f32(logits_v)
    assert st_v == STATUS_OK and np.isneginf(masked_v[7]) and masked_v[6] == pytest.approx(5.5)

    # Budget check: rem=2 (rem_after=1) cannot open 3-byte UTF-8 scalar (needs 2 more bytes)
    sess_b = NativePolicySession(eng, max_tokens=2, mthr_delta=0.0)
    sess_b.configure_think(1, 2, start_in_think=True)
    assert not sess_b.valid_bool_mask()[9]  # 0xE5 needs 2 more tokens > rem_after=1
    assert sess_b.accept_token(9) == STATUS_REJECTED_COMMIT

    # 1c. Protected CH_TOOL (tool_protect_body=True): blocks Han(7), allows ASCII(5)/Hangul(6), </tool_call>(4) at ROOT only, MTHR=0
    sess_tp = NativePolicySession(eng, max_tokens=6, mthr_delta=2.0, mthr_margin=0.5, tool_open_id=3, tool_close_id=4, tool_protect_body=True, extra_allow=(7,))
    assert sess_tp.accept_token(3) == STATUS_OK  # enter protected CH_TOOL
    assert sess_tp.state()[1] == CHAN_TOOL
    lt = np.full(eng.vocab_size, -5.0, dtype=np.float32)
    lt[7] = 12.0  # '原始' MUST be blocked inside protected CH_TOOL even if in extra_allow!
    lt[6] = 3.5   # '원시' allowed, NO MTHR boost inside TOOL
    lt[5] = 4.2   # 'total' allowed
    lt[4] = 1.0   # '</tool_call>' allowed at root
    st_tp, m_tp = sess_tp.apply_dense_f32(lt)
    assert st_tp == STATUS_OK
    assert np.isneginf(m_tp[7]) and np.isneginf(m_tp[0]) and np.isneginf(m_tp[3])
    assert m_tp[6] == pytest.approx(3.5) and m_tp[5] == pytest.approx(4.2) and m_tp[4] == pytest.approx(1.0)
    assert sess_tp.accept_token(7) == STATUS_REJECTED_COMMIT
    assert sess_tp.accept_token(6) == STATUS_OK
    assert sess_tp.accept_token(4) == STATUS_OK
    assert sess_tp.state()[1] == CHAN_VIS

    # 2. Proxy injection + vLLM V1 + SGLang end-to-end THINK + protected TOOL + forward turn channel wiring
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 3, 4, "0" * 64, think_open_id=1, think_close_id=2)
    compile_profile_bundle(qv, tmp_path, ("ko",))
    reg = OperatorTableRegistry(tmp_path)
    assert reg.manifest.think_open_id == 1 and reg.manifest.think_close_id == 2

    cfg_l = ProxyConfig(backend="llama_cpp", upstream_url="http://127.0.0.1:1", registry=reg, start_in_think=True)
    _, fwd_l = prepare_request(
        {
            "messages": [{"role": "user", "content": "안녕"}],
            "tools": [{"type": "function", "function": {"name": "write"}}],
            "language_policy": {"mode": "strict", "target": "ko", "tool_policy": "ascii_plus_target"},
        },
        cfg_l,
    )
    assert fwd_l["lang_policy"]["think_open_id"] == 1 and fwd_l["lang_policy"]["think_close_id"] == 2
    assert fwd_l["lang_policy"]["start_in_think"] is True
    assert fwd_l["lang_policy"]["tool_protect_body"] is True
    # ProxyConfig with retired think_min_vis_reserve=1 MUST fail closed!
    cfg_bad = ProxyConfig(backend="llama_cpp", upstream_url="http://127.0.0.1:1", registry=reg, start_in_think=True, think_min_vis_reserve=1)
    with pytest.raises(ValueError, match="retired think options"):
        prepare_request({"messages": [{"role": "user", "content": "안녕"}]}, cfg_bad)

    # 3a. vLLM V1 engine-side forward turn channel detection (THINK, stale prior turn isolation, forced <tool_call>, protected TOOL)
    from types import SimpleNamespace
    proc_v = LangPolicyLogitsProcessor(device=torch.device("cpu"), registry=reg)
    out_v: list[int] = []
    params_v = SimpleNamespace(
        max_tokens=6,
        extra_args={
            "lang_policy_profile": "ko",
            "lang_policy_think_open_id": 1,
            "lang_policy_think_close_id": 2,
            "lang_policy_tool_open_id": 3,
            "lang_policy_tool_close_id": 4,
            "lang_policy_start_in_think": False,
        },
    )
    bu = SimpleNamespace(removed=[], added=[(0, params_v, [5, 1], out_v)], moved=[])
    proc_v.update_state(bu)
    t_logits = torch.full((1, eng.vocab_size), -5.0, dtype=torch.float32)
    t_logits[0, 7] = 12.0  # '原始'
    t_logits[0, 6] = 4.0   # '원시'
    res_v = proc_v.apply(t_logits.clone())
    assert float(res_v[0, 7]) == pytest.approx(12.0) and float(res_v[0, 6]) == pytest.approx(4.0)  # Inside THINK!
    out_v.extend([7, 2])  # Emit '原始' then '</think>'
    res_v2 = proc_v.apply(t_logits.clone())
    assert torch.isneginf(res_v2[0, 7]) and float(res_v2[0, 6]) == pytest.approx(6.0)  # Back in VIS with MTHR!

    # Forced <tool_call> in prompt with TOOL-only (think disabled) + tool_protect_body=True!
    out_v_ft: list[int] = []
    params_v_ft = SimpleNamespace(
        max_tokens=6,
        extra_args={
            "lang_policy_profile": "ko",
            "lang_policy_tool_open_id": 3,
            "lang_policy_tool_close_id": 4,
            "lang_policy_tool_protect_body": True,
        },
    )
    proc_v.update_state(SimpleNamespace(removed=[0], added=[(0, params_v_ft, [5, 3], out_v_ft)], moved=[]))
    res_v_ft = proc_v.apply(t_logits.clone())
    # Inside protected CHAN_TOOL: Han(7) blocked, Hangul(6) unboosted (4.0), </tool_call>(4) allowed, EOS(0) blocked
    assert torch.isneginf(res_v_ft[0, 7]) and float(res_v_ft[0, 6]) == pytest.approx(4.0) and torch.isfinite(res_v_ft[0, 4]) and torch.isneginf(res_v_ft[0, 0])

    # 3b. SGLang engine-side detection + complete_only fail-closed when THINK is requested
    proc_s = SGLangLangPolicyProcessor(registry=reg)
    req_s = SimpleNamespace(origin_input_ids=[5, 1], output_ids=[])
    p_s = {
        "__req__": req_s,
        "lang_policy_profile": "ko",
        "lang_policy_max_tokens": 6,
        "lang_policy_think_open_id": 1,
        "lang_policy_think_close_id": 2,
    }
    res_s = proc_s(t_logits.clone(), [p_s])
    assert float(res_s[0, 7]) == pytest.approx(12.0)  # Detected start_in_think from origin_input_ids!
    req_s.output_ids.extend([7, 2])
    res_s2 = proc_s(t_logits.clone(), [p_s])
    assert torch.isneginf(res_s2[0, 7]) and float(res_s2[0, 6]) == pytest.approx(6.0)

    # SGLang stateless/complete_only MUST reject THINK requests fail-closed!
    with pytest.raises(RuntimeError, match="complete_only_unsupported_with_think"):
        proc_s(t_logits.clone(), [{**p_s, "__req__": None}])

    # 3c. P1-5: vLLM & SGLang clamp policy budget to engine's real max_tokens / max_new_tokens (=2 -> blocks 3-byte UTF-8 lead 0xE5(9)!)
    out_v_cap: list[int] = []
    params_v_cap = SimpleNamespace(
        max_tokens=2,
        extra_args={
            "lang_policy_profile": "ko",
            "lang_policy_max_tokens": 4096,
            "lang_policy_think_open_id": 1,
            "lang_policy_think_close_id": 2,
        },
    )
    proc_v.update_state(SimpleNamespace(removed=[0], added=[(0, params_v_cap, [5, 1], out_v_cap)], moved=[]))
    res_v_cap = proc_v.apply(t_logits.clone())
    assert torch.isfinite(res_v_cap[0, 2]) and torch.isneginf(res_v_cap[0, 9])

    req_s_cap = SimpleNamespace(
        origin_input_ids=[5, 1],
        output_ids=[],
        sampling_params=SimpleNamespace(max_new_tokens=2),
    )
    res_s_cap = proc_s(t_logits.clone(), [{**p_s, "__req__": req_s_cap, "lang_policy_max_tokens": 4096}])
    assert torch.isfinite(res_s_cap[0, 2]) and torch.isneginf(res_s_cap[0, 9])

    # 3d. Strict extra_allow validation: rejects control(12), empty NORMAL(13), lone BYTE 0xC4(14), continuation 0x8E(10), EOS(0); accepts complete UTF-8 '原始'(7)
    toks_ctrl = list(toks) + [b"<|dummy_ctrl|>", b"", b"\xc4"]  # 12=control(4), 13=empty(1), 14=partial BYTE 0xC4(6)
    vp_ctrl = VocabPack.from_raw(
        toks_ctrl,
        [3, 3, 3, 3, 3, 1, 1, 1, 1, 6, 6, 6, 4, 1, 6],
        [0],
        {0: "<|im_end|>", 1: "<think>", 2: "</think>", 3: "<tool_call>", 4: "</tool_call>", 12: "<|dummy_ctrl|>"},
    )
    eng_ctrl = PolicyEngine("ko", vp_ctrl)
    for bad_ea in (0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 14):
        with pytest.raises(ValueError):
            NativePolicySession(eng_ctrl, max_tokens=6, mthr_delta=0.0, tool_open_id=3, tool_close_id=4, extra_allow=(bad_ea,))
    sess_ea = NativePolicySession(eng_ctrl, max_tokens=6, mthr_delta=0.0, tool_open_id=3, tool_close_id=4, extra_allow=(7,))
    assert sess_ea.accept_token(7) == STATUS_OK  # complete UTF-8 '原始' allowed in VIS at ROOT

    # 3e. P2-1: Empty NORMAL token (13) mask & accept_token MUST agree (both reject mid-UTF-8 and at root in THINK)
    sess_emp = NativePolicySession(eng_ctrl, max_tokens=6, mthr_delta=0.0)
    sess_emp.configure_think(1, 2, start_in_think=True)
    assert not sess_emp.valid_bool_mask()[13]
    assert sess_emp.accept_token(13) == STATUS_REJECTED_COMMIT
    assert sess_emp.accept_token(9) == STATUS_OK  # 0xE5 mid-UTF-8
    assert not sess_emp.valid_bool_mask()[13]
    assert sess_emp.accept_token(13) == STATUS_REJECTED_COMMIT

    # 3f. P1-4: patch_llama_cpp_checkout upgrades BOTH 3509edc-style V1 AND 267e080-style V1 checkouts cleanly to V2
    from llm_lang_output.adapters.llama_cpp.patch_llama_cpp import _MARKER, _MARKER_V1, _PATCH_SPECS
    for variant_idx in (0, 1):
        v1_tree = tmp_path / f"llama_v1_{variant_idx}"
        (v1_tree / "common").mkdir(parents=True)
        (v1_tree / "tools" / "server").mkdir(parents=True)
        for rel, repls in _PATCH_SPECS:
            parts = []
            for _, _, v2, v1_tuple in repls:
                if not v1_tuple:
                    parts.append(v2)
                else:
                    parts.append(v1_tuple[min(variant_idx, len(v1_tuple) - 1)])
            (v1_tree / rel).write_text("\n".join(parts) + "\n", encoding="utf-8")
        touched_up = patch_llama_cpp_checkout(v1_tree)
        assert "common/common.h" in touched_up and "common/sampling.cpp" in touched_up and "tools/server/server-schema.cpp" in touched_up
        for rel in ("common/common.h", "common/sampling.cpp", "tools/server/server-schema.cpp"):
            txt = (v1_tree / rel).read_text(encoding="utf-8")
            assert _MARKER in txt and _MARKER_V1 not in txt
        assert "lang_policy_think_open_id" in (v1_tree / "common/common.h").read_text(encoding="utf-8")
        assert "llama_sampler_lang_policy_observe_prompt" in (v1_tree / "common/sampling.cpp").read_text(encoding="utf-8")
        # Second run is strictly idempotent (zero source rewrites)
        touched_again = patch_llama_cpp_checkout(v1_tree)
        assert all(p.startswith("common/") and p.endswith((".hpp", ".h", ".cpp")) and "sampling.cpp" not in p and "common.h" not in p for p in touched_again)


# ---------------------------------------------------------------------------
# 8. Proxy trust boundary, multi-line SSE, per-choice guards, sealed, budget=0
# ---------------------------------------------------------------------------

def test_proxy_trust_boundary_multiline_sse_per_choice_and_sealed(tmp_path: Path):
    vp = _rich_vocab(16)
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 1, 2, "0" * 64)
    compile_profile_bundle(qv, tmp_path, ("ko", "en"))
    reg = OperatorTableRegistry(tmp_path)

    # 1. SGLang without serialized processor string MUST fail closed
    cfg_sg_bad = ProxyConfig(backend="sglang", upstream_url="http://127.0.0.1:1", registry=reg, sglang_processor_str=None)
    with pytest.raises(ValueError, match="sglang_processor_str"):
        prepare_request({"messages": [{"role": "user", "content": "안녕"}]}, cfg_sg_bad)

    # 2. Zero budget is preserved (never overwritten to 4096) & caller nested dicts are NOT mutated!
    telem = tmp_path / "telemetry.jsonl"
    cfg_ll = ProxyConfig(backend="llama_cpp", upstream_url="http://127.0.0.1:1", registry=reg, telemetry_log=telem)
    caller_body = {
        "messages": [{"role": "user", "content": "안녕"}],
        "max_tokens": 0,
        "extra_body": {"lang_policy": {"profile": "en"}},
    }
    plan, fwd = prepare_request(caller_body, cfg_ll)
    assert fwd["lang_policy"]["max_tokens"] == 0
    assert "lang_policy" in caller_body["extra_body"], "Caller nested dict was mutated!"
    assert telem.exists() and '"profile":"ko"' in telem.read_text(encoding="utf-8")

    # 3. Sealed mode rejected on streaming at admission
    with pytest.raises(ValueError, match="sealed"):
        prepare_request({"stream": True, "language_policy": {"mode": "sealed", "target": "ko"}, "messages": [{"role": "user", "content": "안녕"}]}, cfg_ll)

    # 4. Live proxy checks: route allowlist, multi-line SSE, malformed JSON fail-closed, per-choice isolation!
    upstream_hits: list[str] = []

    class _MockUp(BaseHTTPRequestHandler):
        def log_message(self, *a): return
        def do_GET(self):
            upstream_hits.append(f"GET {self.path}")
            self.send_response(200); self.end_headers(); self.wfile.write(b"{}")
        def do_POST(self):
            upstream_hits.append(f"POST {self.path}")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
            scenario = body.get("model")
            if scenario == "multiline_and_choices":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                # Multi-line JSON event across two data: lines (CRLF) + choice 0 base 'a', choice 1 leading combining mark U+0301 (MUST FAIL!)
                self.wfile.write(b'data: {"choices":[\r\ndata: {"index":0,"delta":{"content":"a"}}]}\r\n\r\n')
                self.wfile.write(b'data: {"choices":[{"index":1,"delta":{"content":"\xcc\x81"}}]}\r\n\r\n')
                self.wfile.write(b"data: [DONE]\r\n\r\n")
            elif scenario == "malformed_sse":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b"data: {not-valid-json \xe7\xb4\xaf}\n\n")
                self.wfile.write(b"data: [DONE]\n\n")
            elif scenario == "sealed_drift":
                raw = json.dumps({"choices": [{"index": 0, "message": {"role": "assistant", "content": "This entire paragraph is written strictly in English prose instead of Korean."}}]}).encode()
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(raw))); self.end_headers()
                self.wfile.write(raw)

    up = ThreadingHTTPServer(("127.0.0.1", 0), _MockUp)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    prx = create_proxy_server("127.0.0.1", 0, ProxyConfig(backend="llama_cpp", upstream_url=f"http://127.0.0.1:{up.server_address[1]}", registry=reg))
    threading.Thread(target=prx.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{prx.server_address[1]}"
    try:
        # Disallowed GET & POST routes MUST 404 without hitting upstream
        for method, path in (("GET", "/admin/secret"), ("POST", "/generate"), ("POST", "/v1/completions")):
            req = urllib.request.Request(base + path, data=(b"{}" if method == "POST" else None), method=method, headers={"Content-Type": "application/json"})
            with pytest.raises(urllib.error.HTTPError) as ei:
                urllib.request.urlopen(req, timeout=5)
            assert ei.value.code == 404
        assert upstream_hits == [], f"Disallowed route reached upstream: {upstream_hits}"

        # Per-choice isolation: base 'a' in choice 0 MUST NOT authorize leading combining mark in choice 1!
        req1 = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({"model": "multiline_and_choices", "stream": True, "messages": [{"role": "user", "content": "안녕"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req1, timeout=5) as r1:
            txt1 = r1.read().decode("utf-8")
            assert "VisibleStreamViolation" in txt1 and "[DONE]" in txt1

        # Malformed JSON in protected SSE MUST NOT pass raw unvalidated Han payload through!
        req2 = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({"model": "malformed_sse", "stream": True, "messages": [{"role": "user", "content": "안녕"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req2, timeout=5) as r2:
            txt2 = r2.read().decode("utf-8")
            assert "VisibleStreamViolation" in txt2 and "累" not in txt2

        # Sealed non-streaming catches same-script English drift when target is Korean!
        req3 = urllib.request.Request(
            base + "/v1/chat/completions",
            data=json.dumps({"model": "sealed_drift", "language_policy": {"mode": "sealed", "target": "ko"}, "messages": [{"role": "user", "content": "한국어로 답해줘"}]}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as ei3:
            urllib.request.urlopen(req3, timeout=5)
        assert ei3.value.code == 502
    finally:
        prx.shutdown(); prx.server_close()
        up.shutdown(); up.server_close()


# ---------------------------------------------------------------------------
# 9. Tokenizer qualification fail-closed & atomic patcher preflight
# ---------------------------------------------------------------------------

def test_tokenizer_qualification_rejects_reordered_sequence_bad_roles_and_deep_gguf(tmp_path: Path):
    # 1. Duplicate/reordered HF Sequence rejected
    bad_seq = tmp_path / "bad_seq.json"
    bad_seq.write_text(json.dumps({
        "model": {"type": "BPE", "vocab": {"▁a": 0}},
        "decoder": {"type": "Sequence", "decoders": [
            {"type": "Fuse"}, {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
        ]},
        "added_tokens": [{"id": 1, "content": "</s>", "special": True}],
    }), encoding="utf-8")
    with pytest.raises(UnsupportedTokenizerError):
        load_hf_tokenizer(bad_seq)

    # 2. Non-special added token spelled "</s>" is NOT auto-promoted to EOS
    nonspec = tmp_path / "nonspec.json"
    nonspec.write_text(json.dumps({
        "model": {"type": "BPE", "vocab": {"a": 0}},
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [{"id": 1, "content": "</s>", "special": False}],
    }), encoding="utf-8")
    with pytest.raises(UnsupportedTokenizerError, match="EOS"):
        load_hf_tokenizer(nonspec)

    # 3. GGUF mismatched token_type array length rejected (not silently treated as all-NORMAL!)
    from tests.test_tokenizers import _write_gguf
    bad_gguf = tmp_path / "bad_types.gguf"
    _write_gguf(bad_gguf, [
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.tokens", 9, (8, ["a", "<|im_end|>"])),
        ("tokenizer.ggml.token_type", 9, (5, [1])),  # length 1 != 2
        ("tokenizer.ggml.eos_token_id", 4, 1),
    ])
    with pytest.raises(UnsupportedTokenizerError, match="length mismatch"):
        load_gguf_tokenizer(bad_gguf)


def test_llama_patcher_preflight_is_atomic(tmp_path: Path):
    """If a late anchor fails, ZERO files may be copied or modified."""
    (tmp_path / "common").mkdir()
    (tmp_path / "tools" / "server").mkdir(parents=True)
    (tmp_path / "common" / "CMakeLists.txt").write_text("    sampling.cpp\n    sampling.h\n", encoding="utf-8")
    (tmp_path / "common" / "common.h").write_text("    bool backend_sampling = false;\n", encoding="utf-8")
    (tmp_path / "common" / "sampling.cpp").write_text('#include "sampling.h"\n', encoding="utf-8")
    (tmp_path / "tools" / "server" / "server-schema.cpp").write_text("broken\n", encoding="utf-8")
    (tmp_path / "tools" / "server" / "server-context.cpp").write_text("broken\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="Anchor"):
        patch_llama_cpp_checkout(tmp_path)
    # Verify ZERO side effects!
    assert not (tmp_path / "common" / "lang_policy_dfa.hpp").exists()
    assert "llama_sampler_lang_policy" not in (tmp_path / "common" / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "LLM_LANG_OUTPUT_PATCH_V1" not in (tmp_path / "common" / "common.h").read_text(encoding="utf-8")


def test_profile_v4_ascii_latin_only_and_mthr_saturation():
    from llm_lang_output.ucd import CP_FORBIDDEN, PROFILES, load_ucd
    db = load_ucd()
    latn_id = db.script_codes.index("Latn")
    for prof in ("ko", "ko-cjk", "ja", "zh-Hans", "zh-Hant", "ru", "uk", "sr-Cyrl"):
        assert PROFILES[prof].ascii_latin_only is True
        assert PROFILES[prof].version == "q4lp-profile-v4"
        cls, _ = build_cp_class_table(prof)
        non_ascii_latn = int(((db.script_id[0x80:] == latn_id) & (cls[0x80:] != CP_FORBIDDEN)).sum())
        ascii_latn = int(((db.script_id[:0x80] == latn_id) & (cls[:0x80] != CP_FORBIDDEN)).sum())
        assert non_ascii_latn == 0 and ascii_latn == 52
    for bad in ("cụ", "nhóm", "görün", "bí", "clássico", "Đ", "café", "Ａ"):
        assert not reference_allowed_bytes(bad.encode(), "ko")
    for good in ("hello", "°", "×", "—", "μ", "Ω", "π", "한글"):
        assert reference_allowed_bytes(good.encode(), "ko")

    # MTHR float32 saturation counterexample: v=nextafterf(FLT_MAX,0), delta=3*2^103 -> FLT_MAX (never +inf!)
    vp = _rich_vocab(16)
    eng = PolicyEngine("ko", vp)
    fmax = np.float32(np.finfo(np.float32).max)
    v_edge = np.nextafter(fmax, np.float32(0.0))
    delta = np.float32(3.0 * (2.0 ** 103))
    with np.errstate(over="ignore"):
        assert np.isinf(np.float32(v_edge + delta))
    sess = NativePolicySession(eng, max_tokens=5, mthr_delta=float(delta), mthr_margin=0.5)
    logits = np.full(eng.vocab_size, -10.0, dtype=np.float32)
    logits[6] = v_edge  # Hangul '누적'
    logits[11] = fmax   # forbidden Han '累计'
    st, masked = sess.apply_dense_f32(logits)
    assert st == STATUS_OK and not np.any(np.isposinf(masked)) and masked[6] == fmax


def test_serving_translation_directive_cautionary_han_tool_policy_and_sealed_preserve(tmp_path: Path):
    # 1. English translation directive with Windows path -> strict ko + MTHR
    p1 = resolve_language_plan(
        {},
        [{"role": "user", "content": r"Translate the file C:\work2\idol mode\ee_work\subbatches\sub_018.txt from English to Korean and save to sub_018.ko.txt."}],
        operator_enabled=True,
        engine_certified=True,
        tools_present=True,
        available_profiles={"ko", "ko-cjk", "en"},
    )
    assert p1.mode == "strict" and p1.profile == "ko" and p1.use_mthr is True

    # 2. Bare 'to Korean' without translate verb MUST NOT falsely trigger ko
    p2 = resolve_language_plan(
        {},
        [{"role": "user", "content": "Send this invoice to Korean Air support."}],
        operator_enabled=True,
        engine_certified=True,
        available_profiles={"ko", "en"},
    )
    assert p2.profile != "ko"

    # 3. Cautionary Han examples ('东西/然后') in Korean prompt stay strict ko + MTHR (not ko-cjk)
    p3 = resolve_language_plan(
        {},
        [{"role": "user", "content": "한자 누출 주의 (东西/然后 같은 중국어 금지). 자연스러운 한국어로 번역해."}],
        operator_enabled=True,
        engine_certified=True,
        available_profiles={"ko", "ko-cjk", "en"},
    )
    assert p3.mode == "strict" and p3.profile == "ko" and p3.use_mthr is True

    # 4. tool_policy="ascii_plus_target" allowed only with explicit target=ko
    p4 = resolve_language_plan(
        {"language_policy": {"mode": "strict", "target": "ko", "tool_policy": "ascii_plus_target"}},
        [{"role": "user", "content": "Translate to Korean"}],
        operator_enabled=True,
        engine_certified=True,
        tools_present=True,
        available_profiles={"ko", "en"},
    )
    assert p4.tool_policy == "ascii_plus_target"
    with pytest.raises(ValueError, match="tool_policy='ascii_plus_target'"):
        resolve_language_plan(
            {"language_policy": {"mode": "strict", "target": "en", "tool_policy": "ascii_plus_target"}},
            [{"role": "user", "content": "Hello"}],
            operator_enabled=True,
            engine_certified=True,
            available_profiles={"ko", "en"},
        )

    # 5. Proxy sealed + profile-forbidden preserve literal fails closed with ValueError (HTTP 400)
    vp = _rich_vocab(16)
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 1, 2, "0" * 64)
    compile_profile_bundle(qv, tmp_path, ("ko", "en"))
    reg = OperatorTableRegistry(tmp_path)
    cfg = ProxyConfig(backend="llama_cpp", upstream_url="http://127.0.0.1:1", registry=reg)
    with pytest.raises(ValueError, match="forbidden by profile"):
        prepare_request(
            {
                "messages": [{"role": "user", "content": "한국어로 답해"}],
                "language_policy": {"mode": "sealed", "target": "ko", "preserve": ["漢"]},
            },
            cfg,
        )

    # 6. Multimodal image handling: default image_input_certified=False abstains; certified=True preserves text & follow-ups while keeping audio/video/file fail-closed
    img_msgs = [
        {"role": "user", "content": "아이돌 매니저 한글패치 점검"},
        {"role": "assistant", "content": "진행할게."},
        {
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                {"type": "input_text", "text": "텍스트는 여전히 작업이 미비함."},
            ],
        },
    ]
    p_uncert, _ = prepare_request({"messages": img_msgs}, cfg)
    assert p_uncert.profile is None and p_uncert.header_value == "off/non-text" and p_uncert.img_cur is True and p_uncert.img_hist is False

    cfg_img = ProxyConfig(backend="llama_cpp", upstream_url="http://127.0.0.1:1", registry=reg, image_input_certified=True)
    p_cert, fwd_cert = prepare_request({"messages": img_msgs}, cfg_img)
    assert p_cert.mode == "strict" and p_cert.profile == "ko" and p_cert.img_cur is True and p_cert.img_hist is False
    assert fwd_cert["lang_policy"]["profile"] == "ko"

    followup_msgs = img_msgs + [{"role": "assistant", "content": "확인했어."}, {"role": "user", "content": "다음 작업 진행해줘."}]
    p_fup, fwd_fup = prepare_request({"messages": followup_msgs}, cfg_img)
    assert p_fup.mode == "strict" and p_fup.profile == "ko" and p_fup.img_cur is False and p_fup.img_hist is True
    assert fwd_fup["lang_policy"]["profile"] == "ko"

    for bad_msgs in (
        [{"role": "user", "content": [{"type": "input_audio", "data": "AAAA"}, {"type": "text", "text": "한국어"}]}],
        [{"role": "assistant", "content": [{"type": "unknown_widget"}]}, {"role": "user", "content": "한국어"}],
        [{"role": "tool", "content": [12]}, {"role": "user", "content": "한국어"}],
        [{"role": "user", "content": [{"type": "tool_result", "content": [{"type": "input_file", "file_id": "f"}]}]}, {"role": "user", "content": "한국어"}],
        [{"role": "user", "content": [{"type": "tool_result", "content": {"type": "input_file"}}]}, {"role": "user", "content": "한국어"}],
        [{"role": "user", "content": [{"type": "function_call_output", "output": [{"type": "input_file"}]}]}, {"role": "user", "content": "한국어"}],
        [{"role": "user", "content": [{"type": "function_call_output", "output": None}]}, {"role": "user", "content": "한국어"}],
        [{"role": "user", "content": [{"type": "tool_result", "content": None}]}, {"role": "user", "content": "한국어"}],
        [{"role": "user", "content": [{"type": []}]}, {"role": "user", "content": "한국어"}],
        [{"role": "user", "content": [{"type": "tool_result", "content": [{"type": {}}]}]}, {"role": "user", "content": "한국어"}],
    ):
        p_bad, _ = prepare_request({"messages": bad_msgs}, cfg_img)
        assert p_bad.profile is None and p_bad.header_value == "off/non-text"
        p_off, _ = prepare_request({"messages": bad_msgs, "language_policy": {"mode": "off"}}, cfg_img)
        assert p_off.mode == "off"
        with pytest.raises(ValueError, match="non-text"):
            prepare_request({"messages": bad_msgs, "language_policy": {"mode": "strict", "target": "ko"}}, cfg_img)

    # Non-dict message items: proxy raises clean ValueError (HTTP 400), serving.py never raises AttributeError even in mode=off.
    for bad_top in ([None], [None, {"role": "user", "content": "한국어"}]):
        with pytest.raises(ValueError, match="array of objects"):
            prepare_request({"messages": bad_top, "language_policy": {"mode": "off"}}, cfg_img)
        with pytest.raises(ValueError, match="array of objects"):
            prepare_request({"messages": bad_top}, cfg_img)
        p_direct_off = resolve_language_plan({"language_policy": {"mode": "off"}}, bad_top, operator_enabled=True, engine_certified=True, image_input_certified=True)
        assert p_direct_off.mode == "off"
        p_direct_auto = resolve_language_plan({}, bad_top, operator_enabled=True, engine_certified=True, image_input_certified=True)
        assert p_direct_auto.header_value == "off/non-text"
        with pytest.raises(ValueError, match="non-text"):
            resolve_language_plan({"language_policy": {"mode": "strict", "target": "ko"}}, bad_top, operator_enabled=True, engine_certified=True, image_input_certified=True)

    p_early, _ = prepare_request({"messages": followup_msgs, "logprobs": True}, cfg_img)
    assert p_early.header_value == "off/logprobs" and p_early.img_cur is False and p_early.img_hist is True
