"""Factored C++20 policy runtime, NativePolicySession (CH_TOOL+budget+MTHR), ExactSpanOverlay, and VisibleStreamGuard."""
from __future__ import annotations
import base64
import ctypes as C
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
import struct
import sys
import numpy as np
from .ucd import (
    CP_BASE_CYRL, CP_NEUTRAL, DEFAULT_UCD_DIR, PROFILES, UCD_VERSION,
    build_cp_class_table, load_ucd, step_reference_root,
)

INVALID_STATE, DIST_INF = 0xFFFF, 0xFFFF
(STATUS_OK, STATUS_EMPTY_SUPPORT, STATUS_NON_FINITE, STATUS_INVALID_STATE,
 STATUS_BUDGET_EXCEEDED, STATUS_REJECTED_COMMIT, STATUS_INVALID_FORMAT,
 STATUS_UNSUPPORTED_SUBSET_MTHR) = range(8)
CHAN_VIS, CHAN_TOOL, CHAN_THINK = 0, 1, 2
NO_TOOL_TOKEN = 0xFFFFFFFF

_EXT = ".dll" if sys.platform == "win32" else (".dylib" if sys.platform == "darwin" else ".so")
_PKG_DLL_PATH = Path(__file__).resolve().parent / f"lang_policy{_EXT}"
_REPO_DLL_PATH = Path(__file__).resolve().parent.parent / "native" / f"lang_policy{_EXT}"
_LIB: C.CDLL | None = None


def _resolve_native_lib_path() -> Path:
    if _PKG_DLL_PATH.exists():
        return _PKG_DLL_PATH
    if _REPO_DLL_PATH.exists():
        return _REPO_DLL_PATH
    raise FileNotFoundError(
        f"Native library not found at {_PKG_DLL_PATH} or {_REPO_DLL_PATH}. "
        "Run `pip install .` or compile native/lang_policy_capi.cpp."
    )


def _get_lib() -> C.CDLL:
    global _LIB
    if _LIB is None:
        lib = C.CDLL(str(_resolve_native_lib_path()))
        u8p, u16p, u32p, u64p, i32p, i64p, f32p = (
            C.POINTER(t) for t in (C.c_uint8, C.c_uint16, C.c_uint32, C.c_uint64, C.c_int32, C.c_int64, C.c_float)
        )
        sigs = {
            "q4lp_compile": ([u8p, C.c_uint16, C.c_uint32, u32p, u8p, u8p, u32p, C.c_uint32], C.c_void_p),
            "q4lp_deserialize": ([u8p, C.c_uint64], C.c_void_p),
            "q4lp_free": ([C.c_void_p], None),
            "q4lp_stats": ([C.c_void_p, u32p, u16p, u16p, u16p, u32p, u32p, u32p, u64p, u64p], None),
            "q4lp_step_bytes": ([C.c_void_p, C.c_uint16, u8p, C.c_uint32], C.c_uint16),
            "q4lp_advance_token": ([C.c_void_p, C.c_uint16, C.c_uint32], C.c_uint16),
            "q4lp_closing_distance": ([C.c_void_p, C.c_uint16], C.c_uint16),
            "q4lp_is_allowed": ([C.c_void_p, C.c_uint16, C.c_uint32, C.c_uint32], C.c_int32),
            "q4lp_fill_valid_bitset": ([C.c_void_p, C.c_uint16, C.c_uint32, u64p], None),
            "q4lp_fill_complete_only_bitset": ([C.c_void_p, u64p], None),
            "q4lp_fill_target_script_bitset": ([C.c_void_p, u64p], None),
            "q4lp_fill_normal_byte_bitset": ([C.c_void_p, u64p], None),
            "q4lp_sample_greedy": ([C.c_void_p, f32p, C.c_uint16, C.c_uint32, i32p], C.c_int32),
            "q4lp_sample_greedy_scalar": ([C.c_void_p, f32p, C.c_uint16, C.c_uint32, i32p], C.c_int32),
            "q4lp_sample_greedy_mthr": ([C.c_void_p, f32p, C.c_uint16, C.c_uint32, C.c_float, i32p, i32p], C.c_int32),
            "q4lp_speculative_verify_prob": ([C.c_void_p, C.c_uint16, C.c_uint32, f32p, f32p, C.c_uint32, C.c_double, C.c_double, i32p, i32p], C.c_int32),
            "q4lp_commit_tokens": ([C.c_void_p, u16p, i32p, C.c_int32, C.c_uint32, i64p], C.c_int32),
            "q4lp_serialize": ([C.c_void_p, C.POINTER(u8p)], C.c_uint64),
            "q4lp_free_buf": ([u8p], None),
            "q4lp_verify_exhaustive_equivalence": ([C.c_void_p, C.c_uint32], C.c_uint64),
            "q4lp_verify_all_codepoints": ([C.c_void_p, u8p], C.c_uint64),
            "lp_session_create": ([C.c_void_p, C.c_uint32, C.c_float, C.c_float, C.c_uint32, C.c_uint32, u32p, C.c_uint32], C.c_void_p),
            "lp_session_clone": ([C.c_void_p], C.c_void_p),
            "lp_session_set_think_tokens": ([C.c_void_p, C.c_uint32, C.c_uint32, C.c_int32], None),
            "lp_session_configure_think": ([C.c_void_p, C.c_uint32, C.c_uint32, C.c_int32, C.c_uint32, C.c_int32, C.c_int32], None),
            "lp_session_set_tool_policy": ([C.c_void_p, C.c_int32], C.c_int32),
            "lp_session_set_initial_channel": ([C.c_void_p, C.c_uint8], C.c_int32),
            "lp_session_observe_prompt_token": ([C.c_void_p, C.c_uint32, C.c_int64], None),
            "lp_session_reset": ([C.c_void_p, C.c_uint32], None),
            "lp_session_free": ([C.c_void_p], None),
            "lp_session_apply_dense_f32": ([C.c_void_p, f32p, C.c_uint32], C.c_int32),
            "lp_session_accept_token": ([C.c_void_p, C.c_uint32], C.c_int32),
            "lp_session_fill_mask": ([C.c_void_p, u64p], C.c_int32),
            "lp_session_state": ([C.c_void_p, u16p, u8p, u32p, i32p], C.c_int32),
            "lp_session_stats": ([C.c_void_p, u64p, u64p, u64p, u64p, u64p], None),
        }
        for name, (args, res) in sigs.items():
            fn = getattr(lib, name)
            fn.argtypes, fn.restype = args, res
        _LIB = lib
    return _LIB


def _check_u16_state(state: int, limit: int) -> None:
    if isinstance(state, bool) or not isinstance(state, int) or not (0 <= state < limit):
        raise ValueError(f"state {state!r} out of range [0, {limit})")


def _check_u32_budget(val: int, name: str = "remaining") -> None:
    if isinstance(val, bool) or not isinstance(val, int) or not (0 <= val <= 0x7FFFFFFF):
        raise ValueError(f"{name}={val!r} out of range [0, 2^31-1]")


def _check_1d_f32(arr: np.ndarray, expected: int, name: str) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float32)
    if out.ndim != 1 or out.shape != (expected,):
        raise ValueError(f"{name}: expected 1-D shape ({expected},), got {out.shape}")
    return out


@dataclass(frozen=True)
class VocabPack:
    tokens: tuple[bytes, ...]
    token_types: np.ndarray
    eos_ids: tuple[int, ...]
    control_schema: dict[int, str]
    offsets: np.ndarray
    flat_bytes: np.ndarray
    pieces_sha256: str
    control_schema_sha256: str

    @staticmethod
    def from_raw(tokens: list[bytes], token_types: list[int] | np.ndarray, eos_ids: list[int] | set[int],
                 control_schema: dict[int, str] | None = None) -> VocabPack:
        v, types_arr = len(tokens), np.asarray(token_types, dtype=np.uint8).copy()
        if len(types_arr) != v:
            raise ValueError("token_types length mismatch")
        lens = np.fromiter((len(raw) for raw in tokens), dtype=np.uint32, count=v)
        offs = np.empty(v + 1, dtype=np.uint32)
        offs[0] = 0
        np.cumsum(lens, dtype=np.uint32, out=offs[1:])
        flat = b"".join(tokens)
        pack_hdr = struct.Struct("<BI").pack
        types_list = types_arr.tolist()
        h = hashlib.sha256()
        h.update(b"".join(pack_hdr(tt, len(raw)) + raw for tt, raw in zip(types_list, tokens)))
        ctrl = control_schema if control_schema is not None else {
            i: tokens[i].decode("utf-8", errors="replace") for i, tt in enumerate(types_list) if tt in (3, 4)
        }
        ch = hashlib.sha256(
            json.dumps(
                {"eos": sorted(map(int, eos_ids)), "controls": sorted((int(k), str(val)) for k, val in ctrl.items())},
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        return VocabPack(
            tuple(tokens), types_arr, tuple(sorted(map(int, eos_ids))), ctrl,
            offs, np.frombuffer(flat, dtype=np.uint8).copy(), h.hexdigest(), ch,
        )

    @staticmethod
    def from_qwen4_tiktoken(tiktoken_path: Path, tokenizer_config_path: Path, vocab_size: int = 248320) -> VocabPack:
        tokens, types, ctrl = [b""] * vocab_size, np.full(vocab_size, 5, dtype=np.uint8), {}
        for line in tiktoken_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                b64, idx_s = line.split()
                idx = int(idx_s)
                tokens[idx] = base64.b64decode(b64)
                types[idx] = 1
        for idx_s, info in json.loads(tokenizer_config_path.read_text(encoding="utf-8")).get("added_tokens_decoder", {}).items():
            idx = int(idx_s)
            if 0 <= idx < vocab_size:
                tokens[idx], types[idx], ctrl[idx] = info["content"].encode(), 3, info["content"]
        eos = [i for i, t in ctrl.items() if t in ("<|endoftext|>", "<|im_end|>")]
        if not eos:
            raise ValueError("No confirmed EOS tokens (<|endoftext|>, <|im_end|>) found in tokenizer_config")
        return VocabPack.from_raw(tokens, types, eos, ctrl)


class PolicyEngine:
    def __init__(self, profile: str, vocab: VocabPack | None, ucd_dir: Path = DEFAULT_UCD_DIR, *, _handle: int | None = None):
        if profile not in PROFILES:
            raise ValueError(f"unknown profile: {profile!r}")
        self.profile, self.vocab, self.ucd_dir, self._lib = profile, vocab, ucd_dir, _get_lib()
        if _handle is not None:
            self._h = _handle
        else:
            if vocab is None:
                raise ValueError("vocab required when not deserializing")
            cp_cls, num_roots = build_cp_class_table(profile, ucd_dir)
            eos_arr = np.asarray(vocab.eos_ids, dtype=np.uint32)
            bptr = vocab.flat_bytes.ctypes.data_as(C.POINTER(C.c_uint8)) if len(vocab.flat_bytes) else C.POINTER(C.c_uint8)()
            self._h = self._lib.q4lp_compile(
                cp_cls.ctypes.data_as(C.POINTER(C.c_uint8)), num_roots, len(vocab.tokens),
                vocab.offsets.ctypes.data_as(C.POINTER(C.c_uint32)), bptr,
                vocab.token_types.ctypes.data_as(C.POINTER(C.c_uint8)),
                eos_arr.ctypes.data_as(C.POINTER(C.c_uint32)), len(eos_arr),
            )
            if not self._h:
                raise RuntimeError("q4lp_compile failed")
        vals = [C.c_uint32(), C.c_uint16(), C.c_uint16(), C.c_uint16(), C.c_uint32(), C.c_uint32(), C.c_uint32(), C.c_uint64(), C.c_uint64()]
        self._lib.q4lp_stats(self._h, *(C.byref(x) for x in vals))
        (self.vocab_size, self.num_roots, self.num_states, self.max_closing_dist, self.cont_token_count,
         self.root_partial_edge_count, self.mid_edge_count, self.runtime_bytes, self.total_resident_bytes) = (x.value for x in vals)
        self.bit_words = (self.vocab_size + 63) >> 6

    @classmethod
    def from_serialized(cls, blob: bytes, profile: str, vocab: VocabPack | None = None, ucd_dir: Path = DEFAULT_UCD_DIR) -> PolicyEngine:
        lib = _get_lib()
        arr = np.frombuffer(blob, dtype=np.uint8)
        h = lib.q4lp_deserialize(arr.ctypes.data_as(C.POINTER(C.c_uint8)), len(arr))
        if not h:
            raise ValueError("invalid or corrupted Q4LP serialized artifact")
        eng = cls(profile, vocab, ucd_dir, _handle=h)
        if vocab is not None and eng.vocab_size != len(vocab.tokens):
            raise ValueError(f"deserialized vocab_size {eng.vocab_size} != expected {len(vocab.tokens)}")
        return eng

    def __del__(self) -> None:
        if getattr(self, "_h", None):
            self._lib.q4lp_free(self._h)
            self._h = None

    @property
    def compile_asset_fingerprint(self) -> str:
        if self.vocab is None:
            raise ValueError("vocab required for compile_asset_fingerprint")
        return hashlib.sha256(json.dumps({
            "policy_version": PROFILES[self.profile].version, "ucd_version": UCD_VERSION,
            "ucd_sha256": load_ucd(self.ucd_dir).sha256, "profile": self.profile,
            "pieces_sha256": self.vocab.pieces_sha256, "control_schema_sha256": self.vocab.control_schema_sha256,
            "decode_semantics": "utf8-strict-combining-v3",
        }, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def step_bytes(self, state: int, data: bytes) -> int:
        _check_u16_state(state, self.num_states)
        arr = np.frombuffer(data, dtype=np.uint8)
        ptr = arr.ctypes.data_as(C.POINTER(C.c_uint8)) if len(arr) else C.POINTER(C.c_uint8)()
        return int(self._lib.q4lp_step_bytes(self._h, state, ptr, len(arr)))

    def advance_token(self, state: int, token: int) -> int:
        _check_u16_state(state, self.num_states)
        if isinstance(token, bool) or not isinstance(token, int) or not (0 <= token < self.vocab_size):
            raise ValueError(f"token {token!r} out of range [0, {self.vocab_size})")
        return int(self._lib.q4lp_advance_token(self._h, state, token))

    def closing_distance(self, state: int) -> int:
        _check_u16_state(state, self.num_states)
        return int(self._lib.q4lp_closing_distance(self._h, state))

    def is_allowed(self, state: int, token: int, remaining_after: int) -> bool:
        _check_u16_state(state, self.num_states)
        _check_u32_budget(remaining_after, "remaining_after")
        if isinstance(token, bool) or not isinstance(token, int) or not (0 <= token < self.vocab_size):
            return False
        return bool(self._lib.q4lp_is_allowed(self._h, state, token, remaining_after))

    def valid_bitset(self, state: int, remaining_after: int) -> np.ndarray:
        _check_u16_state(state, self.num_states)
        _check_u32_budget(remaining_after, "remaining_after")
        out = np.empty(self.bit_words, dtype=np.uint64)
        self._lib.q4lp_fill_valid_bitset(self._h, state, remaining_after, out.ctypes.data_as(C.POINTER(C.c_uint64)))
        return out

    def _unpack_bitset(self, bits: np.ndarray) -> np.ndarray:
        return np.unpackbits(bits.astype("<u8", copy=False).view(np.uint8), bitorder="little")[: self.vocab_size].astype(bool, copy=False)

    def valid_bool_mask(self, state: int, remaining_after: int) -> np.ndarray:
        """Unpack 64-bit valid bitset into a 1-D bool array of shape (vocab_size,)."""
        return self._unpack_bitset(self.valid_bitset(state, remaining_after))

    def complete_only_bool_mask(self) -> np.ndarray:
        """Intersection of root_complete_bits across all complete roots (safe stateless fallback)."""
        out = np.empty(self.bit_words, dtype=np.uint64)
        self._lib.q4lp_fill_complete_only_bitset(self._h, out.ctypes.data_as(C.POINTER(C.c_uint64)))
        return self._unpack_bitset(out)

    def target_script_bool_mask(self) -> np.ndarray:
        """Unpack target_script_bits (MTHR boost targets) into a 1-D bool array of shape (vocab_size,)."""
        out = np.empty(self.bit_words, dtype=np.uint64)
        self._lib.q4lp_fill_target_script_bitset(self._h, out.ctypes.data_as(C.POINTER(C.c_uint64)))
        return self._unpack_bitset(out)

    def normal_byte_bool_mask(self) -> np.ndarray:
        """Unpack native role-eligible (NORMAL=1 / BYTE=6) token mask into a 1-D bool array."""
        out = np.empty(self.bit_words, dtype=np.uint64)
        self._lib.q4lp_fill_normal_byte_bitset(self._h, out.ctypes.data_as(C.POINTER(C.c_uint64)))
        return self._unpack_bitset(out)

    def sample_greedy(self, logits: np.ndarray, state: int, remaining_after: int, *, scalar: bool = False) -> tuple[int, int]:
        _check_u16_state(state, self.num_states)
        _check_u32_budget(remaining_after, "remaining_after")
        arr = _check_1d_f32(logits, self.vocab_size, "logits")
        tok = C.c_int32(-1)
        fn = self._lib.q4lp_sample_greedy_scalar if scalar else self._lib.q4lp_sample_greedy
        return int(fn(self._h, arr.ctypes.data_as(C.POINTER(C.c_float)), state, remaining_after, C.byref(tok))), tok.value

    def sample_greedy_mthr(self, logits: np.ndarray, state: int, remaining_after: int, mthr_delta: float = 2.0) -> tuple[int, int, bool]:
        _check_u16_state(state, self.num_states)
        _check_u32_budget(remaining_after, "remaining_after")
        if not np.isfinite(mthr_delta) or mthr_delta < 0.0:
            raise ValueError(f"mthr_delta={mthr_delta!r} must be finite >= 0")
        arr = _check_1d_f32(logits, self.vocab_size, "logits")
        tok, trig = C.c_int32(-1), C.c_int32(0)
        st = int(self._lib.q4lp_sample_greedy_mthr(
            self._h, arr.ctypes.data_as(C.POINTER(C.c_float)), state, remaining_after,
            C.c_float(float(mthr_delta)), C.byref(tok), C.byref(trig),
        ))
        return st, tok.value, bool(trig.value)

    def speculative_verify_prob(self, state: int, remaining_after: int, target_logits: np.ndarray, draft_probs: np.ndarray,
                                draft_token: int, u_acc: float, u_res: float) -> tuple[int, bool, int]:
        _check_u16_state(state, self.num_states)
        _check_u32_budget(remaining_after, "remaining_after")
        if isinstance(draft_token, bool) or not isinstance(draft_token, int) or not (0 <= draft_token < self.vocab_size):
            raise ValueError(f"draft_token {draft_token!r} out of range")
        tl = _check_1d_f32(target_logits, self.vocab_size, "target_logits")
        dp = _check_1d_f32(draft_probs, self.vocab_size, "draft_probs")
        oa, ot = C.c_int32(0), C.c_int32(-1)
        st = int(self._lib.q4lp_speculative_verify_prob(
            self._h, state, remaining_after, tl.ctypes.data_as(C.POINTER(C.c_float)),
            dp.ctypes.data_as(C.POINTER(C.c_float)), draft_token, u_acc, u_res, C.byref(oa), C.byref(ot),
        ))
        return st, bool(oa.value), ot.value

    def commit_tokens(self, state: int, chosen: list[int] | np.ndarray, remaining_before: int) -> tuple[int, int, int]:
        _check_u16_state(state, self.num_states)
        _check_u32_budget(remaining_before, "remaining_before")
        arr = np.ascontiguousarray(chosen, dtype=np.int32)
        if arr.ndim != 1:
            raise ValueError(f"chosen must be 1-D, got shape {arr.shape}")
        st, part = C.c_uint16(state), C.c_int64(0)
        ptr = arr.ctypes.data_as(C.POINTER(C.c_int32)) if len(arr) else C.POINTER(C.c_int32)()
        return int(self._lib.q4lp_commit_tokens(self._h, C.byref(st), ptr, len(arr), remaining_before, C.byref(part))), st.value, part.value

    def serialize(self) -> bytes:
        ptr = C.POINTER(C.c_uint8)()
        sz = int(self._lib.q4lp_serialize(self._h, C.byref(ptr)))
        if sz == 0 or not ptr:
            raise RuntimeError("serialize failed")
        try:
            return bytes(C.string_at(ptr, sz))
        finally:
            self._lib.q4lp_free_buf(ptr)

    def verify_exhaustive_equivalence(self, max_budget: int | None = None) -> int:
        mb = self.max_closing_dist + 1 if max_budget is None else max_budget
        if isinstance(mb, bool) or not isinstance(mb, int) or not (0 <= mb <= 1024):
            raise ValueError(f"max_budget={mb!r} out of range [0, 1024]")
        return int(self._lib.q4lp_verify_exhaustive_equivalence(self._h, mb))

    def verify_all_codepoints(self) -> int:
        cp_cls, _ = build_cp_class_table(self.profile, self.ucd_dir)
        return int(self._lib.q4lp_verify_all_codepoints(self._h, cp_cls.ctypes.data_as(C.POINTER(C.c_uint8))))


class NativePolicySession:
    """Python wrapper around engine-agnostic C++20 PolicySession (CH_TOOL + budget + MTHR + clone/reset)."""

    def __init__(
        self,
        engine: PolicyEngine,
        *,
        max_tokens: int = 4096,
        mthr_delta: float = 2.0,
        mthr_margin: float = 0.5,
        tool_open_id: int | None = None,
        tool_close_id: int | None = None,
        tool_protect_body: bool = False,
        extra_allow: tuple[int, ...] | list[int] = (),
        _handle: int | None = None,
    ):
        self.engine = engine
        self._lib = engine._lib
        if _handle is not None:
            self._sh = _handle
        else:
            _check_u32_budget(max_tokens, "max_tokens")
            ea_arr = np.asarray(extra_allow, dtype=np.uint32)
            ea_ptr = ea_arr.ctypes.data_as(C.POINTER(C.c_uint32)) if len(ea_arr) else C.POINTER(C.c_uint32)()
            t_open = NO_TOOL_TOKEN if tool_open_id is None else int(tool_open_id)
            t_close = NO_TOOL_TOKEN if tool_close_id is None else int(tool_close_id)
            self._sh = self._lib.lp_session_create(
                engine._h, max_tokens, C.c_float(float(mthr_delta)), C.c_float(float(mthr_margin)),
                t_open, t_close, ea_ptr, len(ea_arr),
            )
            if not self._sh:
                raise ValueError("lp_session_create failed (check MTHR/config/extra_allow bounds)")
            if tool_protect_body:
                rc = int(self._lib.lp_session_set_tool_policy(self._sh, 1))
                if rc != STATUS_OK:
                    self._lib.lp_session_free(self._sh)
                    self._sh = None
                    raise ValueError("tool_protect_body requires valid tool_open_id and tool_close_id")

    def __del__(self) -> None:
        if getattr(self, "_sh", None):
            self._lib.lp_session_free(self._sh)
            self._sh = None

    def clone(self) -> NativePolicySession:
        h = self._lib.lp_session_clone(self._sh)
        if not h:
            raise RuntimeError("lp_session_clone failed")
        return NativePolicySession(self.engine, _handle=h)

    def configure_think(
        self,
        think_open_id: int,
        think_close_id: int,
        *,
        start_in_think: bool = False,
        min_vis_reserve: int = 0,
        allow_tool: bool = False,
        allow_eos: bool = False,
    ) -> None:
        _check_u32_budget(min_vis_reserve, "min_vis_reserve")
        if min_vis_reserve != 0 or allow_tool or allow_eos:
            raise ValueError("retired think options (min_vis_reserve/allow_tool/allow_eos) are unsupported in v0.1")
        self._lib.lp_session_configure_think(
            self._sh,
            int(think_open_id),
            int(think_close_id),
            1 if start_in_think else 0,
            0,
            0,
            0,
        )
        _, _, _, ls = self.state()
        if ls != STATUS_OK:
            raise ValueError(f"lp_session_configure_think failed with status {ls}")

    def set_tool_policy(self, *, protect_body: bool) -> None:
        rc = int(self._lib.lp_session_set_tool_policy(self._sh, 1 if protect_body else 0))
        if rc != STATUS_OK:
            raise ValueError(f"lp_session_set_tool_policy failed with status {rc}")

    def set_initial_channel(self, channel: int) -> None:
        rc = int(self._lib.lp_session_set_initial_channel(self._sh, int(channel)))
        if rc != STATUS_OK:
            raise ValueError(f"lp_session_set_initial_channel({channel}) failed with status {rc}")

    def observe_prompt_token(self, tok: int, *, turn_start_tok: int = -1) -> None:
        if isinstance(tok, bool) or not isinstance(tok, int) or tok < 0:
            return
        self._lib.lp_session_observe_prompt_token(self._sh, int(tok), int(turn_start_tok))

    def reset(self, max_tokens: int) -> None:
        _check_u32_budget(max_tokens, "max_tokens")
        self._lib.lp_session_reset(self._sh, max_tokens)

    def apply_dense_f32(self, logits: np.ndarray, *, inplace: bool = False) -> tuple[int, np.ndarray]:
        arr = _check_1d_f32(logits, self.engine.vocab_size, "logits")
        if not inplace:
            arr = arr.copy()
        st = int(self._lib.lp_session_apply_dense_f32(self._sh, arr.ctypes.data_as(C.POINTER(C.c_float)), len(arr)))
        return st, arr

    def accept_token(self, tok: int) -> int:
        if isinstance(tok, bool) or not isinstance(tok, int) or not (0 <= tok < self.engine.vocab_size):
            return STATUS_REJECTED_COMMIT
        return int(self._lib.lp_session_accept_token(self._sh, tok))

    def valid_bool_mask(self) -> np.ndarray:
        words = np.zeros((self.engine.vocab_size + 63) // 64, dtype=np.uint64)
        rc = int(self._lib.lp_session_fill_mask(self._sh, words.ctypes.data_as(C.POINTER(C.c_uint64))))
        if rc != STATUS_OK:
            raise RuntimeError(f"lp_session_fill_mask failed with status {rc}")
        return np.unpackbits(words.view(np.uint8), bitorder="little")[: self.engine.vocab_size].astype(bool)

    def state(self) -> tuple[int, int, int, int]:
        st, ch, rem, ls = C.c_uint16(), C.c_uint8(), C.c_uint32(), C.c_int32()
        rc = int(self._lib.lp_session_state(self._sh, C.byref(st), C.byref(ch), C.byref(rem), C.byref(ls)))
        if rc != STATUS_OK:
            raise RuntimeError("lp_session_state failed")
        return st.value, ch.value, rem.value, ls.value

    def stats(self) -> dict[str, int]:
        a, c, fb, mt, ts = C.c_uint64(), C.c_uint64(), C.c_uint64(), C.c_uint64(), C.c_uint64()
        self._lib.lp_session_stats(self._sh, C.byref(a), C.byref(c), C.byref(fb), C.byref(mt), C.byref(ts))
        return {
            "apply_calls": a.value,
            "accept_calls": c.value,
            "forbid_top1_blocked": fb.value,
            "mthr_triggered": mt.value,
            "tool_steps": ts.value,
        }


@dataclass
class ExactSpanOverlay:
    """Multi-literal subset-tracked exact-span overlay (handles shared prefixes like 黄銅/黄金 & a漢)."""
    engine: PolicyEngine
    literals: tuple[bytes, ...]
    max_occurrences: tuple[int, ...]
    _min_steps: dict[tuple[int, int], int] = field(default_factory=dict, init=False)
    _by_b0: dict[int, list[int]] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.engine.vocab is None: raise ValueError("ExactSpanOverlay requires vocab")
        if len(self.literals) != len(self.max_occurrences): raise ValueError("literals/max_occurrences mismatch")
        first_bytes = {b for lit in self.literals for b in lit}
        for tid, raw in enumerate(self.engine.vocab.tokens):
            if int(self.engine.vocab.token_types[tid]) in (1, 6) and raw and raw[0] in first_bytes:
                self._by_b0.setdefault(raw[0], []).append(tid)
        for lid, lit in enumerate(self.literals):
            dp = [DIST_INF] * (len(lit) + 1); dp[-1] = 0
            for pos in range(len(lit) - 1, -1, -1):
                best = DIST_INF
                for t in self._by_b0.get(lit[pos], ()):
                    raw = self.engine.vocab.tokens[t]
                    if lit.startswith(raw, pos):
                        nxt_d = dp[pos + len(raw)]
                        if nxt_d != DIST_INF and nxt_d + 1 < best:
                            best = nxt_d + 1
                dp[pos] = best
            for pos, v in enumerate(dp): self._min_steps[(lid, pos)] = v

    def transition(self, dfa_state: int, active: frozenset[tuple[int, int]], locked: bool,
                   used: tuple[int, ...], remaining_after: int) -> dict[int, tuple[frozenset[tuple[int, int]], bool, tuple[int, ...]]]:
        sources: list[tuple[int, int]] = list(active)
        if not locked and dfa_state < self.engine.num_roots:
            for lid, lit in enumerate(self.literals):
                if lit and used[lid] < self.max_occurrences[lid] and (lid, 0) not in sources:
                    sources.append((lid, 0))
        by_tok_next: dict[int, set[tuple[int, int]]] = {}
        by_tok_done: dict[int, list[int]] = {}
        for lid, pos in sources:
            lit = self.literals[lid]
            for tid in self._by_b0.get(lit[pos], ()):
                raw = self.engine.vocab.tokens[tid]
                end = pos + len(raw)
                if end <= len(lit) and lit[pos:end] == raw:
                    if end == len(lit):
                        by_tok_done.setdefault(tid, []).append(lid)
                    else:
                        d = self._min_steps[(lid, end)]
                        if d != DIST_INF and d <= remaining_after:
                            by_tok_next.setdefault(tid, set()).add((lid, end))
        out: dict[int, tuple[frozenset[tuple[int, int]], bool, tuple[int, ...]]] = {}
        for tid in set(by_tok_next) | set(by_tok_done):
            done = tuple(sorted(set(by_tok_done.get(tid, ()))))
            nxt_set = frozenset(by_tok_next.get(tid, ()))
            base_ok = (not locked) and self.engine.is_allowed(dfa_state, tid, remaining_after)
            if done:
                out[tid] = (frozenset(), False, done)
            elif nxt_set:
                out[tid] = (nxt_set, (locked or not base_ok), ())
        return out


class PolicySession:
    """Python stateful sampler + commit barrier integrating PolicyEngine AND ExactSpanOverlay atomically."""

    def __init__(self, engine: PolicyEngine, literals: tuple[bytes, ...] = (), max_occurrences: tuple[int, ...] = ()):
        if engine.vocab is None:
            raise ValueError("PolicySession requires PolicyEngine with vocab")
        self.engine = engine
        self.overlay = ExactSpanOverlay(engine, literals, max_occurrences) if literals else None
        self.dfa_state: int = 0
        self.active_spans: frozenset[tuple[int, int]] = frozenset()
        self.span_locked: bool = False
        self.used_counts: list[int] = [0] * len(literals)
        self.pending_span_bytes = bytearray()
        self.emitted_bytes = bytearray()

    def sample_greedy(self, logits: np.ndarray, remaining_after: int) -> tuple[int, int]:
        arr = _check_1d_f32(logits, self.engine.vocab_size, "logits")
        _check_u32_budget(remaining_after, "remaining_after")
        if self.overlay is None:
            return self.engine.sample_greedy(arr, self.dfa_state, remaining_after)
        trans = self.overlay.transition(self.dfa_state, self.active_spans, self.span_locked, tuple(self.used_counts), remaining_after)
        if self.span_locked:
            best_v, best_t = -np.inf, -1
            for tid in sorted(trans):
                v = float(arr[tid])
                if np.isnan(v) or (np.isinf(v) and v > 0): return STATUS_NON_FINITE, -1
                if not np.isinf(v) and (best_t < 0 or v > best_v or (v == best_v and tid < best_t)):
                    best_v, best_t = v, tid
            return (STATUS_OK, best_t) if best_t >= 0 else (STATUS_EMPTY_SUPPORT, -1)
        sc, base_tok = self.engine.sample_greedy(arr, self.dfa_state, remaining_after)
        if sc == STATUS_NON_FINITE:
            return sc, -1
        best_t = base_tok if sc == STATUS_OK else -1
        best_v = float(arr[best_t]) if best_t >= 0 else -np.inf
        for tid in sorted(trans):
            v = float(arr[tid])
            if np.isnan(v) or (np.isinf(v) and v > 0): return STATUS_NON_FINITE, -1
            if not np.isinf(v) and (best_t < 0 or v > best_v or (v == best_v and tid < best_t)):
                best_v, best_t = v, tid
        return (STATUS_OK, best_t) if best_t >= 0 else (STATUS_EMPTY_SUPPORT, -1)

    def commit_token(self, token: int, remaining_before: int) -> tuple[int, bytes]:
        _check_u32_budget(remaining_before, "remaining_before")
        if remaining_before <= 0 or not (0 <= token < self.engine.vocab_size):
            return STATUS_REJECTED_COMMIT, b""
        rem_after = remaining_before - 1
        raw = self.engine.vocab.tokens[token]
        if self.overlay is not None:
            trans = self.overlay.transition(self.dfa_state, self.active_spans, self.span_locked, tuple(self.used_counts), rem_after)
            if token in trans:
                nxt_active, nxt_locked, done = trans[token]
                if done:
                    self.used_counts[done[0]] += 1
                    self.active_spans = frozenset()
                    self.span_locked = False
                    self.dfa_state = 1
                    flushed = bytes(self.pending_span_bytes) + raw
                    self.pending_span_bytes.clear()
                    self.emitted_bytes.extend(flushed)
                    return STATUS_OK, flushed
                if nxt_locked:
                    self.active_spans = nxt_active
                    self.span_locked = True
                    self.pending_span_bytes.extend(raw)
                    return STATUS_OK, b""
                sc, new_st, _ = self.engine.commit_tokens(self.dfa_state, [token], remaining_before)
                if sc != STATUS_OK:
                    return sc, b""
                self.dfa_state = new_st
                self.active_spans = nxt_active
                self.emitted_bytes.extend(raw)
                return STATUS_OK, raw
            if self.span_locked:
                return STATUS_REJECTED_COMMIT, b""

        sc, new_st, _ = self.engine.commit_tokens(self.dfa_state, [token], remaining_before)
        if sc != STATUS_OK:
            return sc, b""
        self.dfa_state = new_st
        if self.overlay is not None:
            self.active_spans = frozenset()
        pub = b"" if token in self.engine.vocab.eos_ids else raw
        self.emitted_bytes.extend(pub)
        return STATUS_OK, pub


class VisibleStreamViolation(RuntimeError):
    pass


_THINK_OPEN, _THINK_CLOSE, _TOOL_OPEN, _TOOL_CLOSE = "<think>", "</think>", "<tool_call>", "</tool_call>"
_TOOL_ANCHOR_RE = re.compile(r"^<tool_call>\s*<function=([A-Za-z0-9_.:-]+)>")


class VisibleStreamGuard:
    """Hardened chunk-invariant SSE channel & visible-text verifier (raw + typed visible holdback)."""

    def __init__(self, profile: str, *, allowed_literals: tuple[str, ...] = (),
                 literal_max_occurrences: tuple[int, ...] | None = None,
                 registered_tools: frozenset[str] = frozenset(),
                 allow_thinking: bool = True, max_hold_bytes: int = 16384, ucd_dir: Path = DEFAULT_UCD_DIR):
        self.profile, self.registered_tools, self.allow_thinking, self.max_hold_bytes, self.ucd_dir = (
            profile, registered_tools, allow_thinking, max_hold_bytes, ucd_dir,
        )
        clean_lits = [s for s in allowed_literals if s]
        self.allowed_literals = tuple(clean_lits)
        if literal_max_occurrences is not None:
            if len(literal_max_occurrences) != len(clean_lits):
                raise ValueError("literal_max_occurrences length mismatch")
            self._lit_rem = list(literal_max_occurrences)
        else:
            self._lit_rem = [1] * len(clean_lits)
        self._lit_order = sorted(range(len(clean_lits)), key=lambda i: len(clean_lits[i]), reverse=True)
        self._cls, self._num_roots = build_cp_class_table(profile, ucd_dir)
        self._vis_root: int = 0
        self._raw, self._buf, self._ch, self._tool = bytearray(), "", "visible", ""
        self._typed_vis_hold = ""
        self.emitted_visible, self.emitted_thinking, self.emitted_tools = "", "", []

    def _verify_and_advance_visible(self, seg: str, *, final: bool) -> tuple[str, str]:
        if not seg:
            return "", ""
        active_lits = [idx for idx in self._lit_order if self._lit_rem[idx] > 0]
        if not active_lits:
            # Vectorized fast path (>100x faster): if all codepoints are unconditional neutral/base,
            # every char transitions independent of prior root; final root is determined by the last char.
            cps = np.frombuffer(seg.encode("utf-32-le"), dtype="<u4")
            classes = self._cls[cps]
            if int(classes.min()) >= CP_NEUTRAL and int(classes.max()) <= CP_BASE_CYRL:
                nxt = step_reference_root(0, int(cps[-1]), self._cls, self._num_roots)
                if nxt is not None:
                    self._vis_root = nxt
                    return seg, ""
            for ch in seg:
                nxt = step_reference_root(self._vis_root, ord(ch), self._cls, self._num_roots)
                if nxt is None:
                    raise VisibleStreamViolation(f"forbidden char U+{ord(ch):04X} in visible output (profile={self.profile!r})")
                self._vis_root = nxt
            return seg, ""

        i, n = 0, len(seg)
        max_lit_len = max((len(self.allowed_literals[idx]) for idx in active_lits), default=0)
        while i < n:
            # Chunk-invariance: before committing any shorter match or single char, hold if seg[i:]
            # is a proper prefix of ANY active literal (prevents '漢' beating '漢字' across chunk boundaries!).
            if not final and max_lit_len > 1 and (n - i) < max_lit_len:
                rem_slice = seg[i:]
                if any(len(self.allowed_literals[idx]) > len(rem_slice) and self.allowed_literals[idx].startswith(rem_slice) for idx in active_lits):
                    return seg[:i], rem_slice
            matched_idx = -1
            for idx in active_lits:
                lit = self.allowed_literals[idx]
                if seg.startswith(lit, i):
                    matched_idx = idx
                    break
            if matched_idx >= 0:
                lit = self.allowed_literals[matched_idx]
                self._lit_rem[matched_idx] -= 1
                if self._lit_rem[matched_idx] == 0:
                    active_lits = [idx for idx in active_lits if idx != matched_idx]
                    max_lit_len = max((len(self.allowed_literals[idx]) for idx in active_lits), default=0)
                i += len(lit)
                self._vis_root = 1
                continue
            nxt = step_reference_root(self._vis_root, ord(seg[i]), self._cls, self._num_roots)
            if nxt is None:
                raise VisibleStreamViolation(f"forbidden char U+{ord(seg[i]):04X} in visible output (profile={self.profile!r})")
            self._vis_root = nxt
            i += 1
        return seg, ""

    def _decode(self, final: bool) -> str:
        if not self._raw: return ""
        if final:
            try: out = self._raw.decode("utf-8", "strict")
            except UnicodeDecodeError as e: raise VisibleStreamViolation(f"bad UTF-8 at EOF: {e}") from e
            self._raw.clear(); return out
        for cut in range(len(self._raw), max(-1, len(self._raw) - 4), -1):
            try: out = self._raw[:cut].decode("utf-8", "strict"); del self._raw[:cut]; return out
            except UnicodeDecodeError as e:
                if e.end == cut and cut > len(self._raw) - 4: continue
                raise VisibleStreamViolation(f"invalid UTF-8: {e}") from e
        raise VisibleStreamViolation("invalid UTF-8 holdback")

    @staticmethod
    def _hold(text: str, markers: tuple[str, ...]) -> int:
        return max((k for m in markers for k in range(min(len(text), len(m) - 1), 0, -1) if text.endswith(m[:k])), default=0)

    def feed_typed_visible(self, chunk: str) -> str:
        if not chunk:
            return ""
        vis, self._typed_vis_hold = self._verify_and_advance_visible(self._typed_vis_hold + chunk, final=False)
        if vis:
            self.emitted_visible += vis
        return vis

    def finish_typed_visible(self) -> str:
        if not self._typed_vis_hold:
            return ""
        vis, leftover = self._verify_and_advance_visible(self._typed_vis_hold, final=True)
        self._typed_vis_hold = ""
        assert not leftover
        if vis:
            self.emitted_visible += vis
        return vis

    def feed(self, chunk: bytes | str) -> list[tuple[str, str]]:
        self._raw.extend(chunk.encode() if isinstance(chunk, str) else chunk)
        self._buf += self._decode(False)
        return self._drain(False)

    def finish(self) -> list[tuple[str, str]]:
        self._buf += self._decode(True)
        ev = self._drain(True)
        if self._ch == "thinking":
            raise VisibleStreamViolation("unclosed <think> block at EOF")
        return ev

    def _drain(self, final: bool) -> list[tuple[str, str]]:
        ev: list[tuple[str, str]] = []
        while self._buf:
            if self._ch == "visible":
                markers = ((_THINK_OPEN,) if self.allow_thinking else ()) + (_TOOL_OPEN,)
                hits = [(self._buf.find(t), t) for t in markers if self._buf.find(t) >= 0]
                if hits:
                    pos, tag = min(hits)
                    if pos:
                        vis, leftover = self._verify_and_advance_visible(self._buf[:pos], final=True)
                        assert not leftover
                        self.emitted_visible += vis; ev.append(("visible", vis))
                    self._buf = self._buf[pos + len(tag):]
                    self._ch, self._tool = ("thinking", "") if tag == _THINK_OPEN else ("tool", tag)
                    continue
                tag_hold = 0 if final else self._hold(self._buf, markers)
                avail = self._buf[: len(self._buf) - tag_hold]
                tail_tag = self._buf[len(self._buf) - tag_hold :]
                if not avail:
                    break
                vis, lit_hold = self._verify_and_advance_visible(avail, final=(final and not tail_tag))
                self._buf = lit_hold + tail_tag
                if not vis:
                    break
                self.emitted_visible += vis; ev.append(("visible", vis))
            elif self._ch == "thinking":
                idx = self._buf.find(_THINK_CLOSE)
                if idx >= 0:
                    if idx: self.emitted_thinking += self._buf[:idx]; ev.append(("thinking", self._buf[:idx]))
                    self._buf, self._ch = self._buf[idx + len(_THINK_CLOSE):], "visible"
                    continue
                emit_n = len(self._buf) - (0 if final else self._hold(self._buf, (_THINK_CLOSE,)))
                if emit_n <= 0: break
                seg, self._buf = self._buf[:emit_n], self._buf[emit_n:]
                self.emitted_thinking += seg; ev.append(("thinking", seg))
            else:
                self._tool += self._buf; self._buf = ""
                idx = self._tool.find(_TOOL_CLOSE)
                if idx >= 0:
                    end = idx + len(_TOOL_CLOSE)
                    block = self._tool[:end]
                    if len(block.encode()) > self.max_hold_bytes:
                        raise VisibleStreamViolation("tool_call block exceeded holdback limit")
                    self._buf, self._tool, self._ch = self._tool[end:], "", "visible"
                    m = _TOOL_ANCHOR_RE.match(block)
                    if m and m.group(1) in self.registered_tools:
                        self.emitted_tools.append(block); ev.append(("tool", block))
                    else:
                        vis, _ = self._verify_and_advance_visible(block, final=True)
                        self.emitted_visible += vis; ev.append(("visible", vis))
                    continue
                if len(self._tool.encode()) > self.max_hold_bytes:
                    raise VisibleStreamViolation("unclosed tool_call exceeded holdback limit")
                break
        if final and self._ch == "tool" and self._tool:
            block, self._tool, self._ch = self._tool, "", "visible"
            vis, _ = self._verify_and_advance_visible(block, final=True)
            self.emitted_visible += vis; ev.append(("visible", vis))
        return ev
