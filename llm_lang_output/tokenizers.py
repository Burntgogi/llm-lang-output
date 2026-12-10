"""Qualified universal tokenizer loaders (HF tokenizer.json, bounded GGUF v2/v3 metadata, Strata pack).

Fail-closed by design:
- ByteLevel BPE (GPT-2 / Qwen2.5-4 / Llama-3 / DeepSeek / GLM): exact inverse of GPT-2 byte_to_unicode().
- Metaspace / SentencePiece (Llama-2 / Mistral / Gemma): qualifies replacement char, prefix scheme, and ByteFallback.
- Byte fallback `<0xNN>` is decoded to a raw single byte ONLY when decoder config + token role establish byte fallback.
- WordPiece, GGUF `t5`/`bert`/`rwkv`, and unqualified decoder sequences raise UnsupportedTokenizerError.
"""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import struct
from typing import Any
import numpy as np
from .engine import VocabPack

MAX_GGUF_KV_COUNT = 65_536
MAX_GGUF_ARRAY_LEN = 2_000_000
MAX_GGUF_STR_BYTES = 1_048_576
MAX_HF_JSON_BYTES = 128 * 1024 * 1024

_BYTE_FALLBACK_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")
_DEFAULT_EOS_STRINGS = frozenset((
    "<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<|end_of_text|>",
    "<|end|>", "</s>", "<eos>", "<end_of_turn>", "<|return|>",
))
_DEFAULT_TOOL_PAIRS: tuple[tuple[str, str], ...] = (
    ("<tool_call>", "</tool_call>"),
    ("<|tool_call_start|>", "<|tool_call_end|>"),
    ("[TOOL_CALLS]", "[/TOOL_CALLS]"),
)
_DEFAULT_THINK_PAIRS: tuple[tuple[str, str], ...] = (
    ("<think>", "</think>"),
    ("<|thought|>", "<|/thought|>"),
)


class UnsupportedTokenizerError(ValueError):
    """Raised when a tokenizer's decoder semantics cannot be qualified as context-independent bytes."""


def _gpt2_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B: dict[str, int] = _gpt2_unicode_to_byte()


def _decode_gpt2_byte_level(piece: str) -> bytes:
    out = bytearray()
    for ch in piece:
        b = _GPT2_U2B.get(ch)
        if b is None:
            # Some hybrid vocabularies store literal unicode directly; fail-safe UTF-8 bytes
            out.extend(ch.encode("utf-8"))
        else:
            out.append(b)
    return bytes(out)


@dataclass(frozen=True)
class QualifiedVocab:
    vocab: VocabPack
    source_format: str
    decoder_kind: str
    decoder_config: dict[str, Any]
    tool_open_id: int | None
    tool_close_id: int | None
    source_sha256: str
    think_open_id: int | None = None
    think_close_id: int | None = None


def _detect_pair(
    ctrl: dict[int, str],
    default_pairs: tuple[tuple[str, str], ...],
    explicit_pair: tuple[str, str] | None = None,
) -> tuple[int | None, int | None]:
    by_text = {txt: tid for tid, txt in ctrl.items()}
    pairs = (explicit_pair,) if explicit_pair else default_pairs
    for op, cl in pairs:
        oid = by_text.get(op)
        cid = by_text.get(cl)
        if oid is not None and cid is not None and oid != cid:
            return oid, cid
    return None, None


def _detect_tool_pair(ctrl: dict[int, str], explicit_pair: tuple[str, str] | None = None) -> tuple[int | None, int | None]:
    return _detect_pair(ctrl, _DEFAULT_TOOL_PAIRS, explicit_pair)


def _detect_think_pair(ctrl: dict[int, str], explicit_pair: tuple[str, str] | None = None) -> tuple[int | None, int | None]:
    return _detect_pair(ctrl, _DEFAULT_THINK_PAIRS, explicit_pair)


_ALLOWED_SP_SEQUENCES: frozenset[tuple[str, ...]] = frozenset((
    ("Replace", "ByteFallback", "Fuse"),
    ("Replace", "Fuse"),
    ("ByteFallback", "Fuse", "Metaspace"),
    ("Metaspace",),
))


def _qualify_hf_decoder(dec: dict[str, Any] | None, model_type: str) -> tuple[str, dict[str, Any]]:
    if model_type == "WordPiece":
        raise UnsupportedTokenizerError("WordPiece tokenizer is unsupported (context-dependent continuation cleanup)")
    if dec is None:
        raise UnsupportedTokenizerError("Missing HF tokenizer decoder section; cannot qualify byte semantics")

    dtype = dec.get("type")
    if dtype == "ByteLevel":
        return "hf-bytelevel", {"type": "ByteLevel", "model_type": model_type}

    if dtype == "Metaspace":
        repl = str(dec.get("replacement", "▁"))
        if len(repl) != 1:
            raise UnsupportedTokenizerError(f"Unsupported Metaspace replacement: {repl!r}")
        prep = str(dec.get("prepend_scheme", "always" if dec.get("add_prefix_space", True) else "never"))
        return "hf-metaspace", {"type": "Metaspace", "replacement": repl, "prepend_scheme": prep, "byte_fallback": False}

    if dtype == "Sequence":
        steps = dec.get("decoders") or []
        if not all(isinstance(s, dict) for s in steps):
            raise UnsupportedTokenizerError("Malformed HF Sequence decoder steps")
        step_types = tuple(str(s.get("type") or "") for s in steps)
        if step_types == ("ByteLevel",):
            return "hf-bytelevel", {"type": "ByteLevel", "model_type": model_type}
        if step_types in _ALLOWED_SP_SEQUENCES:
            repl = "▁"
            for s in steps:
                if s.get("type") == "Replace":
                    pat = s.get("pattern") or {}
                    if isinstance(pat, dict) and isinstance(pat.get("String"), str) and s.get("content") == " ":
                        repl = pat["String"]
                    else:
                        raise UnsupportedTokenizerError(f"Unqualified Replace decoder step: {s!r}")
                elif s.get("type") == "Metaspace":
                    repl = str(s.get("replacement", "▁"))
            if len(repl) != 1:
                raise UnsupportedTokenizerError(f"Unsupported replacement char {repl!r}")
            return "hf-metaspace", {
                "type": "Sequence",
                "steps": list(step_types),
                "replacement": repl,
                "byte_fallback": "ByteFallback" in step_types,
            }
        raise UnsupportedTokenizerError(
            f"Unqualified HF Sequence decoder {list(step_types)!r} (unsupported stage order or context-dependent edit)"
        )

    raise UnsupportedTokenizerError(f"Unqualified HF decoder type: {dtype!r}")


def _finalize_eos(eos_ids: set[int], types: np.ndarray, tokens: list[bytes], ctrl: dict[int, str], src_name: str) -> None:
    if not eos_ids:
        raise UnsupportedTokenizerError(f"No confirmed EOG/EOS token IDs found in {src_name} (pass explicit_eos_ids)")
    for eid in eos_ids:
        if not (0 <= eid < len(tokens)):
            raise UnsupportedTokenizerError(f"EOS id {eid} out of range [0, {len(tokens)})")
        if types[eid] not in (3, 4):
            types[eid] = 3
            ctrl.setdefault(eid, tokens[eid].decode("utf-8", errors="replace"))


def load_hf_tokenizer(
    tokenizer_json_path: Path | str,
    *,
    tokenizer_config_path: Path | str | None = None,
    explicit_eos_ids: list[int] | None = None,
    tool_pair: tuple[str, str] | None = None,
) -> QualifiedVocab:
    """Load and qualify a HuggingFace `tokenizer.json` into raw per-token bytes."""
    p = Path(tokenizer_json_path)
    if p.stat().st_size > MAX_HF_JSON_BYTES:
        raise UnsupportedTokenizerError(f"tokenizer.json exceeds {MAX_HF_JSON_BYTES} bytes")
    raw_bytes = p.read_bytes()
    src_sha = hashlib.sha256(raw_bytes).hexdigest()
    data = json.loads(raw_bytes.decode("utf-8"))

    model = data.get("model") or {}
    model_type = str(model.get("type") or "")
    dec_kind, dec_cfg = _qualify_hf_decoder(data.get("decoder"), model_type)

    raw_vocab = model.get("vocab")
    if isinstance(raw_vocab, dict):
        # BPE: {piece: id}
        base_entries: list[tuple[int, str]] = [(int(tid), str(tok)) for tok, tid in raw_vocab.items()]
    elif isinstance(raw_vocab, list):
        # Unigram: [[piece, score], ...]
        base_entries = [(idx, str(item[0])) for idx, item in enumerate(raw_vocab)]
    else:
        raise UnsupportedTokenizerError("HF tokenizer.json missing valid model.vocab")

    added = data.get("added_tokens") or []
    max_id = max((tid for tid, _ in base_entries), default=-1)
    for a in added:
        if isinstance(a, dict) and "id" in a:
            max_id = max(max_id, int(a["id"]))
    vocab_size = max_id + 1
    if vocab_size <= 0 or vocab_size > MAX_GGUF_ARRAY_LEN:
        raise UnsupportedTokenizerError(f"Invalid vocab_size {vocab_size}")

    tokens: list[bytes] = [b""] * vocab_size
    types = np.full(vocab_size, 5, dtype=np.uint8)  # 5 = UNUSED
    ctrl: dict[int, str] = {}

    byte_fallback = bool(dec_cfg.get("byte_fallback", False))
    repl_char = str(dec_cfg.get("replacement", "▁"))

    base_ids: set[int] = set()
    for tid, piece in base_entries:
        if tid < 0 or tid >= vocab_size or tid in base_ids:
            raise UnsupportedTokenizerError(f"Invalid or duplicate token id {tid} in model.vocab")
        base_ids.add(tid)
        if byte_fallback and (m := _BYTE_FALLBACK_RE.match(piece)):
            tokens[tid] = bytes([int(m.group(1), 16)])
            types[tid] = 6  # BYTE
        elif dec_kind == "hf-bytelevel":
            tokens[tid] = _decode_gpt2_byte_level(piece)
            types[tid] = 1  # NORMAL
        elif dec_kind == "hf-metaspace":
            tokens[tid] = piece.replace(repl_char, " ").encode("utf-8")
            types[tid] = 1  # NORMAL

    # Classify added_tokens separately BEFORE finalizing EOG
    special_ctrl: dict[int, str] = {}
    for a in added:
        if not isinstance(a, dict) or "id" not in a or "content" not in a:
            continue
        tid = int(a["id"])
        content = str(a["content"])
        if not (0 <= tid < vocab_size):
            raise UnsupportedTokenizerError(f"Invalid added_token id {tid}")
        if a.get("special", False):
            tokens[tid] = content.encode("utf-8")
            types[tid] = 3  # CONTROL
            ctrl[tid] = content
            special_ctrl[tid] = content
        else:
            # Non-special added token: literal UTF-8 content, NOT GPT-2 byte-encoded!
            tokens[tid] = content.encode("utf-8")
            types[tid] = 1
            ctrl[tid] = content  # Record for tool delimiter discovery only (not auto-EOS)

    eos_ids: set[int] = set(explicit_eos_ids or ())
    eos_strs: set[str] = set()
    cfg_path = Path(tokenizer_config_path) if tokenizer_config_path else (p.parent / "tokenizer_config.json")
    if cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        eos_val = cfg.get("eos_token")
        if isinstance(eos_val, str):
            eos_strs.add(eos_val)
        elif isinstance(eos_val, dict) and isinstance(eos_val.get("content"), str):
            eos_strs.add(eos_val["content"])
    for tid, txt in special_ctrl.items():
        if txt in eos_strs or txt in _DEFAULT_EOS_STRINGS:
            eos_ids.add(tid)
            types[tid] = 3
    if not eos_ids and eos_strs:
        # Fallback only for explicit eos_token string declared in tokenizer_config.json
        for tid, txt in ctrl.items():
            if txt in eos_strs:
                eos_ids.add(tid)
                types[tid] = 3
    _finalize_eos(eos_ids, types, tokens, ctrl, "HF tokenizer")

    t_open, t_close = _detect_tool_pair(ctrl, tool_pair)
    th_open, th_close = _detect_think_pair(ctrl)
    # Remove non-special tokens from control_schema except detected tool/think delimiters / controls
    clean_ctrl = {k: v for k, v in ctrl.items() if types[k] in (3, 4) or k in (t_open, t_close, th_open, th_close)}
    vp = VocabPack.from_raw(tokens, types, sorted(eos_ids), clean_ctrl)
    return QualifiedVocab(vp, "hf-tokenizer-json", dec_kind, dec_cfg, t_open, t_close, src_sha, th_open, th_close)


# --- Bounded Pure-Python GGUF v2/v3 Metadata Reader ---

_GGUF_TYPE_SCALAR = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

_GGUF_WANTED_KEYS = frozenset((
    "tokenizer.ggml.model",
    "tokenizer.ggml.pre",
    "tokenizer.ggml.tokens",
    "tokenizer.ggml.token_type",
    "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.eog_token_id",
    "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.add_space_prefix",
))


def _read_exact(f, n: int) -> bytes:
    b = f.read(n)
    if len(b) != n:
        raise UnsupportedTokenizerError("Truncated GGUF metadata")
    return b


def _read_gguf_str(f) -> str:
    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
    if slen > MAX_GGUF_STR_BYTES:
        raise UnsupportedTokenizerError(f"GGUF string length {slen} exceeds cap")
    return _read_exact(f, slen).decode("utf-8", errors="surrogateescape")


def _seek_bounded(f, n: int, fsize: int) -> None:
    pos = f.tell()
    if n < 0 or pos + n > fsize:
        raise UnsupportedTokenizerError("Truncated GGUF metadata (skip exceeds EOF)")
    f.seek(n, 1)


def _skip_gguf_str(f, fsize: int) -> None:
    (slen,) = struct.unpack("<Q", _read_exact(f, 8))
    if slen > MAX_GGUF_STR_BYTES:
        raise UnsupportedTokenizerError(f"GGUF string length {slen} exceeds cap")
    _seek_bounded(f, slen, fsize)


def _read_gguf_val(f, vtype: int, keep: bool, fsize: int, depth: int = 0) -> Any:
    if depth > 4:
        raise UnsupportedTokenizerError("GGUF nested array depth exceeds cap")
    if vtype in _GGUF_TYPE_SCALAR:
        fmt, sz = _GGUF_TYPE_SCALAR[vtype]
        raw = _read_exact(f, sz)
        return struct.unpack(fmt, raw)[0] if keep else None
    if vtype == 8:  # STRING
        if keep:
            return _read_gguf_str(f)
        _skip_gguf_str(f, fsize)
        return None
    if vtype == 9:  # ARRAY
        elem_type, arr_len = struct.unpack("<IQ", _read_exact(f, 12))
        if arr_len > MAX_GGUF_ARRAY_LEN:
            raise UnsupportedTokenizerError(f"GGUF array length {arr_len} exceeds cap")
        if elem_type in _GGUF_TYPE_SCALAR:
            fmt, sz = _GGUF_TYPE_SCALAR[elem_type]
            total = arr_len * sz
            if not keep:
                _seek_bounded(f, total, fsize)
                return None
            raw = _read_exact(f, total)
            return list(struct.unpack(f"<{arr_len}{fmt[1]}", raw))
        if elem_type == 8:
            if not keep:
                for _ in range(arr_len):
                    _skip_gguf_str(f, fsize)
                return None
            return [_read_gguf_str(f) for _ in range(arr_len)]
        if not keep:
            for _ in range(arr_len):
                _read_gguf_val(f, elem_type, False, fsize, depth + 1)
            return None
        return [_read_gguf_val(f, elem_type, True, fsize, depth + 1) for _ in range(arr_len)]
    raise UnsupportedTokenizerError(f"Unknown GGUF value type: {vtype}")


def read_gguf_tokenizer_metadata(gguf_path: Path | str) -> tuple[dict[str, Any], str]:
    """Read only tokenizer KV metadata from a GGUF v2/v3 file (zero tensor I/O, strictly bounded)."""
    p = Path(gguf_path)
    fsize = p.stat().st_size
    meta: dict[str, Any] = {}
    h = hashlib.sha256()
    with p.open("rb") as f:
        hdr = _read_exact(f, 24)
        h.update(hdr)
        magic = hdr[:4]
        if magic != b"GGUF":
            raise UnsupportedTokenizerError(f"Not a GGUF file (magic={magic!r})")
        version, _n_tensors, n_kv = struct.unpack("<IQQ", hdr[4:24])
        if version not in (2, 3):
            raise UnsupportedTokenizerError(f"Unsupported GGUF version: {version}")
        if n_kv > MAX_GGUF_KV_COUNT:
            raise UnsupportedTokenizerError(f"GGUF KV count {n_kv} exceeds cap")
        for _ in range(n_kv):
            key = _read_gguf_str(f)
            (vtype,) = struct.unpack("<I", _read_exact(f, 4))
            keep = key in _GGUF_WANTED_KEYS
            val = _read_gguf_val(f, vtype, keep, fsize)
            if keep:
                meta[key] = val
    h.update(json.dumps({k: v for k, v in meta.items() if k != "tokenizer.ggml.tokens"}, sort_keys=True, default=str).encode())
    return meta, h.hexdigest()


def load_gguf_tokenizer(
    gguf_path: Path | str,
    *,
    explicit_eos_ids: list[int] | None = None,
    tool_pair: tuple[str, str] | None = None,
) -> QualifiedVocab:
    """Load and qualify tokenizer metadata directly from a GGUF v2/v3 file."""
    meta, src_sha = read_gguf_tokenizer_metadata(gguf_path)
    ggml_model = str(meta.get("tokenizer.ggml.model") or "")
    ggml_pre = str(meta.get("tokenizer.ggml.pre") or "")
    raw_tokens = meta.get("tokenizer.ggml.tokens")
    if not isinstance(raw_tokens, list) or not raw_tokens:
        raise UnsupportedTokenizerError("GGUF missing tokenizer.ggml.tokens")

    if ggml_model == "gpt2":
        dec_kind = "gguf-gpt2"
    elif ggml_model == "llama":
        dec_kind = "gguf-llama"
    else:
        raise UnsupportedTokenizerError(
            f"Unqualified GGUF tokenizer.ggml.model={ggml_model!r} (only 'gpt2' and 'llama' are qualified)"
        )

    vocab_size = len(raw_tokens)
    raw_types = meta.get("tokenizer.ggml.token_type")
    if raw_types is None:
        types = np.ones(vocab_size, dtype=np.uint8)
    elif isinstance(raw_types, list) and len(raw_types) == vocab_size:
        types = np.asarray(raw_types, dtype=np.uint8).copy()
    else:
        raise UnsupportedTokenizerError(
            f"GGUF tokenizer.ggml.token_type length mismatch (expected {vocab_size})"
        )

    tokens: list[bytes] = [b""] * vocab_size
    ctrl: dict[int, str] = {}
    for tid, piece in enumerate(raw_tokens):
        tt = int(types[tid])
        # GGUF enum llama_token_type: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE
        if tt == 6:
            m = _BYTE_FALLBACK_RE.match(piece)
            if not m:
                raise UnsupportedTokenizerError(f"GGUF BYTE token {tid} has non-<0xNN> piece {piece!r}")
            tokens[tid] = bytes([int(m.group(1), 16)])
        elif tt in (2, 3, 4, 5):
            # Keep UNKNOWN / CONTROL / USER_DEFINED / UNUSED out of visible normal sampling!
            tokens[tid] = piece.encode("utf-8", errors="surrogateescape")
            if tt in (3, 4):
                ctrl[tid] = piece
        elif tt == 1:
            if dec_kind == "gguf-gpt2":
                tokens[tid] = _decode_gpt2_byte_level(piece)
            else:
                tokens[tid] = piece.replace("▁", " ").encode("utf-8", errors="surrogateescape")
        else:
            raise UnsupportedTokenizerError(f"Unknown GGUF token_type={tt} at id={tid}")

    eos_ids: set[int] = set(explicit_eos_ids or ())
    for k in ("tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eog_token_id"):
        v = meta.get(k)
        if isinstance(v, int) and 0 <= v < vocab_size:
            eos_ids.add(v)
    for tid, txt in ctrl.items():
        if txt in _DEFAULT_EOS_STRINGS:
            eos_ids.add(tid)
    _finalize_eos(eos_ids, types, tokens, ctrl, "GGUF metadata")

    t_open, t_close = _detect_tool_pair(ctrl, tool_pair)
    th_open, th_close = _detect_think_pair(ctrl)
    dec_cfg = {
        "ggml_model": ggml_model,
        "ggml_pre": ggml_pre,
        "add_space_prefix": meta.get("tokenizer.ggml.add_space_prefix"),
    }
    vp = VocabPack.from_raw(tokens, types, sorted(eos_ids), ctrl)
    return QualifiedVocab(vp, "gguf", dec_kind, dec_cfg, t_open, t_close, src_sha, th_open, th_close)


def load_strata_pack(
    tiktoken_path: Path | str,
    tokenizer_config_path: Path | str,
    *,
    vocab_size: int = 248320,
    tool_pair: tuple[str, str] | None = None,
) -> QualifiedVocab:
    """Load legacy Strata Qwen4/Qwen3.8 tiktoken pack."""
    tp, cp = Path(tiktoken_path), Path(tokenizer_config_path)
    src_sha = hashlib.sha256(tp.read_bytes() + cp.read_bytes()).hexdigest()
    vp = VocabPack.from_qwen4_tiktoken(tp, cp, vocab_size=vocab_size)
    t_open, t_close = _detect_tool_pair(vp.control_schema, tool_pair)
    th_open, th_close = _detect_think_pair(vp.control_schema)
    return QualifiedVocab(vp, "strata-tiktoken", "tiktoken-b64", {"vocab_size": vocab_size}, t_open, t_close, src_sha, th_open, th_close)
