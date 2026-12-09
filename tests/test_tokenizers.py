"""Tests for qualified universal tokenizer extractors (HF ByteLevel/Metaspace, GGUF binary, fail-closed checks)."""
from __future__ import annotations
import json
from pathlib import Path
import struct
import pytest

from llm_lang_output import PolicyEngine, UnsupportedTokenizerError, load_gguf_tokenizer, load_hf_tokenizer


def _write_gguf(path: Path, kvs: list[tuple[str, int, object]]) -> None:
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, 0, len(kvs)))

    def put_str(s: str) -> None:
        b = s.encode("utf-8")
        buf.extend(struct.pack("<Q", len(b)))
        buf.extend(b)

    for k, vtype, val in kvs:
        put_str(k)
        buf.extend(struct.pack("<I", vtype))
        if vtype == 4:
            buf.extend(struct.pack("<I", val))
        elif vtype == 7:
            buf.extend(struct.pack("<?", val))
        elif vtype == 8:
            put_str(val)
        elif vtype == 9:
            elem_type, items = val
            buf.extend(struct.pack("<IQ", elem_type, len(items)))
            for it in items:
                if elem_type == 8:
                    put_str(it)
                elif elem_type == 5:
                    buf.extend(struct.pack("<i", it))
    path.write_bytes(bytes(buf))


def test_hf_bytelevel_gpt2_inversion_and_added_tokens(tmp_path: Path):
    # GPT-2 byte-level maps 0x20 (' ') -> 'Ġ' (U+0120), 0x0A ('\n') -> 'Ċ' (U+010A),
    # Hangul '가' (EA B0 80) -> 'ê' (0xEA), '°' (0xB0), 'Ģ' (0x80 -> U+0122? Let's verify via inverse!)
    from llm_lang_output.tokenizers import _GPT2_U2B
    b2u = {b: u for u, b in _GPT2_U2B.items()}
    enc = lambda raw: "".join(b2u[b] for b in raw)

    tok_json = {
        "model": {
            "type": "BPE",
            "vocab": {
                enc(b" hello"): 0,
                enc(b"\n"): 1,
                enc("안녕".encode("utf-8")): 2,
                enc("累计".encode("utf-8")): 3,
                "<0x41>": 4,  # Literal text token in ByteLevel (NOT byte fallback!)
            },
        },
        "decoder": {"type": "ByteLevel"},
        "added_tokens": [
            {"id": 5, "content": "<|im_end|>", "special": True},
            {"id": 6, "content": "<tool_call>", "special": True},
            {"id": 7, "content": "</tool_call>", "special": True},
        ],
    }
    p = tmp_path / "tokenizer.json"
    p.write_text(json.dumps(tok_json), encoding="utf-8")
    qv = load_hf_tokenizer(p)
    assert qv.decoder_kind == "hf-bytelevel"
    assert qv.vocab.tokens[0] == b" hello"
    assert qv.vocab.tokens[1] == b"\n"
    assert qv.vocab.tokens[2] == "안녕".encode("utf-8")
    assert qv.vocab.tokens[3] == "累计".encode("utf-8")
    assert qv.vocab.tokens[4] == b"<0x41>"  # Must stay literal, NOT 'A'!
    assert qv.vocab.eos_ids == (5,)
    assert (qv.tool_open_id, qv.tool_close_id) == (6, 7)

    eng = PolicyEngine("ko", qv.vocab)
    assert eng.is_allowed(0, 0, 5)
    assert eng.is_allowed(0, 2, 5)
    assert not eng.is_allowed(0, 3, 5)  # Han blocked!


def test_hf_metaspace_with_byte_fallback_and_fail_closed_wordpiece(tmp_path: Path):
    tok_sp = {
        "model": {"type": "BPE", "vocab": {"▁hello": 0, "<0xED>": 1, "<0x99>": 2, "<0x89>": 3, "▁累计": 4}},
        "decoder": {
            "type": "Sequence",
            "decoders": [
                {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                {"type": "ByteFallback"},
                {"type": "Fuse"},
            ],
        },
        "added_tokens": [{"id": 5, "content": "</s>", "special": True}],
    }
    p = tmp_path / "sp.json"
    p.write_text(json.dumps(tok_sp), encoding="utf-8")
    qv = load_hf_tokenizer(p)
    assert qv.decoder_kind == "hf-metaspace"
    assert qv.vocab.tokens[0] == b" hello"
    assert qv.vocab.tokens[1] == b"\xed"
    assert int(qv.vocab.token_types[1]) == 6  # BYTE
    eng = PolicyEngine("ko", qv.vocab)
    assert eng.is_allowed(0, 1, 2)  # ED -> 99 -> 89 = '홉' (3 tokens -> rem_after=2)
    assert not eng.is_allowed(0, 1, 1)  # Needs 2 more tokens!
    assert not eng.is_allowed(0, 4, 5)  # ' 累计' blocked!

    # WordPiece MUST fail closed
    wp = tmp_path / "wp.json"
    wp.write_text(json.dumps({"model": {"type": "WordPiece", "vocab": {"a": 0}}, "decoder": {"type": "WordPiece"}}), encoding="utf-8")
    with pytest.raises(UnsupportedTokenizerError):
        load_hf_tokenizer(wp)


def test_gguf_binary_reader_gpt2_and_rejects_t5(tmp_path: Path):
    from llm_lang_output.tokenizers import _GPT2_U2B
    b2u = {b: u for u, b in _GPT2_U2B.items()}
    enc = lambda raw: "".join(b2u[b] for b in raw)

    gguf_p = tmp_path / "mini.gguf"
    _write_gguf(gguf_p, [
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.pre", 8, "qwen2"),
        ("tokenizer.ggml.tokens", 9, (8, [
            enc(b" world"), enc("한글".encode("utf-8")), enc("汉字".encode("utf-8")),
            "<|endoftext|>", "<tool_call>", "</tool_call>", "<0x89>",
        ])),
        ("tokenizer.ggml.token_type", 9, (5, [1, 1, 1, 3, 3, 3, 6])),
        ("tokenizer.ggml.eos_token_id", 4, 3),
    ])
    qv = load_gguf_tokenizer(gguf_p)
    assert qv.decoder_kind == "gguf-gpt2"
    assert qv.vocab.tokens[0] == b" world"
    assert qv.vocab.tokens[1] == "한글".encode("utf-8")
    assert qv.vocab.tokens[6] == b"\x89"
    assert qv.vocab.eos_ids == (3,)
    assert (qv.tool_open_id, qv.tool_close_id) == (4, 5)

    t5_p = tmp_path / "t5.gguf"
    _write_gguf(t5_p, [
        ("tokenizer.ggml.model", 8, "t5"),
        ("tokenizer.ggml.tokens", 9, (8, ["a", "</s>"])),
        ("tokenizer.ggml.eos_token_id", 4, 1),
    ])
    with pytest.raises(UnsupportedTokenizerError):
        load_gguf_tokenizer(t5_p)
