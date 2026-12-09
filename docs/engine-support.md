# Engine Support, Verification Evidence & Contributor Guide

This document records exact verification environments, known technical boundaries, and how to contribute testing or new engine adapters.

## 1. Tokenizer Qualification Rules (Fail-Closed)

`llm_lang_output/tokenizers.py` refuses to compile tables when a tokenizer's runtime byte semantics cannot be proven context-independent:

| Source / Decoder | Status | Notes |
| --- | --- | --- |
| HuggingFace `ByteLevel` BPE (`Qwen2.5`–`Qwen4`, `Llama-3`, `DeepSeek`, `GLM`) | **Qualified** | Exact inverse of GPT-2 `bytes_to_unicode()`; `added_tokens` classified before byte conversion; literal `<0x41>` tokens are NOT treated as byte fallback. |
| HuggingFace `Metaspace` / `Sequence(Replace, ByteFallback, Fuse)` | **Qualified** | Checks replacement character and decodes `<0xNN>` only when `ByteFallback` is declared. |
| GGUF v2/v3 `gpt2` and `llama` | **Qualified** | Bounded pure-Python metadata reader (zero tensor I/O); classifies `token_type` (`1=NORMAL`, `2=UNKNOWN`, `3=CONTROL`, `4=USER_DEFINED`, `5=UNUSED`, `6=BYTE`) before byte conversion. |
| Strata tiktoken packs | **Qualified** | Backward compatible with `qwen4-35B-lang-output` and `qwen38-fn-ko-output`. |
| `WordPiece`, GGUF `t5`/`bert`/`rwkv`, `Strip`-based sequences | **Rejected (fail-closed)** | Context-dependent continuation cleanup cannot be represented by a static byte DFA. |

Every compiled directory writes a trusted `manifest.json` binding each `.q4lp` SHA-256 digest to `vocab_size`, `pieces_sha256`, `control_schema_sha256`, `eos_ids`, `decoder_kind`, `ucd_sha256`, and qualified single-ID `tool_open_id` / `tool_close_id`.

## 2. Recorded Verification Evidence

### Phase 1 — Engine-Agnostic Core (`llm_lang_output` + C++17/20 `lang_policy`)
- **Cross-repo wire parity**: Byte-for-byte identical Q4LP v4 serialization (`Q4LP\x04\x00\x00\x00`) vs `qwen4-35B-lang-output v0.3.0` across `ko`, `ko-cjk`, `en`, `ru`, `ja`, `zh-Hans`.
- **Exhaustive UCD 17.0.0**: 0 mismatches across all 1,114,112 Unicode codepoints and exhaustive state/budget equivalence checks.
- **Native builds verified**: MSVC 2022 (`cl /std:c++17` and `/std:c++20`) on Windows x64; GCC `13.3.0` (`-std=c++17` and `-std=c++20`) on Ubuntu 24.04 x64.

### Phase 2 — `llama.cpp` (`llama_sampler_i` + `llama-server` + Proxy)
- **Pinned revision**: `llama.cpp` b9896 (`56e49d9a5e8721e929219832395b380de0b8e3b4`), CPU-only build (`-DGGML_CUDA=OFF`, zero GPU libraries linked).
- **Model**: `qwen2.5-3b-instruct-q4_k_m.gguf` (`vocab_size=151936`, `decoder_kind=gguf-gpt2`, `eos_ids=[151643, 151645]`, `tool_open_id=151657`, `tool_close_id=151658`, `ko.q4lp=1,872,330 B`).
- **Live HTTP E2E (`temperature=0.0`, `max_tokens=96`, `seed=42`)**:
  - Direct baseline (no policy) on adversarial Han-forcing prompt: **4 Han characters leaked**.
  - Proxy `strict;profile=ko`: **0 Han / 0 Kana / 0 Arabic**, 21 Hangul chars.
  - Interleaved concurrent slots (`ko` + `ru` in `auto` mode): Korean **0 Han / 0 Cyrillic** (103 Hangul); Russian **0 Han / 0 Hangul** (275 Cyrillic).
  - SSE streaming (`stream=true`, `strict;profile=ko`): `[DONE]` received, 40 chunks, **0 Han / 0 Kana / 0 Arabic** (56 Hangul).
- **Known limits**: Backend preselection is disabled and speculative decoding fails closed with HTTP 400 when `lang_policy` is active. CUDA `llama-server` build verification is open for community testing.

### Phase 3 — `vLLM V1` (Smoke-Tested Only — Not Production-Verified)
- **Runtime**: `vLLM 0.24.0+cpu`, PyTorch `2.11.0+cpu`, Python `3.12.3`, `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`), CPU float32, greedy (`max_tokens=64`).
- **Verified**:
  - Auto-discovery of `LangPolicyLogitsProcessor` via `[project.entry-points."vllm.logits_processors"]`.
  - Protected `ko` (`28 Hangul`, `0` Han/Kana/Arabic) and interleaved mixed batch (`ko` + `ru`: `114 Cyrillic`, `0` forbidden cross-script chars).
  - Real `Qwen2.5-0.5B-Instruct` HF logit-loop suppression test: baseline leaked **8 Han** → protected `ko` **0 Han** (`forbid_top1_blocked=2`, `mthr_triggered=2`); interleaved `ko`/`ru` **0** forbidden chars (`forbid_top1_blocked=3`, `mthr_triggered=3`).
- **Not yet verified**: CUDA GPU execution, high-concurrency production traffic, vLLM V1 nightly module-path changes (`0.35+`), speculative decoding.

### Phase 3 — `SGLang` (Smoke-Tested Only — Not Production-Verified)
- **Runtime checked**: Installed `SGLang 1.0.0` (Python `3.12.3`, `dill 0.4.1`), `Qwen/Qwen2.5-0.5B-Instruct` (`7ae557604adf67be50417f59c2c2f167def9a775`).
- **Verified**:
  - `SGLangLangPolicyProcessor.to_str()` / `from_str()` `dill` serialization round-trip against installed SGLang `1.0.0`.
  - Confirmed upstream `SGLang 1.0.0` provides `__req__.output_ids` in `custom_param_list`.
  - HF CPU logit-loop smoke: baseline leaked **8 Han** (`ko`) / **6 Han** (`ru`) → stateful mode **0/0** and `complete_only` fallback **0/0**.
- **Not yet verified**: Live `sglang.launch_server` GPU run (`sgl_kernel` requires an idle CUDA GPU).

## 3. Contributing

We actively welcome PRs and test reports for:
1. **CUDA GPU smoke & throughput benchmarks** for `vLLM V1` (including newer vLLM module layouts) and `SGLang` (`--enable-custom-logit-processor` behind `llm-lang-output proxy`).
2. **`llama.cpp` CUDA + newer build anchor updates** (and speculative-rollback verification).
3. **`Project Maya` and `NInfer` adapters** reusing `native/lang_policy_dfa.hpp`, `native/lang_policy_session.hpp`, and `native/lang_policy_gpu.cuh`.
