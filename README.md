<p align="center"><strong>English</strong> · <a href="README.ko.md">한국어</a></p>

<h1 align="center">llm-lang-output</h1>

<p align="center">Engine-agnostic zero-cross-script-leak output policy for <strong>llama.cpp</strong>, <strong>vLLM V1</strong>, <strong>SGLang</strong>, and <strong>Strata</strong>. Uses a UCD 17.0.0 UTF-8 byte-level DFA (<code>Q4LP v4</code> / <code>q4lp-profile-v4</code>), AVX2/L1-bitset <code>PolicySession</code>, <strong>Margin-Aware MTHR</strong>, <strong><code>CHAN_THINK</code> &amp; <code>CH_TOOL</code></strong> channel separation, and <strong>Script Lattice (<code>Invariant U</code>)</strong> routing across 16 profiles with zero weight changes.</p>

<p align="center">
  <a href="https://github.com/Burntgogi/llm-lang-output/actions/workflows/ci.yml"><img src="https://github.com/Burntgogi/llm-lang-output/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Burntgogi/llm-lang-output/releases/tag/v0.2.1"><img src="https://img.shields.io/badge/release-v0.2.1%20pre--release-orange" alt="v0.2.1 Pre-release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://github.com/Burntgogi/llm-lang-output/releases/tag/v0.2.1"><strong>v0.2.1 Pre-release</strong></a> ·
  <a href="docs/engine-support.md">Engine Support &amp; Verification</a> ·
  <a href="https://github.com/Burntgogi/qwen4-35B-lang-output">Strata Production Repo (Qwen4)</a> ·
  <a href="https://github.com/Burntgogi/qwen38-fn-ko-output">Strata Repo (Qwen 3.8)</a>
</p>

---

> [!IMPORTANT]
> **Verification Status &amp; Call for Contributions (`vLLM V1` / `SGLang`)**
> - **`vLLM V1` and `SGLang` adapters have ONLY undergone small-model smoke testing (`Qwen/Qwen2.5-0.5B-Instruct` on CPU). They have NOT been verified in production workloads or on CUDA GPUs.**
> - **Community testing, GPU benchmarks, bug reports, and PRs for `vLLM V1`, `SGLang`, `llama.cpp` CUDA, `Project Maya`, and `NInfer` are very welcome!** See [docs/engine-support.md](docs/engine-support.md).

## Key Highlights (`v0.2.1` Pre-release)

| Area | Measured Result / Guarantee |
| --- | --- |
| **`q4lp-profile-v4` Non-ASCII Latin Block** | Non-Latin primary profiles (`ko`, `ko-cjk`, `ja`, `zh-*`, `ru`, `uk`, `sr-Cyrl`) block all 1,440 non-ASCII `Latn` codepoints (`cụ`, `nhóm`, `görün`, `Đ`, `café`, fullwidth Latin) while preserving ASCII 52 letters &amp; `Zyyy` symbols (`° × —`). Requires `.q4lp` table recompile. |
| **`CHAN_THINK` &amp; Protected `CH_TOOL`** | Simplified `<think>…</think>` pass-through (UTF-8 boundary guard, MTHR suppressed) + unified forward per-turn channel detection (stale prior-turn isolation, forced `<tool_call>`) + opt-in `tool_policy="ascii_plus_target"` for Korean tool-body protection across C++, `llama.cpp`, `vLLM V1`, `SGLang`, and proxy |
| **`llama.cpp` Live CPU E2E** | `llama.cpp` b9896 (`56e49d9a`, `Qwen2.5-3B-Instruct Q4_K_M`): adversarial baseline **4 Han** → protected `ko` **0**, concurrent `ko`+`ru` **0**, SSE streaming **0**; speculative mode fails closed; atomic V1→V2 patcher upgrade |
| **Core &amp; Adapter Speed (152K vocab, CPU)** | Native AVX2/L1-bitset `PolicySession::apply_dense_f32` **0.075 ms/step** (42× speedup) · `VisibleStreamGuard` (10 KB) **0.052 ms** (49× / 100×+ verify) · `SGLang` O(1) incremental checkpoint **0.0115 ms/step** at `len=2048+` (202× speedup) |
| **Security &amp; Integrity** | Byte-exact `Q4LP v4` parity with `qwen4-35B-lang-output v0.4.1`; `image_input_certified` opt-in multimodal gating (default `False`) + `text+image` text preservation &amp; `img_cur`/`img_hist` telemetry; hardened proxy client auth, body/concurrency limits, and redirect boundary; FIPS 180-4 SHA-256 `manifest.json` verification; fail-closed `sealed` + forbidden `preserve` admission; strict ROOT→ROOT `extra_allow` &amp; float32 MTHR saturation |
| **Automated Suite** | `pytest` **77 passed** — Hypothesis property tests, 31 proxy security tests, differential parity (Native / Scalar Oracle / `vLLM V1` / `SGLang`), C++17 &amp; C++20 `llama_sampler_i` harness, isolated non-editable wheel install outside checkout |

## Engine Support &amp; Verification Matrix

| Engine | Integration | Verification Status | Notes |
| --- | --- | --- | --- |
| **Core (`llm_lang_output` + C++17/20)** | Self-contained `pip install .` native lib + Python | **Verified (CI)** | Byte-exact `Q4LP v4`, exhaustive 1,114,112-codepoint UCD 17.0 (16 profiles incl. `ko-cjk`), fail-closed HF ByteLevel/Metaspace &amp; pure-Python GGUF v2/v3 loaders, atomic SHA-256 manifest. |
| **`llama.cpp`** | `llama_sampler_i` + atomic `llama-server` patcher + optional proxy | **CPU Live E2E Verified** | Verified on `llama.cpp` b9896 (`56e49d9a`, `Qwen2.5-3B-Instruct Q4_K_M`). Zero-dependency C++17 SHA-256 manifest check. CUDA build verification open for community testing. |
| **`vLLM V1`** | Official `vllm.logits_processors` entry point (`pip install .`) | **Smoke-Tested Only (CPU)** | Auto-discovered on `vLLM 0.24.0+cpu` (`Qwen/Qwen2.5-0.5B-Instruct`, mixed `ko`/`ru` batch) + HF logit-loop (`8 Han → 0`). Implements `removed → added → moved` batch updates &amp; rollback detection. **GPU testing &amp; PRs welcome.** |
| **`SGLang`** | `CustomLogitProcessor` (O(1) checkpoint via `__req__.output_ids` + `complete_only` fallback) | **Smoke-Tested Only (CPU)** | `dill` round-trip &amp; `__req__.output_ids` verified on `SGLang 1.0.0` + HF logit-loop (`8/6 Han → 0`). Live GPU server smoke pending idle CUDA GPU. **GPU testing &amp; PRs welcome.** |
| **`Strata`** | Dedicated production repos (same `Q4LP v4` tables) | **Production Verified** | Dual RTX 3090 (MTP &amp; DFlash2): [qwen4-35B-lang-output](https://github.com/Burntgogi/qwen4-35B-lang-output) (`v0.4.0`) &amp; [qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output) (`v0.2.4`). |
| **`Project Maya` / `NInfer`** | Shared `native/lang_policy_*.hpp` | **Roadmap / Community** | Reuse engine-agnostic C++17/20 core headers; thin engine bridge needed. |

## Quick Start

Requires Python 3.10+ and a C++17 compiler (`g++`, `clang++`, or MSVC).

### 1. Install (Compiles Native Library &amp; Bundles UCD 17.0 Automatically)

```bash
pip install .
# Or editable development install:
pip install -e ".[dev]"
```

### 2. Compile `.q4lp` Tables &amp; Trusted `manifest.json`

```bash
# From a GGUF model (bounded pure-Python metadata reader — zero tensor I/O)
llm-lang-output compile --gguf /path/to/model.gguf \
  --profiles ko,ko-cjk,en,ru,ja,zh-Hans,zh-Hant \
  --out ./tables

# Or from a HuggingFace tokenizer.json
llm-lang-output compile --hf-tokenizer /path/to/tokenizer.json \
  --profiles ko,ko-cjk,en,ru,ja,zh-Hans,zh-Hant \
  --out ./tables

# Verify SHA-256 manifest integrity
llm-lang-output verify --tables ./tables
```

### 3. Connect Your Serving Engine

#### Option A: `llama.cpp` (`llama-server`)

```bash
# 1. Atomically patch a llama.cpp checkout (verified on b9896 / 56e49d9a) and build llama-server
python3 -c 'from llm_lang_output.adapters.llama_cpp import patch_llama_cpp_checkout; print(patch_llama_cpp_checkout("/path/to/llama.cpp"))'
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON
cmake --build /path/to/llama.cpp/build --target llama-server -j "$(nproc)"

# 2. Start llama-server with operator table directory (verifies manifest.json SHA-256 on load)
LLAMA_LANG_POLICY_DIR=./tables /path/to/llama.cpp/build/bin/llama-server \
  -m /path/to/model.gguf --host 127.0.0.1 --port 18098

# 3. (Optional) Start hardened OpenAI routing + VisibleStreamGuard proxy
llm-lang-output proxy --backend llama_cpp --upstream http://127.0.0.1:18098 --tables ./tables --port 18099
```

#### Option B: `vLLM V1` *(Smoke-Tested Only — Contributions Welcome)*

```bash
# `pip install .` registers the `vllm.logits_processors` entry point automatically
export LLM_LANG_POLICY_DIR=./tables
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000

# Optional OpenAI auto-routing proxy:
llm-lang-output proxy --backend vllm --upstream http://127.0.0.1:8000 --tables ./tables --port 18099
```

#### Option C: `SGLang` *(Smoke-Tested Only — Contributions Welcome)*

> [!WARNING]
> **Security Boundary**: SGLang's `--enable-custom-logit-processor` deserializes incoming processors with `dill.loads`. **Never expose SGLang directly to untrusted clients.** Bind SGLang to `127.0.0.1` and place `llm-lang-output proxy --backend sglang` (strict route allowlist + strips client `custom_logit_processor` / `custom_params`) in front of it.

```bash
export LLM_LANG_POLICY_DIR=./tables
python3 -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 30000 --enable-custom-logit-processor

llm-lang-output proxy --backend sglang --upstream http://127.0.0.1:30000 --tables ./tables --port 18099
```

## Supported Languages (16 Profiles · UCD 17.0)

| Group | Profiles | Allowed Scripts | Blocked Cross-Script Leaks |
| --- | --- | --- | --- |
| Korean | `ko`, `ko-cjk` | `Hang + ASCII Latn` (`ko-cjk` adds `Hani+Hira+Kana` for CJK i18n) | **0%** Han/Cyrl/Kana/non-ASCII Latn (`ko`), **0%** Arabic/Cyrl/non-ASCII Latn (`ko-cjk`) |
| English &amp; Latin | `en`, `de`, `fr`, `es`, `pl`, `vi`, `sr-Latn` | `Latn` | **0%** Han, Hangul, Cyrillic, Kana |
| Cyrillic | `ru`, `uk`, `sr-Cyrl`, `ru-strict-script` | `Cyrl + ASCII Latn` (`Cyrl` only for strict) | **0%** Han, Hangul, Kana, non-ASCII Latn |
| Japanese | `ja` | `Hani + Hira + Kana + ASCII Latn` | **0%** Hangul, Cyrillic, non-ASCII Latn |
| Chinese | `zh-Hans`, `zh-Hant` | `Hani (+ Bopo) + ASCII Latn` | **0%** Hangul, Cyrillic, Kana, non-ASCII Latn |

## Detailed Documentation &amp; Sister Repositories

- **[Engine Support, Verification Evidence &amp; Contributor Guide](docs/engine-support.md)** — Tokenizer qualification rules, recorded E2E &amp; smoke evidence, known limits, and contribution checklist
- **[qwen4-35B-lang-output (`v0.4.0`)](https://github.com/Burntgogi/qwen4-35B-lang-output)** — Production-verified Strata CUDA L2-bitset + MTP/DFlash2 integration for Qwen4-35B-A3B (byte-identical `Q4LP v4` tables &amp; [Interactive Guide](https://burntgogi.github.io/qwen4-35B-lang-output/))
- **[qwen38-fn-ko-output (`v0.2.4`)](https://github.com/Burntgogi/qwen38-fn-ko-output)** — Strata integration for Qwen 3.8 Flash Next

---

Licensed under [Apache-2.0](LICENSE) · See [NOTICE](NOTICE) for Unicode License v3 attributions.
