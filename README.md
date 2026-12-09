# llm-lang-output

**English** | [한국어](README.ko.md)

**Engine-agnostic zero-cross-script-leak output policy for local LLM serving (`llama.cpp`, `vLLM V1`, `SGLang`, and `Strata`).**

Eliminates cross-script leakage (e.g., unwanted Chinese Han characters in Korean/English/Russian responses) **without changing model weights**, using a UCD 17.0.0 byte-level UTF-8 DFA (Q4LP v4), **Margin-Aware MTHR** (rescues natural target-language tokens when a forbidden token spikes without touching legitimate technical English), **Phase 2 `CH_TOOL`** (unmasked foreign-script tool arguments inside `<tool_call>…</tool_call>`), and **Script Lattice (`Invariant U`)** routing.

> [!IMPORTANT]
> **Verification Status & Call for Contributions (`vLLM V1` / `SGLang`)**
> - **`vLLM V1` and `SGLang` adapters have ONLY undergone small-model smoke testing (`Qwen/Qwen2.5-0.5B-Instruct` on CPU). They have NOT been verified in production workloads or on CUDA GPUs.**
> - **Community testing, bug reports, GPU benchmarks, and PRs for `vLLM V1`, `SGLang`, `Project Maya`, and `NInfer` are very welcome!** See [docs/engine-support.md](docs/engine-support.md).

## Engine Support & Verification Matrix

| Engine | Integration | Verification Status | Notes |
| --- | --- | --- | --- |
| **Core (`llm_lang_output` + C++17/20)** | Native `lang_policy.{so,dll}` + Python | **Verified** | Byte-exact Q4LP v4 parity with `qwen4-35B-lang-output v0.3.0`; exhaustive 1,114,112-codepoint UCD 17.0 (16 profiles incl. `ko-cjk`); HF ByteLevel/Metaspace + GGUF v2/v3 + Strata loaders; SHA-256 trusted manifest. |
| **`llama.cpp`** | `llama_sampler_i` + `llama-server` patch + optional OpenAI proxy | **CPU Live E2E Verified** | Verified on `llama.cpp` b9896 (`56e49d9a`, CPU-only build, `Qwen2.5-3B-Instruct Q4_K_M` GGUF): baseline leaked **4 Han** → protected `ko` **0**, concurrent `ko`+`ru` **0**, SSE streaming **0**. Speculative mode fails closed. |
| **`vLLM V1`** | Official `vllm.logits_processors` entry point (`pip install`) | **Smoke-Tested Only (CPU)** | Auto-discovered and run on `vLLM 0.24.0+cpu` (`Qwen/Qwen2.5-0.5B-Instruct`, mixed `ko`/`ru` batch) + HF logit-loop suppression (`8 Han → 0`). **Not production-verified; GPU testing & PRs welcome.** |
| **`SGLang`** | `CustomLogitProcessor` (stateful via `__req__.output_ids` + `complete_only` fallback) | **Smoke-Tested Only (CPU)** | `dill` `to_str()`/`from_str()` round-trip & `__req__.output_ids` verified on installed `SGLang 1.0.0` + HF logit-loop (`8/6 Han → 0`). Live SGLang GPU server smoke pending idle CUDA GPU. **Not production-verified; contributions welcome.** |
| **`Strata`** | Dedicated production repos | **Production Verified** | See [qwen4-35B-lang-output](https://github.com/Burntgogi/qwen4-35B-lang-output) (`v0.3.0`) & [qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output) (`v0.2.4`). |
| **`Project Maya` / `NInfer`** | Shared `native/lang_policy_*.hpp` | **Roadmap / Community** | Reuse engine-agnostic C++17/20 core headers; thin engine bridge needed. |

## Quick Start

### 1. Build Native Library & Install

```bash
# Linux / macOS (C++17 or C++20)
g++ -std=c++17 -O2 -fPIC -shared native/lang_policy_capi.cpp -o native/lang_policy.so
pip install -e .
```

### 2. Compile `.q4lp` Tables + Trusted `manifest.json`

```bash
# From a GGUF file (pure-Python bounded metadata reader — zero tensor I/O)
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

### 3. Run With Your Serving Engine

#### Option A: `llama.cpp` (`llama-server`)

```bash
# 1. Patch a llama.cpp checkout (verified on b9896 / 56e49d9a) and build llama-server
python3 -c 'from llm_lang_output.adapters.llama_cpp import patch_llama_cpp_checkout; print(patch_llama_cpp_checkout("/path/to/llama.cpp"))'
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON
cmake --build /path/to/llama.cpp/build --target llama-server -j "$(nproc)"

# 2. Start llama-server with operator table directory
LLAMA_LANG_POLICY_DIR=./tables /path/to/llama.cpp/build/bin/llama-server \
  -m /path/to/model.gguf --host 127.0.0.1 --port 18098

# 3. (Optional) Start OpenAI routing + VisibleStreamGuard proxy
llm-lang-output proxy --backend llama_cpp --upstream http://127.0.0.1:18098 --tables ./tables --port 18099
```

#### Option B: `vLLM V1` (Smoke-Tested Only — Community Contributions Welcome)

```bash
# `pip install -e .` automatically registers the `vllm.logits_processors` entry point
export LLM_LANG_POLICY_DIR=./tables
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000

# Pass per-request policy via extra_args / vllm_xargs (or use `llm-lang-output proxy --backend vllm`)
```

#### Option C: `SGLang` (Smoke-Tested Only — Community Contributions Welcome)

> [!WARNING]
> **Security Boundary**: SGLang's `--enable-custom-logit-processor` deserializes incoming processors with `dill.loads`. **Never expose it directly to untrusted clients.** Bind SGLang to `127.0.0.1` and place `llm-lang-output proxy --backend sglang` (which strips client-supplied `custom_logit_processor` and `custom_params`) in front of it.

```bash
export LLM_LANG_POLICY_DIR=./tables
python3 -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 30000 --enable-custom-logit-processor

llm-lang-output proxy --backend sglang --upstream http://127.0.0.1:30000 --tables ./tables --port 18099
```

## Architecture & Docs

- **[docs/engine-support.md](docs/engine-support.md)** — Detailed verification evidence, tokenizer qualification rules, known limitations, and contributor guide.
- **16 UCD 17.0 Profiles**: `ko`, `ko-cjk`, `en`, `de`, `fr`, `es`, `pl`, `vi`, `sr-Latn`, `ru`, `uk`, `sr-Cyrl`, `ru-strict-script`, `ja`, `zh-Hans`, `zh-Hant`.
- **Tests**: `pytest -v` runs 43 offline unit, differential, and Hypothesis property tests (Q4LP v4 parity & structural fuzzing, exhaustive UCD 17.0, C++17 & C++20 `llama_sampler_i` harness, HF/GGUF tokenizers, manifest tampering, `vLLM V1` BatchUpdate state machine/swaps/rollbacks, `SGLang` incremental checkpoints & isolation, OpenAI multi-line SSE proxy & trust boundary).

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
