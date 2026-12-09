# llm-lang-output

[English](README.md) | **한국어**

**로컬 LLM 서빙 엔진(`llama.cpp`, `vLLM V1`, `SGLang`, `Strata`)용 범용 이질 스크립트 누출 0% 출력 정책.**

모델 가중치를 수정하지 않고 UCD 17.0.0 기반 UTF-8 바이트 DFA(Q4LP v4), **Margin-Aware MTHR**(금지 토큰 스파이크 시 정상 영어 기술어는 보존하면서 자연스러운 대상 언어 복원), **Phase 2 `CH_TOOL`**(`<tool_call>…</tool_call>` 도구 인자 다국어 패스스루), **Script Lattice (`Invariant U`)** 라우팅을 통합 제공합니다.

> [!IMPORTANT]
> **검증 범위 고지 및 기여 안내 (`vLLM V1` / `SGLang`)**
> - **`vLLM V1` 및 `SGLang` 어댑터는 소형 모델(`Qwen/Qwen2.5-0.5B-Instruct`, CPU) 기준의 작동 점검(smoke test)만 수행했으며, 실사용 환경 및 CUDA GPU 대규모 검증은 아직 완료되지 않았습니다.**
> - **`vLLM V1`, `SGLang`, `Project Maya`, `NInfer` 환경에서의 실사용 테스트, 버그 제보, GPU 벤치마크 및 PR 기여를 환영합니다.** 자세한 내용은 [docs/engine-support.md](docs/engine-support.md)를 참고하세요.

## 엔진별 지원 및 검증 현황

| 엔진 | 연동 방식 | 검증 상태 | 비고 |
| --- | --- | --- | --- |
| **공통 코어 (`llm_lang_output` + C++17/20)** | 네이티브 `lang_policy.{so,dll}` + Python | **검증 완료** | `qwen4-35B-lang-output v0.3.0`과 Q4LP v4 바이트 100% 일치; UCD 17.0 16개 프로파일(`ko-cjk` 포함); HF ByteLevel/Metaspace·GGUF v2/v3·Strata 로더; SHA-256 신뢰 매니페스트. |
| **`llama.cpp`** | `llama_sampler_i` + `llama-server` 패치 + 선택형 OpenAI 프록시 | **CPU 실서버 E2E 검증 완료** | `llama.cpp` b9896(`56e49d9a`, CPU 전용 빌드, `Qwen2.5-3B-Instruct Q4_K_M` GGUF) 실측: 베이스라인 한자 **4자** 누출 → `ko` 보호 **0자**, 한/러 동시 처리 **0자**, SSE 스트리밍 **0자**. 스펙 디코딩은 fail-closed 차단. |
| **`vLLM V1`** | 공식 `vllm.logits_processors` 엔트리포인트 (`pip install`) | **소형 모델 작동 점검만 완료 (실사용 미검증)** | `vLLM 0.24.0+cpu`(`Qwen/Qwen2.5-0.5B-Instruct`)에서 엔트리포인트 자동 로드 및 혼합 배치(`ko`/`ru`) 작동 점검 + HF 로짓 루프 한자 차단(`8자 → 0자`). **GPU·실사용 검증 기여 환영.** |
| **`SGLang`** | `CustomLogitProcessor` (`__req__.output_ids` 상태 추적 + `complete_only` 폴백) | **소형 모델 작동 점검만 완료 (실사용 미검증)** | 설치된 `SGLang 1.0.0`에서 `dill` `to_str()`/`from_str()` 왕복 및 `__req__.output_ids` 구조 확인 + HF 로짓 루프(`8/6자 → 0자`). 라이브 GPU 서버 점검은 유휴 CUDA GPU 대기 중. **실사용 검증 기여 환영.** |
| **`Strata`** | 전용 실서버 검증 저장소 | **실서버 검증 완료** | [qwen4-35B-lang-output](https://github.com/Burntgogi/qwen4-35B-lang-output) (`v0.3.0`), [qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output) (`v0.2.4`). |
| **`Project Maya` / `NInfer`** | 공통 `native/lang_policy_*.hpp` 재사용 | **로드맵 / 기여 환영** | 엔진 독립 C++17/20 핵심 헤더 재사용 가능(엔진별 얇은 브리지 연결 필요). |

## 빠른 시작

### 1. 네이티브 라이브러리 빌드 및 설치

```bash
# Linux / macOS (C++17 또는 C++20)
g++ -std=c++17 -O2 -fPIC -shared native/lang_policy_capi.cpp -o native/lang_policy.so
pip install -e .
```

### 2. `.q4lp` 테이블 및 신뢰 `manifest.json` 컴파일

```bash
# GGUF 모델에서 바로 컴파일 (메타데이터만 경량 파싱, 텐서 I/O 없음)
llm-lang-output compile --gguf /path/to/model.gguf \
  --profiles ko,ko-cjk,en,ru,ja,zh-Hans,zh-Hant \
  --out ./tables

# 또는 HuggingFace tokenizer.json에서 컴파일
llm-lang-output compile --hf-tokenizer /path/to/tokenizer.json \
  --profiles ko,ko-cjk,en,ru,ja,zh-Hans,zh-Hant \
  --out ./tables

# SHA-256 매니페스트 무결성 검증
llm-lang-output verify --tables ./tables
```

### 3. 서빙 엔진 연동

#### A. `llama.cpp` (`llama-server`)

```bash
# 1. llama.cpp 체크아웃(b9896 / 56e49d9a 검증) 패치 및 빌드
python3 -c 'from llm_lang_output.adapters.llama_cpp import patch_llama_cpp_checkout; print(patch_llama_cpp_checkout("/path/to/llama.cpp"))'
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON
cmake --build /path/to/llama.cpp/build --target llama-server -j "$(nproc)"

# 2. 운영자 테이블 디렉터리 지정 후 llama-server 실행
LLAMA_LANG_POLICY_DIR=./tables /path/to/llama.cpp/build/bin/llama-server \
  -m /path/to/model.gguf --host 127.0.0.1 --port 18098

# 3. (선택) OpenAI 자동 라우팅 + VisibleStreamGuard 프록시 실행
llm-lang-output proxy --backend llama_cpp --upstream http://127.0.0.1:18098 --tables ./tables --port 18099
```

#### B. `vLLM V1` (소형 모델 작동 점검만 완료 · 사용자 기여 환영)

```bash
# `pip install -e .` 시 vllm.logits_processors 엔트리포인트가 자동 등록됩니다.
export LLM_LANG_POLICY_DIR=./tables
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000
```

#### C. `SGLang` (소형 모델 작동 점검만 완료 · 사용자 기여 환영)

> [!WARNING]
> **보안 주의**: SGLang의 `--enable-custom-logit-processor`는 `dill.loads`로 입력 프로세서를 역직렬화합니다. **외부/비신뢰 클라이언트에 직접 노출하지 말고**, SGLang을 `127.0.0.1`에 바인딩한 뒤 클라이언트 입력 필드를 제거하는 `llm-lang-output proxy --backend sglang` 뒤에 배치하세요.

```bash
export LLM_LANG_POLICY_DIR=./tables
python3 -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 30000 --enable-custom-logit-processor

llm-lang-output proxy --backend sglang --upstream http://127.0.0.1:30000 --tables ./tables --port 18099
```

## 문서 및 테스트

- **[docs/engine-support.md](docs/engine-support.md)** — 검증 상세 기록, 토크나이저 적격성 기준, 알려진 제약, 기여 가이드.
- **오프라인 테스트**: `pytest -v` (43건: Q4LP v4 동등성·구조 검증, UCD 17.0 전수 검증, C++17/C++20 `llama_sampler_i` 하네스, HF/GGUF 토크나이저, 매니페스트 위변조 차단, `vLLM V1` 배치 상태 머신·스왑·롤백, `SGLang` 증분 체크포인트·격리, OpenAI 멀티라인 SSE 프록시·신뢰 경계).

## 라이선스

Apache License 2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)).
