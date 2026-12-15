<p align="center"><a href="README.md">English</a> · <strong>한국어</strong></p>

<h1 align="center">llm-lang-output</h1>

<p align="center"><strong>llama.cpp</strong>, <strong>vLLM V1</strong>, <strong>SGLang</strong>, <strong>Strata</strong>용 범용 이질 스크립트 누출 0% 출력 정책. 모델 가중치를 건드리지 않고 UCD 17.0.0 UTF-8 바이트 DFA(<code>Q4LP v4</code> / <code>q4lp-profile-v4</code>) + AVX2/L1 비트셋 <code>PolicySession</code> + <strong>Margin-Aware MTHR</strong> + <strong><code>CHAN_THINK</code>·<code>CH_TOOL</code></strong> 채널 분리 + <strong>Script Lattice(<code>Invariant U</code>)</strong> 라우팅으로 16개 프로파일의 문자 혼입을 차단합니다.</p>

<p align="center">
  <a href="https://github.com/Burntgogi/llm-lang-output/actions/workflows/ci.yml"><img src="https://github.com/Burntgogi/llm-lang-output/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://github.com/Burntgogi/llm-lang-output/releases/tag/v0.2.1"><img src="https://img.shields.io/badge/release-v0.2.1%20pre--release-orange" alt="v0.2.1 Pre-release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0"></a>
</p>

<p align="center">
  <a href="https://github.com/Burntgogi/llm-lang-output/releases/tag/v0.2.1"><strong>v0.2.1 프리릴리즈</strong></a> ·
  <a href="docs/engine-support.md">엔진별 검증 상세</a> ·
  <a href="https://github.com/Burntgogi/qwen4-35B-lang-output">Strata 실서버 저장소 (Qwen4)</a> ·
  <a href="https://github.com/Burntgogi/qwen38-fn-ko-output">Strata 저장소 (Qwen 3.8)</a>
</p>

---

> [!IMPORTANT]
> **검증 범위 고지 및 기여 안내 (`vLLM V1` / `SGLang`)**
> - **`vLLM V1` 및 `SGLang` 어댑터는 소형 모델(`Qwen/Qwen2.5-0.5B-Instruct`, CPU) 기준의 작동 점검(smoke test)만 수행했으며, 실사용 환경 및 CUDA GPU 대규모 검증은 아직 완료되지 않았습니다.**
> - **`vLLM V1`, `SGLang`, `llama.cpp` CUDA, `Project Maya`, `NInfer` 환경에서의 실사용 테스트, GPU 벤치마크, 버그 제보 및 PR 기여를 환영합니다.** 자세한 내용은 [docs/engine-support.md](docs/engine-support.md)를 참고하세요.

## 핵심 요약 (`v0.2.1` 프리릴리즈)

| 항목 | 실측 결과 / 보장 |
| --- | --- |
| **`q4lp-profile-v4` 비ASCII Latin 차단** | 비라틴 주 언어 프로파일(`ko`, `ko-cjk`, `ja`, `zh-*`, `ru`, `uk`, `sr-Cyrl`)에서 비ASCII `Latn` 1,440자(`cụ`, `nhóm`, `görün`, `Đ`, `café`, 전각 영문) 차단, ASCII 52자·`Zyyy` 기호(`° × —`) 유지. `.q4lp` 테이블 재컴파일 필요. |
| **`CHAN_THINK` &amp; 보호형 `CH_TOOL`** | `<think>…</think>` 패스스루(UTF-8 경계 보호·MTHR 억제) + 턴 단위 순방향 채널 복원(이전 턴 오염 차단·강제 `<tool_call>`) + 요청별 `tool_policy="ascii_plus_target"` 한국어 도구 본문 보호를 C++·`llama.cpp`·`vLLM V1`·`SGLang`·프록시에 일관 적용 |
| **`llama.cpp` CPU 실서버 E2E** | `llama.cpp` b9896(`56e49d9a`, `Qwen2.5-3B-Instruct Q4_K_M`): 베이스라인 한자 **4자** 누출 → `ko` 보호 **0자**, 한/러 동시 처리 **0자**, SSE 스트리밍 **0자**; 스펙 디코딩 fail-closed 차단; 원자적 V1→V2 패처 업그레이드 |
| **코어·어댑터 성능 (152K 어휘, CPU)** | 네이티브 AVX2/L1 비트셋 `PolicySession::apply_dense_f32` **0.075 ms/step** (42배 가속) · `VisibleStreamGuard`(10 KB) **0.052 ms** (49배 / 검증 구간 100배+) · `SGLang` O(1) 증분 체크포인트 **0.0115 ms/step** (`len=2048+`, 202배 가속) |
| **보안·무결성** | `qwen4-35B-lang-output v0.4.1`과 `Q4LP v4` 바이트 100% 일치; `image_input_certified` 선택형 멀티모달 인증(기본 `False`)·`text+image` 텍스트 보존·`img_cur`/`img_hist` 텔레메트리; 프록시 클라이언트 인증·본문/동시성 제한·리다이렉트 경계 하드닝; FIPS 180-4 SHA-256 `manifest.json` 검증; `sealed` 금지 `preserve` fail-closed; 엄격한 ROOT→ROOT `extra_allow` 및 float32 MTHR 포화 |
| **자동 테스트** | `pytest` **77 통과** — Hypothesis 속성 테스트, 프록시 보안 테스트 31종, 차분 오라클(네이티브 / 스칼라 / `vLLM V1` / `SGLang`), C++17·C++20 `llama_sampler_i` 하네스, 체크아웃 외부 비편집 휠 격리 설치 검증 |

## 엔진별 지원 및 검증 현황

| 엔진 | 연동 방식 | 검증 상태 | 비고 |
| --- | --- | --- | --- |
| **공통 코어 (`llm_lang_output` + C++17/20)** | 자체 포함 `pip install .` 네이티브 + Python | **검증 완료 (CI)** | `Q4LP v4` 바이트 일치, UCD 17.0 전수 1,114,112 코드포인트(16개 프로파일, `ko-cjk` 포함), fail-closed HF ByteLevel/Metaspace·순수 Python GGUF v2/v3 로더, 원자적 SHA-256 매니페스트. |
| **`llama.cpp`** | `llama_sampler_i` + 원자적 `llama-server` 패처 + 선택형 프록시 | **CPU 실서버 E2E 검증 완료** | `llama.cpp` b9896(`56e49d9a`, `Qwen2.5-3B-Instruct Q4_K_M`) 실측. 외부 의존성 없는 C++17 SHA-256 매니페스트 검증 내장. CUDA 빌드 검증 기여 환영. |
| **`vLLM V1`** | 공식 `vllm.logits_processors` 엔트리포인트 (`pip install .`) | **소형 모델 작동 점검만 완료 (CPU)** | `vLLM 0.24.0+cpu`(`Qwen/Qwen2.5-0.5B-Instruct`, 혼합 `ko`/`ru` 배치) 자동 로드 + HF 로짓 루프(`8자 → 0자`). `removed → added → moved` 배치 업데이트 및 롤백 감지 구현. **GPU 검증·PR 환영.** |
| **`SGLang`** | `CustomLogitProcessor` (`__req__.output_ids` O(1) 체크포인트 + `complete_only` 폴백) | **소형 모델 작동 점검만 완료 (CPU)** | `SGLang 1.0.0` `dill` 왕복 및 `__req__.output_ids` 확인 + HF 로짓 루프(`8/6자 → 0자`). 라이브 GPU 서버 점검은 유휴 CUDA GPU 대기 중. **GPU 검증·PR 환영.** |
| **`Strata`** | 전용 실서버 검증 저장소 (동일 `Q4LP v4` 테이블 호환) | **실서버 검증 완료** | Dual RTX 3090 (MTP·DFlash2): [qwen4-35B-lang-output](https://github.com/Burntgogi/qwen4-35B-lang-output) (`v0.4.0`), [qwen38-fn-ko-output](https://github.com/Burntgogi/qwen38-fn-ko-output) (`v0.2.4`). |
| **`Project Maya` / `NInfer`** | 공통 `native/lang_policy_*.hpp` 재사용 | **로드맵 / 기여 환영** | 엔진 독립 C++17/20 핵심 헤더 재사용 가능(엔진별 얇은 브리지 연결 필요). |

## 빠른 시작

Python 3.10+ 및 C++17 컴파일러(`g++`, `clang++`, 또는 MSVC)가 필요합니다.

### 1. 설치 (C++17 네이티브 라이브러리 빌드 및 UCD 17.0 자동 번들)

```bash
pip install .
# 개발용 편집 설치:
pip install -e ".[dev]"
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
# 1. llama.cpp 체크아웃(b9896 / 56e49d9a 검증) 원자적 패치 및 빌드
python3 -c 'from llm_lang_output.adapters.llama_cpp import patch_llama_cpp_checkout; print(patch_llama_cpp_checkout("/path/to/llama.cpp"))'
cmake -S /path/to/llama.cpp -B /path/to/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON
cmake --build /path/to/llama.cpp/build --target llama-server -j "$(nproc)"

# 2. 운영자 테이블 디렉터리 지정 후 llama-server 실행 (로드 시 manifest.json SHA-256 자동 검증)
LLAMA_LANG_POLICY_DIR=./tables /path/to/llama.cpp/build/bin/llama-server \
  -m /path/to/model.gguf --host 127.0.0.1 --port 18098

# 3. (선택) OpenAI 자동 라우팅 + VisibleStreamGuard 프록시 실행
llm-lang-output proxy --backend llama_cpp --upstream http://127.0.0.1:18098 --tables ./tables --port 18099
```

#### B. `vLLM V1` *(소형 모델 작동 점검만 완료 · 기여 환영)*

```bash
# `pip install .` 시 vllm.logits_processors 엔트리포인트가 자동 등록됩니다.
export LLM_LANG_POLICY_DIR=./tables
vllm serve Qwen/Qwen2.5-0.5B-Instruct --port 8000

# (선택) OpenAI 자동 라우팅 프록시:
llm-lang-output proxy --backend vllm --upstream http://127.0.0.1:8000 --tables ./tables --port 18099
```

#### C. `SGLang` *(소형 모델 작동 점검만 완료 · 기여 환영)*

> [!WARNING]
> **보안 주의**: SGLang의 `--enable-custom-logit-processor`는 `dill.loads`로 입력 프로세서를 역직렬화합니다. **외부/비신뢰 클라이언트에 직접 노출하지 말고**, SGLang을 `127.0.0.1`에 바인딩한 뒤 경로 화이트리스트와 클라이언트 필드 제거를 수행하는 `llm-lang-output proxy --backend sglang` 뒤에 배치하세요.

```bash
export LLM_LANG_POLICY_DIR=./tables
python3 -m sglang.launch_server --model-path Qwen/Qwen2.5-0.5B-Instruct \
  --host 127.0.0.1 --port 30000 --enable-custom-logit-processor

llm-lang-output proxy --backend sglang --upstream http://127.0.0.1:30000 --tables ./tables --port 18099
```

## 지원 언어 (16개 프로파일 · UCD 17.0)

| 구분 | 프로파일 | 허용 스크립트 | 차단 보장 |
| --- | --- | --- | --- |
| 한국어 | `ko`, `ko-cjk` | `Hang + ASCII Latn` (`ko-cjk`는 CJK i18n용 `Hani+Hira+Kana` 추가) | 한자·키릴·가나·비ASCII Latn **0%** (`ko`), 아랍어·키릴·비ASCII Latn **0%** (`ko-cjk`) |
| 영어·라틴계 | `en`, `de`, `fr`, `es`, `pl`, `vi`, `sr-Latn` | `Latn` | 한자·한글·키릴·가나 **0%** |
| 키릴계 | `ru`, `uk`, `sr-Cyrl`, `ru-strict-script` | `Cyrl + ASCII Latn` (`strict`는 `Cyrl` 단독) | 한자·한글·가나·비ASCII Latn **0%** |
| 일본어 | `ja` | `Hani + Hira + Kana + ASCII Latn` | 한글·키릴·비ASCII Latn **0%** |
| 중국어 | `zh-Hans`, `zh-Hant` | `Hani (+ Bopo) + ASCII Latn` | 한글·키릴·가나·비ASCII Latn **0%** |

## 상세 문서 및 자매 저장소

- **[엔진별 지원·검증 상세 및 기여 가이드](docs/engine-support.md)** — 토크나이저 적격성 기준, 실측·작동 점검 기록, 알려진 제약, 기여 체크리스트
- **[qwen4-35B-lang-output (`v0.4.0`)](https://github.com/Burntgogi/qwen4-35B-lang-output)** — Qwen4-35B-A3B Strata 실서버 검증 저장소 (`Q4LP v4` 테이블 바이트 호환 · [인터랙티브 가이드](https://burntgogi.github.io/qwen4-35B-lang-output/index.ko.html))
- **[qwen38-fn-ko-output (`v0.2.4`)](https://github.com/Burntgogi/qwen38-fn-ko-output)** — Qwen 3.8 Flash Next용 Strata 저장소

---

[Apache-2.0](LICENSE) 라이선스 · Unicode License v3 고지는 [NOTICE](NOTICE) 참고.
