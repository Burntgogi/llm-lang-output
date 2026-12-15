"""C++20 unit test harness compiling and verifying llama_sampler_lang_policy.cpp against mock llama.h."""
from __future__ import annotations
from pathlib import Path
import shutil
import subprocess
import sys
import pytest

from llm_lang_output import VocabPack, compile_profile_bundle
from llm_lang_output.tokenizers import QualifiedVocab

MOCK_LLAMA_H = r"""#pragma once
#include <cstddef>
#include <cstdint>

typedef int32_t llama_token;
struct llama_vocab { int32_t n_tokens; };
struct llama_token_data { llama_token id; float logit; float p; };
struct llama_token_data_array { llama_token_data * data; size_t size; int64_t selected; bool sorted; };
typedef void * llama_sampler_context_t;
struct llama_sampler;
struct ggml_context;
struct ggml_cgraph;
struct ggml_tensor;
struct llama_sampler_data;
typedef void * ggml_backend_buffer_type_t;

struct llama_sampler_i {
    const char *           (*name)(const struct llama_sampler * smpl);
    void                   (*accept)(struct llama_sampler * smpl, llama_token token);
    void                   (*apply)(struct llama_sampler * smpl, llama_token_data_array * cur_p);
    void                   (*reset)(struct llama_sampler * smpl);
    struct llama_sampler * (*clone)(const struct llama_sampler * smpl);
    void                   (*free)(struct llama_sampler * smpl);
    bool (*backend_init)(struct llama_sampler * smpl, ggml_backend_buffer_type_t buft);
    void (*backend_accept)(struct llama_sampler * smpl, struct ggml_context * ctx,
                           struct ggml_cgraph * gf, struct ggml_tensor * selected_token);
    void (*backend_apply)(struct llama_sampler * smpl, struct ggml_context * ctx,
                          struct ggml_cgraph * gf, struct llama_sampler_data * data);
    void (*backend_set_input)(struct llama_sampler * smpl);
};

struct llama_sampler {
    struct llama_sampler_i * iface;
    llama_sampler_context_t ctx;
};

inline int32_t llama_vocab_n_tokens(const struct llama_vocab * v) { return v ? v->n_tokens : 0; }
inline struct llama_sampler * llama_sampler_init(struct llama_sampler_i * iface, llama_sampler_context_t ctx) {
    return new llama_sampler{iface, ctx};
}
inline void llama_sampler_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) { smpl->iface->apply(smpl, cur_p); }
inline void llama_sampler_accept(struct llama_sampler * smpl, llama_token token) { smpl->iface->accept(smpl, token); }
inline void llama_sampler_reset(struct llama_sampler * smpl) { smpl->iface->reset(smpl); }
inline struct llama_sampler * llama_sampler_clone(const struct llama_sampler * smpl) { return smpl->iface->clone(smpl); }
inline void llama_sampler_free(struct llama_sampler * smpl) { smpl->iface->free(smpl); delete smpl; }
"""

HARNESS_CPP = r"""
#include "llama.h"
#include "llama_sampler_lang_policy.h"
#include "lang_policy_dfa.hpp"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) return 2;
    // Exhaustive ctz64 property (historical C++17 portability fix 1cb69cd)
    for (uint32_t bit = 0; bit < 64u; ++bit) {
        uint64_t x = 1ULL << bit;
        assert(lang_policy::ctz64(x) == bit);
    }
    uint64_t pattern = 0x8000000100010011ULL;
    uint32_t prev = 0, cnt = 0;
    while (pattern) {
        uint32_t idx = lang_policy::ctz64(pattern);
        if (cnt > 0) assert(idx > prev);
        prev = idx; ++cnt;
        pattern &= pattern - 1ULL;
    }
    assert(cnt == 5u);

    llama_vocab vocab{12};
    llama_lang_policy_params params;
    params.table_dir = argv[1];
    params.profile = "ko";
    params.max_tokens = 5;
    params.mthr_delta = 2.0f;
    params.mthr_margin = 0.5f;
    params.tool_open_id = 1;
    params.tool_close_id = 2;

    llama_sampler * smpl = llama_sampler_init_lang_policy(&vocab, params);
    assert(smpl != nullptr);

    // 1. Permuted candidate array + MTHR rescue (Han 8 at 12.0 beats Latin 3 at 4.2 -> Hangul 4 boosted 3.5 -> 5.5)
    std::vector<llama_token_data> cand;
    for (int i = 11; i >= 0; --i) cand.push_back({i, -5.0f, 0.0f});
    for (auto & d : cand) {
        if (d.id == 8) d.logit = 12.0f;
        if (d.id == 3) d.logit = 4.2f;
        if (d.id == 4) d.logit = 3.5f;
    }
    llama_token_data_array arr{cand.data(), cand.size(), -1, true};
    llama_sampler_apply(smpl, &arr);
    assert(llama_sampler_lang_policy_last_status(smpl) == 0);
    assert(arr.sorted == false);
    for (const auto & d : cand) {
        if (d.id == 8) assert(std::isinf(d.logit) && d.logit < 0);
        if (d.id == 4) assert(std::fabs(d.logit - 5.5f) < 1e-5f);
        if (d.id == 3) assert(std::fabs(d.logit - 4.2f) < 1e-5f);
    }

    // 2. Clone isolates mutable state; enter CH_TOOL (1) on original
    llama_sampler * cl = llama_sampler_clone(smpl);
    llama_sampler_accept(smpl, 1);  // rem: 4, CHAN_TOOL
    assert(llama_sampler_lang_policy_last_status(smpl) == 0);

    // Inside CH_TOOL: Japanese Han (9) allowed, EOS (0) and nested open (1) blocked
    for (auto & d : cand) d.logit = 0.0f;
    arr.sorted = true;
    llama_sampler_apply(smpl, &arr);
    assert(llama_sampler_lang_policy_last_status(smpl) == 0);
    for (const auto & d : cand) {
        if (d.id == 9) assert(std::isfinite(d.logit));
        if (d.id == 0 || d.id == 1) assert(std::isinf(d.logit) && d.logit < 0);
    }

    // Budget boundary in CH_TOOL: force </tool_call> (2) when rem_after == 0
    llama_sampler_accept(smpl, 9); // rem: 3
    llama_sampler_accept(smpl, 9); // rem: 2
    llama_sampler_accept(smpl, 9); // rem: 1
    for (auto & d : cand) d.logit = 0.0f;
    llama_sampler_apply(smpl, &arr);
    assert(llama_sampler_lang_policy_last_status(smpl) == 0);
    for (const auto & d : cand) {
        if (d.id == 2) assert(std::isfinite(d.logit));
        else assert(std::isinf(d.logit) && d.logit < 0);
    }
    llama_sampler_accept(smpl, 2); // rem: 0, back to CHAN_VIS
    assert(llama_sampler_lang_policy_last_status(smpl) == 0);

    // Clone is still at CHAN_VIS rem=5 -> Han (9) blocked, reset restores clean state
    for (auto & d : cand) d.logit = 0.0f;
    llama_sampler_apply(cl, &arr);
    assert(llama_sampler_lang_policy_last_status(cl) == 0);
    for (const auto & d : cand) {
        if (d.id == 9) assert(std::isinf(d.logit) && d.logit < 0);
    }
    // Empty support check (all -inf -> STATUS_EMPTY_SUPPORT = 1)
    for (auto & d : cand) d.logit = -std::numeric_limits<float>::infinity();
    llama_sampler_apply(cl, &arr);
    assert(llama_sampler_lang_policy_last_status(cl) == 1);

    llama_sampler_reset(cl);
    assert(llama_sampler_lang_policy_last_status(cl) == 0);

    auto st = llama_sampler_lang_policy_get_stats(smpl);
    assert(st.forbid_top1_blocked == 1 && st.mthr_triggered == 1 && st.tool_steps == 2);

    llama_sampler_free(cl);
    llama_sampler_free(smpl);

    // 2b. Engine-side prompt observation for <think> prefill (start_in_think=false -> observe_prompt(<think>) enters CHAN_THINK!)
    {
        // Retired non-zero think options MUST throw fail-closed
        for (int bad = 0; bad < 3; ++bad) {
            bool threw = false;
            try {
                llama_lang_policy_params bp = params;
                bp.tool_open_id = 0xFFFFFFFFu;
                bp.tool_close_id = 0xFFFFFFFFu;
                bp.think_open_id = 1;
                bp.think_close_id = 2;
                if (bad == 0) bp.think_min_vis_reserve = 1;
                if (bad == 1) bp.think_allow_tool = true;
                if (bad == 2) bp.think_allow_eos = true;
                llama_sampler * s = llama_sampler_init_lang_policy(&vocab, bp);
                if (s) llama_sampler_free(s);
            } catch (const std::exception &) {
                threw = true;
            }
            assert(threw);
        }

        llama_lang_policy_params tp = params;
        tp.tool_open_id = 0xFFFFFFFFu;
        tp.tool_close_id = 0xFFFFFFFFu;
        tp.think_open_id = 1;
        tp.think_close_id = 2;
        tp.start_in_think = false;
        tp.turn_start_tok = 3;  // use token 3 as synthetic turn boundary
        tp.think_min_vis_reserve = 0;
        llama_sampler * ts = llama_sampler_init_lang_policy(&vocab, tp);
        assert(ts != nullptr);
        // Stale unclosed <think>(1) BEFORE turn_start_tok(3) MUST NOT pollute current turn!
        llama_sampler_lang_policy_observe_prompt(ts, 1);
        llama_sampler_lang_policy_observe_prompt(ts, 3);
        for (auto & d : cand) d.logit = -5.0f;
        for (auto & d : cand) {
            if (d.id == 8) d.logit = 12.0f;
            if (d.id == 4) d.logit = 3.5f;
        }
        llama_sampler_apply(ts, &arr);
        assert(llama_sampler_lang_policy_last_status(ts) == 0);
        for (const auto & d : cand) {
            if (d.id == 8) assert(std::isinf(d.logit) && d.logit < 0);  // VIS blocks Han!
            if (d.id == 4) assert(std::fabs(d.logit - 5.5f) < 1e-5f);
        }
        // Unclosed <think>(1) AFTER turn_start_tok(3) enters CHAN_THINK!
        llama_sampler_lang_policy_observe_prompt(ts, 1);
        for (auto & d : cand) d.logit = -5.0f;
        for (auto & d : cand) {
            if (d.id == 8) d.logit = 12.0f;  // Han allowed in THINK without MTHR
            if (d.id == 4) d.logit = 3.5f;
        }
        llama_sampler_apply(ts, &arr);
        assert(llama_sampler_lang_policy_last_status(ts) == 0);
        for (const auto & d : cand) {
            if (d.id == 8) assert(std::fabs(d.logit - 12.0f) < 1e-5f);
            if (d.id == 4) assert(std::fabs(d.logit - 3.5f) < 1e-5f);
        }
        // Observing </think> in prompt returns initial channel to CHAN_VIS!
        llama_sampler_lang_policy_observe_prompt(ts, 2);
        for (auto & d : cand) d.logit = -5.0f;
        for (auto & d : cand) {
            if (d.id == 8) d.logit = 12.0f;
            if (d.id == 4) d.logit = 3.5f;
        }
        llama_sampler_apply(ts, &arr);
        assert(llama_sampler_lang_policy_last_status(ts) == 0);
        for (const auto & d : cand) {
            if (d.id == 8) assert(std::isinf(d.logit) && d.logit < 0);
            if (d.id == 4) assert(std::fabs(d.logit - 5.5f) < 1e-5f);
        }
        llama_sampler_free(ts);
    }

    // 2c. Protected CH_TOOL (tool_protect_body=true) + forced <tool_call> detection in prompt
    {
        llama_lang_policy_params pp = params;
        pp.tool_protect_body = true;
        pp.turn_start_tok = 3;
        llama_sampler * ps = llama_sampler_init_lang_policy(&vocab, pp);
        assert(ps != nullptr);
        llama_sampler_lang_policy_observe_prompt(ps, 3);
        llama_sampler_lang_policy_observe_prompt(ps, 1);  // forced <tool_call> in prompt -> CHAN_TOOL!
        for (auto & d : cand) d.logit = -5.0f;
        for (auto & d : cand) {
            if (d.id == 8) d.logit = 12.0f;  // Han BLOCKED even inside protected CH_TOOL!
            if (d.id == 4) d.logit = 3.5f;   // Hangul ALLOWED without MTHR boost!
            if (d.id == 2) d.logit = 1.0f;   // </tool_call> ALLOWED at root!
        }
        llama_sampler_apply(ps, &arr);
        assert(llama_sampler_lang_policy_last_status(ps) == 0);
        for (const auto & d : cand) {
            if (d.id == 8) assert(std::isinf(d.logit) && d.logit < 0);
            if (d.id == 4) assert(std::fabs(d.logit - 3.5f) < 1e-5f);
            if (d.id == 2) assert(std::fabs(d.logit - 1.0f) < 1e-5f);
            if (d.id == 0) assert(std::isinf(d.logit) && d.logit < 0);  // EOS blocked in TOOL
        }
        llama_sampler_free(ps);
    }

    // 3. Tampered manifest SHA-256 directory (argv[2]) MUST fail closed!
    if (argc == 3) {
        bool caught = false;
        try {
            llama_lang_policy_params bad_p = params;
            bad_p.table_dir = argv[2];
            llama_sampler * bad_s = llama_sampler_init_lang_policy(&vocab, bad_p);
            if (bad_s) llama_sampler_free(bad_s);
        } catch (const std::exception &) {
            caught = true;
        }
        assert(caught);
    }

    std::printf("PASS: cpp_llama_sampler_harness\n");
    return 0;
}
"""


@pytest.mark.parametrize("cxx_std", ["c++17", "c++20"])
def test_cpp_llama_sampler_interface_harness(tmp_path: Path, cxx_std: str):
    toks = [
        b"<|im_end|>", b"<tool_call>", b"</tool_call>", b"total",
        "누적".encode("utf-8"), b"\xed\x99", b"\xe4\xb8", b"\x89",
        "累计".encode("utf-8"), "故郷".encode("utf-8"), "привет".encode("utf-8"), "مرحبا".encode("utf-8"),
    ]
    vp = VocabPack.from_raw(toks, [3, 3, 3] + [1] * 9, [0], {0: "<|im_end|>", 1: "<tool_call>", 2: "</tool_call>"})
    qv = QualifiedVocab(vp, "synthetic", "hf-bytelevel", {"type": "ByteLevel"}, 1, 2, "0" * 64)
    tables_dir = tmp_path / "tables"
    compile_profile_bundle(qv, tables_dir, ("ko",))

    build_dir = tmp_path / f"build_{cxx_std}"
    build_dir.mkdir()
    (build_dir / "llama.h").write_text(MOCK_LLAMA_H, encoding="utf-8")
    harness_cpp = build_dir / "harness.cpp"
    harness_cpp.write_text(HARNESS_CPP, encoding="utf-8")

    root = Path(__file__).resolve().parent.parent
    native_dir = root / "native"
    adapter_dir = root / "llm_lang_output" / "adapters" / "llama_cpp"
    sampler_cpp = adapter_dir / "llama_sampler_lang_policy.cpp"
    exe = build_dir / ("harness.exe" if sys.platform == "win32" else "harness")

    if sys.platform == "win32":
        vcvars = Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat")
        if not vcvars.exists():
            pytest.skip("MSVC BuildTools not found")
        bat = build_dir / "compile.bat"
        bat.write_text(
            f'@echo off\r\ncall "{vcvars}" >nul\r\n'
            f'cl /nologo /std:{cxx_std} /O2 /EHsc /I"{build_dir}" /I"{native_dir}" /I"{adapter_dir}" '
            f'/Fe:"{exe}" "{harness_cpp}" "{sampler_cpp}"\r\n',
            encoding="utf-8",
        )
        r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True, cwd=str(build_dir))
    else:
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            pytest.skip("No C++ compiler found")
        r = subprocess.run(
            [cxx, f"-std={cxx_std}", "-O2", f"-I{build_dir}", f"-I{native_dir}", f"-I{adapter_dir}",
             str(harness_cpp), str(sampler_cpp), "-o", str(exe)],
            capture_output=True, text=True,
        )
    assert r.returncode == 0, f"Compile failed:\n{r.stdout}\n{r.stderr}"
    # Build a tampered directory where ko.q4lp is valid Q4LP v4 but manifest.json has a mismatched SHA-256!
    import json as _json
    bad_dir = tmp_path / f"bad_tables_{cxx_std}"
    shutil.copytree(tables_dir, bad_dir)
    md = _json.loads((tables_dir / "manifest.json").read_text(encoding="utf-8"))
    orig_sha = md["tables"]["ko"]["q4lp_sha256"]
    md["tables"]["ko"]["q4lp_sha256"] = ("0" if orig_sha[0] != "0" else "1") + orig_sha[1:]
    (bad_dir / "manifest.json").write_text(_json.dumps(md, indent=2), encoding="utf-8")

    run = subprocess.run([str(exe), str(tables_dir), str(bad_dir)], capture_output=True, text=True)
    assert run.returncode == 0, f"Harness failed:\n{run.stdout}\n{run.stderr}"
    assert "PASS: cpp_llama_sampler_harness" in run.stdout
