"""Fail-closed anchor patcher for llama.cpp (verified on b9896 / 56e49d9a).

Copies engine-agnostic C++20 headers (`lang_policy_dfa.hpp`, `lang_policy_session.hpp`) and
`llama_sampler_lang_policy.{h,cpp}` into `common/`, wires `lang_policy` as a first-class
member of `common_sampler` (applied FIRST on full logits, advanced ONLY on generated tokens,
disables backend sampling, rejects speculative mode when active, throws clean std::runtime_error
on empty support / NaN / budget exhaustion), and adds `"lang_policy"` JSON schema parsing to
`tools/server/server-schema.cpp`.
"""
from __future__ import annotations
from pathlib import Path
import shutil

_MARKER = "/* LLM_LANG_OUTPUT_PATCH_V1 */"


def _replace_once(path: Path, anchor: str, replacement: str, label: str) -> None:
    text = path.read_text(encoding="utf-8")
    if _MARKER in text and label in text:
        return
    cnt = text.count(anchor)
    if cnt != 1:
        raise RuntimeError(f"Anchor {label!r} in {path} matched {cnt} times (expected 1); refusing to patch")
    path.write_text(text.replace(anchor, replacement, 1), encoding="utf-8", newline="\n")


def patch_llama_cpp_checkout(llama_dir: Path | str) -> list[str]:
    """Apply fail-closed llm-lang-output patch to a llama.cpp source tree. Returns list of modified files."""
    root = Path(llama_dir).resolve()
    repo_root = Path(__file__).resolve().parent.parent.parent.parent
    native_dir = repo_root / "native"
    adapter_dir = Path(__file__).resolve().parent

    # 1. Copy C++20 headers & llama_sampler_i implementation into common/
    common_dir = root / "common"
    for src in (
        native_dir / "lang_policy_dfa.hpp",
        native_dir / "lang_policy_session.hpp",
        adapter_dir / "llama_sampler_lang_policy.h",
        adapter_dir / "llama_sampler_lang_policy.cpp",
    ):
        if not src.exists():
            raise FileNotFoundError(f"Missing required native source: {src}")
        shutil.copy2(src, common_dir / src.name)

    modified: list[str] = []

    # 2. common/CMakeLists.txt — compile llama_sampler_lang_policy.cpp with C++20
    cmake_p = common_dir / "CMakeLists.txt"
    cmake_txt = cmake_p.read_text(encoding="utf-8")
    if "llama_sampler_lang_policy.cpp" not in cmake_txt:
        anchor = "    sampling.cpp\n    sampling.h\n"
        if cmake_txt.count(anchor) != 1:
            raise RuntimeError(f"Could not find unique sampling.cpp anchor in {cmake_p}")
        cmake_txt = cmake_txt.replace(
            anchor,
            "    sampling.cpp\n    sampling.h\n    llama_sampler_lang_policy.cpp\n    llama_sampler_lang_policy.h\n",
            1,
        )
        cmake_txt += (
            "\n# llm-lang-output C++20 sampler\n"
            "set_source_files_properties(llama_sampler_lang_policy.cpp PROPERTIES\n"
            "    CXX_STANDARD 20\n"
            "    CXX_STANDARD_REQUIRED ON\n"
            ")\n"
        )
        cmake_p.write_text(cmake_txt, encoding="utf-8", newline="\n")
        modified.append("common/CMakeLists.txt")

    # 3. common/common.h — add lang_policy fields to common_params_sampling
    common_h = common_dir / "common.h"
    _replace_once(
        common_h,
        "    bool backend_sampling = false;\n",
        (
            "    bool backend_sampling = false;\n\n"
            f"    {_MARKER} // lang_policy_fields\n"
            "    std::string           lang_policy_dir;\n"
            "    std::string           lang_policy_profile;\n"
            "    uint32_t              lang_policy_max_tokens    = 4096;\n"
            "    float                 lang_policy_mthr_delta    = 2.0f;\n"
            "    float                 lang_policy_mthr_margin   = 0.5f;\n"
            "    uint32_t              lang_policy_tool_open_id  = 0xFFFFFFFFu;\n"
            "    uint32_t              lang_policy_tool_close_id = 0xFFFFFFFFu;\n"
            "    std::vector<uint32_t> lang_policy_extra_allow;\n"
        ),
        "lang_policy_fields",
    )
    modified.append("common/common.h")

    # 4. common/sampling.cpp — wire lang_policy member, full-logit apply, generated-only accept, error throw
    sampling_cpp = common_dir / "sampling.cpp"
    _replace_once(
        sampling_cpp,
        '#include "sampling.h"\n',
        f'#include "sampling.h"\n{_MARKER} // lang_policy_inc\n#include "llama_sampler_lang_policy.h"\n#include <stdexcept>\n',
        "lang_policy_inc",
    )
    _replace_once(
        sampling_cpp,
        "    struct llama_sampler * rbudget;\n    struct llama_sampler * chain;\n",
        (
            "    struct llama_sampler * rbudget;\n"
            f"    struct llama_sampler * lang_policy; {_MARKER} // lang_policy_member\n"
            "    struct llama_sampler * chain;\n"
        ),
        "lang_policy_member",
    )
    _replace_once(
        sampling_cpp,
        "        llama_sampler_reset(chain);\n    }\n",
        (
            "        llama_sampler_reset(chain);\n"
            f"        if (lang_policy) llama_sampler_reset(lang_policy); {_MARKER} // lang_policy_reset\n"
            "    }\n"
        ),
        "lang_policy_reset",
    )
    _replace_once(
        sampling_cpp,
        (
            "    auto * result = new common_sampler {\n"
            "        /* .params  = */ params,\n"
            "        /* .grmr    = */ grmr,\n"
            "        /* .rbudget = */ rbudget,\n"
            "        /* .chain   = */ chain,\n"
        ),
        (
            f"    {_MARKER} // lang_policy_init\n"
            "    struct llama_sampler * lang_policy = nullptr;\n"
            "    if (!params.lang_policy_profile.empty()) {\n"
            "        llama_lang_policy_params lp_p;\n"
            "        lp_p.table_dir     = params.lang_policy_dir;\n"
            "        lp_p.profile       = params.lang_policy_profile;\n"
            "        lp_p.max_tokens    = params.lang_policy_max_tokens;\n"
            "        lp_p.mthr_delta    = params.lang_policy_mthr_delta;\n"
            "        lp_p.mthr_margin   = params.lang_policy_mthr_margin;\n"
            "        lp_p.tool_open_id  = params.lang_policy_tool_open_id;\n"
            "        lp_p.tool_close_id = params.lang_policy_tool_close_id;\n"
            "        lp_p.extra_allow   = params.lang_policy_extra_allow;\n"
            "        lang_policy = llama_sampler_init_lang_policy(llama_model_get_vocab(model), lp_p);\n"
            "        if (params.backend_sampling) {\n"
            "            LOG_WRN(\"%s: backend sampling is not compatible with lang_policy, disabling\\n\", __func__);\n"
            "            params.backend_sampling = false;\n"
            "        }\n"
            "    }\n\n"
            "    auto * result = new common_sampler {\n"
            "        /* .params      = */ params,\n"
            "        /* .grmr        = */ grmr,\n"
            "        /* .rbudget     = */ rbudget,\n"
            "        /* .lang_policy = */ lang_policy,\n"
            "        /* .chain       = */ chain,\n"
        ),
        "lang_policy_init",
    )
    _replace_once(
        sampling_cpp,
        "    llama_sampler_free(gsmpl->rbudget);\n    llama_sampler_free(gsmpl->chain);\n",
        (
            "    llama_sampler_free(gsmpl->rbudget);\n"
            f"    llama_sampler_free(gsmpl->lang_policy); {_MARKER} // lang_policy_free\n"
            "    llama_sampler_free(gsmpl->chain);\n"
        ),
        "lang_policy_free",
    )
    _replace_once(
        sampling_cpp,
        "    if (gsmpl->rbudget && is_generated) {\n        llama_sampler_accept(gsmpl->rbudget, token);\n    }\n",
        (
            "    if (gsmpl->rbudget && is_generated) {\n"
            "        llama_sampler_accept(gsmpl->rbudget, token);\n"
            "    }\n\n"
            f"    {_MARKER} // lang_policy_accept\n"
            "    if (gsmpl->lang_policy && is_generated) {\n"
            "        llama_sampler_accept(gsmpl->lang_policy, token);\n"
            "        int32_t lp_st = llama_sampler_lang_policy_last_status(gsmpl->lang_policy);\n"
            "        if (lp_st != 0) {\n"
            "            throw std::runtime_error(std::string(\"lang_policy accept failed: \") + llama_sampler_lang_policy_status_str(lp_st));\n"
            "        }\n"
            "    }\n"
        ),
        "lang_policy_accept",
    )
    _replace_once(
        sampling_cpp,
        (
            "        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),\n"
            "        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),\n"
            "        /* .chain   = */ llama_sampler_clone(gsmpl->chain),\n"
        ),
        (
            "        /* .grmr        = */ llama_sampler_clone(gsmpl->grmr),\n"
            "        /* .rbudget     = */ llama_sampler_clone(gsmpl->rbudget),\n"
            f"        /* .lang_policy = */ llama_sampler_clone(gsmpl->lang_policy), {_MARKER} // lang_policy_clone\n"
            "        /* .chain       = */ llama_sampler_clone(gsmpl->chain),\n"
        ),
        "lang_policy_clone",
    )
    _replace_once(
        sampling_cpp,
        "    // apply reasoning budget first\n    llama_sampler_apply(rbudget, &cur_p);\n",
        (
            f"    {_MARKER} // lang_policy_apply_first\n"
            "    if (gsmpl->lang_policy) {\n"
            "        llama_sampler_apply(gsmpl->lang_policy, &cur_p);\n"
            "        int32_t lp_st = llama_sampler_lang_policy_last_status(gsmpl->lang_policy);\n"
            "        if (lp_st != 0) {\n"
            "            throw std::runtime_error(std::string(\"lang_policy apply failed: \") + llama_sampler_lang_policy_status_str(lp_st));\n"
            "        }\n"
            "    }\n\n"
            "    // apply reasoning budget first\n"
            "    llama_sampler_apply(rbudget, &cur_p);\n"
        ),
        "lang_policy_apply_first",
    )
    _replace_once(
        sampling_cpp,
        "    gsmpl->set_logits(ctx, idx);\n\n    llama_sampler_apply(rbudget,  &cur_p);\n",
        (
            "    gsmpl->set_logits(ctx, idx);\n\n"
            f"    {_MARKER} // lang_policy_apply_retry\n"
            "    if (gsmpl->lang_policy) {\n"
            "        llama_sampler_apply(gsmpl->lang_policy, &cur_p);\n"
            "        int32_t lp_st = llama_sampler_lang_policy_last_status(gsmpl->lang_policy);\n"
            "        if (lp_st != 0) {\n"
            "            throw std::runtime_error(std::string(\"lang_policy retry apply failed: \") + llama_sampler_lang_policy_status_str(lp_st));\n"
            "        }\n"
            "    }\n\n"
            "    llama_sampler_apply(rbudget,  &cur_p);\n"
        ),
        "lang_policy_apply_retry",
    )
    modified.append("common/sampling.cpp")

    # 5. tools/server/server-schema.cpp — parse optional `"lang_policy"` JSON object
    schema_cpp = root / "tools" / "server" / "server-schema.cpp"
    _replace_once(
        schema_cpp,
        "            ctx.params.sampling.reasoning_budget_forced = common_tokenize(ctx.vocab, message + end_tag, false, true);\n        }));\n",
        (
            "            ctx.params.sampling.reasoning_budget_forced = common_tokenize(ctx.vocab, message + end_tag, false, true);\n"
            "        }));\n\n"
            f"    {_MARKER} // lang_policy_schema\n"
            "    add((new field_json(\"lang_policy\"))\n"
            "        ->set_desc(\"Explicit language output policy object (profile, mthr_delta, mthr_margin, max_tokens, tool_open_id, tool_close_id)\")\n"
            "        ->set_handler([&](field_eval_context & ctx, const json & data) {\n"
            "            const auto & lp = data.at(\"lang_policy\");\n"
            "            if (!lp.is_object()) throw std::invalid_argument(\"lang_policy must be an object\");\n"
            "            ctx.params.sampling.lang_policy_profile = json_value(lp, \"profile\", std::string());\n"
            "            ctx.params.sampling.lang_policy_mthr_delta = json_value(lp, \"mthr_delta\", 2.0f);\n"
            "            ctx.params.sampling.lang_policy_mthr_margin = json_value(lp, \"mthr_margin\", 0.5f);\n"
            "            int32_t req_max = json_value(lp, \"max_tokens\", ctx.params.n_predict > 0 ? ctx.params.n_predict : 4096);\n"
            "            ctx.params.sampling.lang_policy_max_tokens = req_max > 0 ? static_cast<uint32_t>(req_max) : 4096u;\n"
            "            if (lp.contains(\"tool_open_id\") && lp.contains(\"tool_close_id\") && lp[\"tool_open_id\"].is_number_integer() && lp[\"tool_close_id\"].is_number_integer()) {\n"
            "                ctx.params.sampling.lang_policy_tool_open_id = lp[\"tool_open_id\"].get<uint32_t>();\n"
            "                ctx.params.sampling.lang_policy_tool_close_id = lp[\"tool_close_id\"].get<uint32_t>();\n"
            "            }\n"
            "            if (lp.contains(\"extra_allow\") && lp[\"extra_allow\"].is_array()) {\n"
            "                ctx.params.sampling.lang_policy_extra_allow = lp[\"extra_allow\"].get<std::vector<uint32_t>>();\n"
            "            }\n"
            "        }));\n"
        ),
        "lang_policy_schema",
    )
    modified.append("tools/server/server-schema.cpp")

    # 6. tools/server/server-context.cpp — enforce non-speculative fail-closed & disable backend sampling
    ctx_cpp = root / "tools" / "server" / "server-context.cpp"
    _replace_once(
        ctx_cpp,
        "                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));\n",
        (
            f"                {_MARKER} // lang_policy_budget_sync\n"
            "                if (!task.params.sampling.lang_policy_profile.empty() && task.params.n_predict > 0) {\n"
            "                    uint32_t np = static_cast<uint32_t>(task.params.n_predict);\n"
            "                    if (task.params.sampling.lang_policy_max_tokens == 0 || np < task.params.sampling.lang_policy_max_tokens) {\n"
            "                        task.params.sampling.lang_policy_max_tokens = np;\n"
            "                    }\n"
            "                }\n"
            "                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));\n"
        ),
        "lang_policy_budget_sync",
    )
    _replace_once(
        ctx_cpp,
        "            backend_sampling &= task.params.sampling.backend_sampling;\n",
        (
            "            backend_sampling &= task.params.sampling.backend_sampling;\n"
            f"            {_MARKER} // lang_policy_slot_guard\n"
            "            if (!task.params.sampling.lang_policy_profile.empty()) {\n"
            "                backend_sampling = false;\n"
            "                if (slot.can_speculate()) {\n"
            "                    send_error(task, \"lang_policy is not yet qualified with speculative decoding in llama-server\", ERROR_TYPE_INVALID_REQUEST);\n"
            "                    return false;\n"
            "                }\n"
            "            }\n"
        ),
        "lang_policy_slot_guard",
    )
    modified.append("tools/server/server-context.cpp")
    return modified
