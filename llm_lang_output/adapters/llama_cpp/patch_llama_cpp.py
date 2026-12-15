"""Atomic fail-closed anchor patcher for llama.cpp (verified on b9896 / 56e49d9a).

Preflights EVERY required source file and EVERY target anchor BEFORE writing a single byte,
copies engine-agnostic C++17/20 headers (`lang_policy_dfa.hpp`, `lang_policy_session.hpp`)
and `llama_sampler_lang_policy.{h,cpp}` into `common/`, and patches `common/` + `tools/server/`.
Supports clean idempotent re-runs AND atomic in-place upgrades from V1-patched checkouts to V2.
"""
from __future__ import annotations
from pathlib import Path
import shutil

_MARKER_V1 = "/* LLM_LANG_OUTPUT_PATCH_V1 */"
_MARKER = "/* LLM_LANG_OUTPUT_PATCH_V2 */"

# Each spec entry is (label, clean_anchor, v2_replacement, tuple_of_v1_blocks_for_upgrade).
_PATCH_SPECS: tuple[tuple[str, tuple[tuple[str, str, str, tuple[str, ...]], ...]], ...] = (
    ("common/CMakeLists.txt", (
        ("cmake_sources",
         "    sampling.cpp\n    sampling.h\n",
         "    sampling.cpp\n    sampling.h\n    llama_sampler_lang_policy.cpp\n    llama_sampler_lang_policy.h\n",
         ()),
    )),
    ("common/common.h", (
        ("lang_policy_fields",
         "    bool backend_sampling = false;\n",
         "    bool backend_sampling = false;\n\n"
         f"    {_MARKER} // lang_policy_fields\n"
         "    std::string           lang_policy_dir;\n"
         "    std::string           lang_policy_profile;\n"
         "    uint32_t              lang_policy_max_tokens    = 4096;\n"
         "    float                 lang_policy_mthr_delta    = 2.0f;\n"
         "    float                 lang_policy_mthr_margin   = 0.5f;\n"
         "    uint32_t              lang_policy_tool_open_id  = 0xFFFFFFFFu;\n"
         "    uint32_t              lang_policy_tool_close_id = 0xFFFFFFFFu;\n"
         "    bool                  lang_policy_tool_protect_body = false;\n"
         "    uint32_t              lang_policy_think_open_id = 0xFFFFFFFFu;\n"
         "    uint32_t              lang_policy_think_close_id = 0xFFFFFFFFu;\n"
         "    bool                  lang_policy_start_in_think = false;\n"
         "    bool                  lang_policy_start_in_tool = false;\n"
         "    int64_t               lang_policy_turn_start_tok = -1;\n"
         "    uint32_t              lang_policy_think_min_vis_reserve = 0;\n"
         "    bool                  lang_policy_think_allow_tool = false;\n"
         "    bool                  lang_policy_think_allow_eos = false;\n"
         "    std::vector<uint32_t> lang_policy_extra_allow;\n",
         (
             "    bool backend_sampling = false;\n\n"
             f"    {_MARKER_V1} // lang_policy_fields\n"
             "    std::string           lang_policy_dir;\n"
             "    std::string           lang_policy_profile;\n"
             "    uint32_t              lang_policy_max_tokens    = 4096;\n"
             "    float                 lang_policy_mthr_delta    = 2.0f;\n"
             "    float                 lang_policy_mthr_margin   = 0.5f;\n"
             "    uint32_t              lang_policy_tool_open_id  = 0xFFFFFFFFu;\n"
             "    uint32_t              lang_policy_tool_close_id = 0xFFFFFFFFu;\n"
             "    std::vector<uint32_t> lang_policy_extra_allow;\n",
             "    bool backend_sampling = false;\n\n"
             f"    {_MARKER_V1} // lang_policy_fields\n"
             "    std::string           lang_policy_dir;\n"
             "    std::string           lang_policy_profile;\n"
             "    uint32_t              lang_policy_max_tokens    = 4096;\n"
             "    float                 lang_policy_mthr_delta    = 2.0f;\n"
             "    float                 lang_policy_mthr_margin   = 0.5f;\n"
             "    uint32_t              lang_policy_tool_open_id  = 0xFFFFFFFFu;\n"
             "    uint32_t              lang_policy_tool_close_id = 0xFFFFFFFFu;\n"
             "    uint32_t              lang_policy_think_open_id = 0xFFFFFFFFu;\n"
             "    uint32_t              lang_policy_think_close_id = 0xFFFFFFFFu;\n"
             "    bool                  lang_policy_start_in_think = false;\n"
             "    uint32_t              lang_policy_think_min_vis_reserve = 0;\n"
             "    bool                  lang_policy_think_allow_tool = false;\n"
             "    bool                  lang_policy_think_allow_eos = false;\n"
             "    std::vector<uint32_t> lang_policy_extra_allow;\n",
         )),
    )),
    ("common/sampling.cpp", (
        ("lang_policy_inc",
         '#include "sampling.h"\n',
         f'#include "sampling.h"\n{_MARKER} // lang_policy_inc\n#include "llama_sampler_lang_policy.h"\n#include <stdexcept>\n',
         (f'#include "sampling.h"\n{_MARKER_V1} // lang_policy_inc\n#include "llama_sampler_lang_policy.h"\n#include <stdexcept>\n',)),
        ("lang_policy_member",
         "    struct llama_sampler * rbudget;\n    struct llama_sampler * chain;\n",
         f"    struct llama_sampler * rbudget;\n    struct llama_sampler * lang_policy; {_MARKER} // lang_policy_member\n    struct llama_sampler * chain;\n",
         (f"    struct llama_sampler * rbudget;\n    struct llama_sampler * lang_policy; {_MARKER_V1} // lang_policy_member\n    struct llama_sampler * chain;\n",)),
        ("lang_policy_reset",
         "        llama_sampler_reset(chain);\n    }\n",
         f"        llama_sampler_reset(chain);\n        if (lang_policy) llama_sampler_reset(lang_policy); {_MARKER} // lang_policy_reset\n    }}\n",
         (f"        llama_sampler_reset(chain);\n        if (lang_policy) llama_sampler_reset(lang_policy); {_MARKER_V1} // lang_policy_reset\n    }}\n",)),
        ("lang_policy_init",
         "    auto * result = new common_sampler {\n        /* .params  = */ params,\n        /* .grmr    = */ grmr,\n        /* .rbudget = */ rbudget,\n        /* .chain   = */ chain,\n",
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
         "        lp_p.tool_protect_body = params.lang_policy_tool_protect_body;\n"
         "        lp_p.think_open_id = params.lang_policy_think_open_id;\n"
         "        lp_p.think_close_id = params.lang_policy_think_close_id;\n"
         "        lp_p.start_in_think = params.lang_policy_start_in_think;\n"
         "        lp_p.start_in_tool = params.lang_policy_start_in_tool;\n"
         "        lp_p.turn_start_tok = params.lang_policy_turn_start_tok;\n"
         "        lp_p.think_min_vis_reserve = params.lang_policy_think_min_vis_reserve;\n"
         "        lp_p.think_allow_tool = params.lang_policy_think_allow_tool;\n"
         "        lp_p.think_allow_eos = params.lang_policy_think_allow_eos;\n"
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
         "        /* .chain       = */ chain,\n",
         (
             f"    {_MARKER_V1} // lang_policy_init\n"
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
             "        /* .chain       = */ chain,\n",
             f"    {_MARKER_V1} // lang_policy_init\n"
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
             "        lp_p.think_open_id = params.lang_policy_think_open_id;\n"
             "        lp_p.think_close_id = params.lang_policy_think_close_id;\n"
             "        lp_p.start_in_think = params.lang_policy_start_in_think;\n"
             "        lp_p.think_min_vis_reserve = params.lang_policy_think_min_vis_reserve;\n"
             "        lp_p.think_allow_tool = params.lang_policy_think_allow_tool;\n"
             "        lp_p.think_allow_eos = params.lang_policy_think_allow_eos;\n"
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
             "        /* .chain       = */ chain,\n",
         )),
        ("lang_policy_free",
         "    llama_sampler_free(gsmpl->rbudget);\n    llama_sampler_free(gsmpl->chain);\n",
         f"    llama_sampler_free(gsmpl->rbudget);\n    llama_sampler_free(gsmpl->lang_policy); {_MARKER} // lang_policy_free\n    llama_sampler_free(gsmpl->chain);\n",
         (f"    llama_sampler_free(gsmpl->rbudget);\n    llama_sampler_free(gsmpl->lang_policy); {_MARKER_V1} // lang_policy_free\n    llama_sampler_free(gsmpl->chain);\n",)),
        ("lang_policy_accept",
         "    if (gsmpl->rbudget && is_generated) {\n        llama_sampler_accept(gsmpl->rbudget, token);\n    }\n",
         "    if (gsmpl->rbudget && is_generated) {\n        llama_sampler_accept(gsmpl->rbudget, token);\n    }\n\n"
         f"    {_MARKER} // lang_policy_accept\n"
         "    if (gsmpl->lang_policy) {\n"
         "        if (is_generated) {\n"
         "            llama_sampler_accept(gsmpl->lang_policy, token);\n"
         "            int32_t lp_st = llama_sampler_lang_policy_last_status(gsmpl->lang_policy);\n"
         "            if (lp_st != 0) throw std::runtime_error(std::string(\"lang_policy accept failed: \") + llama_sampler_lang_policy_status_str(lp_st));\n"
         "        } else {\n"
         "            llama_sampler_lang_policy_observe_prompt(gsmpl->lang_policy, token);\n"
         "        }\n"
         "    }\n",
         ("    if (gsmpl->rbudget && is_generated) {\n        llama_sampler_accept(gsmpl->rbudget, token);\n    }\n\n"
          f"    {_MARKER_V1} // lang_policy_accept\n"
          "    if (gsmpl->lang_policy && is_generated) {\n"
          "        llama_sampler_accept(gsmpl->lang_policy, token);\n"
          "        int32_t lp_st = llama_sampler_lang_policy_last_status(gsmpl->lang_policy);\n"
          "        if (lp_st != 0) throw std::runtime_error(std::string(\"lang_policy accept failed: \") + llama_sampler_lang_policy_status_str(lp_st));\n"
          "    }\n",)),
        ("lang_policy_clone",
         "        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),\n        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),\n        /* .chain   = */ llama_sampler_clone(gsmpl->chain),\n",
         f"        /* .grmr        = */ llama_sampler_clone(gsmpl->grmr),\n        /* .rbudget     = */ llama_sampler_clone(gsmpl->rbudget),\n        /* .lang_policy = */ llama_sampler_clone(gsmpl->lang_policy), {_MARKER} // lang_policy_clone\n        /* .chain       = */ llama_sampler_clone(gsmpl->chain),\n",
         (f"        /* .grmr        = */ llama_sampler_clone(gsmpl->grmr),\n        /* .rbudget     = */ llama_sampler_clone(gsmpl->rbudget),\n        /* .lang_policy = */ llama_sampler_clone(gsmpl->lang_policy), {_MARKER_V1} // lang_policy_clone\n        /* .chain       = */ llama_sampler_clone(gsmpl->chain),\n",)),
        ("lang_policy_apply_first",
         "    // apply reasoning budget first\n    llama_sampler_apply(rbudget, &cur_p);\n",
         f"    {_MARKER} // lang_policy_apply_first\n"
         "    if (gsmpl->lang_policy) {\n"
         "        llama_sampler_apply(gsmpl->lang_policy, &cur_p);\n"
         "        int32_t lp_st = llama_sampler_lang_policy_last_status(gsmpl->lang_policy);\n"
         "        if (lp_st != 0) throw std::runtime_error(std::string(\"lang_policy apply failed: \") + llama_sampler_lang_policy_status_str(lp_st));\n"
         "    }\n\n    // apply reasoning budget first\n    llama_sampler_apply(rbudget, &cur_p);\n",
         (f"    {_MARKER_V1} // lang_policy_apply_first\n"
          "    if (gsmpl->lang_policy) {\n"
          "        llama_sampler_apply(gsmpl->lang_policy, &cur_p);\n"
          "        int32_t lp_st = llama_sampler_lang_policy_last_status(gsmpl->lang_policy);\n"
          "        if (lp_st != 0) throw std::runtime_error(std::string(\"lang_policy apply failed: \") + llama_sampler_lang_policy_status_str(lp_st));\n"
          "    }\n\n    // apply reasoning budget first\n    llama_sampler_apply(rbudget, &cur_p);\n",)),
        ("lang_policy_apply_retry",
         "    gsmpl->set_logits(ctx, idx);\n\n    llama_sampler_apply(rbudget,  &cur_p);\n",
         "    gsmpl->set_logits(ctx, idx);\n\n"
         f"    {_MARKER} // lang_policy_apply_retry\n"
         "    if (gsmpl->lang_policy) {\n"
         "        llama_sampler_apply(gsmpl->lang_policy, &cur_p);\n"
         "        int32_t lp_st = llama_sampler_lang_policy_last_status(gsmpl->lang_policy);\n"
         "        if (lp_st != 0) throw std::runtime_error(std::string(\"lang_policy retry apply failed: \") + llama_sampler_lang_policy_status_str(lp_st));\n"
         "    }\n\n    llama_sampler_apply(rbudget,  &cur_p);\n",
         ("    gsmpl->set_logits(ctx, idx);\n\n"
          f"    {_MARKER_V1} // lang_policy_apply_retry\n"
          "    if (gsmpl->lang_policy) {\n"
          "        llama_sampler_apply(gsmpl->lang_policy, &cur_p);\n"
          "        int32_t lp_st = llama_sampler_lang_policy_last_status(gsmpl->lang_policy);\n"
          "        if (lp_st != 0) throw std::runtime_error(std::string(\"lang_policy retry apply failed: \") + llama_sampler_lang_policy_status_str(lp_st));\n"
          "    }\n\n    llama_sampler_apply(rbudget,  &cur_p);\n",)),
    )),
    ("tools/server/server-schema.cpp", (
        ("lang_policy_schema",
         "            ctx.params.sampling.reasoning_budget_forced = common_tokenize(ctx.vocab, message + end_tag, false, true);\n        }));\n",
         "            ctx.params.sampling.reasoning_budget_forced = common_tokenize(ctx.vocab, message + end_tag, false, true);\n        }));\n\n"
         f"    {_MARKER} // lang_policy_schema\n"
         "    add((new field_json(\"lang_policy\"))\n"
         "        ->set_desc(\"Explicit language output policy object (profile, mthr_delta, mthr_margin, max_tokens, tool_open_id, tool_close_id, think_*)\")\n"
         "        ->set_handler([&](field_eval_context & ctx, const json & data) {\n"
         "            const auto & lp = data.at(\"lang_policy\");\n"
         "            if (!lp.is_object()) throw std::invalid_argument(\"lang_policy must be an object\");\n"
         "            ctx.params.sampling.lang_policy_profile = json_value(lp, \"profile\", std::string());\n"
         "            ctx.params.sampling.lang_policy_mthr_delta = json_value(lp, \"mthr_delta\", 2.0f);\n"
         "            ctx.params.sampling.lang_policy_mthr_margin = json_value(lp, \"mthr_margin\", 0.5f);\n"
         "            int32_t req_max = json_value(lp, \"max_tokens\", ctx.params.n_predict > 0 ? ctx.params.n_predict : 4096);\n"
         "            ctx.params.sampling.lang_policy_max_tokens = req_max >= 0 ? static_cast<uint32_t>(req_max) : 4096u;\n"
         "            if (lp.contains(\"tool_open_id\") && lp.contains(\"tool_close_id\") && lp[\"tool_open_id\"].is_number_integer() && lp[\"tool_close_id\"].is_number_integer()) {\n"
         "                ctx.params.sampling.lang_policy_tool_open_id = lp[\"tool_open_id\"].get<uint32_t>();\n"
         "                ctx.params.sampling.lang_policy_tool_close_id = lp[\"tool_close_id\"].get<uint32_t>();\n"
         "                ctx.params.sampling.lang_policy_tool_protect_body = json_value(lp, \"tool_protect_body\", false);\n"
         "                ctx.params.sampling.lang_policy_start_in_tool = json_value(lp, \"start_in_tool\", false);\n"
         "            }\n"
         "            if (lp.contains(\"turn_start_tok\") && lp[\"turn_start_tok\"].is_number_integer()) {\n"
         "                ctx.params.sampling.lang_policy_turn_start_tok = lp[\"turn_start_tok\"].get<int64_t>();\n"
         "            }\n"
         "            if (lp.contains(\"think_open_id\") && lp.contains(\"think_close_id\") && lp[\"think_open_id\"].is_number_integer() && lp[\"think_close_id\"].is_number_integer()) {\n"
         "                ctx.params.sampling.lang_policy_think_open_id = lp[\"think_open_id\"].get<uint32_t>();\n"
         "                ctx.params.sampling.lang_policy_think_close_id = lp[\"think_close_id\"].get<uint32_t>();\n"
         "                ctx.params.sampling.lang_policy_start_in_think = json_value(lp, \"start_in_think\", false);\n"
         "                int32_t min_vis = json_value(lp, \"think_min_vis_reserve\", 0);\n"
         "                ctx.params.sampling.lang_policy_think_min_vis_reserve = min_vis > 0 ? static_cast<uint32_t>(min_vis) : 0u;\n"
         "                ctx.params.sampling.lang_policy_think_allow_tool = json_value(lp, \"think_allow_tool\", false);\n"
         "                ctx.params.sampling.lang_policy_think_allow_eos = json_value(lp, \"think_allow_eos\", false);\n"
         "            }\n"
         "            if (lp.contains(\"extra_allow\") && lp[\"extra_allow\"].is_array()) {\n"
         "                ctx.params.sampling.lang_policy_extra_allow = lp[\"extra_allow\"].get<std::vector<uint32_t>>();\n"
         "            }\n"
         "        }));\n",
         (
             "            ctx.params.sampling.reasoning_budget_forced = common_tokenize(ctx.vocab, message + end_tag, false, true);\n        }));\n\n"
             f"    {_MARKER_V1} // lang_policy_schema\n"
             "    add((new field_json(\"lang_policy\"))\n"
             "        ->set_desc(\"Explicit language output policy object (profile, mthr_delta, mthr_margin, max_tokens, tool_open_id, tool_close_id)\")\n"
             "        ->set_handler([&](field_eval_context & ctx, const json & data) {\n"
             "            const auto & lp = data.at(\"lang_policy\");\n"
             "            if (!lp.is_object()) throw std::invalid_argument(\"lang_policy must be an object\");\n"
             "            ctx.params.sampling.lang_policy_profile = json_value(lp, \"profile\", std::string());\n"
             "            ctx.params.sampling.lang_policy_mthr_delta = json_value(lp, \"mthr_delta\", 2.0f);\n"
             "            ctx.params.sampling.lang_policy_mthr_margin = json_value(lp, \"mthr_margin\", 0.5f);\n"
             "            int32_t req_max = json_value(lp, \"max_tokens\", ctx.params.n_predict > 0 ? ctx.params.n_predict : 4096);\n"
             "            ctx.params.sampling.lang_policy_max_tokens = req_max >= 0 ? static_cast<uint32_t>(req_max) : 4096u;\n"
             "            if (lp.contains(\"tool_open_id\") && lp.contains(\"tool_close_id\") && lp[\"tool_open_id\"].is_number_integer() && lp[\"tool_close_id\"].is_number_integer()) {\n"
             "                ctx.params.sampling.lang_policy_tool_open_id = lp[\"tool_open_id\"].get<uint32_t>();\n"
             "                ctx.params.sampling.lang_policy_tool_close_id = lp[\"tool_close_id\"].get<uint32_t>();\n"
             "            }\n"
             "            if (lp.contains(\"extra_allow\") && lp[\"extra_allow\"].is_array()) {\n"
             "                ctx.params.sampling.lang_policy_extra_allow = lp[\"extra_allow\"].get<std::vector<uint32_t>>();\n"
             "            }\n"
             "        }));\n",
             "            ctx.params.sampling.reasoning_budget_forced = common_tokenize(ctx.vocab, message + end_tag, false, true);\n        }));\n\n"
             f"    {_MARKER_V1} // lang_policy_schema\n"
             "    add((new field_json(\"lang_policy\"))\n"
             "        ->set_desc(\"Explicit language output policy object (profile, mthr_delta, mthr_margin, max_tokens, tool_open_id, tool_close_id)\")\n"
             "        ->set_handler([&](field_eval_context & ctx, const json & data) {\n"
             "            const auto & lp = data.at(\"lang_policy\");\n"
             "            if (!lp.is_object()) throw std::invalid_argument(\"lang_policy must be an object\");\n"
             "            ctx.params.sampling.lang_policy_profile = json_value(lp, \"profile\", std::string());\n"
             "            ctx.params.sampling.lang_policy_mthr_delta = json_value(lp, \"mthr_delta\", 2.0f);\n"
             "            ctx.params.sampling.lang_policy_mthr_margin = json_value(lp, \"mthr_margin\", 0.5f);\n"
             "            int32_t req_max = json_value(lp, \"max_tokens\", ctx.params.n_predict > 0 ? ctx.params.n_predict : 4096);\n"
             "            ctx.params.sampling.lang_policy_max_tokens = req_max >= 0 ? static_cast<uint32_t>(req_max) : 4096u;\n"
             "            if (lp.contains(\"tool_open_id\") && lp.contains(\"tool_close_id\") && lp[\"tool_open_id\"].is_number_integer() && lp[\"tool_close_id\"].is_number_integer()) {\n"
             "                ctx.params.sampling.lang_policy_tool_open_id = lp[\"tool_open_id\"].get<uint32_t>();\n"
             "                ctx.params.sampling.lang_policy_tool_close_id = lp[\"tool_close_id\"].get<uint32_t>();\n"
             "            }\n"
             "            if (lp.contains(\"think_open_id\") && lp.contains(\"think_close_id\") && lp[\"think_open_id\"].is_number_integer() && lp[\"think_close_id\"].is_number_integer()) {\n"
             "                ctx.params.sampling.lang_policy_think_open_id = lp[\"think_open_id\"].get<uint32_t>();\n"
             "                ctx.params.sampling.lang_policy_think_close_id = lp[\"think_close_id\"].get<uint32_t>();\n"
             "                ctx.params.sampling.lang_policy_start_in_think = json_value(lp, \"start_in_think\", false);\n"
             "                int32_t min_vis = json_value(lp, \"think_min_vis_reserve\", 0);\n"
             "                ctx.params.sampling.lang_policy_think_min_vis_reserve = min_vis > 0 ? static_cast<uint32_t>(min_vis) : 0u;\n"
             "                ctx.params.sampling.lang_policy_think_allow_tool = json_value(lp, \"think_allow_tool\", false);\n"
             "                ctx.params.sampling.lang_policy_think_allow_eos = json_value(lp, \"think_allow_eos\", false);\n"
             "            }\n"
             "            if (lp.contains(\"extra_allow\") && lp[\"extra_allow\"].is_array()) {\n"
             "                ctx.params.sampling.lang_policy_extra_allow = lp[\"extra_allow\"].get<std::vector<uint32_t>>();\n"
             "            }\n"
             "        }));\n",
         )),
    )),
    ("tools/server/server-context.cpp", (
        ("lang_policy_budget_sync",
         "                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));\n",
         f"                {_MARKER} // lang_policy_budget_sync\n"
         "                if (!task.params.sampling.lang_policy_profile.empty() && task.params.n_predict > 0) {\n"
         "                    uint32_t np = static_cast<uint32_t>(task.params.n_predict);\n"
         "                    if (task.params.sampling.lang_policy_max_tokens == 0 || np < task.params.sampling.lang_policy_max_tokens) {\n"
         "                        task.params.sampling.lang_policy_max_tokens = np;\n"
         "                    }\n"
         "                }\n"
         "                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));\n",
         (f"                {_MARKER_V1} // lang_policy_budget_sync\n"
          "                if (!task.params.sampling.lang_policy_profile.empty() && task.params.n_predict > 0) {\n"
          "                    uint32_t np = static_cast<uint32_t>(task.params.n_predict);\n"
          "                    if (task.params.sampling.lang_policy_max_tokens == 0 || np < task.params.sampling.lang_policy_max_tokens) {\n"
          "                        task.params.sampling.lang_policy_max_tokens = np;\n"
          "                    }\n"
          "                }\n"
          "                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));\n",)),
        ("lang_policy_slot_guard",
         "            backend_sampling &= task.params.sampling.backend_sampling;\n",
         "            backend_sampling &= task.params.sampling.backend_sampling;\n"
         f"            {_MARKER} // lang_policy_slot_guard\n"
         "            if (!task.params.sampling.lang_policy_profile.empty()) {\n"
         "                backend_sampling = false;\n"
         "                if (slot.can_speculate()) {\n"
         "                    send_error(task, \"lang_policy is not yet qualified with speculative decoding in llama-server\", ERROR_TYPE_INVALID_REQUEST);\n"
         "                    return false;\n"
         "                }\n"
         "            }\n",
         ("            backend_sampling &= task.params.sampling.backend_sampling;\n"
          f"            {_MARKER_V1} // lang_policy_slot_guard\n"
          "            if (!task.params.sampling.lang_policy_profile.empty()) {\n"
          "                backend_sampling = false;\n"
          "                if (slot.can_speculate()) {\n"
          "                    send_error(task, \"lang_policy is not yet qualified with speculative decoding in llama-server\", ERROR_TYPE_INVALID_REQUEST);\n"
          "                    return false;\n"
          "                }\n"
          "            }\n",)),
    )),
)


def patch_llama_cpp_checkout(llama_dir: Path | str) -> list[str]:
    """Atomically preflight and apply fail-closed llm-lang-output V2 patch (including V1 -> V2 upgrade)."""
    root = Path(llama_dir).resolve()
    pkg_root = Path(__file__).resolve().parent.parent.parent
    repo_root = pkg_root.parent
    native_dir = (repo_root / "native") if (repo_root / "native" / "lang_policy_dfa.hpp").exists() else (pkg_root / "_native_src")
    adapter_dir = Path(__file__).resolve().parent
    common_dir = root / "common"

    copy_srcs = (
        native_dir / "lang_policy_dfa.hpp",
        native_dir / "lang_policy_session.hpp",
        adapter_dir / "llama_sampler_lang_policy.h",
        adapter_dir / "llama_sampler_lang_policy.cpp",
    )
    # Phase 1: Preflight ALL sources & target anchors in memory (zero writes on any failure!)
    for src in copy_srcs:
        if not src.exists():
            raise FileNotFoundError(f"Missing required native source: {src}")
    if not common_dir.is_dir():
        raise FileNotFoundError(f"Target llama.cpp common/ directory not found: {common_dir}")

    staged_writes: list[tuple[str, Path, str]] = []
    for rel_path, replacements in _PATCH_SPECS:
        target = root / rel_path
        if not target.exists():
            raise FileNotFoundError(f"Target llama.cpp file missing: {target}")
        text = target.read_text(encoding="utf-8")
        orig = text
        for label, anchor, repl, v1_blocks in replacements:
            if label == "cmake_sources" and "llama_sampler_lang_policy.cpp" in text:
                continue
            if f"{_MARKER} // {label}" in text:
                continue
            if v1_blocks and f"{_MARKER_V1} // {label}" in text:
                matched_v1 = [b for b in v1_blocks if text.count(b) == 1]
                if len(matched_v1) != 1:
                    raise RuntimeError(
                        f"V1 upgrade block {label!r} in {target} matched {len(matched_v1)} variants (expected 1); refusing to patch"
                    )
                text = text.replace(matched_v1[0], repl, 1)
                continue
            cnt = text.count(anchor)
            if cnt != 1:
                raise RuntimeError(f"Anchor {label!r} in {target} matched {cnt} times (expected 1); refusing to patch")
            text = text.replace(anchor, repl, 1)
        if text != orig:
            staged_writes.append((rel_path, target, text))

    # Phase 2: Commit copies & staged edits
    touched: list[str] = []
    for src in copy_srcs:
        shutil.copy2(src, common_dir / src.name)
        touched.append(f"common/{src.name}")
    for rel_path, target, new_text in staged_writes:
        target.write_text(new_text, encoding="utf-8", newline="\n")
        touched.append(rel_path)
    return touched
