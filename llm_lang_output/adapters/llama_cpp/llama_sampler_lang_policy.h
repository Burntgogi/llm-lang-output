#pragma once
// Official `llama_sampler_i` adapter for llm-lang-output (Q4LP v4 byte DFA + MTHR + CH_TOOL + budget).
#include <cstdint>
#include <string>
#include <vector>

struct llama_sampler;
struct llama_vocab;

struct llama_lang_policy_params {
    std::string table_dir;
    std::string profile;
    uint32_t    max_tokens    = 4096;
    float       mthr_delta    = 2.0f;
    float       mthr_margin   = 0.5f;
    uint32_t    tool_open_id  = 0xFFFFFFFFu;
    uint32_t    tool_close_id = 0xFFFFFFFFu;
    bool        tool_protect_body = false;
    uint32_t    think_open_id = 0xFFFFFFFFu;
    uint32_t    think_close_id = 0xFFFFFFFFu;
    bool        start_in_think = false;
    bool        start_in_tool = false;
    int64_t     turn_start_tok = -1;
    uint32_t    think_min_vis_reserve = 0;
    bool        think_allow_tool = false;
    bool        think_allow_eos = false;
    std::vector<uint32_t> extra_allow;
    bool        require_full_mthr = false;
};

struct llama_lang_policy_stats {
    uint64_t apply_calls         = 0;
    uint64_t accept_calls        = 0;
    uint64_t forbid_top1_blocked = 0;
    uint64_t mthr_triggered      = 0;
    uint64_t tool_steps          = 0;
    int32_t  last_status         = 0;
};

// Creates a llama_sampler implementing llama_sampler_i backed by lang_policy::PolicySession.
// Throws std::invalid_argument / std::runtime_error on missing/tampered table, bad profile name, or vocab mismatch.
struct llama_sampler * llama_sampler_init_lang_policy(
    const struct llama_vocab * vocab,
    const llama_lang_policy_params & params);

// Returns lang_policy::Status (0 == STATUS_OK). Check immediately after llama_sampler_apply()
// so callers throw a clean C++ exception instead of indexing selected=-1 / GGML_ABORT.
int32_t llama_sampler_lang_policy_last_status(const struct llama_sampler * smpl);
const char * llama_sampler_lang_policy_status_str(int32_t status);
llama_lang_policy_stats llama_sampler_lang_policy_get_stats(const struct llama_sampler * smpl);
void llama_sampler_lang_policy_set_remaining(struct llama_sampler * smpl, uint32_t remaining);
// Engine-side prompt observation: called per rendered prompt token (is_generated == false) to track unclosed <think>.
void llama_sampler_lang_policy_observe_prompt(struct llama_sampler * smpl, int32_t token);
// Engine-side helper: scan rendered prompt tokens to determine whether generation starts inside an unclosed <think>.
bool llama_sampler_lang_policy_detect_prompt_think(
    const int32_t * prompt_tokens,
    size_t n_tokens,
    uint32_t think_open_id,
    uint32_t think_close_id);
