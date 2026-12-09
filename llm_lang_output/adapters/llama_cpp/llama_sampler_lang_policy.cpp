#include "llama_sampler_lang_policy.h"
#include "lang_policy_session.hpp"
#include "llama.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace lang_policy;

bool is_safe_profile_name(const std::string & s) noexcept {
    if (s.empty() || s.size() > 32) return false;
    for (unsigned char c : s) {
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                  (c >= '0' && c <= '9') || c == '-' || c == '_';
        if (!ok) return false;
    }
    return true;
}

std::shared_ptr<const CompiledPolicy> load_cached_policy(
    const std::string & table_dir,
    const std::string & profile,
    uint32_t expected_vocab_size)
{
    if (!is_safe_profile_name(profile)) {
        throw std::invalid_argument("llama_lang_policy: invalid profile name '" + profile + "'");
    }
    std::string dir = table_dir;
    if (dir.empty()) {
        if (const char * env = std::getenv("LLAMA_LANG_POLICY_DIR")) dir = env;
        else if (const char * env2 = std::getenv("STRATA_Q4LP_DIR")) dir = env2;
    }
    if (dir.empty()) {
        throw std::invalid_argument("llama_lang_policy: table_dir not configured (set LLAMA_LANG_POLICY_DIR)");
    }

    static std::mutex g_mu;
    static std::unordered_map<std::string, std::shared_ptr<const CompiledPolicy>> g_cache;
    const std::string key = dir + "\x1f" + profile;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_cache.find(key);
        if (it != g_cache.end()) {
            if (expected_vocab_size > 0 && it->second->vocab_size != expected_vocab_size) {
                throw std::runtime_error("llama_lang_policy: cached table vocab_size mismatch");
            }
            return it->second;
        }
    }

    fs::path base = fs::weakly_canonical(fs::path(dir));
    fs::path fpath = fs::weakly_canonical(base / (profile + ".q4lp"));
    if (fpath.parent_path() != base) {
        throw std::invalid_argument("llama_lang_policy: path traversal rejected");
    }
    std::ifstream ifs(fpath, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("llama_lang_policy: failed to open table " + fpath.string());
    }
    std::streamsize sz = ifs.tellg();
    if (sz <= 48 || static_cast<size_t>(sz) > MAX_Q4LP_BLOB_BYTES) {
        throw std::runtime_error("llama_lang_policy: invalid table file size");
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char *>(buf.data()), sz)) {
        throw std::runtime_error("llama_lang_policy: failed to read table file");
    }

    auto sp = std::make_shared<CompiledPolicy>(CompiledPolicy::deserialize(buf.data(), buf.size()));
    if (expected_vocab_size > 0 && sp->vocab_size != expected_vocab_size) {
        throw std::runtime_error(
            "llama_lang_policy: table vocab_size (" + std::to_string(sp->vocab_size) +
            ") != model vocab_size (" + std::to_string(expected_vocab_size) + ")");
    }
    {
        std::lock_guard<std::mutex> lk(g_mu);
        g_cache.emplace(key, sp);
    }
    return sp;
}

struct llama_sampler_lang_policy_ctx {
    std::unique_ptr<PolicySession> session;
    uint32_t vocab_size = 0;
};

static const char * lp_name(const struct llama_sampler *) {
    return "lang-policy";
}

static void lp_apply(struct llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = static_cast<llama_sampler_lang_policy_ctx *>(smpl->ctx);
    if (!ctx || !ctx->session || !cur_p) return;
    const bool is_full = (cur_p->size == ctx->vocab_size);
    ctx->session->apply_candidates(
        cur_p->data,
        cur_p->size,
        is_full,
        [](const llama_token_data & d) noexcept { return d.id; },
        [](const llama_token_data & d) noexcept { return d.logit; },
        [](llama_token_data & d, float v) noexcept { d.logit = v; }
    );
    cur_p->sorted = false;
}

static void lp_accept(struct llama_sampler * smpl, llama_token token) {
    auto * ctx = static_cast<llama_sampler_lang_policy_ctx *>(smpl->ctx);
    if (!ctx || !ctx->session || token < 0) return;
    ctx->session->accept_token(static_cast<uint32_t>(token));
}

static void lp_reset(struct llama_sampler * smpl) {
    auto * ctx = static_cast<llama_sampler_lang_policy_ctx *>(smpl->ctx);
    if (ctx && ctx->session) ctx->session->reset();
}

static struct llama_sampler_i * get_lp_sampler_i();

static struct llama_sampler * lp_clone(const struct llama_sampler * smpl) {
    const auto * ctx = static_cast<const llama_sampler_lang_policy_ctx *>(smpl->ctx);
    if (!ctx || !ctx->session) return nullptr;
    auto * cloned = new llama_sampler_lang_policy_ctx{ctx->session->clone(), ctx->vocab_size};
    return llama_sampler_init(get_lp_sampler_i(), cloned);
}

static void lp_free(struct llama_sampler * smpl) {
    delete static_cast<llama_sampler_lang_policy_ctx *>(smpl->ctx);
}

static struct llama_sampler_i g_lp_sampler_i = {
    /* .name              = */ lp_name,
    /* .accept            = */ lp_accept,
    /* .apply             = */ lp_apply,
    /* .reset             = */ lp_reset,
    /* .clone             = */ lp_clone,
    /* .free              = */ lp_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
};

static struct llama_sampler_i * get_lp_sampler_i() { return &g_lp_sampler_i; }

} // namespace

struct llama_sampler * llama_sampler_init_lang_policy(
    const struct llama_vocab * vocab,
    const llama_lang_policy_params & params)
{
    uint32_t n_vocab = vocab ? static_cast<uint32_t>(llama_vocab_n_tokens(vocab)) : 0u;
    auto pol = load_cached_policy(params.table_dir, params.profile, n_vocab);

    SessionConfig cfg;
    cfg.max_tokens = params.max_tokens > 0 ? params.max_tokens : 4096u;
    cfg.mthr_delta = params.mthr_delta;
    cfg.mthr_margin = params.mthr_margin;
    cfg.tool_tokens = ToolTokens::make(params.tool_open_id, params.tool_close_id, pol->vocab_size);
    cfg.extra_allow = params.extra_allow;
    cfg.require_full_mthr = params.require_full_mthr;

    auto * ctx = new llama_sampler_lang_policy_ctx{
        std::make_unique<PolicySession>(pol, std::move(cfg)),
        pol->vocab_size,
    };
    return llama_sampler_init(get_lp_sampler_i(), ctx);
}

int32_t llama_sampler_lang_policy_last_status(const struct llama_sampler * smpl) {
    if (!smpl || !smpl->ctx) return STATUS_INVALID_STATE;
    const auto * ctx = static_cast<const llama_sampler_lang_policy_ctx *>(smpl->ctx);
    return static_cast<int32_t>(ctx->session->last_status());
}

const char * llama_sampler_lang_policy_status_str(int32_t status) {
    switch (status) {
        case STATUS_OK: return "ok";
        case STATUS_EMPTY_SUPPORT: return "empty_support";
        case STATUS_NON_FINITE: return "non_finite_logit";
        case STATUS_INVALID_STATE: return "invalid_state";
        case STATUS_BUDGET_EXCEEDED: return "budget_exceeded";
        case STATUS_REJECTED_COMMIT: return "rejected_commit";
        case STATUS_INVALID_FORMAT: return "invalid_format";
        case STATUS_UNSUPPORTED_SUBSET_MTHR: return "unsupported_subset_mthr";
        default: return "unknown";
    }
}

llama_lang_policy_stats llama_sampler_lang_policy_get_stats(const struct llama_sampler * smpl) {
    llama_lang_policy_stats out{};
    if (!smpl || !smpl->ctx) {
        out.last_status = STATUS_INVALID_STATE;
        return out;
    }
    const auto * ctx = static_cast<const llama_sampler_lang_policy_ctx *>(smpl->ctx);
    const auto & s = ctx->session->stats();
    out.apply_calls = s.apply_calls;
    out.accept_calls = s.accept_calls;
    out.forbid_top1_blocked = s.forbid_top1_blocked;
    out.mthr_triggered = s.mthr_triggered;
    out.tool_steps = s.tool_steps;
    out.last_status = static_cast<int32_t>(ctx->session->last_status());
    return out;
}

void llama_sampler_lang_policy_set_remaining(struct llama_sampler * smpl, uint32_t remaining) {
    if (!smpl || !smpl->ctx) return;
    auto * ctx = static_cast<llama_sampler_lang_policy_ctx *>(smpl->ctx);
    ctx->session->set_remaining(remaining);
}
