#include "llama_sampler_lang_policy.h"
#include "lang_policy_session.hpp"
#include "llama.h"

#include <array>
#include <cctype>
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

// Self-contained FIPS 180-4 SHA-256 (zero external crypto dependencies)
std::string sha256_hex(const uint8_t * data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u,
    };
    auto rotr = [](uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32u - n)); };
    uint32_t h[8] = {
        0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
        0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u,
    };
    auto process_block = [&](const uint8_t * blk) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(blk[i * 4]) << 24) | (uint32_t(blk[i * 4 + 1]) << 16) |
                   (uint32_t(blk[i * 4 + 2]) << 8) | uint32_t(blk[i * 4 + 3]);
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    size_t full = (len / 64u) * 64u;
    for (size_t off = 0; off < full; off += 64u) process_block(data + off);
    uint8_t tail[128] = {};
    size_t rem = len - full;
    for (size_t i = 0; i < rem; ++i) tail[i] = data[full + i];
    tail[rem] = 0x80u;
    size_t pad_len = (rem < 56u) ? 64u : 128u;
    uint64_t bit_len = uint64_t(len) * 8ULL;
    for (int i = 0; i < 8; ++i) tail[pad_len - 1u - size_t(i)] = uint8_t((bit_len >> (i * 8)) & 0xFFu);
    process_block(tail);
    if (pad_len == 128u) process_block(tail + 64u);
    static constexpr char HEX[17] = "0123456789abcdef";
    std::string out(64u, '0');
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j)
            out[size_t(i * 8 + j)] = HEX[(h[i] >> ((7 - j) * 4)) & 0xFu];
    return out;
}

// Extract brace-balanced JSON object for key `"name": { ... }` inside `src`
bool extract_json_object(const std::string & src, const std::string & key, std::string & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = 0;
    while ((pos = src.find(needle, pos)) != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < src.size() && std::isspace(static_cast<unsigned char>(src[p]))) ++p;
        if (p < src.size() && src[p] == ':') {
            ++p;
            while (p < src.size() && std::isspace(static_cast<unsigned char>(src[p]))) ++p;
            if (p < src.size() && src[p] == '{') {
                size_t start = p;
                int depth = 0;
                bool in_str = false;
                for (; p < src.size(); ++p) {
                    char ch = src[p];
                    if (in_str) {
                        if (ch == '\\' && p + 1 < src.size()) { ++p; continue; }
                        if (ch == '"') in_str = false;
                    } else {
                        if (ch == '"') in_str = true;
                        else if (ch == '{') ++depth;
                        else if (ch == '}' && --depth == 0) {
                            out = src.substr(start, p - start + 1);
                            return true;
                        }
                    }
                }
            }
        }
        pos += needle.size();
    }
    return false;
}

bool extract_json_string(const std::string & obj, const std::string & key, std::string & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    size_t p = pos + needle.size();
    while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) ++p;
    if (p >= obj.size() || obj[p] != ':') return false;
    ++p;
    while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) ++p;
    if (p >= obj.size() || obj[p] != '"') return false;
    ++p;
    size_t start = p;
    while (p < obj.size() && obj[p] != '"') {
        if (obj[p] == '\\') return false;
        ++p;
    }
    if (p >= obj.size()) return false;
    out = obj.substr(start, p - start);
    return true;
}

bool extract_json_u64(const std::string & obj, const std::string & key, uint64_t & out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = obj.find(needle);
    if (pos == std::string::npos) return false;
    size_t p = pos + needle.size();
    while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) ++p;
    if (p >= obj.size() || obj[p] != ':') return false;
    ++p;
    while (p < obj.size() && std::isspace(static_cast<unsigned char>(obj[p]))) ++p;
    if (p >= obj.size() || !std::isdigit(static_cast<unsigned char>(obj[p]))) return false;
    uint64_t v = 0;
    while (p < obj.size() && std::isdigit(static_cast<unsigned char>(obj[p]))) {
        v = v * 10ULL + uint64_t(obj[p] - '0');
        ++p;
    }
    out = v;
    return true;
}

void verify_manifest_digest(
    const fs::path & base,
    const std::string & profile,
    const std::vector<uint8_t> & blob,
    uint32_t table_vocab_size)
{
    fs::path mpath = base / "manifest.json";
    std::ifstream ifs(mpath, std::ios::binary | std::ios::ate);
    if (!ifs) {
        throw std::runtime_error("llama_lang_policy: trusted manifest.json missing in " + base.string());
    }
    std::streamsize sz = ifs.tellg();
    if (sz <= 0 || sz > 4 * 1024 * 1024) {
        throw std::runtime_error("llama_lang_policy: invalid manifest.json size");
    }
    ifs.seekg(0, std::ios::beg);
    std::string text(static_cast<size_t>(sz), '\0');
    if (!ifs.read(&text[0], sz)) {
        throw std::runtime_error("llama_lang_policy: failed to read manifest.json");
    }

    uint64_t manifest_vocab = 0;
    if (!extract_json_u64(text, "vocab_size", manifest_vocab) || manifest_vocab != table_vocab_size) {
        throw std::runtime_error("llama_lang_policy: manifest vocab_size mismatch");
    }
    std::string tables_obj, prof_obj, expected_sha, expected_fname;
    uint64_t expected_bytes = 0;
    if (!extract_json_object(text, "tables", tables_obj) ||
        !extract_json_object(tables_obj, profile, prof_obj) ||
        !extract_json_string(prof_obj, "filename", expected_fname) ||
        !extract_json_string(prof_obj, "q4lp_sha256", expected_sha) ||
        !extract_json_u64(prof_obj, "q4lp_bytes", expected_bytes)) {
        throw std::runtime_error("llama_lang_policy: profile '" + profile + "' missing or invalid in manifest.json");
    }
    if (expected_fname != profile + ".q4lp") {
        throw std::runtime_error("llama_lang_policy: manifest filename mismatch for profile '" + profile + "'");
    }
    if (expected_bytes != blob.size()) {
        throw std::runtime_error("llama_lang_policy: manifest q4lp_bytes mismatch for profile '" + profile + "'");
    }
    std::string got_sha = sha256_hex(blob.data(), blob.size());
    if (got_sha != expected_sha) {
        throw std::runtime_error("llama_lang_policy: SHA-256 mismatch for profile '" + profile + "'");
    }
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
        else if (const char * env2 = std::getenv("LLM_LANG_POLICY_DIR")) dir = env2;
        else if (const char * env3 = std::getenv("STRATA_Q4LP_DIR")) dir = env3;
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
    verify_manifest_digest(base, profile, buf, sp->vocab_size);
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
    int64_t turn_start_tok = -1;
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
    auto * cloned = new llama_sampler_lang_policy_ctx{ctx->session->clone(), ctx->vocab_size, ctx->turn_start_tok};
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
    cfg.tool_tokens = ToolTokens::make(params.tool_open_id, params.tool_close_id, pol->vocab_size, params.tool_protect_body);
    cfg.think_tokens = ToolTokens::make(params.think_open_id, params.think_close_id, pol->vocab_size);
    cfg.start_in_think = params.start_in_think;
    cfg.start_in_tool = params.start_in_tool;
    cfg.think_min_vis_reserve = params.think_min_vis_reserve;
    cfg.think_allow_tool = params.think_allow_tool;
    cfg.think_allow_eos = params.think_allow_eos;
    cfg.extra_allow = params.extra_allow;
    cfg.require_full_mthr = params.require_full_mthr;

    auto * ctx = new llama_sampler_lang_policy_ctx{
        std::make_unique<PolicySession>(pol, std::move(cfg)),
        pol->vocab_size,
        params.turn_start_tok,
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

void llama_sampler_lang_policy_observe_prompt(struct llama_sampler * smpl, int32_t token) {
    if (!smpl || !smpl->ctx || token < 0) return;
    auto * ctx = static_cast<llama_sampler_lang_policy_ctx *>(smpl->ctx);
    ctx->session->observe_prompt_token(static_cast<uint32_t>(token), ctx->turn_start_tok);
}

bool llama_sampler_lang_policy_detect_prompt_think(
    const int32_t * prompt_tokens,
    size_t n_tokens,
    uint32_t think_open_id,
    uint32_t think_close_id)
{
    if (!prompt_tokens || n_tokens == 0 || think_open_id == 0xFFFFFFFFu ||
        think_close_id == 0xFFFFFFFFu || think_open_id == think_close_id) {
        return false;
    }
    for (size_t i = n_tokens; i > 0; --i) {
        const int32_t t = prompt_tokens[i - 1];
        if (t < 0) continue;
        if (static_cast<uint32_t>(t) == think_close_id) return false;
        if (static_cast<uint32_t>(t) == think_open_id) return true;
    }
    return false;
}
