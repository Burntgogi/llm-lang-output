#define LP_BUILDING_DLL 1
#include "lang_policy_capi.h"
#include "lang_policy_session.hpp"

using namespace lang_policy;

struct PolicyHandle {
    std::shared_ptr<const CompiledPolicy> pol;
};
struct SessionHandle {
    std::unique_ptr<PolicySession> sess;
};

static inline const CompiledPolicy* P(const void* h) noexcept {
    return h ? static_cast<const PolicyHandle*>(h)->pol.get() : nullptr;
}
static inline PolicySession* S(void* h) noexcept {
    return h ? static_cast<SessionHandle*>(h)->sess.get() : nullptr;
}
static inline const PolicySession* SC(const void* h) noexcept {
    return h ? static_cast<const SessionHandle*>(h)->sess.get() : nullptr;
}

extern "C" {

LP_API void* q4lp_compile(const uint8_t* cp_class, uint16_t nr, uint32_t V, const uint32_t* offs,
                          const uint8_t* bytes, const uint8_t* types, const uint32_t* eos, uint32_t eos_n) {
    try {
        auto sp = std::make_shared<CompiledPolicy>(
            CompiledPolicy::compile(ByteDfa::build(cp_class, nr), V, offs, bytes, types, eos, eos_n));
        return new PolicyHandle{std::move(sp)};
    } catch (...) { return nullptr; }
}

LP_API void* q4lp_deserialize(const uint8_t* data, uint64_t len) {
    try {
        auto sp = std::make_shared<CompiledPolicy>(CompiledPolicy::deserialize(data, size_t(len)));
        return new PolicyHandle{std::move(sp)};
    } catch (...) { return nullptr; }
}

LP_API void q4lp_free(void* h) { delete static_cast<PolicyHandle*>(h); }

LP_API void q4lp_stats(const void* h, uint32_t* v, uint16_t* r, uint16_t* s, uint16_t* md,
                       uint32_t* ct, uint32_t* rpe, uint32_t* me, uint64_t* rb, uint64_t* tb) {
    const auto* p = P(h); if (!p) return;
    if (v) *v = p->vocab_size; if (r) *r = p->dfa.num_roots; if (s) *s = p->dfa.num_states;
    if (md) *md = p->max_closing_dist; if (ct) *ct = p->cont_token_count;
    if (rpe) *rpe = uint32_t(p->root_partial_edges.size()); if (me) *me = uint32_t(p->mid_edges.size());
    if (rb) *rb = uint64_t(p->factored_mask_bytes()); if (tb) *tb = uint64_t(p->total_resident_bytes());
}

LP_API uint16_t q4lp_step_bytes(const void* h, uint16_t st, const uint8_t* d, uint32_t n) {
    const auto* p = P(h); return (p && (!n || d)) ? p->dfa.step_bytes(st, d, n) : INVALID_STATE;
}
LP_API uint16_t q4lp_advance_token(const void* h, uint16_t st, uint32_t t) {
    const auto* p = P(h); return p ? p->advance_token(st, t) : INVALID_STATE;
}
LP_API uint16_t q4lp_closing_distance(const void* h, uint16_t st) {
    const auto* p = P(h); return (p && st < p->closing_distance.size()) ? p->closing_distance[st] : DIST_INF;
}
LP_API int32_t q4lp_is_allowed(const void* h, uint16_t st, uint32_t t, uint32_t rem) {
    const auto* p = P(h); return (p && p->is_allowed(st, t, rem)) ? 1 : 0;
}
LP_API void q4lp_fill_valid_bitset(const void* h, uint16_t st, uint32_t rem, uint64_t* out) {
    const auto* p = P(h); if (p && out) p->fill_valid_bitset(st, rem, out);
}
LP_API void q4lp_fill_complete_only_bitset(const void* h, uint64_t* out) {
    const auto* p = P(h); if (p && out) p->fill_complete_only_bitset(out);
}
LP_API void q4lp_fill_target_script_bitset(const void* h, uint64_t* out) {
    const auto* p = P(h);
    if (p && out && !p->target_script_bits.empty())
        std::memcpy(out, p->target_script_bits.data(), p->target_script_bits.size() * sizeof(uint64_t));
}
LP_API void q4lp_fill_normal_byte_bitset(const void* h, uint64_t* out) {
    const auto* p = P(h); if (p && out) p->fill_normal_byte_bitset(out);
}
LP_API int32_t q4lp_sample_greedy(const void* h, const float* l, uint16_t st, uint32_t rem, int32_t* out) {
    const auto* p = P(h); return p ? p->sample_greedy(l, st, rem, out) : STATUS_INVALID_STATE;
}
LP_API int32_t q4lp_sample_greedy_scalar(const void* h, const float* l, uint16_t st, uint32_t rem, int32_t* out) {
    const auto* p = P(h); return p ? p->sample_greedy_scalar(l, st, rem, out) : STATUS_INVALID_STATE;
}
LP_API int32_t q4lp_sample_greedy_mthr(const void* h, const float* l, uint16_t st, uint32_t rem,
                                       float mthr_delta, int32_t* out, int32_t* triggered) {
    const auto* p = P(h); return p ? p->sample_greedy_mthr(l, st, rem, mthr_delta, out, triggered) : STATUS_INVALID_STATE;
}
LP_API int32_t q4lp_speculative_verify_prob(const void* h, uint16_t st, uint32_t rem, const float* tl, const float* dp,
                                            uint32_t dt, double ua, double ur, int32_t* oa, int32_t* ot) {
    const auto* p = P(h);
    if (!p) return STATUS_INVALID_STATE;
    try { return p->speculative_verify_prob(st, rem, tl, dp, dt, ua, ur, oa, ot); }
    catch (...) { return STATUS_INVALID_STATE; }
}
LP_API int32_t q4lp_commit_tokens(const void* h, uint16_t* st, const int32_t* c, int32_t n, uint32_t rem, int64_t* part) {
    const auto* p = P(h);
    return (p && st && part) ? p->commit_tokens(*st, c, n, rem, *part) : STATUS_INVALID_STATE;
}
LP_API uint64_t q4lp_serialize(const void* h, uint8_t** out_buf) {
    const auto* p = P(h);
    if (!p || !out_buf) return 0;
    try {
        auto b = p->serialize();
        auto* raw = new uint8_t[b.size()];
        std::memcpy(raw, b.data(), b.size());
        *out_buf = raw;
        return b.size();
    } catch (...) { return 0; }
}
LP_API void q4lp_free_buf(uint8_t* buf) { delete[] buf; }

LP_API uint64_t q4lp_verify_exhaustive_equivalence(const void* h, uint32_t max_budget) {
    const auto* p = P(h);
    if (!p || max_budget > 1024u) return UINT64_MAX;
    try {
        uint64_t err = 0;
        std::vector<uint64_t> bits(p->bit_words);
        for (uint16_t st = 0; st < p->dfa.num_states; ++st) {
            if (p->closing_distance[st] == DIST_INF) continue;
            for (uint64_t rem = 0; rem <= uint64_t(max_budget); ++rem) {
                p->fill_valid_bitset(st, uint32_t(rem), bits.data());
                for (uint32_t t = 0; t < p->vocab_size; ++t) {
                    bool fast = ((bits[t >> 6] >> (t & 63u)) & 1ULL) != 0;
                    uint16_t nxt = p->advance_token(st, t);
                    err += (fast != (nxt != INVALID_STATE && p->closing_distance[nxt] <= rem));
                }
            }
        }
        return err;
    } catch (...) { return UINT64_MAX; }
}

LP_API uint64_t q4lp_verify_all_codepoints(const void* h, const uint8_t* cp_class) {
    const auto* p = P(h); if (!p || !cp_class) return UINT64_MAX;
    const auto& d = p->dfa;
    uint64_t err = 0;
    for (uint32_t cp = 0; cp < 0x110000u; ++cp) {
        if (cp >= 0xD800u && cp <= 0xDFFFu) continue;
        uint8_t utf8[4]; size_t n = 0;
        if (cp < 0x80u) { utf8[0] = uint8_t(cp); n = 1; }
        else if (cp < 0x800u) { utf8[0] = uint8_t(0xC0u | (cp >> 6)); utf8[1] = uint8_t(0x80u | (cp & 0x3Fu)); n = 2; }
        else if (cp < 0x10000u) { utf8[0] = uint8_t(0xE0u | (cp >> 12)); utf8[1] = uint8_t(0x80u | ((cp >> 6) & 0x3Fu)); utf8[2] = uint8_t(0x80u | (cp & 0x3Fu)); n = 3; }
        else { utf8[0] = uint8_t(0xF0u | (cp >> 18)); utf8[1] = uint8_t(0x80u | ((cp >> 12) & 0x3Fu)); utf8[2] = uint8_t(0x80u | ((cp >> 6) & 0x3Fu)); utf8[3] = uint8_t(0x80u | (cp & 0x3Fu)); n = 4; }
        for (uint16_t r = 0; r < d.num_roots; ++r) {
            uint16_t exp = cp_class[cp] ? ByteDfa::target_root(r, cp_class[cp], d.num_roots) : INVALID_STATE;
            err += (d.step_bytes(r, utf8, n) != exp);
        }
    }
    return err;
}

LP_API void* lp_session_create(const void* policy_handle, uint32_t max_tokens,
                               float mthr_delta, float mthr_margin,
                               uint32_t tool_open_id, uint32_t tool_close_id,
                               const uint32_t* extra_allow, uint32_t extra_allow_n) {
    if (!policy_handle) return nullptr;
    try {
        auto sp = static_cast<const PolicyHandle*>(policy_handle)->pol;
        SessionConfig cfg;
        cfg.max_tokens = max_tokens;
        cfg.mthr_delta = mthr_delta;
        cfg.mthr_margin = mthr_margin;
        cfg.tool_tokens = ToolTokens::make(tool_open_id, tool_close_id, sp->vocab_size);
        if (extra_allow && extra_allow_n > 0) {
            cfg.extra_allow.assign(extra_allow, extra_allow + extra_allow_n);
        }
        return new SessionHandle{std::make_unique<PolicySession>(std::move(sp), std::move(cfg))};
    } catch (...) { return nullptr; }
}

LP_API void* lp_session_clone(const void* sess) {
    const auto* s = SC(sess);
    if (!s) return nullptr;
    try { return new SessionHandle{s->clone()}; }
    catch (...) { return nullptr; }
}

LP_API void lp_session_set_think_tokens(void* sess, uint32_t think_open_id, uint32_t think_close_id, int32_t start_in_think) {
    if (auto* s = S(sess)) {
        try {
            s->set_think_tokens(ToolTokens::make(think_open_id, think_close_id, s->policy().vocab_size), start_in_think != 0);
        } catch (...) {}
    }
}

LP_API void lp_session_configure_think(void* sess, uint32_t think_open_id, uint32_t think_close_id,
                                       int32_t start_in_think, uint32_t min_vis_reserve,
                                       int32_t allow_tool, int32_t allow_eos) {
    if (auto* s = S(sess)) {
        try {
            s->set_think_tokens(
                ToolTokens::make(think_open_id, think_close_id, s->policy().vocab_size),
                start_in_think != 0,
                min_vis_reserve,
                allow_tool != 0,
                allow_eos != 0
            );
        } catch (...) {
            s->mark_invalid_format();
        }
    }
}

LP_API int32_t lp_session_set_tool_policy(void* sess, int32_t protect_body) {
    if (auto* s = S(sess)) {
        try {
            s->set_tool_protect_body(protect_body != 0);
            return STATUS_OK;
        } catch (...) {
            return STATUS_INVALID_FORMAT;
        }
    }
    return STATUS_INVALID_STATE;
}

LP_API int32_t lp_session_set_initial_channel(void* sess, uint8_t channel) {
    if (auto* s = S(sess)) {
        return static_cast<int32_t>(s->set_initial_channel(channel));
    }
    return STATUS_INVALID_STATE;
}

LP_API void lp_session_observe_prompt_token(void* sess, uint32_t tok, int64_t turn_start_tok) {
    if (auto* s = S(sess)) {
        s->observe_prompt_token(tok, turn_start_tok);
    }
}

LP_API void lp_session_reset(void* sess, uint32_t max_tokens) {
    if (auto* s = S(sess)) s->reset(max_tokens);
}

LP_API void lp_session_free(void* sess) { delete static_cast<SessionHandle*>(sess); }

LP_API int32_t lp_session_apply_dense_f32(void* sess, float* logits, uint32_t n) {
    auto* s = S(sess);
    return s ? int32_t(s->apply_dense_f32(logits, n)) : STATUS_INVALID_STATE;
}

LP_API int32_t lp_session_accept_token(void* sess, uint32_t tok) {
    auto* s = S(sess);
    return s ? int32_t(s->accept_token(tok)) : STATUS_INVALID_STATE;
}

LP_API int32_t lp_session_fill_mask(void* sess, uint64_t* out_bits) {
    auto* s = S(sess);
    if (!s || !out_bits) return STATUS_INVALID_STATE;
    if (s->remaining() == 0) return STATUS_BUDGET_EXCEEDED;
    s->fill_session_mask(s->remaining() - 1u);
    const auto& buf = s->last_mask_words();
    std::memcpy(out_bits, buf.data(), buf.size() * sizeof(uint64_t));
    return STATUS_OK;
}

LP_API int32_t lp_session_state(const void* sess, uint16_t* dfa_state, uint8_t* channel,
                                uint32_t* remaining, int32_t* last_status) {
    const auto* s = SC(sess);
    if (!s) return STATUS_INVALID_STATE;
    if (dfa_state) *dfa_state = s->dfa_state();
    if (channel) *channel = s->channel();
    if (remaining) *remaining = s->remaining();
    if (last_status) *last_status = int32_t(s->last_status());
    return STATUS_OK;
}

LP_API void lp_session_stats(const void* sess, uint64_t* apply_calls, uint64_t* accept_calls,
                             uint64_t* forbid_top1_blocked, uint64_t* mthr_triggered, uint64_t* tool_steps) {
    const auto* s = SC(sess);
    if (!s) return;
    const auto& st = s->stats();
    if (apply_calls) *apply_calls = st.apply_calls;
    if (accept_calls) *accept_calls = st.accept_calls;
    if (forbid_top1_blocked) *forbid_top1_blocked = st.forbid_top1_blocked;
    if (mthr_triggered) *mthr_triggered = st.mthr_triggered;
    if (tool_steps) *tool_steps = st.tool_steps;
}

} // extern "C"
