#pragma once
// Engine-agnostic C++20 stateful language policy session:
// - UTF-8 byte DFA + remaining-budget enforcement
// - Phase 2 CH_TOOL channel separation (qualified single-ID <tool_call>/<\/tool_call> pair)
// - Margin-Aware MTHR (strict `max_forbid > max_valid + margin`, suppressed in CH_TOOL)
// - Fail-closed NaN / +inf / empty-support / budget-exhausted status reporting
// - Pure apply (never mutates committed state; safe under grammar retry / rollback)
// - O(1) clone() sharing immutable CompiledPolicy; reset() restores initial session state
#include "lang_policy_dfa.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

namespace lang_policy {

constexpr uint8_t CHAN_VIS  = 0;
constexpr uint8_t CHAN_TOOL = 1;

struct ToolTokens {
    uint32_t open_id  = UINT32_MAX;
    uint32_t close_id = UINT32_MAX;
    bool enabled      = false;

    static ToolTokens make(uint32_t open_tok, uint32_t close_tok, uint32_t vocab_size) noexcept {
        ToolTokens t;
        if (open_tok < vocab_size && close_tok < vocab_size && open_tok != close_tok) {
            t.open_id = open_tok;
            t.close_id = close_tok;
            t.enabled = true;
        }
        return t;
    }
};

struct SessionConfig {
    uint32_t max_tokens       = 4096;
    float    mthr_delta       = 2.0f;
    float    mthr_margin      = 0.5f;
    ToolTokens tool_tokens    = {};
    std::vector<uint32_t> extra_allow;
    bool     require_full_mthr = false;
};

struct SessionStats {
    uint64_t apply_calls         = 0;
    uint64_t accept_calls        = 0;
    uint64_t forbid_top1_blocked = 0;
    uint64_t mthr_triggered      = 0;
    uint64_t tool_steps          = 0;
};

struct Candidate {
    int32_t id;
    float   logit;
};

class PolicySession {
public:
    PolicySession(std::shared_ptr<const CompiledPolicy> pol, SessionConfig cfg)
        : pol_(std::move(pol)), cfg_(std::move(cfg))
    {
        if (!pol_) throw std::invalid_argument("PolicySession: null policy");
        if (!std::isfinite(cfg_.mthr_delta) || cfg_.mthr_delta < 0.0f ||
            !std::isfinite(cfg_.mthr_margin) || cfg_.mthr_margin < 0.0f) {
            throw std::invalid_argument("PolicySession: non-finite or negative MTHR params");
        }
        // Validate & deduplicate extra_allow
        std::vector<uint32_t> clean_extra;
        clean_extra.reserve(cfg_.extra_allow.size());
        for (uint32_t tid : cfg_.extra_allow) {
            if (tid < pol_->vocab_size) clean_extra.push_back(tid);
        }
        std::sort(clean_extra.begin(), clean_extra.end());
        clean_extra.erase(std::unique(clean_extra.begin(), clean_extra.end()), clean_extra.end());
        cfg_.extra_allow = std::move(clean_extra);

        if (cfg_.tool_tokens.enabled) {
            if (cfg_.tool_tokens.open_id >= pol_->vocab_size ||
                cfg_.tool_tokens.close_id >= pol_->vocab_size ||
                cfg_.tool_tokens.open_id == cfg_.tool_tokens.close_id ||
                pol_->is_eos_flag[cfg_.tool_tokens.open_id] ||
                pol_->is_eos_flag[cfg_.tool_tokens.close_id]) {
                cfg_.tool_tokens = ToolTokens{};
            }
        }
        reset(cfg_.max_tokens);
    }

    void reset(uint32_t max_tokens) noexcept {
        cfg_.max_tokens = max_tokens;
        dfa_state_ = 0;
        channel_ = CHAN_VIS;
        remaining_ = max_tokens;
        last_status_ = STATUS_OK;
        stats_ = SessionStats{};
    }

    void reset() noexcept { reset(cfg_.max_tokens); }

    std::unique_ptr<PolicySession> clone() const {
        auto copy = std::make_unique<PolicySession>(*this);
        return copy;
    }

    const CompiledPolicy& policy() const noexcept { return *pol_; }
    const SessionConfig&  config() const noexcept { return cfg_; }
    const SessionStats&   stats()  const noexcept { return stats_; }
    uint16_t dfa_state()  const noexcept { return dfa_state_; }
    uint8_t  channel()    const noexcept { return channel_; }
    uint32_t remaining()  const noexcept { return remaining_; }
    Status   last_status() const noexcept { return last_status_; }

    void set_remaining(uint32_t rem) noexcept { remaining_ = rem; }

    inline bool is_extra_allowed(uint32_t tok) const noexcept {
        return std::binary_search(cfg_.extra_allow.begin(), cfg_.extra_allow.end(), tok);
    }

    inline bool is_token_allowed(uint32_t tok, uint32_t rem_after) const noexcept {
        if (tok >= pol_->vocab_size) return false;
        if (channel_ == CHAN_TOOL) {
            if (!cfg_.tool_tokens.enabled) return false;
            if (pol_->is_eos_flag[tok]) return false;
            if (tok == cfg_.tool_tokens.open_id) return false;
            if (rem_after == 0) return tok == cfg_.tool_tokens.close_id;
            if (tok == cfg_.tool_tokens.close_id) return true;
            uint8_t tt = pol_->tok_types[tok];
            return (tt == 1 || tt == 6) || is_extra_allowed(tok);
        }
        // CHAN_VIS
        if (cfg_.tool_tokens.enabled && tok == cfg_.tool_tokens.open_id) {
            return (dfa_state_ < pol_->dfa.num_roots) && (rem_after >= 1u);
        }
        if (cfg_.tool_tokens.enabled && tok == cfg_.tool_tokens.close_id) {
            return false; // stray closer outside CHAN_TOOL
        }
        if (pol_->is_allowed(dfa_state_, tok, rem_after)) return true;
        // Privileged extra_allow (e.g. <think>, </think>) only at complete roots
        return (dfa_state_ < pol_->dfa.num_roots) && is_extra_allowed(tok);
    }

    // Pure logit mutation over dense [0..n-1] array (n must equal vocab_size).
    // NEVER advances committed state; safe under grammar retries.
    Status apply_dense_f32(float* logits, uint32_t n) noexcept {
        stats_.apply_calls++;
        if (!logits || n != pol_->vocab_size) {
            last_status_ = STATUS_INVALID_STATE;
            return last_status_;
        }
        if (remaining_ == 0) {
            last_status_ = STATUS_BUDGET_EXCEEDED;
            return last_status_;
        }
        const uint32_t rem_after = remaining_ - 1u;
        const float ninf = -std::numeric_limits<float>::infinity();

        if (channel_ == CHAN_TOOL) {
            stats_.tool_steps++;
            uint32_t finite_valid = 0;
            for (uint32_t t = 0; t < n; ++t) {
                if (is_token_allowed(t, rem_after)) {
                    float v = logits[t];
                    if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
                        last_status_ = STATUS_NON_FINITE;
                        return last_status_;
                    }
                    if (!std::isinf(v)) finite_valid++;
                } else {
                    logits[t] = ninf;
                }
            }
            last_status_ = finite_valid > 0 ? STATUS_OK : STATUS_EMPTY_SUPPORT;
            return last_status_;
        }

        // CHAN_VIS: single-pass mask + full-domain max_valid / max_forbid stats
        float max_valid = ninf;
        float max_forbid = ninf;
        uint32_t finite_valid = 0;
        for (uint32_t t = 0; t < n; ++t) {
            float v = logits[t];
            if (is_token_allowed(t, rem_after)) {
                if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
                    last_status_ = STATUS_NON_FINITE;
                    return last_status_;
                }
                if (!std::isinf(v)) {
                    finite_valid++;
                    if (v > max_valid) max_valid = v;
                }
            } else {
                uint8_t tt = pol_->tok_types[t];
                if ((tt == 1 || tt == 6) && std::isfinite(v) && v > max_forbid) {
                    max_forbid = v;
                }
                logits[t] = ninf;
            }
        }
        if (finite_valid == 0) {
            last_status_ = STATUS_EMPTY_SUPPORT;
            return last_status_;
        }
        if (max_forbid > max_valid) {
            stats_.forbid_top1_blocked++;
            if (cfg_.mthr_delta > 0.0f && dfa_state_ < pol_->dfa.num_roots &&
                max_forbid > max_valid + cfg_.mthr_margin) {
                stats_.mthr_triggered++;
                const uint64_t* root_bits = pol_->root_complete_bits.data() + size_t(dfa_state_) * pol_->bit_words;
                for (uint32_t w = 0; w < pol_->bit_words; ++w) {
                    uint64_t tm = root_bits[w] & pol_->target_script_bits[w];
                    uint32_t base = w << 6;
                    while (tm) {
                        uint32_t t = base + static_cast<uint32_t>(std::countr_zero(tm));
                        tm &= tm - 1ULL;
                        if (t >= n) break;
                        if (std::isfinite(logits[t])) logits[t] += cfg_.mthr_delta;
                    }
                }
            }
        }
        last_status_ = STATUS_OK;
        return STATUS_OK;
    }

    // Pure logit mutation over candidate array (e.g. llama_token_data_array).
    // Supports arbitrary order or subset; sets *out_mutated = true when any logit was modified.
    template <typename ElemT, typename GetIdFn, typename GetLogitFn, typename SetLogitFn>
    Status apply_candidates(
        ElemT* elems, size_t count, bool is_full_vocab,
        GetIdFn&& get_id, GetLogitFn&& get_logit, SetLogitFn&& set_logit) noexcept
    {
        stats_.apply_calls++;
        if (!elems && count > 0) {
            last_status_ = STATUS_INVALID_STATE;
            return last_status_;
        }
        if (remaining_ == 0) {
            last_status_ = STATUS_BUDGET_EXCEEDED;
            return last_status_;
        }
        if (!is_full_vocab && cfg_.require_full_mthr && cfg_.mthr_delta > 0.0f && channel_ == CHAN_VIS) {
            last_status_ = STATUS_UNSUPPORTED_SUBSET_MTHR;
            return last_status_;
        }
        const uint32_t rem_after = remaining_ - 1u;
        const float ninf = -std::numeric_limits<float>::infinity();

        if (channel_ == CHAN_TOOL) {
            stats_.tool_steps++;
            uint32_t finite_valid = 0;
            for (size_t i = 0; i < count; ++i) {
                int32_t raw_id = get_id(elems[i]);
                if (raw_id < 0 || static_cast<uint32_t>(raw_id) >= pol_->vocab_size) {
                    last_status_ = STATUS_INVALID_STATE;
                    return last_status_;
                }
                uint32_t tid = static_cast<uint32_t>(raw_id);
                if (is_token_allowed(tid, rem_after)) {
                    float v = get_logit(elems[i]);
                    if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
                        last_status_ = STATUS_NON_FINITE;
                        return last_status_;
                    }
                    if (!std::isinf(v)) finite_valid++;
                } else {
                    set_logit(elems[i], ninf);
                }
            }
            last_status_ = finite_valid > 0 ? STATUS_OK : STATUS_EMPTY_SUPPORT;
            return last_status_;
        }

        float max_valid = ninf;
        float max_forbid = ninf;
        uint32_t finite_valid = 0;
        for (size_t i = 0; i < count; ++i) {
            int32_t raw_id = get_id(elems[i]);
            if (raw_id < 0 || static_cast<uint32_t>(raw_id) >= pol_->vocab_size) {
                last_status_ = STATUS_INVALID_STATE;
                return last_status_;
            }
            uint32_t tid = static_cast<uint32_t>(raw_id);
            float v = get_logit(elems[i]);
            if (is_token_allowed(tid, rem_after)) {
                if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) {
                    last_status_ = STATUS_NON_FINITE;
                    return last_status_;
                }
                if (!std::isinf(v)) {
                    finite_valid++;
                    if (v > max_valid) max_valid = v;
                }
            } else {
                uint8_t tt = pol_->tok_types[tid];
                if ((tt == 1 || tt == 6) && std::isfinite(v) && v > max_forbid) {
                    max_forbid = v;
                }
                set_logit(elems[i], ninf);
            }
        }
        if (finite_valid == 0) {
            last_status_ = STATUS_EMPTY_SUPPORT;
            return last_status_;
        }
        // Only fire MTHR on full-domain candidate arrays (subset cannot establish global max_forbid).
        if (is_full_vocab && max_forbid > max_valid) {
            stats_.forbid_top1_blocked++;
            if (cfg_.mthr_delta > 0.0f && dfa_state_ < pol_->dfa.num_roots &&
                max_forbid > max_valid + cfg_.mthr_margin) {
                stats_.mthr_triggered++;
                for (size_t i = 0; i < count; ++i) {
                    uint32_t tid = static_cast<uint32_t>(get_id(elems[i]));
                    if (pol_->is_target_script(tid) &&
                        ((pol_->root_complete_bits[size_t(dfa_state_) * pol_->bit_words + (tid >> 6)] >> (tid & 63u)) & 1ULL)) {
                        float v = get_logit(elems[i]);
                        if (std::isfinite(v)) set_logit(elems[i], v + cfg_.mthr_delta);
                    }
                }
            }
        }
        last_status_ = STATUS_OK;
        return STATUS_OK;
    }

    // Advance committed state by exactly one generated token (atomic: no mutation on rejection).
    Status accept_token(uint32_t tok) noexcept {
        stats_.accept_calls++;
        if (remaining_ == 0) {
            last_status_ = STATUS_BUDGET_EXCEEDED;
            return last_status_;
        }
        const uint32_t rem_after = remaining_ - 1u;
        if (!is_token_allowed(tok, rem_after)) {
            last_status_ = STATUS_REJECTED_COMMIT;
            return last_status_;
        }
        if (channel_ == CHAN_TOOL) {
            if (tok == cfg_.tool_tokens.close_id) {
                channel_ = CHAN_VIS;
                dfa_state_ = 0;
            }
            remaining_ = rem_after;
            last_status_ = STATUS_OK;
            return STATUS_OK;
        }
        // CHAN_VIS
        if (cfg_.tool_tokens.enabled && tok == cfg_.tool_tokens.open_id) {
            channel_ = CHAN_TOOL;
            dfa_state_ = 0;
            remaining_ = rem_after;
            last_status_ = STATUS_OK;
            return STATUS_OK;
        }
        if (pol_->is_eos_flag[tok]) {
            remaining_ = rem_after;
            last_status_ = STATUS_OK;
            return STATUS_OK;
        }
        if (dfa_state_ < pol_->dfa.num_roots && is_extra_allowed(tok) && !pol_->is_allowed(dfa_state_, tok, rem_after)) {
            // Structural control token (e.g. <think>, </think>): return to neutral root 0
            dfa_state_ = 0;
            remaining_ = rem_after;
            last_status_ = STATUS_OK;
            return STATUS_OK;
        }
        uint16_t nxt = pol_->advance_token(dfa_state_, tok);
        if (nxt == INVALID_STATE || pol_->closing_distance[nxt] > rem_after) {
            last_status_ = STATUS_REJECTED_COMMIT;
            return last_status_;
        }
        dfa_state_ = nxt;
        remaining_ = rem_after;
        last_status_ = STATUS_OK;
        return STATUS_OK;
    }

private:
    std::shared_ptr<const CompiledPolicy> pol_;
    SessionConfig cfg_;
    uint16_t dfa_state_ = 0;
    uint8_t  channel_   = CHAN_VIS;
    uint32_t remaining_ = 0;
    Status   last_status_ = STATUS_OK;
    SessionStats stats_{};
};

} // namespace lang_policy
