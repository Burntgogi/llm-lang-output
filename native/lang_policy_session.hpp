#pragma once
// Engine-agnostic C++17/C++20 stateful language policy session:
// - UTF-8 byte DFA + remaining-budget enforcement via L1-resident bitset mask (O(1) per token, zero binary searches)
// - Phase 2 CH_TOOL channel separation (qualified single-ID <tool_call>/</tool_call> pair)
// - Margin-Aware MTHR (strict `max_forbid > max_valid + margin`, suppressed in CH_TOOL, overflow-clamped)
// - Fail-closed NaN / +inf / empty-support / budget-exhausted status reporting
// - Pure apply (never mutates committed state; safe under grammar retry / rollback)
// - O(1) clone() sharing immutable CompiledPolicy and precomputed tool bitset
#include "lang_policy_dfa.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

namespace lang_policy {

constexpr uint8_t CHAN_VIS   = 0;
constexpr uint8_t CHAN_TOOL  = 1;
constexpr uint8_t CHAN_THINK = 2;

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
    ToolTokens think_tokens   = {};
    bool     start_in_think   = false;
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
        std::vector<uint32_t> clean_extra;
        clean_extra.reserve(cfg_.extra_allow.size());
        for (uint32_t tid : cfg_.extra_allow)
            if (tid < pol_->vocab_size) clean_extra.push_back(tid);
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
        rebuild_channel_bitsets();
        mask_buf_.resize(pol_->bit_words, 0ULL);
        reset(cfg_.max_tokens);
    }

    void set_think_tokens(ToolTokens think_toks, bool start_in_think = false) {
        cfg_.think_tokens = think_toks;
        cfg_.start_in_think = start_in_think;
        rebuild_channel_bitsets();
        reset(cfg_.max_tokens);
    }

    void reset(uint32_t max_tokens) noexcept {
        cfg_.max_tokens = max_tokens;
        dfa_state_ = 0;
        channel_ = (cfg_.think_tokens.enabled && cfg_.start_in_think) ? CHAN_THINK : CHAN_VIS;
        remaining_ = max_tokens;
        last_status_ = STATUS_OK;
        stats_ = SessionStats{};
    }

    void reset() noexcept { reset(cfg_.max_tokens); }

    std::unique_ptr<PolicySession> clone() const { return std::make_unique<PolicySession>(*this); }

    const CompiledPolicy& policy() const noexcept { return *pol_; }
    const SessionConfig&  config() const noexcept { return cfg_; }
    const SessionStats&   stats()  const noexcept { return stats_; }
    uint16_t dfa_state()   const noexcept { return dfa_state_; }
    uint8_t  channel()     const noexcept { return channel_; }
    uint32_t remaining()   const noexcept { return remaining_; }
    Status   last_status() const noexcept { return last_status_; }

    void set_remaining(uint32_t rem) noexcept { remaining_ = rem; }

    inline bool is_extra_allowed(uint32_t tok) const noexcept {
        return std::binary_search(cfg_.extra_allow.begin(), cfg_.extra_allow.end(), tok);
    }

    inline bool is_token_allowed(uint32_t tok, uint32_t rem_after) const noexcept {
        if (tok >= pol_->vocab_size) return false;
        if (channel_ == CHAN_TOOL) {
            if (!cfg_.tool_tokens.enabled) return false;
            if (pol_->is_eos_flag[tok] || tok == cfg_.tool_tokens.open_id) return false;
            if (rem_after == 0) return tok == cfg_.tool_tokens.close_id;
            if (tok == cfg_.tool_tokens.close_id) return true;
            uint8_t tt = pol_->tok_types[tok];
            return (tt == 1 || tt == 6) || is_extra_allowed(tok);
        }
        if (channel_ == CHAN_THINK) {
            if (!cfg_.think_tokens.enabled) return false;
            if (pol_->is_eos_flag[tok] || tok == cfg_.think_tokens.open_id) return false;
            if (cfg_.tool_tokens.enabled && (tok == cfg_.tool_tokens.open_id || tok == cfg_.tool_tokens.close_id))
                return false;
            if (rem_after == 0) return tok == cfg_.think_tokens.close_id;
            if (tok == cfg_.think_tokens.close_id) return true;
            uint8_t tt = pol_->tok_types[tok];
            return (tt == 1 || tt == 6) || is_extra_allowed(tok);
        }
        if (cfg_.tool_tokens.enabled) {
            if (tok == cfg_.tool_tokens.open_id) return (dfa_state_ < pol_->dfa.num_roots) && (rem_after >= 1u);
            if (tok == cfg_.tool_tokens.close_id) return false;
        }
        if (cfg_.think_tokens.enabled) {
            if (tok == cfg_.think_tokens.open_id) return (dfa_state_ < pol_->dfa.num_roots) && (rem_after >= 1u);
            if (tok == cfg_.think_tokens.close_id) return false;
        }
        if (pol_->is_allowed(dfa_state_, tok, rem_after)) return true;
        return (dfa_state_ < pol_->dfa.num_roots) && is_extra_allowed(tok);
    }

    // Populate mask_buf_ so bit `t` is mathematically identical to is_token_allowed(t, rem_after).
    void fill_session_mask(uint32_t rem_after) noexcept {
        uint64_t* out = mask_buf_.data();
        const size_t nbytes = size_t(pol_->bit_words) * sizeof(uint64_t);
        if (channel_ == CHAN_TOOL || channel_ == CHAN_THINK) {
            const ToolTokens& ch_toks = (channel_ == CHAN_TOOL) ? cfg_.tool_tokens : cfg_.think_tokens;
            const auto& ch_bits = (channel_ == CHAN_TOOL) ? tool_allowed_bits_ : think_allowed_bits_;
            if (!ch_toks.enabled) {
                std::memset(out, 0, nbytes);
            } else if (rem_after == 0) {
                std::memset(out, 0, nbytes);
                out[ch_toks.close_id >> 6] |= 1ULL << (ch_toks.close_id & 63u);
            } else {
                std::memcpy(out, ch_bits->data(), nbytes);
            }
            return;
        }
        pol_->fill_valid_bitset(dfa_state_, rem_after, out);
        const bool at_root = dfa_state_ < pol_->dfa.num_roots;
        if (at_root) {
            for (uint32_t tid : cfg_.extra_allow) out[tid >> 6] |= 1ULL << (tid & 63u);
        }
        auto apply_pair = [&](const ToolTokens& pair) {
            if (!pair.enabled) return;
            if (at_root && rem_after >= 1u) out[pair.open_id >> 6] |= 1ULL << (pair.open_id & 63u);
            else out[pair.open_id >> 6] &= ~(1ULL << (pair.open_id & 63u));
            out[pair.close_id >> 6] &= ~(1ULL << (pair.close_id & 63u));
        };
        apply_pair(cfg_.tool_tokens);
        apply_pair(cfg_.think_tokens);
    }

    // Pure logit mutation over dense [0..n-1] array (n must equal vocab_size).
    // NEVER advances committed state; safe under grammar retries.
    Status apply_dense_f32(float* logits, uint32_t n) noexcept {
        stats_.apply_calls++;
        if (!logits || n != pol_->vocab_size) return (last_status_ = STATUS_INVALID_STATE);
        if (remaining_ == 0) return (last_status_ = STATUS_BUDGET_EXCEEDED);

        const uint32_t rem_after = remaining_ - 1u;
        const bool is_passthrough = (channel_ == CHAN_TOOL || channel_ == CHAN_THINK);
        if (channel_ == CHAN_TOOL) stats_.tool_steps++;
        fill_session_mask(rem_after);

        const float ninf = -std::numeric_limits<float>::infinity();
        const uint64_t* mask = mask_buf_.data();
        const uint64_t* nb = pol_->normal_byte_bits.data();
        float max_valid = ninf, max_forbid = ninf;
        uint32_t finite_valid = 0;

        const uint32_t full_words = n >> 6;
        uint32_t w = 0;
#if defined(__AVX2__)
        {
            const __m256 v_ninf = _mm256_set1_ps(ninf);
            const __m256 v_pinf = _mm256_set1_ps(std::numeric_limits<float>::infinity());
            const __m256i v_bit = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
            __m256 v_mv = v_ninf, v_mf = v_ninf, v_bad = _mm256_setzero_ps(), v_hv = _mm256_setzero_ps();

            for (; w < full_words; ++w) {
                const uint64_t m = mask[w];
                const uint64_t fnb = is_passthrough ? 0ULL : ((~m) & nb[w]);
                float* lp = logits + (size_t(w) << 6);
                if (m == ~0ULL) {
                    // All 64 allowed: zero writes!
                    for (uint32_t g = 0; g < 8u; ++g) {
                        __m256 lv = _mm256_loadu_ps(lp + (g << 3));
                        __m256 bad = _mm256_or_ps(_mm256_cmp_ps(lv, lv, _CMP_UNORD_Q), _mm256_cmp_ps(lv, v_pinf, _CMP_EQ_OQ));
                        v_bad = _mm256_or_ps(v_bad, bad);
                        __m256 fin = _mm256_cmp_ps(lv, v_ninf, _CMP_GT_OQ);
                        v_hv = _mm256_or_ps(v_hv, fin);
                        v_mv = _mm256_max_ps(v_mv, _mm256_blendv_ps(v_ninf, lv, fin));
                    }
                } else if (m == 0ULL) {
                    // All 64 forbidden: vectorized -inf store!
                    if (fnb) {
                        for (uint32_t g = 0; g < 8u; ++g) {
                            uint32_t fb = uint32_t((fnb >> (g << 3)) & 0xFFu);
                            if (fb) {
                                __m256 lv = _mm256_loadu_ps(lp + (g << 3));
                                __m256 fm = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(int32_t(fb)), v_bit), v_bit));
                                __m256 fin = _mm256_and_ps(_mm256_cmp_ps(lv, v_ninf, _CMP_GT_OQ), _mm256_cmp_ps(lv, v_pinf, _CMP_LT_OQ));
                                v_mf = _mm256_max_ps(v_mf, _mm256_blendv_ps(v_ninf, lv, _mm256_and_ps(fm, fin)));
                            }
                            _mm256_storeu_ps(lp + (g << 3), v_ninf);
                        }
                    } else {
                        for (uint32_t g = 0; g < 8u; ++g) _mm256_storeu_ps(lp + (g << 3), v_ninf);
                    }
                } else {
                    for (uint32_t g = 0; g < 8u; ++g) {
                        uint32_t ab = uint32_t((m >> (g << 3)) & 0xFFu);
                        uint32_t fb = uint32_t((fnb >> (g << 3)) & 0xFFu);
                        float* gp = lp + (g << 3);
                        if (ab == 0xFFu) {
                            __m256 lv = _mm256_loadu_ps(gp);
                            __m256 bad = _mm256_or_ps(_mm256_cmp_ps(lv, lv, _CMP_UNORD_Q), _mm256_cmp_ps(lv, v_pinf, _CMP_EQ_OQ));
                            v_bad = _mm256_or_ps(v_bad, bad);
                            __m256 fin = _mm256_cmp_ps(lv, v_ninf, _CMP_GT_OQ);
                            v_hv = _mm256_or_ps(v_hv, fin);
                            v_mv = _mm256_max_ps(v_mv, _mm256_blendv_ps(v_ninf, lv, fin));
                        } else if (ab == 0u) {
                            if (fb) {
                                __m256 lv = _mm256_loadu_ps(gp);
                                __m256 fm = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(int32_t(fb)), v_bit), v_bit));
                                __m256 fin = _mm256_and_ps(_mm256_cmp_ps(lv, v_ninf, _CMP_GT_OQ), _mm256_cmp_ps(lv, v_pinf, _CMP_LT_OQ));
                                v_mf = _mm256_max_ps(v_mf, _mm256_blendv_ps(v_ninf, lv, _mm256_and_ps(fm, fin)));
                            }
                            _mm256_storeu_ps(gp, v_ninf);
                        } else {
                            __m256 lv = _mm256_loadu_ps(gp);
                            __m256 am = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(int32_t(ab)), v_bit), v_bit));
                            __m256 bad = _mm256_or_ps(_mm256_cmp_ps(lv, lv, _CMP_UNORD_Q), _mm256_cmp_ps(lv, v_pinf, _CMP_EQ_OQ));
                            v_bad = _mm256_or_ps(v_bad, _mm256_and_ps(am, bad));
                            __m256 fin_a = _mm256_and_ps(am, _mm256_cmp_ps(lv, v_ninf, _CMP_GT_OQ));
                            v_hv = _mm256_or_ps(v_hv, fin_a);
                            v_mv = _mm256_max_ps(v_mv, _mm256_blendv_ps(v_ninf, lv, fin_a));
                            if (fb) {
                                __m256 fm = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32(int32_t(fb)), v_bit), v_bit));
                                __m256 fin_f = _mm256_and_ps(_mm256_cmp_ps(lv, v_ninf, _CMP_GT_OQ), _mm256_cmp_ps(lv, v_pinf, _CMP_LT_OQ));
                                v_mf = _mm256_max_ps(v_mf, _mm256_blendv_ps(v_ninf, lv, _mm256_and_ps(fm, fin_f)));
                            }
                            _mm256_storeu_ps(gp, _mm256_blendv_ps(v_ninf, lv, am));
                        }
                    }
                }
            }
            if (!_mm256_testz_si256(_mm256_castps_si256(v_bad), _mm256_castps_si256(v_bad)))
                return (last_status_ = STATUS_NON_FINITE);
            if (!_mm256_testz_si256(_mm256_castps_si256(v_hv), _mm256_castps_si256(v_hv)))
                finite_valid = 1;
            alignas(32) float mv_arr[8], mf_arr[8];
            _mm256_store_ps(mv_arr, v_mv);
            _mm256_store_ps(mf_arr, v_mf);
            for (int k = 0; k < 8; ++k) {
                if (mv_arr[k] > max_valid) max_valid = mv_arr[k];
                if (mf_arr[k] > max_forbid) max_forbid = mf_arr[k];
            }
        }
#endif
        for (; w < pol_->bit_words; ++w) {
            const uint32_t base = w << 6;
            const uint32_t end = std::min(base + 64u, n);
            const uint64_t m = mask[w];
            const uint64_t fnb = is_passthrough ? 0ULL : ((~m) & nb[w]);
            for (uint32_t t = base; t < end; ++t) {
                const uint64_t bit = 1ULL << (t & 63u);
                const float v = logits[t];
                if (m & bit) {
                    if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) return (last_status_ = STATUS_NON_FINITE);
                    if (!std::isinf(v)) {
                        finite_valid++;
                        if (v > max_valid) max_valid = v;
                    }
                } else {
                    if ((fnb & bit) && std::isfinite(v) && v > max_forbid) max_forbid = v;
                    logits[t] = ninf;
                }
            }
        }

        if (finite_valid == 0) return (last_status_ = STATUS_EMPTY_SUPPORT);
        if (!is_passthrough && max_forbid > max_valid) {
            stats_.forbid_top1_blocked++;
            if (cfg_.mthr_delta > 0.0f && dfa_state_ < pol_->dfa.num_roots &&
                max_forbid > max_valid + cfg_.mthr_margin) {
                stats_.mthr_triggered++;
                const float fmax = std::numeric_limits<float>::max();
                const uint64_t* root_bits = pol_->root_complete_bits.data() + size_t(dfa_state_) * pol_->bit_words;
                for (uint32_t bw = 0; bw < pol_->bit_words; ++bw) {
                    uint64_t tm = mask[bw] & root_bits[bw] & pol_->target_script_bits[bw];
                    uint32_t base = bw << 6;
                    while (tm) {
                        uint32_t t = base + ctz64(tm);
                        tm &= tm - 1ULL;
                        float v = logits[t];
                        if (std::isfinite(v))
                            logits[t] = (v > fmax - cfg_.mthr_delta) ? fmax : (v + cfg_.mthr_delta);
                    }
                }
            }
        }
        return (last_status_ = STATUS_OK);
    }

    // Pure logit mutation over candidate array (e.g. llama_token_data_array), O(1) bitset lookup per candidate.
    template <typename ElemT, typename GetIdFn, typename GetLogitFn, typename SetLogitFn>
    Status apply_candidates(
        ElemT* elems, size_t count, bool is_full_vocab,
        GetIdFn&& get_id, GetLogitFn&& get_logit, SetLogitFn&& set_logit) noexcept
    {
        stats_.apply_calls++;
        if (!elems && count > 0) return (last_status_ = STATUS_INVALID_STATE);
        if (remaining_ == 0) return (last_status_ = STATUS_BUDGET_EXCEEDED);
        const bool is_passthrough = (channel_ == CHAN_TOOL || channel_ == CHAN_THINK);
        if (!is_full_vocab && cfg_.require_full_mthr && cfg_.mthr_delta > 0.0f && !is_passthrough)
            return (last_status_ = STATUS_UNSUPPORTED_SUBSET_MTHR);

        const uint32_t rem_after = remaining_ - 1u;
        if (channel_ == CHAN_TOOL) stats_.tool_steps++;
        fill_session_mask(rem_after);

        const uint64_t* mask = mask_buf_.data();
        const uint64_t* nb = pol_->normal_byte_bits.data();
        const float ninf = -std::numeric_limits<float>::infinity();
        float max_valid = ninf, max_forbid = ninf;
        uint32_t finite_valid = 0;

        for (size_t i = 0; i < count; ++i) {
            int32_t raw_id = get_id(elems[i]);
            if (raw_id < 0 || static_cast<uint32_t>(raw_id) >= pol_->vocab_size)
                return (last_status_ = STATUS_INVALID_STATE);
            const uint32_t tid = static_cast<uint32_t>(raw_id);
            const uint32_t w = tid >> 6;
            const uint64_t bit = 1ULL << (tid & 63u);
            const float v = get_logit(elems[i]);
            if (mask[w] & bit) {
                if (std::isnan(v) || (std::isinf(v) && v > 0.0f)) return (last_status_ = STATUS_NON_FINITE);
                if (!std::isinf(v)) {
                    finite_valid++;
                    if (v > max_valid) max_valid = v;
                }
            } else {
                if (!is_passthrough && (nb[w] & bit) && std::isfinite(v) && v > max_forbid) max_forbid = v;
                set_logit(elems[i], ninf);
            }
        }
        if (finite_valid == 0) return (last_status_ = STATUS_EMPTY_SUPPORT);
        if (!is_passthrough && is_full_vocab && max_forbid > max_valid) {
            stats_.forbid_top1_blocked++;
            if (cfg_.mthr_delta > 0.0f && dfa_state_ < pol_->dfa.num_roots &&
                max_forbid > max_valid + cfg_.mthr_margin) {
                stats_.mthr_triggered++;
                const float fmax = std::numeric_limits<float>::max();
                const uint64_t* root_bits = pol_->root_complete_bits.data() + size_t(dfa_state_) * pol_->bit_words;
                for (size_t i = 0; i < count; ++i) {
                    const uint32_t tid = static_cast<uint32_t>(get_id(elems[i]));
                    const uint32_t w = tid >> 6;
                    const uint64_t bit = 1ULL << (tid & 63u);
                    if ((mask[w] & root_bits[w] & pol_->target_script_bits[w]) & bit) {
                        const float v = get_logit(elems[i]);
                        if (std::isfinite(v))
                            set_logit(elems[i], (v > fmax - cfg_.mthr_delta) ? fmax : (v + cfg_.mthr_delta));
                    }
                }
            }
        }
        return (last_status_ = STATUS_OK);
    }

    // Advance committed state by exactly one generated token (atomic: no mutation on rejection).
    Status accept_token(uint32_t tok) noexcept {
        stats_.accept_calls++;
        if (remaining_ == 0) return (last_status_ = STATUS_BUDGET_EXCEEDED);
        const uint32_t rem_after = remaining_ - 1u;
        if (!is_token_allowed(tok, rem_after)) return (last_status_ = STATUS_REJECTED_COMMIT);

        if (channel_ == CHAN_TOOL) {
            if (tok == cfg_.tool_tokens.close_id) { channel_ = CHAN_VIS; dfa_state_ = 0; }
            remaining_ = rem_after;
            return (last_status_ = STATUS_OK);
        }
        if (channel_ == CHAN_THINK) {
            if (tok == cfg_.think_tokens.close_id) { channel_ = CHAN_VIS; dfa_state_ = 0; }
            remaining_ = rem_after;
            return (last_status_ = STATUS_OK);
        }
        if (cfg_.tool_tokens.enabled && tok == cfg_.tool_tokens.open_id) {
            channel_ = CHAN_TOOL; dfa_state_ = 0; remaining_ = rem_after;
            return (last_status_ = STATUS_OK);
        }
        if (cfg_.think_tokens.enabled && tok == cfg_.think_tokens.open_id) {
            channel_ = CHAN_THINK; dfa_state_ = 0; remaining_ = rem_after;
            return (last_status_ = STATUS_OK);
        }
        if (pol_->is_eos_flag[tok]) {
            remaining_ = rem_after;
            return (last_status_ = STATUS_OK);
        }
        if (dfa_state_ < pol_->dfa.num_roots && is_extra_allowed(tok) && !pol_->is_allowed(dfa_state_, tok, rem_after)) {
            dfa_state_ = 0; remaining_ = rem_after;
            return (last_status_ = STATUS_OK);
        }
        uint16_t nxt = pol_->advance_token(dfa_state_, tok);
        if (nxt == INVALID_STATE || pol_->closing_distance[nxt] > rem_after)
            return (last_status_ = STATUS_REJECTED_COMMIT);
        dfa_state_ = nxt;
        remaining_ = rem_after;
        return (last_status_ = STATUS_OK);
    }

private:
    void rebuild_channel_bitsets() {
        auto validate_pair = [&](ToolTokens& p) {
            if (!p.enabled) return;
            if (p.open_id >= pol_->vocab_size || p.close_id >= pol_->vocab_size ||
                p.open_id == p.close_id || pol_->is_eos_flag[p.open_id] || pol_->is_eos_flag[p.close_id]) {
                p = ToolTokens{};
            }
        };
        validate_pair(cfg_.tool_tokens);
        validate_pair(cfg_.think_tokens);
        if (cfg_.tool_tokens.enabled && cfg_.think_tokens.enabled) {
            if (cfg_.think_tokens.open_id == cfg_.tool_tokens.open_id ||
                cfg_.think_tokens.open_id == cfg_.tool_tokens.close_id ||
                cfg_.think_tokens.close_id == cfg_.tool_tokens.open_id ||
                cfg_.think_tokens.close_id == cfg_.tool_tokens.close_id) {
                cfg_.think_tokens = ToolTokens{};
            }
        }
        auto tb = std::make_shared<std::vector<uint64_t>>(pol_->bit_words, 0ULL);
        if (cfg_.tool_tokens.enabled) {
            *tb = pol_->normal_byte_bits;
            for (uint32_t tid : cfg_.extra_allow) (*tb)[tid >> 6] |= 1ULL << (tid & 63u);
            (*tb)[cfg_.tool_tokens.close_id >> 6] |= 1ULL << (cfg_.tool_tokens.close_id & 63u);
            for (uint32_t eid : pol_->eos_ids) (*tb)[eid >> 6] &= ~(1ULL << (eid & 63u));
            (*tb)[cfg_.tool_tokens.open_id >> 6] &= ~(1ULL << (cfg_.tool_tokens.open_id & 63u));
        }
        tool_allowed_bits_ = std::move(tb);

        auto th = std::make_shared<std::vector<uint64_t>>(pol_->bit_words, 0ULL);
        if (cfg_.think_tokens.enabled) {
            *th = pol_->normal_byte_bits;
            for (uint32_t tid : cfg_.extra_allow) (*th)[tid >> 6] |= 1ULL << (tid & 63u);
            (*th)[cfg_.think_tokens.close_id >> 6] |= 1ULL << (cfg_.think_tokens.close_id & 63u);
            for (uint32_t eid : pol_->eos_ids) (*th)[eid >> 6] &= ~(1ULL << (eid & 63u));
            (*th)[cfg_.think_tokens.open_id >> 6] &= ~(1ULL << (cfg_.think_tokens.open_id & 63u));
            if (cfg_.tool_tokens.enabled) {
                (*th)[cfg_.tool_tokens.open_id >> 6] &= ~(1ULL << (cfg_.tool_tokens.open_id & 63u));
                (*th)[cfg_.tool_tokens.close_id >> 6] &= ~(1ULL << (cfg_.tool_tokens.close_id & 63u));
            }
        }
        think_allowed_bits_ = std::move(th);
    }

    std::shared_ptr<const CompiledPolicy> pol_;
    SessionConfig cfg_;
    std::shared_ptr<const std::vector<uint64_t>> tool_allowed_bits_;
    std::shared_ptr<const std::vector<uint64_t>> think_allowed_bits_;
    std::vector<uint64_t> mask_buf_;
    uint16_t dfa_state_ = 0;
    uint8_t  channel_   = CHAN_VIS;
    uint32_t remaining_ = 0;
    Status   last_status_ = STATUS_OK;
    SessionStats stats_{};
};

} // namespace lang_policy
