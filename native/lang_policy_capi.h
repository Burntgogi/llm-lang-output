#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#  if defined(LP_BUILDING_DLL)
#    define LP_API __declspec(dllexport)
#  else
#    define LP_API __declspec(dllimport)
#  endif
#else
#  define LP_API __attribute__((visibility("default")))
#endif

/* Q4LP v4 compiled policy C ABI */
LP_API void*    q4lp_compile(const uint8_t* cp_class, uint16_t nr, uint32_t V, const uint32_t* offs,
                             const uint8_t* bytes, const uint8_t* types, const uint32_t* eos, uint32_t eos_n);
LP_API void*    q4lp_deserialize(const uint8_t* data, uint64_t len);
LP_API void     q4lp_free(void* h);
LP_API void     q4lp_stats(const void* h, uint32_t* v, uint16_t* r, uint16_t* s, uint16_t* md,
                           uint32_t* ct, uint32_t* rpe, uint32_t* me, uint64_t* rb, uint64_t* tb);
LP_API uint16_t q4lp_step_bytes(const void* h, uint16_t st, const uint8_t* d, uint32_t n);
LP_API uint16_t q4lp_advance_token(const void* h, uint16_t st, uint32_t t);
LP_API uint16_t q4lp_closing_distance(const void* h, uint16_t st);
LP_API int32_t  q4lp_is_allowed(const void* h, uint16_t st, uint32_t t, uint32_t rem);
LP_API void     q4lp_fill_valid_bitset(const void* h, uint16_t st, uint32_t rem, uint64_t* out);
LP_API void     q4lp_fill_complete_only_bitset(const void* h, uint64_t* out);
LP_API void     q4lp_fill_target_script_bitset(const void* h, uint64_t* out);
LP_API void     q4lp_fill_normal_byte_bitset(const void* h, uint64_t* out);
LP_API int32_t  q4lp_sample_greedy(const void* h, const float* l, uint16_t st, uint32_t rem, int32_t* out);
LP_API int32_t  q4lp_sample_greedy_scalar(const void* h, const float* l, uint16_t st, uint32_t rem, int32_t* out);
LP_API int32_t  q4lp_sample_greedy_mthr(const void* h, const float* l, uint16_t st, uint32_t rem,
                                        float mthr_delta, int32_t* out, int32_t* triggered);
LP_API int32_t  q4lp_speculative_verify_prob(const void* h, uint16_t st, uint32_t rem, const float* tl, const float* dp,
                                             uint32_t dt, double ua, double ur, int32_t* oa, int32_t* ot);
LP_API int32_t  q4lp_commit_tokens(const void* h, uint16_t* st, const int32_t* c, int32_t n, uint32_t rem, int64_t* part);
LP_API uint64_t q4lp_serialize(const void* h, uint8_t** out_buf);
LP_API void     q4lp_free_buf(uint8_t* buf);
LP_API uint64_t q4lp_verify_exhaustive_equivalence(const void* h, uint32_t max_budget);
LP_API uint64_t q4lp_verify_all_codepoints(const void* h, const uint8_t* cp_class);

/* Engine-agnostic stateful PolicySession C ABI (CH_TOOL + budget + MTHR + clone/reset) */
LP_API void*    lp_session_create(const void* policy_handle, uint32_t max_tokens,
                                  float mthr_delta, float mthr_margin,
                                  uint32_t tool_open_id, uint32_t tool_close_id,
                                  const uint32_t* extra_allow, uint32_t extra_allow_n);
LP_API void*    lp_session_clone(const void* sess);
LP_API void     lp_session_set_think_tokens(void* sess, uint32_t think_open_id, uint32_t think_close_id, int32_t start_in_think);
LP_API void     lp_session_configure_think(void* sess, uint32_t think_open_id, uint32_t think_close_id,
                                           int32_t start_in_think, uint32_t min_vis_reserve,
                                           int32_t allow_tool, int32_t allow_eos);
LP_API int32_t  lp_session_set_tool_policy(void* sess, int32_t protect_body);
LP_API int32_t  lp_session_set_initial_channel(void* sess, uint8_t channel);
LP_API void     lp_session_observe_prompt_token(void* sess, uint32_t tok, int64_t turn_start_tok);
LP_API void     lp_session_reset(void* sess, uint32_t max_tokens);
LP_API void     lp_session_free(void* sess);
LP_API int32_t  lp_session_apply_dense_f32(void* sess, float* logits, uint32_t n);
LP_API int32_t  lp_session_accept_token(void* sess, uint32_t tok);
LP_API int32_t  lp_session_fill_mask(void* sess, uint64_t* out_bits);
LP_API int32_t  lp_session_state(const void* sess, uint16_t* dfa_state, uint8_t* channel,
                                 uint32_t* remaining, int32_t* last_status);
LP_API void     lp_session_stats(const void* sess, uint64_t* apply_calls, uint64_t* accept_calls,
                                 uint64_t* forbid_top1_blocked, uint64_t* mthr_triggered, uint64_t* tool_steps);

#ifdef __cplusplus
}
#endif
