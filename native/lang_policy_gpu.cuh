#pragma once
// Zero-copy GPU-resident L2-cached factored bitset mask + Mask-Triggered Hangul Recovery (MTHR) kernel.
// VRAM footprint: ~165 KiB per policy (vs 558 MiB dense float bias -> >3,300x smaller, 100% L2 resident!).
// Works with ALL Strata sampling modes (greedy, top-k, top-p, temperature, min-p, penalties, split 61-block).

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace strata::kernels::q4lp_gpu {

// Convert float to sortable uint32 for warp/block atomicMax on IEEE-754 floats.
__device__ __forceinline__ int float_to_ordered_int(float f) {
    int i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_int_to_float(int i) {
    int u = (i >= 0) ? i : (i ^ 0x7fffffff);
    return __int_as_float(u);
}

// Pass 1: Vectorized float4 in-place mask of head_logits_[row * V + v] using L2-resident 1-bit valid_mask.
// Zero global writes on all-allowed float4 quads (~85% of vocab); warp+block reduction cuts atomics 256x!
__global__ void q4lp_mask_and_stats_kernel(
    float* __restrict__ logits,
    int n_vocab,
    int bit_words_u32,
    const uint32_t* __restrict__ row_masks,  // [n_rows * bit_words_u32] (31 KiB per row!)
    int* __restrict__ row_nonfinite,         // [n_rows], initialized 0
    int* __restrict__ row_has_valid,         // [n_rows], initialized 0
    int* __restrict__ row_max_valid_ord,     // [n_rows], initialized float_to_ordered_int(-inf)
    int* __restrict__ row_max_forbid_ord)    // [n_rows], initialized float_to_ordered_int(-inf)
{
    const int row = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float* l = logits + (size_t) row * n_vocab;
    const uint32_t* mask = row_masks + (size_t) row * bit_words_u32;

    const float ninf = __int_as_float(0xff800000);
    int local_nf = 0, local_hv = 0;
    float local_mv = ninf;
    float local_mf = ninf;

    auto process_lane = [&](float val, bool ok, float* dst) {
        if (ok) {
            if (isnan(val) || (isinf(val) && val > 0.0f)) {
                local_nf = 1;
            } else if (!isinf(val)) {
                local_hv = 1;
                if (val > local_mv) local_mv = val;
            }
        } else {
            if (!isnan(val) && !isinf(val) && val > local_mf) local_mf = val;
            *dst = ninf;  // -inf hard ban (sparse write: only forbidden lanes touch DRAM!)
        }
    };

    const int n_vec4 = n_vocab >> 2;
    const bool aligned4 = ((((uintptr_t) l) & 15u) == 0u);
    if (aligned4) {
        const float4* __restrict__ l4 = reinterpret_cast<const float4*>(l);
        for (int q = tid; q < n_vec4; q += stride) {
            const int v = q << 2;
            const uint32_t m4 = (mask[v >> 5] >> (v & 31)) & 0xFu;
            const float4 val = l4[q];
            if (m4 == 0xFu) {
                // Fast path (~85% of vocab): all 4 tokens allowed -> ZERO global memory writes!
                const float arr[4] = {val.x, val.y, val.z, val.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float x = arr[k];
                    if (isnan(x) || (isinf(x) && x > 0.0f)) local_nf = 1;
                    else if (!isinf(x)) {
                        local_hv = 1;
                        if (x > local_mv) local_mv = x;
                    }
                }
            } else if (m4 == 0u) {
                // All 4 forbidden -> single vectorized float4 store of -inf!
                const float arr[4] = {val.x, val.y, val.z, val.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float x = arr[k];
                    if (!isnan(x) && !isinf(x) && x > local_mf) local_mf = x;
                }
                reinterpret_cast<float4*>(l)[q] = make_float4(ninf, ninf, ninf, ninf);
            } else {
                process_lane(val.x, (m4 & 1u) != 0u, l + v);
                process_lane(val.y, (m4 & 2u) != 0u, l + v + 1);
                process_lane(val.z, (m4 & 4u) != 0u, l + v + 2);
                process_lane(val.w, (m4 & 8u) != 0u, l + v + 3);
            }
        }
        for (int v = (n_vec4 << 2) + tid; v < n_vocab; v += stride) {
            const bool ok = ((mask[v >> 5] >> (v & 31)) & 1u) != 0u;
            process_lane(l[v], ok, l + v);
        }
    } else {
        for (int v = tid; v < n_vocab; v += stride) {
            const bool ok = ((mask[v >> 5] >> (v & 31)) & 1u) != 0u;
            process_lane(l[v], ok, l + v);
        }
    }

    // Warp reduction (32 -> 1)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_nf |= __shfl_down_sync(0xFFFFFFFFu, local_nf, off);
        local_hv |= __shfl_down_sync(0xFFFFFFFFu, local_hv, off);
        local_mv = fmaxf(local_mv, __shfl_down_sync(0xFFFFFFFFu, local_mv, off));
        local_mf = fmaxf(local_mf, __shfl_down_sync(0xFFFFFFFFu, local_mf, off));
    }

    // Block reduction (up to 32 warps -> 1 thread -> 1 atomic per block instead of 256!)
    __shared__ int s_nf[32];
    __shared__ int s_hv[32];
    __shared__ float s_mv[32];
    __shared__ float s_mf[32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_nf[warp] = local_nf;
        s_hv[warp] = local_hv;
        s_mv[warp] = local_mv;
        s_mf[warp] = local_mf;
    }
    __syncthreads();
    if (warp == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        int w_nf = (lane < nwarps) ? s_nf[lane] : 0;
        int w_hv = (lane < nwarps) ? s_hv[lane] : 0;
        float w_mv = (lane < nwarps) ? s_mv[lane] : ninf;
        float w_mf = (lane < nwarps) ? s_mf[lane] : ninf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_nf |= __shfl_down_sync(0xFFFFFFFFu, w_nf, off);
            w_hv |= __shfl_down_sync(0xFFFFFFFFu, w_hv, off);
            w_mv = fmaxf(w_mv, __shfl_down_sync(0xFFFFFFFFu, w_mv, off));
            w_mf = fmaxf(w_mf, __shfl_down_sync(0xFFFFFFFFu, w_mf, off));
        }
        if (lane == 0) {
            if (w_nf) atomicOr(&row_nonfinite[row], 1);
            if (w_hv) atomicOr(&row_has_valid[row], 1);
            if (w_mv > ninf) atomicMax(&row_max_valid_ord[row], float_to_ordered_int(w_mv));
            if (w_mf > ninf) atomicMax(&row_max_forbid_ord[row], float_to_ordered_int(w_mf));
        }
    }
}

// Pass 2 (optional MTHR): ONLY activates on rows where a forbidden token (e.g. 累计/上来/事项/恋爱)
// had strictly higher logit than EVERY allowed token -> boosts valid target-script (Hangul) tokens by +mthr_delta.
// Uses word-level sparse bitset iteration (skips ~92% of vocab with ZERO logit reads/writes!).
__global__ void q4lp_mthr_boost_kernel(
    float* __restrict__ logits,
    int n_vocab,
    int bit_words_u32,
    const uint32_t* __restrict__ row_masks,
    const uint32_t* __restrict__ target_script_bits,
    const int* __restrict__ row_max_valid_ord,
    const int* __restrict__ row_max_forbid_ord,
    float mthr_delta)
{
    const int row = blockIdx.y;
    if (mthr_delta <= 0.0f || row_max_forbid_ord[row] <= row_max_valid_ord[row]) return;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float* l = logits + (size_t) row * n_vocab;
    const uint32_t* mask = row_masks + (size_t) row * bit_words_u32;
    for (int w = tid; w < bit_words_u32; w += stride) {
        uint32_t bits = mask[w] & target_script_bits[w];
        while (bits) {
            const int b = __ffs(bits) - 1;
            bits &= bits - 1u;
            const int v = (w << 5) + b;
            if (v < n_vocab) {
                const float val = l[v];
                if (!isnan(val) && !isinf(val)) l[v] = val + mthr_delta;
            }
        }
    }
}

// Pass 3 (post-sample_tokens sentinel guard): overwrites out[row] with -2 (nonfinite) or -1 (empty support)
// so token 0 can NEVER leak on strict protected paths!
__global__ void q4lp_sentinel_guard_kernel(
    int* __restrict__ out,
    int n_rows,
    const int* __restrict__ row_nonfinite,
    const int* __restrict__ row_has_valid)
{
    const int row = threadIdx.x;
    if (row < n_rows) {
        if (row_nonfinite[row]) out[row] = -2;
        else if (!row_has_valid[row]) out[row] = -1;
    }
}

// Zero-PCIe L2-resident indexed slot selector (64 bytes passed by value in constant parameter space).
// slot in [0..3] -> L2-resident d_root_masks[slot]; slot >= 4 -> d_scratch_masks[slot - 4].
// no_mthr_mask bit `row` == 1 -> suppress MTHR boost & telemetry on CH_TOOL pass-through rows.
struct Q4lpRowSlots {
    int slot[16];
    uint16_t no_mthr_mask;
};

__global__ void q4lp_mask_and_stats_indexed_kernel(
    float* __restrict__ logits,
    int n_vocab,
    int bit_words_u32,
    const uint32_t* __restrict__ root_masks,     // [<=4 * bit_words_u32] L2-resident (<=124 KiB!)
    const uint32_t* __restrict__ scratch_masks,  // [<=16 * bit_words_u32] custom mid-scalar/rem==1 rows
    Q4lpRowSlots slots,
    int* __restrict__ row_nonfinite,
    int* __restrict__ row_has_valid,
    int* __restrict__ row_max_valid_ord,
    int* __restrict__ row_max_forbid_ord)
{
    const int row = blockIdx.y;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float* l = logits + (size_t) row * n_vocab;
    const int s = slots.slot[row];
    const uint32_t* mask = (s < 4)
        ? (root_masks + (size_t) s * bit_words_u32)
        : (scratch_masks + (size_t) (s - 4) * bit_words_u32);

    const float ninf = __int_as_float(0xff800000);
    int local_nf = 0, local_hv = 0;
    float local_mv = ninf;
    float local_mf = ninf;

    auto process_lane = [&](float val, bool ok, float* dst) {
        if (ok) {
            if (isnan(val) || (isinf(val) && val > 0.0f)) local_nf = 1;
            else if (!isinf(val)) {
                local_hv = 1;
                if (val > local_mv) local_mv = val;
            }
        } else {
            if (!isnan(val) && !isinf(val) && val > local_mf) local_mf = val;
            *dst = ninf;
        }
    };

    const int n_vec4 = n_vocab >> 2;
    const bool aligned4 = ((((uintptr_t) l) & 15u) == 0u);
    if (aligned4) {
        const float4* __restrict__ l4 = reinterpret_cast<const float4*>(l);
        for (int q = tid; q < n_vec4; q += stride) {
            const int v = q << 2;
            const uint32_t m4 = (mask[v >> 5] >> (v & 31)) & 0xFu;
            const float4 val = l4[q];
            if (m4 == 0xFu) {
                const float arr[4] = {val.x, val.y, val.z, val.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float x = arr[k];
                    if (isnan(x) || (isinf(x) && x > 0.0f)) local_nf = 1;
                    else if (!isinf(x)) {
                        local_hv = 1;
                        if (x > local_mv) local_mv = x;
                    }
                }
            } else if (m4 == 0u) {
                const float arr[4] = {val.x, val.y, val.z, val.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float x = arr[k];
                    if (!isnan(x) && !isinf(x) && x > local_mf) local_mf = x;
                }
                reinterpret_cast<float4*>(l)[q] = make_float4(ninf, ninf, ninf, ninf);
            } else {
                process_lane(val.x, (m4 & 1u) != 0u, l + v);
                process_lane(val.y, (m4 & 2u) != 0u, l + v + 1);
                process_lane(val.z, (m4 & 4u) != 0u, l + v + 2);
                process_lane(val.w, (m4 & 8u) != 0u, l + v + 3);
            }
        }
        for (int v = (n_vec4 << 2) + tid; v < n_vocab; v += stride) {
            const bool ok = ((mask[v >> 5] >> (v & 31)) & 1u) != 0u;
            process_lane(l[v], ok, l + v);
        }
    } else {
        for (int v = tid; v < n_vocab; v += stride) {
            const bool ok = ((mask[v >> 5] >> (v & 31)) & 1u) != 0u;
            process_lane(l[v], ok, l + v);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_nf |= __shfl_down_sync(0xFFFFFFFFu, local_nf, off);
        local_hv |= __shfl_down_sync(0xFFFFFFFFu, local_hv, off);
        local_mv = fmaxf(local_mv, __shfl_down_sync(0xFFFFFFFFu, local_mv, off));
        local_mf = fmaxf(local_mf, __shfl_down_sync(0xFFFFFFFFu, local_mf, off));
    }
    __shared__ int s_nf[32], s_hv[32];
    __shared__ float s_mv[32], s_mf[32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) { s_nf[warp] = local_nf; s_hv[warp] = local_hv; s_mv[warp] = local_mv; s_mf[warp] = local_mf; }
    __syncthreads();
    if (warp == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        int w_nf = (lane < nwarps) ? s_nf[lane] : 0;
        int w_hv = (lane < nwarps) ? s_hv[lane] : 0;
        float w_mv = (lane < nwarps) ? s_mv[lane] : ninf;
        float w_mf = (lane < nwarps) ? s_mf[lane] : ninf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_nf |= __shfl_down_sync(0xFFFFFFFFu, w_nf, off);
            w_hv |= __shfl_down_sync(0xFFFFFFFFu, w_hv, off);
            w_mv = fmaxf(w_mv, __shfl_down_sync(0xFFFFFFFFu, w_mv, off));
            w_mf = fmaxf(w_mf, __shfl_down_sync(0xFFFFFFFFu, w_mf, off));
        }
        if (lane == 0) {
            if (w_nf) atomicOr(&row_nonfinite[row], 1);
            if (w_hv) atomicOr(&row_has_valid[row], 1);
            if (w_mv > ninf) atomicMax(&row_max_valid_ord[row], float_to_ordered_int(w_mv));
            if (w_mf > ninf) atomicMax(&row_max_forbid_ord[row], float_to_ordered_int(w_mf));
        }
    }
}

__global__ void q4lp_mthr_boost_indexed_kernel(
    float* __restrict__ logits,
    int n_vocab,
    int bit_words_u32,
    const uint32_t* __restrict__ root_masks,
    const uint32_t* __restrict__ scratch_masks,
    Q4lpRowSlots slots,
    const uint32_t* __restrict__ target_script_bits,
    const int* __restrict__ row_max_valid_ord,
    const int* __restrict__ row_max_forbid_ord,
    float mthr_delta,
    float mthr_margin)
{
    const int row = blockIdx.y;
    if (mthr_delta <= 0.0f || ((slots.no_mthr_mask >> row) & 1u)) return;
    const float mv = ordered_int_to_float(row_max_valid_ord[row]);
    const float mf = ordered_int_to_float(row_max_forbid_ord[row]);
    // Margin-Aware MTHR: only fire when forbidden token decisively beats top valid token by > mthr_margin!
    if (!(mf > mv + mthr_margin)) return;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float* l = logits + (size_t) row * n_vocab;
    const int s = slots.slot[row];
    const uint32_t* mask = (s < 4)
        ? (root_masks + (size_t) s * bit_words_u32)
        : (scratch_masks + (size_t) (s - 4) * bit_words_u32);
    for (int w = tid; w < bit_words_u32; w += stride) {
        uint32_t bits = mask[w] & target_script_bits[w];
        while (bits) {
            const int b = __ffs(bits) - 1;
            bits &= bits - 1u;
            const int v = (w << 5) + b;
            if (v < n_vocab) {
                const float val = l[v];
                if (!isnan(val) && !isinf(val)) l[v] = val + mthr_delta;
            }
        }
    }
}

// Guard + live GPU telemetry + auto-reset stats right on GPU so the NEXT step needs ZERO cudaMemcpyAsync(d_stats)!
// telemetry[0] += count of rows where unmasked top-1 was forbidden; telemetry[1] += count of rows where MTHR fired.
__global__ void q4lp_sentinel_guard_and_reset_kernel(
    int* __restrict__ out,
    int n_rows,
    int* __restrict__ row_nonfinite,
    int* __restrict__ row_has_valid,
    int* __restrict__ row_max_valid_ord,
    int* __restrict__ row_max_forbid_ord,
    float mthr_delta,
    float mthr_margin,
    unsigned long long* __restrict__ telemetry,
    uint16_t no_mthr_mask = 0u)
{
    const int row = threadIdx.x;
    if (row < n_rows) {
        if (row_nonfinite[row]) out[row] = -2;
        else if (!row_has_valid[row]) out[row] = -1;
        if (telemetry && !((no_mthr_mask >> row) & 1u)) {
            const float mv = ordered_int_to_float(row_max_valid_ord[row]);
            const float mf = ordered_int_to_float(row_max_forbid_ord[row]);
            if (mf > mv) {
                atomicAdd(&telemetry[0], 1ULL);
                if (mthr_delta > 0.0f && mf > mv + mthr_margin)
                    atomicAdd(&telemetry[1], 1ULL);
            }
        }
        const int ninf_ord = (int) (0xff800000u ^ 0x7fffffffu);
        row_nonfinite[row] = 0;
        row_has_valid[row] = 0;
        row_max_valid_ord[row] = ninf_ord;
        row_max_forbid_ord[row] = ninf_ord;
    }
}

}  // namespace strata::kernels::q4lp_gpu
