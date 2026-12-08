// Extracted optimization (Phase 9, P9-01): DeepSeek-V4.1 DSpark Top-256 Shortlist Fused Markov Walk
// Upstream inspiration: kindlingai/tessera v0.6.5 DSpark shortlist Markov walk
// Source paths:
//   - basalt-repo/src/models/deepseek41/dspark_kernels.hpp
//   - basalt-repo/src/models/deepseek41/dspark_kernels.cu (k_dspark_base_topk256, k_dspark_shortlist_walk<STOCHASTIC>)
//   - basalt-repo/src/models/deepseek41/dspark.cpp (reuses existing sample_ws, 0 extra VRAM)
// Effect (RTX 5090 sm_120a, #15 DeepSeek-V4.1-Flash):
//   - Replaces per-step full-vocab k_markov_bias (5 * 66 MiB = 330 MiB BF16 w2 sweeps) + 25 separate kernel launches
//     on stochastic T=1.0 with 2 launches total:
//       1) k_dspark_base_topk256<<<n, 512>>> (REG:40 STACK:0 SHARED:17504 LOCAL:0): 12-bit histogram + tie-breaking
//          12-bit sub-histogram extracts Top-256 (id, logit) candidates per draft row in parallel.
//       2) k_dspark_shortlist_walk<false/true><<<1, 512>>> (REG:40/52 STACK:0 SHARED:2256/5200 LOCAL:0): single 16-warp CTA
//          walks all n Markov steps in-kernel (w1 gather + fused sigmoid confidence head + 256-candidate BF16x8 w2 dot +
//          greedy argmax or exact FP64 softmax top_k -> top_p -> min_p -> temp -> Philox draw).
//   - Verified 48/48 tokens 100.000% deterministic bit-exact parity (identical 32/75 draft acceptance breakdown
//     10/15 7/15 5/15 5/15 5/15); draft block 1.59 -> 1.56 ms on RTX 5090 (96 MiB L2) and saves 330 MB DRAM/draft
//     on GPUs with smaller L2 (< 66 MiB).
// Killswitch: BASALT_DSPARK_SHORTLIST=0

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace basalt::models::deepseek41 {

constexpr int kMarkovRank = 256;
constexpr int kShortlistK = 256;
constexpr int kShortlistBins = 4096;

__device__ __forceinline__ uint32_t ds_float_ord_key(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float bf16f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Stage 1: 1 block (512T) per draft row extracts Top-256 (id, logit) candidates via 12-bit shared histogram
// (+ 12-bit sub-histogram on bits [19:8] if the boundary bin has more elements than remaining slots).
__global__ void __launch_bounds__(512)
k_dspark_base_topk256(const float* __restrict__ logits, int n_vocab, int2* __restrict__ cand_out) {
    __shared__ uint32_t hist[kShortlistBins];
    __shared__ uint32_t wsum[16];
    __shared__ int32_t s_tb, s_above, s_need;
    __shared__ uint32_t s_cnt_hi, s_cnt_eq, s_cnt_tie;
    __shared__ int32_t s_tb2, s_above2;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const float* row = logits + (size_t)blockIdx.x * (size_t)n_vocab;
    int2* out = cand_out + (size_t)blockIdx.x * kShortlistK;

    for (int b = tid; b < kShortlistBins; b += 512) hist[b] = 0u;
    if (tid == 0) { s_cnt_hi = 0u; s_cnt_eq = 0u; s_cnt_tie = 0u; }
    __syncthreads();

    for (int i = tid; i < n_vocab; i += 512)
        atomicAdd(&hist[ds_float_ord_key(row[i]) >> 20], 1u);
    __syncthreads();

    uint32_t ws = 0u;
    const int hi_base = 4095 - warp * 256;
#pragma unroll
    for (int j = 0; j < 8; ++j) ws += hist[hi_base - (j * 32 + lane)];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, off);
    if (lane == 0) wsum[warp] = ws;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int tw = 15, tb = 0;
        for (int w = 0; w < 16; ++w) {
            if (acc + wsum[w] >= (uint32_t)kShortlistK) { tw = w; break; }
            acc += wsum[w];
        }
        const int b_hi = 4095 - tw * 256;
        for (int b = b_hi; b >= b_hi - 255; --b) {
            if (acc + hist[b] >= (uint32_t)kShortlistK) { tb = b; break; }
            acc += hist[b];
        }
        s_tb = tb; s_above = (int32_t)acc; s_need = kShortlistK - (int32_t)acc;
    }
    __syncthreads();

    const uint32_t tb = (uint32_t)s_tb;
    const int32_t above = s_above, need = s_need;
    const bool exact_eq = hist[tb] <= (uint32_t)need;
    for (int i = tid; i < n_vocab; i += 512) {
        const float v = row[i];
        const uint32_t bin = ds_float_ord_key(v) >> 20;
        if (bin > tb) {
            const uint32_t slot = atomicAdd(&s_cnt_hi, 1u);
            if (slot < (uint32_t)above) out[slot] = make_int2(i, __float_as_int(v));
        } else if (exact_eq && bin == tb) {
            const uint32_t slot = atomicAdd(&s_cnt_eq, 1u);
            if (slot < (uint32_t)need) out[above + slot] = make_int2(i, __float_as_int(v));
        }
    }
    if (exact_eq) return;

    // Boundary bin overflow: second 12-bit pass on bits [19:8] (top 24 bits of IEEE float order).
    __syncthreads();
    for (int b = tid; b < kShortlistBins; b += 512) hist[b] = 0u;
    __syncthreads();
    for (int i = tid; i < n_vocab; i += 512) {
        const uint32_t key = ds_float_ord_key(row[i]);
        if ((key >> 20) == tb) atomicAdd(&hist[(key >> 8) & 0xfffu], 1u);
    }
    __syncthreads();

    ws = 0u;
#pragma unroll
    for (int j = 0; j < 8; ++j) ws += hist[hi_base - (j * 32 + lane)];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, off);
    if (lane == 0) wsum[warp] = ws;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        int tw = 15, tb2 = 0;
        for (int w = 0; w < 16; ++w) {
            if (acc + wsum[w] >= (uint32_t)need) { tw = w; break; }
            acc += wsum[w];
        }
        const int b_hi = 4095 - tw * 256;
        for (int b = b_hi; b >= b_hi - 255; --b) {
            if (acc + hist[b] >= (uint32_t)need) { tb2 = b; break; }
            acc += hist[b];
        }
        s_tb2 = tb2; s_above2 = (int32_t)acc;
    }
    __syncthreads();

    const uint32_t tb2 = (uint32_t)s_tb2;
    const int32_t above2 = s_above2, rem = need - above2;
    for (int i = tid; i < n_vocab; i += 512) {
        const float v = row[i];
        const uint32_t key = ds_float_ord_key(v);
        if ((key >> 20) != tb) continue;
        const uint32_t sub = (key >> 8) & 0xfffu;
        if (sub > tb2) {
            const uint32_t slot = atomicAdd(&s_cnt_eq, 1u);
            if (slot < (uint32_t)above2) out[above + slot] = make_int2(i, __float_as_int(v));
        } else if (sub == tb2) {
            const uint32_t slot = atomicAdd(&s_cnt_tie, 1u);
            if (slot < (uint32_t)rem) out[above + above2 + slot] = make_int2(i, __float_as_int(v));
        }
    }
}

// Stage 2 (greedy skeleton): 1 CTA (16 warps x 16 candidates = 256) walks all n Markov steps in-kernel:
//   - Gather w1[cur_tok] into SMEM p[256]
//   - Compute fused sigmoid confidence head dconf[step_i]
//   - Dot w2[cand_id] . p via uint4 (8x BF16) loads and add to base_v
//   - Pick next cur_tok (greedy argmax or, in <true>, exact top_k -> top_p -> min_p -> temp -> FP64 softmax -> Philox).

}  // namespace basalt::models::deepseek41
