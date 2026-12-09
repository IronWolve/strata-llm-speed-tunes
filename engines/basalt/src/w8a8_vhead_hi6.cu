// Extracted optimization (Phase 9, P9-02): Certified hi6 Two-Stage Screened W8A8 LM Head (SM120a)
// Upstream inspiration: kindlingai/tessera v0.6.5 screened vocab head + Basalt W8A8 LD256 PDL head
// Source paths:
//   - basalt-repo/include/basalt/models/qwen4exp/kernels/dense_tc.hpp
//   - basalt-repo/src/models/qwen4exp/kernels/dense_w8a8.cu (w8a8_vproxy_pack_kernel, w8a8_vhead_screen_kernel, w8a8_vhead_exact_kernel)
//   - basalt-repo/src/models/qwen4exp/decode/native_head.{hpp,cpp} (one-time startup pack of 365.6 MiB hi6 proxy; keeps head_->i8() intact for dflash2/mtp)
//   - basalt-repo/src/models/qwen4exp/decode/verify/{lifecycle,record_head,sampling}.cpp
// Effect (RTX 5090 sm_120a, isolated mirrored ABBA on #22 & live HTTP on #24, 100.000% bit-exact ON vs OFF):
//   - Cuts W8A8 LM-head weight traffic from 2048 B/row (508.6 MiB) -> 1536 B/row (75%, 365.6 MiB) during screening:
//       1024 B nibbles (bits 2..5) via 256-bit ld_evf_u8 + 512 B top-2-bit (bits 6..7) via 128-bit ld_evf_u4 (.nc)
//       + float2 {w_scale, err_l2 = ||lo2 - 1.5||_2} (1.99 MiB)
//   - #22 isolated ABBA (STREAK=0, identical acc & dl): struct 1,139.2 -> 1,175.5 (+3.18%), conv 479.8 -> 486.3 (+1.35%), prose 443.2 -> 448.2 (+1.14%); GPU head 0.34 -> 0.30 ms/win (-11.8%).
//   - #24 1M nvfp4_rk live HTTP: PARITY +1.24% (954.2->966.0), DiffMirror +1.55% (1,115.8->1,133.1), JsonCopy +0.86%, sampled_k20 +0.63%, 98.6K gen 586.0 (+12.7%), 462.2K gen 529.1 (+31.2% vs pre-P8!).
//   - Zero spills (REG:36/79/74, STACK:0, LOCAL:0), 100.000% bit-exact SHA parity across greedy_k1, sampled_k20, sampled_k0 (exact fallback), PARITY, DiffMirror, JsonCopy.
// Guardrails:
//   - G9-01: NEVER use int4_g32 (98-100% survivors) or hi5 (41-99.7% survivors) for top_k=20 sampling on Qwen4 head_i8;
//     hi6 with min(L1, L2) certified bounds (1.001x + 32) stays tight and exact. Keep head_->i8() untouched (dflash2 reads it).
//   - G9-02: Use ld_evf_u4 (ld.global.nc.L1::no_allocate.v4.u32), NOT __ldcs, for 128-bit top loads on sm_120a
//     (and never apply .L2::evict_first to .v4.b32 -- ptxas requires .v8.b32/.v4.b64).
//   - G6-06: Plain loads on live act/a_scale ONLY AFTER pdl_wait(); only immutable weights preloaded before pdl_wait().
// Killswitch: BASALT_I8_VHEAD=0

#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

namespace basalt::kernels {

constexpr int kVWarps = 8;
constexpr int kVHist = 1024;
constexpr float kVBin = 8.0f;
constexpr int kVListCap = 1024;
constexpr int kW8a8VheadKeepMax = 64;
constexpr size_t kVProxyRowBytes = 1536;  // K=2048: 1024 B nibbles (bits 2..5) + 512 B top (bits 6..7)

struct I8VScratch {
    unsigned hist[8][kVHist];
    float thr[8];
    unsigned done;
};

struct __align__(32) u32x8 { uint4 lo; uint4 hi; };

__device__ __forceinline__ u32x8 ld_evf_u8(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    u32x8 v;
    asm volatile(
        "ld.global.nc.L1::evict_first.L2::evict_first.v8.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr));
    return v;
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    return {__ldg(p), __ldg(p + 1)};
#endif
}

__device__ __forceinline__ uint4 ld_evf_u4(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
#else
    return __ldg(reinterpret_cast<const uint4*>(ptr));
#endif
}

__device__ __forceinline__ float w8a8_i8_value(int acc, float sa, float sw) {
    return __fmul_rn(__fmul_rn((float)acc, sa), sw);  // Bit-identical to w8a8_head
}

// One-time startup pack (36 regs, LOCAL:0): splits int8 weights biased by ^0x80 into:
//   - nib0/nib1 (bits 2..5, 4 bits/weight -> 1024 B/row)
//   - top       (bits 6..7, 2 bits/weight ->  512 B/row)
//   - err_l2    = sqrt(sum((lo2 - 1.5)^2)) stored alongside w_scale in float2 meta[row].
__device__ __forceinline__ void pack_half16(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                                            uint32_t& nib0, uint32_t& nib1, uint32_t& top, float& sq) {
    const uint32_t u0 = w0 ^ 0x80808080u, u1 = w1 ^ 0x80808080u;
    const uint32_t u2 = w2 ^ 0x80808080u, u3 = w3 ^ 0x80808080u;
    nib0 = ((u0 >> 2) & 0x0f0f0f0fu) | (((u1 >> 2) & 0x0f0f0f0fu) << 4);
    nib1 = ((u2 >> 2) & 0x0f0f0f0fu) | (((u3 >> 2) & 0x0f0f0f0fu) << 4);
    top  = ((u0 >> 6) & 0x03030303u) | (((u1 >> 6) & 0x03030303u) << 2) |
           (((u2 >> 6) & 0x03030303u) << 4) | (((u3 >> 6) & 0x03030303u) << 6);
    const uint32_t us[4] = {u0, u1, u2, u3};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const float e = (float)((us[i] >> (8 * b)) & 3u) - 1.5f;
            sq += e * e;
        }
    }
}

// Hoisted hi6 unpack: runs ONCE per 32-weight slice and is reused across all NC columns (8x fewer ops).
__device__ __forceinline__ void unpack_hi6_16(uint32_t nib0, uint32_t nib1, uint32_t top,
                                              int& h0, int& h1, int& h2, int& h3) {
    h0 = (int)((nib0 & 0x0f0f0f0fu) | ((top << 4) & 0x30303030u));
    h1 = (int)(((nib0 >> 4) & 0x0f0f0f0fu) | ((top << 2) & 0x30303030u));
    h2 = (int)((nib1 & 0x0f0f0f0fu) | (top & 0x30303030u));
    h3 = (int)(((nib1 >> 4) & 0x0f0f0f0fu) | ((top >> 2) & 0x30303030u));
}

// Certified interval arithmetic in Pass 1 (w8a8_vhead_screen_kernel<NC>, REG:79, LOCAL:0):
//   w_i = 4 * hi6_i + lo2_i - 128  where  lo2_i in {0,1,2,3}, so (lo2_i - 1.5) in {-1.5, -0.5, +0.5, +1.5}.
//   Exact integer dot: w . x = (4*u - 128*sum(x)) + 1.5*sum(x) + sum((lo2_i - 1.5) * x_i).
//   Sound half-width:  hw = min(1.5 * sum(|x_i|), err_l2 * ||x||_2), inflated by fmaf(hw, 1.001f, 32.0f) for FP32 safety.
//   Lower bound lo_b = (center - hw_safe) * scale populates a 1024-bin histogram (resolution 0.125 logit).
//   Upper bound hi_b = (center + hw_safe) * scale is written to y[col, row].
//   Last CTA finds the exact keep-th (e.g., top_k=20 or greedy=1) lower-bound threshold thr[col].
//
// Pass 2 (w8a8_vhead_exact_kernel<NC>, REG:74, LOCAL:0):
//   - When keep == 0 (e.g. top_k=0/all-vocab needed), bypasses Pass 1 and runs full exact LD256 W8A8 GEMV.
//   - Otherwise scans y[col, row] >= thr[col] (with NaN always surviving), builds per-CTA survivor list (row | col_mask<<16).
//   - Returns immediately WITHOUT staging s_act if a CTA has 0 survivors.
//   - For surviving rows, loads full int8 row via ld_evf_u8 and rescores ONLY the columns with bit (m >> t) & 1 set
//     using exact __dp4a + w8a8_i8_value(acc, sa, ws) -- bit-identical to full w8a8_head.
//
// Phase 11 (T07 Part A) Upgrades: Exact-Seed-1 + Certified min_p (BASALT_I8_VHEAD=1, 100.000% bit-exact):
//   - Exact-Seed-1: Each CTA tracks the highest hi6 lower-bound row via atomicMax on vs->seed_best[c] = (ord << 32) | row.
//     The last CTA evaluates the exact int8 __dp4a dot product of that single seed_row using s_act already in SMEM and sets
//     hist_thr = fmaxf(hist_thr, exact_val), collapsing the 0.125-logit histogram quantization slack on greedy (k=1) and min_p.
//   - Certified min_p (top_p >= 1.0 && min_p > 0, no grammar mask): Encodes keep = 64 + ceil(-log(min_p) * 16) in 65..255
//     so Pass 1 computes exact_max via Exact-Seed-1 and sets thr = exact_max - (keep - 64) * 0.0625f, screening out >99% of
//     vocab rows while guaranteeing every token with p >= min_p * p_max survives bit-identically (5/5 HTTP SHA parity!).
//   - Phase 11 RTX 5090 #24 ABA (VHEAD=1 vs 0): struct 1,319.0 -> 1,335.9 (+1.28%, pk 1,337.4), conv 625.8 -> 628.9 (+0.50%),
//     prose 485.7 -> 490.3 (+0.95%), DiffMirror 1,249.5 -> 1,273.4 (+1.91%), JsonCopy 1,173.3 -> 1,196.1 (+1.94%).
//
// CUDA Graph Replay Note (head_exact_again() for grammar resample_row / logprobs / copy_logits):
//   - Because w8a8_quantize() runs inside captured CUDA graphs exec_[1..8], host-side Plane::ncols stays at the last
//     *captured* width (e.g., 8) when a shorter window (T=2/4/5/6) replays. In head_exact_again(), always call
//     w8a8_quantize(head_mixed_, xq_, n_embd, last_t_, cs_) before w8a8_head(...) (~3 us) so both the GPU int8 plane
//     and host metadata match last_t_ unconditionally.

}  // namespace basalt::kernels
