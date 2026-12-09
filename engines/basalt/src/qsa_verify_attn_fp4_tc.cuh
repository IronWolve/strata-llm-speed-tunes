// Extracted optimization (Phase 11, T02 Step 2): Blackwell FP16 Tensor-Core verify_attn<KV_MODE=6> for nvfp4_rk QSA Decode
// Source paths:
//   - basalt-repo/src/models/qwen4exp/kernels/qsa_dec_attn_body.inc (verify_attn<6, ...>, verify_attn_merge, verify_attn_launch)
//   - basalt-repo/tests/models/qwen4exp/kernels/qsa_verify_attn_parity.cpp (8/8 shapes PASS, bitwise row invariance)
// Effect (RTX 5090 sm_120a, #24 Qwen4-35B 1M ALL-VRAM nvfp4_rk, LOCAL:0):
//   - Replaces scalar chunk attention on nvfp4_rk (KV_MODE=6, rotated K/Q + unrotated V) with FP16 Tensor-Core mma.m16n8k16
//     using Blackwell hardware cvt.rn.f16x2.e2m1x2 + cvt.rn.f16x2.e4m3x2 + __hmul2 dequantization.
//   - Because packed NVFP4 KV blocks take half the SMEM of INT8, wide calls (n_rows > 1, e.g. T=2..8 verify windows) run with
//     VSTG_WIDE_FP4 = 2 async stages inside just 35.8 KB SMEM -> 2 CTAs/SM occupancy across all 170 SMs!
//   - Live RTX 5090 #24 deep-context dual-needle+sum recall (100% exact A+B+SUM=True):
//       98,611 tok:  586.0 -> 671.7 tok/s gen (+14.6% vs P9, 34,721 pp, 3.04 s total)
//       462,244 tok: 529.1 -> 598.4 tok/s gen (+13.1% vs P9, +48.3% vs pre-P8 403.4!, 30,232 pp, 15.58 s total)
//   - Standalone parity (qsa_verify_attn_parity): 8/8 shapes PASS, 100% bitwise row invariance across T=1..8,
//     FP32 relative RMS 2.68e-4 .. 4.50e-4.
// Killswitch: BASALT_QSA_FP4_TC=0

#pragma once
#include <cuda_fp16.h>
#include <cstdint>

namespace basalt::qsa_fp4_tc {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
// Blackwell sm_120a native FP4 (E2M1) + micro-scale (E4M3) -> FP16x2 dequantization
__device__ __forceinline__ unsigned qsa_fp4_e4m3x2_h2(unsigned w) {
    unsigned r;
    const unsigned short v = static_cast<unsigned short>(w & 0xffffu);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}

__device__ __forceinline__ unsigned qsa_fp4_e2m1x2_h2(unsigned w) {
    unsigned r;
    const unsigned short tmp = static_cast<unsigned short>(w & 0xffu);
    asm("{\n\t.reg .b8 b0, b1;\n\tmov.b16 {b0, b1}, %1;\n\tcvt.rn.f16x2.e2m1x2 %0, b0;\n}"
        : "=r"(r) : "h"(tmp));
    return r;
}

__device__ __forceinline__ unsigned qsa_h2_mul(unsigned a, unsigned b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const unsigned*>(&r);
}
#endif

// Launch geometry summary (qsa_dec_attn_body.inc):
//   constexpr int VNW_ONE  = 8, VSTG_ONE  = 4;             // n_rows == 1: 8 warps, 4 tiles staged at once
//   constexpr int VRP_WIDE = 2, VNW_WIDE  = 4;             // n_rows >= 2: 2 rows/CTA sharing staged KV tiles
//   constexpr int VSTG_WIDE = 1, VSTG_WIDE_FP4 = 2;        // KV_MODE==6 uses 2 async stages in 35.8 KB -> 2 CTAs/SM!
//
// Merge kernel (verify_attn_merge):
//   - Log2-domain online softmax merge (v_ex2) with PRE=36 register-prefetched partial spans.
//   - Optional fused sigmoid gate + q8_1_store_fm directly into downstream MoE/O-proj quantized input buffer (unrotated V!).

}  // namespace basalt::qsa_fp4_tc
