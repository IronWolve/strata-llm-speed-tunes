// Extracted optimization (Phase 8, P8-01): Blackwell 256-bit Streaming Weight Loads + XOR-Swizzled W8A8 LM-Head PDL
// Source paths:
//   - basalt-repo/include/basalt/kernels/ld256.cuh (SM100+/SM120a 256-bit evict_first & L2::256B cp.async)
//   - basalt-repo/src/prefill/i8_gemm.cu (gemv_kernel_fast2048<T>, 62-64 regs, LOCAL:0)
//   - basalt-repo/src/models/qwen4exp/kernels/dense_w8a8.cu (pdl_launch_dependents in w8a8_quantize_kernel)
//   - basalt-repo/src/models/qwen4exp/decode/verify/record_head.cpp (skip wasted q8_1 quant + PdlScope around w8a8 head)
// Effect (RTX 5090 sm_120a, isolated 4-arm A/B on #22, 100% bit-exact):
//   - BASALT_LD256_HEAD=1 (SK=0): +3.1% mean across conv/struct/prose (688.3 -> 709.3 t/s)
//   - Guardrail G8-01: BASALT_LD256_SK=1 on dense_sk_kernel regressed -2.4% when paired with HEAD=1 (kept opt-in 0).
//   - Guardrail G6-06: ld.global.nc.L1::evict_first.L2::evict_first.v8.b32 is ONLY valid on immutable weights,
//     NEVER on live producer outputs read after pdl_wait(); on SM120a, .L2::evict_first requires 256-bit .v8.b32/.v4.b64.
// Killswitch: BASALT_LD256_HEAD=0

#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels {

struct __align__(32) u32x8 {
    uint4 lo;
    uint4 hi;
};

__device__ __forceinline__ u32x8 ld_evf_u8(const void* ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    u32x8 v;
    asm volatile(
        "ld.global.nc.L1::evict_first.L2::evict_first.v8.b32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(v.lo.x), "=r"(v.lo.y), "=r"(v.lo.z), "=r"(v.lo.w),
          "=r"(v.hi.x), "=r"(v.hi.y), "=r"(v.hi.z), "=r"(v.hi.w)
        : "l"(ptr));
    return v;
#else
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    u32x8 v;
    v.lo = __ldg(p);
    v.hi = __ldg(p + 1);
    return v;
#endif
}

// gemv_kernel_fast2048<T> (K=2048, 8 warps = 8 rows/CTA, 32 lanes x 64 int8 = 2048):
//   1. Preload first 256-bit weight slice (32 int8 per lane) via ld_evf_u8 BEFORE pdl_wait().
//   2. After pdl_wait() (triggered by w8a8_quantize_kernel's pdl_launch_dependents()), stage act[T][2048]
//      ONCE per CTA into bank-conflict-free XOR-swizzled SMEM: slot = j ^ ((j >> 3) & 1).
//   3. Accumulate first half via __dp4a, stream second 32 int8 via ld_evf_u8, accumulate & warp-reduce.
//   4. 62-64 regs, 3-17 KB SMEM, LOCAL:0, 100% bit-exact with reference W8A8 GEMV.

}  // namespace basalt::kernels
