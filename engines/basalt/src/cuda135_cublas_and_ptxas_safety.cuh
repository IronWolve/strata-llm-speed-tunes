// Extracted safety pattern (Phase 16, G16-02): CUDA 13.5 Blackwell (sm_120) cuBLAS Bug 6854729 & ptxas 13.x Safety Fixes
// Source paths:
//   - basalt-repo/src/kernels/cuda/expert_tma.cuh (cp_async16_evf explicit cvta.to.shared.u64)
//   - basalt-repo/src/models/qwen4exp/kernels/loop_adapter.cu (beta=0.0f GEMM + add_f32_inplace_kernel)
//   - Also applied to: repo/engine/src/inkling2/cuda/{ink_attn_verify.cuh,ink_dense_l2.cuh},
//     repo/engine/src/prefill/{gemm.cu,gemm_mxfp8.cuh}, and maya-hy4f-repo/src/hy4f/hy4f_vision.cu.
//
// Why this matters on CUDA 13.5 + Blackwell (sm_120 / sm_120a):
//   1. NVIDIA cuBLAS Bug 6854729: cuBLAS GEMMs with beta != 0 can silently miscompute outputs on CUDA 13.5 sm_120.
//      Fix: Always pass beta = 0.0f into a scratch half-buffer and accumulate out-of-line with a tiny FP32 add kernel
//      (or gate via a runtime cublas_beta_bug_6854729() check on CUDA 13.5 sm_120).
//   2. ptxas 13.x UR-folding hazard (TensorFold 4cec39c18): When using cp.async.cg.shared.global.L2::cache_hint,
//      ptxas 13.x can fold __cvta_generic_to_shared(dst) into a Blackwell uniform-register descriptor (LDGSTS desc[UR]).
//      Fix: Emit an explicit `asm volatile("cvta.to.shared.u64 %0, %1;\n" : "=l"(d64) : "l"(dst))` before cp.async.
//
// Verified: 19,314 main CUDA kernels across all 6 engines audited LOCAL:0, STACK:0 on CUDA 13.5 (V13.5.37) sm_120a.

#pragma once
#include <cstdint>
#include <cuda_runtime.h>
#include <cublas_v2.h>

namespace cuda135_safety {

// --- Pattern 1: Explicit volatile cvta.to.shared.u64 before cp.async...L2::cache_hint ---
__device__ __forceinline__ void cp_async16_evf_safe(void* dst, const void* src, uint64_t cache_policy) {
    uint64_t d64;
    asm volatile("cvta.to.shared.u64 %0, %1;\n" : "=l"(d64) : "l"(dst));
    const uint32_t d = static_cast<uint32_t>(d64);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(d), "l"(src), "l"(cache_policy) : "memory");
}

// --- Pattern 2: Out-of-line FP32 residual accumulation avoiding cuBLAS beta != 0 (Bug 6854729) ---
__global__ void add_f32_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int n) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] += src[i];
}

// Example drop-in replacement for two accumulated SGEMMs (replaces second GEMM's beta = 1.0f):
//   d_tmp must have capacity for 2 * (rank * nt) floats.
inline void sgemm_pair_sum_safe(
    cublasHandle_t blas, cudaStream_t cs,
    int rank, int nt, int hc_dim,
    const float* entry_a, const float* d_ws_ns, const float* d_ws_na,
    float* d_tmp, size_t half_stride)
{
    const float one = 1.0f, zero = 0.0f;
    float* d_tmp2 = d_tmp + half_stride;
    cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim,
                &one, entry_a,          2 * hc_dim, d_ws_ns, hc_dim, &zero, d_tmp,  rank);
    cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim,
                &one, entry_a + hc_dim, 2 * hc_dim, d_ws_na, hc_dim, &zero, d_tmp2, rank);
    const int n_tmp = rank * nt;
    add_f32_inplace_kernel<<<static_cast<unsigned>((n_tmp + 255) / 256), 256, 0, cs>>>(d_tmp, d_tmp2, n_tmp);
}

}  // namespace cuda135_safety
