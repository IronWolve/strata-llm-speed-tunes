// Extracted optimization (Phase 11D-1): DS4.1 SM120 Native MXFP4 Tensor-Core Sparse Indexer (basalt#1800)
// Source paths:
//   - basalt-repo/src/models/deepseek41/kernels/attn_index.cu (mma16864_mxfp4 + 2-stage cp.async index_score_tc_kernel)
//   - basalt-repo/src/models/deepseek41/kernels/mqa_tc_helpers.cuh & attn_mqa.cu (split-K FP16 TC sparse MQA, d3b5198ac)
//   - basalt-repo/src/core/expert_tier.cpp (zero-slot-loss 2-bank fetch_scratch + kBusShareMax=0.85, 5e3506f9e)
// Effect (RTX 5090 sm_120a, #15 DeepSeek-V4.1-Flash, LOCAL:0):
//   - Replaces FP16-dequantized sparse indexer scoring with native Blackwell mma.sync.aligned.kind::mxf4.block_scale.m16n8k64.ue8m0,
//     processing 64 E2M1 elements per instruction with hardware ue8m0 block scaling and 2-stage cp.async double buffering.
//   - Standalone parity (ds41_attn_index_parity): [fp8] Full/L1/L2 top-k overlap = 1.0000 (0 far-misses!),
//     Full T=1 n=98,304 in 78.30 us (234.3 GB/s), L2 T=2 in 52.21 us; ds41_prefill_index_parity PASS (0/24,576 diff).
//   - Paired with Split-K FP16 TC sparse decode MQA (ds41_attn_mqa_parity PASS: T=4 fp8/fp4 14.77 us, rms_rel 3.16e-4)
//     and zero-slot-loss 2-bank fetch_scratch (2-way overlapped PCIe H2D fetch without shrinking VRAM expert residency).

#include <cstdint>

namespace basalt::ds41_sm120 {

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ void mma16864_mxfp4(float (&d)[4], const uint32_t (&a)[4],
                                               uint32_t b0, uint32_t b1,
                                               uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
#endif

// Inner loop structure (index_score_tc_kernel, kTcRows=64, 2-stage cp.async SMEM ring Bs[2]):
//   - Pre-loads query heads into registers (a0, a1) with ue8m0 scale factors (sfa0, sfa1).
//   - Walks candidate compressed KV rows in 64-row double-buffered cp.async tiles:
//       for n in 0..3:
//         sfb = br[16];  // packed 2x2 ue8m0 scales for K=[0..63] and K=[64..127]
//         mma16864_mxfp4(acc[n], a0, br[tig],   br[4+tig],  sfa0, sfb & 0xffffu);
//         mma16864_mxfp4(acc[n], a1, br[8+tig], br[12+tig], sfa1, sfb >> 16);
//   - Applies ReLU-weighted head reduction: fmaxf(acc[n][0], 0.f) * w0 + fmaxf(acc[n][2], 0.f) * w1
//     across 8-lane warp shuffles (xor 16, 8, 4) + two-half SMEM combine -> writes final candidate scores.

}  // namespace basalt::ds41_sm120
