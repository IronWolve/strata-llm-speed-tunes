// Extracted optimization (Phase 11, T01): NVFP4 MoE GateUpSmall512 + L2::evict_first on Streaming Expert Weights
// Source paths:
//   - basalt-repo/src/kernels/cuda/expert_tma.cuh (TmaCfg<..., EVF_> + cp_async16_evf)
//   - basalt-repo/src/kernels/cuda/moe_tile.cu (GateUpSmall512, DownEvf, GateUpMid, GateUp, DownWide)
// Effect (RTX 5090 sm_120a, 10,240/10,240 NVFP4 MoE experts on #24 1M nvfp4_rk, 100% bit-exact moe_ffn_parity):
//   - GateUpSmall512 (KS=512, NS=2, 1 CTA/SM): streams 2x wider 288-byte weight pieces with half the mbarrier roundtrips (+0.6-0.9% alone).
//   - cp_async16_evf (cp.async.cg.shared.global.L2::cache_hint with createpolicy.fractional.L2::evict_first.b64) applied ONLY to
//     streaming MoE expert weights (NOT activations!): prevents 10,240 cold MoE experts from evicting hot dense/KV/DFlash2 lines
//     from RTX 5090's 96 MiB L2 cache.
//   - Preserves 3 CTAs/SM occupancy on DownEvf (KS=256, NS=2, EVF_=true) -- critical!
//   - Isolated ABBA on #24 solo: struct 1,294.8 -> 1,319.0 (+1.87%), conv 611.0 -> 614.8, prose 478.8 -> 480.4;
//     stacked with T02 + T07 on fresh idle GPU: 1,336.1 struct (pk 1,337.4), 628.1 conv (pk 631.3), 490.0 prose (pk 494.8).
// Guardrails (G11-01):
//   - NEVER use DownBulk4 (2 CTAs/SM) or Down512 (1 CTA/SM) -- both regressed in 6-leg ABBA vs 3-CTA/SM DownEvf!
//   - NEVER apply L2::evict_first to shared activations (x / h) or hot dense/KV buffers -- weights ONLY.
//   - NEVER use GateUpBulkK4 (breaks 1-ULP batch invariance) or GateUpBulk1/2 (drops to 2 warps/SM).
// Killswitch: BASALT_MOE_KS512=0

#pragma once
#include <cstdint>

namespace basalt::kernels::xt {

template<int K, int CW_, int TT_, int NS_, bool F32_ = false, int KS_ = 256, int PW_ = 1, bool EVF_ = false>
struct TmaCfg {
    static constexpr int CW = CW_, TT = TT_, NS = NS_, ROWS = 16 * CW_, PW = PW_, NT = 32 * (CW_ + PW_);
    static constexpr bool F32 = F32_, EVF = EVF_;
    static constexpr int KS = KS_, RS = KS_ / 64 * 36;  // KS=512 -> 288 B row piece (2x wider than KS=256's 144 B)
    static constexpr int ROWB = K / 64 * 36;
    static constexpr int KC = K / KS_;                  // K=2048, KS=512 -> 4 stages instead of 8 (half mbarrier syncs)
};

namespace tma {

__device__ __forceinline__ uint64_t evict_first_policy() {
    uint64_t pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return pol;
}

// Streaming weight copy ONLY: evicts cold MoE expert weights first from L2 while leaving activations on normal L2 policy.
// Explicit volatile cvta prevents ptxas 13.x Blackwell UR folding into LDGSTS desc[UR] (TensorFold 4cec39c18, Phase 16 G16-02).
__device__ __forceinline__ void cp_async16_evf(void* dst, const void* src, uint64_t pol) {
    uint64_t d64;
    asm volatile("cvta.to.shared.u64 %0, %1;\n" : "=l"(d64) : "l"(dst));
    const uint32_t s = static_cast<uint32_t>(d64);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"(s), "l"(src), "l"(pol) : "memory");
#else
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(src) : "memory");
#endif
}

}  // namespace tma

// Verified tile schedule in moe_tile.cu (kHidden=2048, kFf=512, LOCAL:0):
//   using GateUpSmall512 = TmaCfg<2048, 4,  8, 2, true,  512, 4, /*EVF_=*/true>;  // 1 CTA/SM, 288 B pieces, 4 stages
//   using GateUpMid      = TmaCfg<2048, 4, 16, 2, false, 512, 1, /*EVF_=*/true>;  // 256..1024 pairs
//   using GateUp         = TmaCfg<2048, 8, 16, 3, false, 256, 1, /*EVF_=*/true>;  // >1024 pairs
//   using DownEvf        = TmaCfg< 512, 4,  8, 2, false, 256, 4, /*EVF_=*/true>;  // Preserves 3 CTAs/SM!
//   using DownWide       = TmaCfg< 512, 8, 16, 2, false, 256, 1, /*EVF_=*/true>;  // >=1024 pairs

}  // namespace basalt::kernels::xt
