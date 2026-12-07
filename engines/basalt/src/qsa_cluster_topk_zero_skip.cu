// Extracted optimization (Phase 8, P8-02): 1M-Context 8-CTA Cluster QSA Top-K SMEM Cap + Bit-Exact Zero-Bin-Skip
// Source path: basalt-repo/src/models/qwen4exp/kernels/qsa_select.cu
// Problem solved:
//   1. At 1M context (max_blocks = 262,145), `block_topk_cluster_kernel` computed `per_cta = 32,769 -> 131 KB SMEM > 99 KB`,
//      silently falling back to the 1-CTA `block_topk_wide_kernel` (128 threads serial scan across all blocks)!
//   2. QSA ReLU scores produce 70-95% exact-zero blocks (`k == 0x80000000u`), all colliding on bin 0x8000 via
//      `__match_any_sync` + SMEM atomicAdd contention on every radix pass.
// Fix (100% bit-exact, REG:62/59 STACK:0 LOCAL:0):
//   1. Cap cluster SMEM key cache at `kClKeysCap = 16384` (64 KB): caches all contexts <= 512K in SMEM and streams
//      512K-1M+ cleanly across 8 cluster CTAs (`CL_N = 8`) using `smem_cap = min(per_cta, kClKeysCap)`.
//   2. Skip bin 0x8000 in radix pass 0 (`k == 0x80000000u`): count locally in `zero_cnt` / warp-reduce `zero_w`
//      and add once per warp instead of contending on SMEM bin 0x8000! Also add `__match_any_sync` warp aggregation
//      + zero-bin-skip to `block_topk_wide_kernel`.
// Effect (RTX 5090 #24 1M nvfp4_rk, isolated BASALT_QSA_TOPK_FAST=1 vs 0, 256/256 bit-exact):
//   - 262K ctx QSA `q+q-idx`: 1.35 ms -> 0.34 ms/window (4.0x faster!)
//   - 262K ctx decode (256 tok): 1,333.4 -> 1,113.5 ms (+19.7% faster decode)
//   - 262K ctx prefill: 30,077 -> 31,689 t/s (+5.4%)
//   - 462.2K live HTTP dual-needle+sum decode: 400.3 -> 484.2 tok/s (+21.0% faster decode, 100% exact recall!)
// Killswitch: BASALT_QSA_TOPK_FAST=0

constexpr int kClKeysCap = 16384;   // 64 KiB max SMEM key cache per cluster CTA (fits 99 KiB sm_120a limit)
constexpr uint32_t kZeroOrderKey = 0x80000000u;

// Pass-0 radix histogram with bit-exact zero-bin-skip (for both 8-CTA cluster and 1-CTA wide kernels):
//   uint32_t zero_cnt = 0;
//   for (int64_t b = cta_lo + tid; b < cta_hi; b += CL_TPB) {
//       const uint32_t k = order_key(scores[b]);
//       if (cached) keys[idx] = k;
//       if (k == kZeroOrderKey) { ++zero_cnt; continue; }
//       const uint32_t bin = k >> 20;
//       const unsigned m = __match_any_sync(__activemask(), bin);
//       if (lane == (__ffs(m) - 1)) atomicAdd(&hist[bin], __popc(m));
//   }
//   #pragma unroll
//   for (int o = 16; o > 0; o >>= 1) zero_cnt += __shfl_xor_sync(0xffffffffu, zero_cnt, o);
//   if (lane == 0 && zero_cnt) atomicAdd(&hist[kZeroOrderKey >> 20], zero_cnt);
