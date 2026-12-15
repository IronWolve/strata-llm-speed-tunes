# Qwen4-35B-A3B NVFP4 (`strata-q4-lite.exe`) — Coding-Agent Porting Brief

```text
Optimize Strata's Qwen4-35B-A3B NVFP4 CUDA backend (-DSTRATA_GEOMETRY=q4_lite, 40L = 10x [3 GDN + 1 QSA],
256x8 MoE all-GPU NVFP4, 19.1 GiB FP8 PLE direct NVMe, GQA-8 DFlash2) on RTX 5090 (sm_120a, 32 GiB, Win11):

1. Critical DFlash2 & Prefill Fixes (402.5 -> 695.0 tok/s decode, 6.54K -> 17.02K W4A4 prefill):
   - Block-input tap fix (Strata bd90b8c52 + Basalt 891bfb62): tap post-HC-mix block input instead of
     layer-output stream mean in BOTH verify.cpp decode AND BOTH prefill.cpp paths (gate to q4_lite).
   - Causal block attention in dflash2.cu attn_part_tc_kernel (PR #7810, is_causal=true, +21.5% on 5090).
   - 106K subset draft head (--mtp-draft-vocab draft_vocab.bin, remove STRATA_DF2_HEAD=native): cuts
     draft-head GEMV rows 248,320 -> 106,299 (-57.2%, bitwise-identical greedy output).
   - Fix 16-head QSA OOB in prefill/kernels.cu (PR #7835: replace hardcoded 24*256 with dynamic head count).
   - Pass explicit --prefill 8192 --no-prefill-borrow (4096 on Vision/Looped) + --conversation-cache-mib 8192
     to stop false expert borrowing (357 GB/session SSD thrash) without triggering --prefill auto's 2048 trap.

2. BasinKV Rotated INT8 Discovery (512K #30/#31: 350.6 -> 720.2-754.5 tok/s; 1M #32: 397.1 -> 755.2 tok/s!):
   - Qwen4 applies attn_k_norm to K, leaving V unnormalized (6.1x channel-crest outliers). 4-bit V (k8v4/q4_0)
     collapses 18-turn coding 83.3% -> 33.3% and cuts DFlash2 acc 82.4% -> 69.0%.
   - Always use rotated INT8 KV (STRATA_KV_ROT=1, --kv int8) with --kv-resident 131072 on 512K/1M,
     plus STRATA_KV_PREFETCH=1 and STRATA_BATCH_QSA_STREAM_OPT=1.

3. Wave 3 Blackwell sm_120a Kernels & Memory-Safety Hardening (695.0 -> 730.7-755.2 tok/s):
   - Fix native STRATA_LFUSE=1 for T=1..8 (no dead STRATA_MMVF_ROWS gate); add sort-once PER=8 redux.sync
     router + fused route_and_plan_256x8 (kills 1/64-rate FP64 exp((double)) on RTX 5090).
   - Add HC-down RPW=1 (T=1, +3%) / RPW=2 (T=8 Q8, -1.55 ms/step), split gr_finalize_lo_kernel (#7834),
     and block-per-row prefill HC write+norm (TensorFold 889b58843).
   - Add QSA BC=32 decode chunks (Strata-DS b63b3720), 12-bit 4096-bin shared-histogram top-k (tessera 0fa6f99),
     SM-scaled 4*sm_count kv_stream.cu UVA copy (BasinKV 1c80405), warp-ballot top-16 DFlash2 selector
     (wavecut cf79f18) + uint4 tap gather (TensorFold abd66432d), STRATA_DF_PLE=1, lock-free/spin PLE IOCP
     reader (basalt cce2964d), inverted AVX PLE dequant guard fix (#7930), and last-layer prefill crop.
   - Apply mandatory P0 safety fixes: DFlash2 defer_rows 2048 ring-wrap overflow, #7929/#7927 stream race,
     TensorFold 9c4a30abc async-park DMA UAF, #7961 MXFP8 HC cache poisoning, Win11 cuMemSetAccess 20x retry,
     and unlock Win11 arch_defaults.cpp parallel stack.

4. Native CUDA Looped Qwen4 T=3 (72 eff. L, 419.4 / 435.6+V tok/s, +18.3 pp LCB v6):
   - Support v4 delta_rms_match / rms_match / sparse-mixer (mixers=4/16) / zero-LoRA loop_adapter.cu on
     core L12..27 with per-pass isolated GDN/QSA states and shared NVFP4 experts.

5. Phases 13-16 Sync (fde35bb / 2890690cb301, 3,491 kernels LOCAL:0):
   - Add runtime cublas_beta_bug_6854729() fallback in prefill/{gemm.cu,gemm_mxfp8.cuh} (G16-02).
   - Port DXGI shared_system WDDM pin ceiling (STRATA_PIN_CEILING), PR #9291 bitplane_gen_ UAF fix, ~ExpertPool()
     deadlock fix, PR #9486 atomic ConversationCache::put, PR #9681 opt-in STRATA_GDN_FUSE_QK=1 (64 regs LOCAL:0,
     +4.9% bit-exact pp), PR #9798 Win32 overlapped whole-layer startup fill, PR #9395 contiguous DFlash2 VRAM arena
     (vram_arena.hpp), PR #9729 <8K sys-prompt checkpoint (root_boundary.hpp), PR #8738 INT8 TC i-quant down kernels,
     and PR #9748 opt-in batched DF2/GDN.
   - Verify cuobjdump LOCAL:0 (0 spills; skip PR #8516 STRATA_SELECT_LONG due to LOCAL:8); keep STRATA_NVFP4_DEC_SM120 /
     STRATA_QSA_VERIFY_SHARE / STRATA_GDN_WY_BF16_TC default 0 (G13-01, -28% on #16); never enable --rope-scaling yarn.
```
