# Project Maya (`GLM-5.3-Flash`) — Coding-Agent Porting Brief

```text
Optimize Project Maya (GLM-5.3-Flash 321B-A18B, 94.7 GB, 34L KDA + 11L NoPE-MLA, 42x288 MoE)
for single RTX 5090 (32 GiB, sm_120a) + 1-socket Ryzen 9 9950X3D (64 GiB DDR5) + NVMe on Windows:

1. Zen 5 AVX-512 & Windows CPU pool:
   - Wire iqv_z512_rows (VBMI+BITALG+VNNI for IQ2_XXS/IQ2_S/IQ3_XXS/IQ4_XS) into both pick_rows
     and pick_rows1 with 306-vector ggml startup parity check and MSVC __cpuidex/_xgetbv detection.
   - Guard GCC inline-asm barriers in exl3_cpu.cpp with #if defined(__GNUC__) || defined(__clang__).
   - Implement Windows GetLogicalProcessorInformationEx CCD0 (96 MiB L3) physical-core pinning
     (MAYA_GLM_CPU_PIN=1, Basalt PR #584 SetThreadGroupAffinity), use std::memory_order_seq_cst
     on Workers::run gen_ store before sleeping_ load, and overlap NVMe chunk reads with
     fast_cpu_experts on cpu_pool.
   - Include Windows 11 SystemFileCacheInformation (MmSystemCacheWs, B1) in RAM budget accounting
     and support \\?\ extended-length UTF-8 paths + TF5 continuation-consensus SuffixDrafter +
     Basalt PR #929 all-VRAM prior gated on off_card_share=1.0 default + PR #1082 raw image
     SHA-256 vision cache before PIL normalize.
2. DFlash 2 v2 fused verify window (1-socket 64 GB safe):
   - Wire F->disk_skip_from, F->disk_skip_w, and layer-gated F->miss_w into glm_window.cu
     gf::moe_route(...) calls (never hardcode 8, 0.0f, 0.0f).
   - Keep kWinScratch = 32 (eliminates 45-layer clash redos) and gate batch_fetch/route_fused
     host-table paths on F->ram_resident so 94.7 GB models run safely with RAM_RESIDENT=0.
   - Enable fused DFlash2 kernels + 3-segment CUDA graphs, fused KDA/DSA window prep,
     SPLIT_SHARED=1 (guarded by cudaStreamIsCapturing), MV_BF16_W1=1, and wait-free BatchSlot.
   - Configure 1-socket 32GB+64GB defaults: DFLASH_GPU_STAGE=0, WIN_LANES=0, WIN_CPU_MERGE=1,
     WIN_ALLCPU_MAX_T=16, PROMOTE_MIN=1 (--kv-streaming off for 1.05 GiB all-GPU INT8 MLA).
3. Prompt cache & prefill (V02, TF4):
   - Replace std::ifstream 4 KiB reads in slot_load_prefix with 4 MiB buffered FILE* into a
     16 MiB cudaHostAlloc pinned staging buffer + MAYA_GLM_PROMPT_CACHE_SECOND_SIGHT=1.
   - Default MAYA_GLM_CKPT_EVERY=32768 and MAYA_GLM_PREFILL_MIN=96 (48 on Exact); accumulate
     S->ct_disk_ms around host landing-slot spins.
4. Dec 5 Wave 1-3 Safety & Kernels (a25df6c):
   - CRITICAL (PR #1545): Wrap hc3_rows_kernel/hc3_kernel/hc2_kernel in cudaLaunchCooperativeKernel
     with barrier-free hc_kernel fallback to fix 100%-GPU spin-barrier deadlocks under DFlash2.
   - Add Win11 pin-cap margin max(1.5 GB, 3%) + post-refusal cudaMalloc step-down (c19311d5),
     single-pass 12-bit 4096-bin shared-histogram DSA top-k (tessera 0fa6f99), warp-ballot top-16
     DFlash2 + dflash.logit_scale/transposed codebook compat, lift V100-only gate in glm_window.cu,
     shared CUDA runtime, and opt-in MAYA_GLM_ROLE_STOP=1 (99285227) + MAYA_GLM_REPLY_REUSE=1 (#1526).
5. Phases 13-16 Sync (fde35bb / 4dcfdfbdb12a, 3,437 kernels LOCAL:0):
   - Port #1547 Win11 single-GPU glm_set_device() skip (202 call sites; +27.3% cold math, +9.1% coding), FP64
     inv_freq + 2pi wrap in glm_dflash.cu, opt-in #1166 MAYA_GLM_LOOKUP=1/2, PR #1148 MAYA_GLM_POOL_FILL=1,
     PR #1719 AVX-512 _mm512_dpbusd_epi32 iq1v_rows + ik_llama #3155 shift-mask IQ1_S/IQ2_S/IQ3_S.
   - Port PR #1717 Win11 WDDM small-H2D write_ints512_kernel (__grid_constant__) in glm_prefill.cu + DS4 IOCP,
     exllamav3 #764 default exclude prefill from GLM-5.3 decode expert hotness, PR #1720 ds4_iq.cuh struct-padding
     fix, PR #1715 compact SuffixDrafter, PR #1716 size-classed ds4_store + DS4_STORE_PIN=1, and MAYA_GLM_NO_MTP guard.
6. Guardrails:
   - Verify cuobjdump LOCAL:0; NEVER port 117.7 KB dynamic smem moe_gate_up_kernel (sm_120a max
     is 99 KB), MAYA_GLM_DECODE_CHUNK=4096, or MAYA_GLM_RAM_RESIDENT=1 on 64 GB RAM.
   - NEVER call cudaStreamQuery(F->cs) from Maya's concurrent fast_service background thread on
     Windows CUDA WDDM: cross-thread CUcontext lock contention cuts coding decode -38.1%
     (41.92 -> 25.95 tok/s) and warmup -60.8%. Keep WDDM flush strictly same-thread.
```
