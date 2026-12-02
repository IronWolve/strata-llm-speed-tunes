# QFN Engine — Coding-Agent Porting Brief

```text
Optimize Strata's QFN CUDA backend (Signal-2 TQ1_0, ISTA/Swift IQ3_S, Looped Flash-Next T=2/3/4)
for RTX 5090 (sm_120a, 32 GiB VRAM, 64 GiB DDR5, PCIe Gen5 x16, CUDA 13.5):

1. Blackwell sm_120a kernels:
   - Add 4-CTA Thread-Block Cluster DSMEM Gated-DeltaNet (gdn_step_norm_cluster_kernel,
     __cluster_dims__(4,1,1), STRATA_GDN_CLUSTER=1 default on sm_90+) with griddepcontrol.wait
     to scale 36 GDN layers from 48 -> 192 CTAs across 170 SMs.
   - Skip dead 4th 16-bit VRAM load in iq_kernels.cu tq_states4<145> (if constexpr (K != 6)) and
     add PDL triggers across fused_gr.cu, qsa_decode_attn.cu, dense_i8_tc.cu, dflash2.cu,
     native_router.cu, and mode-8 iq_kernels.cu.
   - Compile host control TUs with -DSTRATA_NATIVE_HOST_AVX2=ON and verify cuobjdump LOCAL:0.
2. Bugfixes on hot path:
   - In core/verify.cpp, make verify_timeout (getenv("STRATA_VERIFY_TIMEOUT_S")) `static const`
     so the verify loop doesn't lock Windows CRT env 48-96x per window.
   - In program/generate.cpp, honor explicit --prefill auto:N ceilings < 8192 (down to 256)
     across all 4 clamping sites while preserving bare `auto`'s 8192 ceiling.
3. Serving & profile flags:
   - Use --pcie-frac 1.0 --pcie-mode direct + STRATA_DMA_BATCH=1 + STRATA_QFUSE=1 +
     STRATA_QFUSE_HC=1 + STRATA_DF2_GEMM_TC=1 (explicitly set on IQ3_S profiles too).
   - Use --spec 8 on TQ1_0 Signal-2 and --spec 6 on IQ3_S ISTA/Looped models.
   - Do NOT enable SMEM tq_lut_i8, STRATA_VHEAD_BITPLANE=1, STRATA_ATTN_SELFMERGE=1, or
     STRATA_PROMPT_ATTN_IMMA=1 (all empirically regressed on RTX 5090).
```
