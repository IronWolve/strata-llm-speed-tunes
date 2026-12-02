# Inkling-2-Mini — Coding-Agent Porting Brief

Copy-paste into a coding agent working on a Strata / CUDA `sm_120a` Inkling-2-Mini build:

```text
Optimize the CUDA sm_120a backend for Inkling-2-Mini (24 layers, 3x looped core = 48 visits,
128x8 MoE, 20 SWA-1024 + 4 Global attention layers) on RTX 5090 (32 GiB, CUDA 13.5):

1. Attention verify & prefill:
   - Use double-buffered cp.async FP8/K8V8/K8V4 tiled GQA-3 tree-verify (M=1..8, 42 global splits,
     0 spills, ~1.55 TB/s) and BM=64/BN=64 GQA-3 FlashAttention prefill across FP16/FP8/K8V8/K8V4.
   - Reserve global KV once upfront to min(max_ctx, prompt_len + reserve) before cold prefill.
2. MoE, dense FP8, warp binning & WDDM flush:
   - Add mma.m16n8k16 SF4/MX8 MoE decode with warp-level expert dedup and parallel 9-warp down-proj.
   - Replace multi-warp atomic/radix MoE token binning with 1-warp __match_any_sync grouping
     (k_ink_moe_bin_warp, 0 __syncthreads, 0 global atomics; TensorFold cbbdae648/#5912).
   - Upgrade sm_120a MoE prefill tile schedule to TR={16 (M<=192), 32 (193..512), 64 (513..1023),
     128 (M>=1024 persistent K256 SF4 via k_quant_act_fp4_row + k_moe_sf4_tc_tr128_q, killswitch
     STRATA_INK_SM120_PFQ=0, bypassed in exact mode)}.
   - Create main runtime stream at cudaDeviceGetStreamPriorityRange greatest priority
     (killswitch STRATA_INK_STREAM_PRIO=0) and call same-thread cudaStreamQuery(main_stream)
     immediately after cudaGraphLaunch to flush the Windows WDDM command queue.
   - Pack all 177 dense projections into 8-way row-scaled FP8; use 16-CTA cluster BF16 router +
     loop controllers emitting out_f16; fuse logit_softcap into unembed; swap bank pointers.
3. 5-Layer SWA-2048 DFlash 2 drafter, consensus suffix & multi-turn cache:
   - Support 5L SWA-2048 block-8 drafter (40.3 MiB flat KV) with dynamic 49K shortlist,
     prefix-causal {2,4,8} width scheduler, TF5 continuation-consensus SuffixDrafter, and
     1-launch GPU full-vocab rejection (top_k=0).
   - Live-partition early exit on short-context draft attention (read d_apos on-device so CUDA
     graph shape stays invariant; skip out-of-range chunks in k_df2_attn_part_tc & merge).
   - Do NOT invalidate sample_lookahead_ready_ on incremental shortlist appends (only on reset==true).
   - Record sample.copied immediately after host_result D2H ahead of commit/lookahead tail, and
     skip DFlash2 prefill tap ingest on chunks outside the final + checkpoint 2048 windows.
   - Add dual prompt_ckpt + branched turn_ckpt aligned to end-of-sampling boundaries.
4. VRAM & extended context (512K / 1M):
   - Trim unused embedded drafter weights (357 MiB) when using an external drafter or draft off.
   - Use Hybrid SWA-K8V8 + Global-K8V4 when --kv k8v4 is set (multi-clip L2-MSE scale search).
   - Add opt-in --kv-last-loop (shared core loop KV, preserving 48 ShortConv4 states) for 512K/1M.
   - Lazy-load the 23-layer CUDA BF16 vision encoder on first image (0 idle VRAM on text).
5. Verification & Guardrails:
   - Gate every kernel on cuobjdump LOCAL:0 (0 spills), standalone CUDA unit tests, and full-vocab
     KL vs FP16 KV + BF16 dense ground truth.
   - Do NOT enable LoopCD, STRATA_SPEC_COUPLED=1, or SWA L2::evict_first.
```
