# Basalt `v0.7.3+` (`Qwen4-35B` `#22–#25`, `Swift-Qwen4` `#26–#28`, `Qwen3.8-27B QUASAR`, `Inkling Unbound v3.1 / Cyber v2` & `DeepSeek-V4.1-1214 Uncensored`) — Coding-Agent Porting Brief

```text
Optimize Basalt v0.6.2+ (-DBASALT_MODELS="deepseek41;inkling2;qwen35") on Windows 11 + RTX 5090 (32 GiB)
+ 9950X3D (64 GiB DDR5) across Qwen3.8-27B QUASAR NVFP4 (16.0 GiB + 256K INT8 KV + DFlash2),
Inkling-2-Mini Unbound v3.1 DF2 (16.57 GiB NVFP4 + data/draft-vocab/inkling2-dflash2.txt + spec=12),
Inkling-2-Mini Cyber v2 (16.48 GiB NVFP4, 256K FP8 & 1M Hybrid FP8/NVFP4 KV), and
DeepSeek-V4.1-Flash-1017 (Uncensored UD-IQ2_XXS & 242.1 GiB UD-IQ1_M .basalt):

1. CRITICAL Windows 11 MemAvailable & Standby reclaim fix (B1, +60-82% decode, 0 Turn-2 aborts):
   - In src/platform/memory.cpp, add win_reclaimable_file_cache() calling
     NtQuerySystemInformation(21 /*SystemFileCacheInformation*/) via ntdll.dll and returning
     max(0, current_size - 512 MiB); add it to os_available_memory() (clamped to total RAM).
   - Replace VirtualUnlock in reclaim_view_now() with
     SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1, 0) so scattered
     clean pages in a sparse 242 GiB MapViewOfFile view return to Standby without touching
     VirtualLock or CUDA Host-VMM pinned expert tiers.
   - Register ExpertTier::file_ with ram_guard_reclaim_view() in src/core/expert_tier.cpp.
2. CRITICAL v0.6.2 InklingModel::take_room free-VRAM fast path (+51.0% solo 1M prefill):
   - In src/models/inkling2/model.cpp InklingModel::take_room(), check cudaMemGetInfo(&room0, ...)
     first and return early when room0 >= keep + bytes so wide prompt chunks do NOT unconditionally
     demote 1,136 MiB (266 experts) from VRAM when 14+ GiB VRAM is free.
3. Continuation-consensus Suffix-3 drafting (TF5):
   - In src/spec/suffix_drafter.cpp propose(), rank candidates by match-length band
     (>=32, >=16, >=8, <8) + next-token consensus votes across WAYS slots, and return 0
     (defer to DSpark) when best_len < 5 && band_cands >= 3 && best_votes * 2 < band_cands.
4. Required Windows + sm_120a PRs on Basalt v0.6.2 (68f775b3):
   - Win32 overlapped pread + TLS event (#711), SetThreadGroupAffinity L3-ordered pinning (#584),
     NVML MemV2 excluding WDDM reserved VRAM (#822), all-VRAM kResidentRow=0.14 prior with safe
     off_card_expert_share()=1.0 default (#929), register-cached prompt router kXregTok=4 (#970),
     ExpertTier RAM-guard view + WDDM stream flushes (#1040), raw image SHA-256 vision cache
     before PIL normalize + compress_level=1 (#1082), MSVC AVX-512 NVFP4 __mmask64 (#1125),
     single-pass mhc_plain (#1146), and inkling2 SWA visit_row_bytes(true) NVFP4 KV fix (#1175).
5. Dec 5 Wave 1-3 + qwen35 / Unbound v3.1 Upgrades (de5ea33):
   - Compile with -DBASALT_MODELS="deepseek41;inkling2;qwen35" (verify LOCAL:0) and copy
     data/draft-vocab/inkling2-dflash2.txt alongside runtime binary for #7 Unbound v3.1 DF2 (spec=12).
   - Fix Windows --pool-affinity auto no-op via SetThreadGroupAffinity (27dc0beb, cpu.cpp), unconditional
     nvml_free on paged WDDM drivers (#1469), 20x cuMemSetAccess retry (pin-vmmretry), DS41 kv_valid_/slot-0
     restore (51303567), inkling2 routed_ids_ spill-slot bug (a72a49ec) & grid.y=65535 1M split (3a47ccc3),
     shared CUDA runtime (d3a06b4c), -1.25 GiB DS41 scratch aliasing (fc16f1da), direct RAM-tier NVMe reads
     (#1356), 1-GPU inter-layer pump (6da1a103), lock-free/spin PLE (cce2964d), lossless drawn_drafts DSpark
     (#1432), 2.09x SM120a TC indexer (#1455), ik_llama #3102 MMQ, FreeToken #967 single-read hc_mixes + PDL,
     and wavecut redux.sync router.
6. Dec 7 Phase 7 Qwen4-35B SM120a / 1M / DFlash2-Graph / Shadow-Suffix Pack (a84355a, 6,039 kernels LOCAL:0):
   - Zero-patch DFlash2 CUDA graphs (+10.8..14.7% on #22/#24, +5.3..12.3% on #23 Looped T=3, 100% exact parity):
     add device row_base(r) in src/kernels/cuda/gqa_attn.cu for (r.pos_dev && r.window > 0) across the 4 device
     uses of r.base; capture solo Dflash2Drafter::draft() (~65 kernels + H2D/D2H) and commit(0, sess, 0, n<=16)
     per session via cudaStreamBeginCapture + cudaGraphUpload with cell0_dev=pos3 and gs.pos_dev=pos3 (killswitch
     BASALT_DF2_GRAPH=0).
   - 1M nvfp4_rk prefill rocket (+44.6..47.1% across 16K-512K; 33.9K@64K, 31.7K@256K, 28.1K@512K, 25.0K@768K):
     add KvFmt::Fp4 SM120a inline e2m1x2/e4m3x2 dequant + unchanged-max rescale skip to qsa_prompt_union.cu;
     add 8-way mid_merge_kernel (128 parts = 2M ctx) + hybrid bitmap (<=256K) / warp-synced 512+1 bitonic sort
     (>256K) to qsa_topk_part.cu; add <=48 MiB L2 compact sel_stride for >256K pools in prefill/qsa.cpp; add
     block_scores_fp8_kernel (FP8_QT=64, FP8_NB=32, stages/8, STACK:24, auto reach > 40960, BASALT_QSA_SCORE_FP8).
   - Full-rate Blackwell mxf8f6f4 FP8 HC MMA (gr_up_mix_q_kernel<true>) + pure-FP32 RopeDekker32 (REG:21 STACK:0).
   - Lazy DiffMirror (+26.3% unified diffs; 1,126.7 tok/s post-Phase 8) + JsonCopy (+62.6% JSON file writes)
     shadow suffix proposers in src/spec/suffix_drafter.cpp via decoupled ShadowCodec with mutex-guarded encode()
     and BASALT_SUFFIX_SHADOW=0.
7. Dec 7 Phase 8 Qwen4-35B SM120a LD256 / 1M QSA Cluster Top-K / DFlash2 NVFP4 MLP + Fused Norm (875cb4c, 6,060 kernels LOCAL:0):
   - SM120a 256-bit ld.global.nc.L1::evict_first.L2::evict_first.v8.b32 W8A8 LM-head (gemv_kernel_fast2048<T>,
     XOR-swizzled SMEM, 62-64 regs, LOCAL:0) + PDL overlap from w8a8_quantize + skip wasted hc_up_q8 launch when
     use_i8_head is true (+3.1% mean on #22, 100% bit-exact; killswitch BASALT_LD256_HEAD=0; see ld256.cuh,
     i8_gemm.cu, dense_w8a8.cu, record_head.cpp). Keep BASALT_LD256_SK default false (G8-01).
   - 1M-ctx 8-CTA cluster QSA top-k SMEM cap (kClKeysCap=16384 = 64 KB, fixing silent 131 KB > 99 KB overflow
     forcing 1-CTA wide fallback) + bit-exact zero-bin-skip (0x80000000u) & __match_any_sync warp aggregation
     in qsa_select.cu (4.0x QSA q+q-idx 1.35->0.34 ms/win, +19.7% 262K decode bit-exact, +22.2% live 462.2K
     dual-needle+sum decode 403.4->493.0 tok/s; killswitch BASALT_QSA_TOPK_FAST=0).
   - On-load in-place NVFP4 DFlash2 MLP (gate/up/down via nvfp4p::from_q8, -87.7 MB/draft, 0 extra VRAM,
     attention Q8) + fused Epilogue::SwiGLU eliminating 5 swiglu_bf16 launches + fused dyn_conv2_add_norm_pack
     (REG:62 LOCAL:0, replacing 10 pairs in draft_body/draft_pass): -17.2% draft GPU latency (0.547->0.453 ms),
     +1.6% fused + +3.4..4.0% prose, 100% exact greedy target parity (BASALT_DF2_MLP_NVFP4=0, BASALT_DF2_FUSE=0).
   - Targeted .L2::256B cp.async prefetch on contiguous tiles only (head_topk.cu, window_gemm.cuh, and
     gdn_prompt.cu QkTile/ControlTile; keep strided 64B V rows on plain cp16).
8. Dec 8 Phase 9 Tessera v0.6.5 Audit — Certified hi6 Screened W8A8 Head / Suffix Copy-Streak / DS41 Shortlist (f0fa34f, 6,080 kernels LOCAL:0):
   - Certified hi6 two-stage screened W8A8 LM head (P9-02, killswitch BASALT_I8_VHEAD=0): pack head_i8 (248,320x2048)
     once at load into 365.6 MiB (1536 B/row = 75%: 1024 B nibbles via ld_evf_u8 + 512 B top-2-bit via ld_evf_u4 +
     float2 {w_scale, err_l2}), keeping head_->i8() untouched for dflash2/mtp; hoist hi6 unpack outside NC-col loop,
     use min(L1, L2) sound interval bounds (1.001x + 32), skip s_act staging on 0-survivor CTAs in Pass 2, and rescore
     only surviving (row, col) pairs with exact w8a8_i8_value (REG:36/79/74, LOCAL:0; isolated #22 ABBA +3.18% struct,
     +1.35% conv, +1.14% prose, -11.8% GPU head ms; #24 98.6K 586.0 / 462.2K 529.1 (+31.2% vs pre-P8!), 100% bit-exact).
   - Self-output min_match+2 gate + full-window hot copy-streak bypass (P9-03, killswitch BASALT_SUFFIX_STREAK=0):
     require min_match_+2=5 for matches inside model output (p >= prompt_len) while keeping 3 for prompt/shadows; skip
     GPU DFlash2 when sfx_streak_>=2 && pre_match>=LONG_ORDER(8) && pre_k>=max_window()-1 && lookup_rate>=0.90 (#22
     struct acc 94.0->94.7%, +2.95% stacked ABBA struct).
   - DS41 DSpark Top-256 shortlist fused Markov walk (P9-01, killswitch BASALT_DSPARK_SHORTLIST=0): 12-bit histogram +
     sub-histogram k_dspark_base_topk256 (REG:40) + single-CTA k_dspark_shortlist_walk<false/true> (REG:40/52, fused
     dconf + exact greedy or FP64 Philox sampling, reuses sample_ws with 0 extra VRAM; 48/48 bit-exact, 25->2 launches).
9. Dec 8 Phase 10, 10.1 & 10.2 Multi-Slot 64-Agent Hardening, ld.global.cg PDL Preload & Pipelined union_attn (6,167 kernels LOCAL:0):
   - Segmented 4-bit KV batched verify (attn_chunk_v2<6, true>, REG:122 LOCAL:0) + kSoloSets=min(max(4,batch),16) +
     P10-01 batch gap opt (cm_ commit graphs, early_ DF2 commit, 1-pass zero-patch draft_batch_graphs_[1..64],
     draft-before-emit + single fflush; -32.7% gap 2.26->1.52 ms, 1,955 wall / 2,278 live pk at 8 slots; BASALT_BATCH_GAP_OPT=0).
   - Phase 10.1/10.2 64-slot Win11 WDDM hardening (zero solo impact): call ver.refresh_residency() after res_upload(),
     yield kv_fit() to idle-park/preemption while resident_peers(s)>0 (preserving 10,240/10,240 experts), remove kPassRows=320
     cap for 1-pass 64-slot graphed DF2 (draft launch 0.74->0.07 ms), 4-pass batch trim loop (0 mid-run captures), batch-only
     Win11 WDDM headroom (+512 MiB hard floor / +512 MiB cushion + 1 s post-wave reclaim), and per-idle-spell disk_spilled
     flag eliminating infinite idle disk-cache livelock (Wave 1/2 64x8192: 2,889->2,919 tok/s wall [+56%], 3,988 live pk, +0 MiB shr).
   - P10-02a ld.global.cg.v4.u32 PDL preload in dense_sk.cu (LOAD_MODE=2 ahead of pdl_wait; +1.40% conv / +0.73% struct;
     BASALT_PDL_CG_LOAD=0) + P10-03 kf[2]/vf[2] pipelined union_attn_kernel (+2.42% pp64K, keep split_d PIPE=false; BASALT_UNION_PIPE=0).
10. Dec 9 Phase 11 Solo #24 Kernel Breakthroughs & #15 DS4.1 SM120 Upgrades (c69c6aa / 22757273eb9a, 6,173 kernels LOCAL:0):
   - T01 NVFP4 MoE GateUpSmall512 + L2::evict_first on streaming expert weights ONLY (expert_tma.cuh cp_async16_evf +
     moe_tile.cu GateUpSmall512 KS=512 NS=2 + 3-CTA/SM DownEvf KS=256 NS=2; +1.87% ABBA struct, 100% bit-exact moe_ffn_parity;
     killswitch BASALT_MOE_KS512=0).
   - T02 Step 2 Blackwell FP16 TC verify_attn<KV_MODE=6> for nvfp4_rk QSA decode (qsa_dec_attn_body.inc, 2-stage async
     VSTG_WIDE_FP4=2 in 35.8 KB SMEM = 2 CTAs/SM; 98.6K gen 586.0->671.7 [+14.6%], 462.2K gen 529.1->598.4 [+13.1%, +48.3%
     vs pre-P8], 100% 462K recall; killswitch BASALT_QSA_FP4_TC=0).
   - T07 Part A Exact-Seed-1 (atomicMax seed_best[8] + exact int8 dot on 1 seed_row in last CTA) + certified min_p (1-byte
     keep 65..255) on hi6 W8A8 LM head (5/5 100% bit-exact HTTP SHA parity; #24 solo 1,336.1 struct [+8.2%], 628.1 conv [+10.3%],
     490.0 prose [+9.6%], 36,252 pp16K record, DiffMirror 1,273.4, JsonCopy 1,196.1).
   - T07 Part B CUDA-graphed lossless Leviathan DFlash2 rejection (const CandidateDraw* draw_dev in candidate_walk_kernel so
     both solo and batch graphs stay 100% captured; sampler_parity --drawn PASS all 8 configs, +4.5% sampled conv 591.0->617.6;
     killswitch --exp df2_draw_temp=0).
   - Track 11D-1 DS4.1 SM120 MXFP4 TC sparse indexer (basalt#1800 mma.m16n8k64.ue8m0, 1.0000 overlap, 78.3 us Full / 52.2 us L2),
     Split-K FP16 TC sparse decode MQA (d3b5198ac, 14.8 us T=4, rms_rel 3.16e-4), zero-slot-loss 2-bank fetch_scratch +
     kBusShareMax=0.85 (5e3506f9e), and B14c window_cold()/window_capture_ms().
11. Dec 9 Phase 12 Basalt Deep Gap Sync (Tracks 12A-12D, cdceb91 / 58861a06e292, 6,246 kernels LOCAL:0):
   - Track 12A core & serve correctness: commit_settle on slot save/restore/copy, zero_slot solo_bound_ PLE clear,
     slot_cancel race fix, shared finite q8_group_quant, Win32 pipe_eof/UTF-8, serve/ thinking-budget wrap &
     passage_loop.py (36/36 CTests + 1,897/1,897 Python serve/tests PASS).
   - Track 12B #24 1M VRAM, #2004 default cs_prio=0 & opt-in --indexer-fp8: host-mapped DFlash2 codebooks (242.5 MiB
     pinned RAM, 40,282 shortlist rows VRAM) + host-mapped Q8_0 token embeddings (515 MiB RAM, 8,192 rows VRAM) +
     incremental ConvCache segment reuse + park_prefault (+690..+971 MiB free VRAM -> 9,764-10,045 MiB); default
     BASALT_MAIN_DEFAULT_PRIO=1 in lifecycle.cpp (+ o.batch > 1 in verify.cpp) fixing Win11 WDDM stream-priority beat
     stalls (+3.7-10.1% solo, +2.7% 8-slot, clean med struct 1,346.8, T=8 ver 5.027 ms, 5/5 bit-exact SHA); opt-in
     --indexer-fp8 (#1739/#1753) cutting 1M KV 7.09->6.16 GiB (-0.93 GiB) and lifting 462.2K decode to 643.7 tok/s
     (+59.6% vs pre-P8, 100% recall).
   - Track 12C multi-slot batch upgrades: #1514 bucketed zero-doorbell batch graphs (64->36 graphs, 316->178 MiB = -44%
     VRAM, 0.2s warm, +917 MiB free at 8 slots -> 9,178 MiB), #1397 8192-row chunked prefill between decode windows
     (read_pause + prefill_between_min_rows=16384; verified 8/8 = 24/24 needles @ 188K KV, 0 leaks), #1479 short-prompt
     folding, and zero-drain KvArena::unmap_bytes.
   - Track 12D secondary models: #9 Qwen3.8-27B decode-only scratch sizing (241012701: +947 MiB free -> 12,257 MiB,
     316,792 KV slots), #4 Inkling2 dense arena packing (+523 MiB free -> 12,238 MiB), #15 DS4.1 fused QKV/prefill
     scratch reuse + FP8/INT8 KV fix (b23b8ec28).
12. Dec 11-14 Phases 13-16 Sync, CUDA 13.5 Safety, PEFT --lora, Qwen4 #2605+#2606 & DS4.1 #2685 (fde35bb, 6,266 kernels LOCAL:0):
   - CUDA 13.5 safety (G16-02): replace cublasSgemm beta=1.0f in loop_adapter.cu (NVIDIA Bug 6854729) with doubled
     d_tmp + add_f32_inplace_kernel; emit explicit asm volatile("cvta.to.shared.u64 ...") in expert_tma.cuh
     cp_async16_evf (ptxas 13.x UR-folding hazard, TensorFold 4cec39c18).
   - In-place bit-plane i8p_head (-365 MiB proxy) + 80-reg 3-CTA/SM head_topk + min_p unlocked (top_k<=64) +
     load-time PEFT --lora (dense_i8 in-place merge in 521 ms, 0 MiB VRAM delta, 0% speed penalty) + opt-in --kv k8v5.
   - Qwen4 #2605+#2606 direct-decode NVFP4 prefill + BF16 QSA layout + fused BF16->FWHT->NVFP4 KV append + 4-CTA/SM
     zero-bank-conflict verify_attn_nvfp4 (full ROT_K/ROT_V parity for nvfp4/nvfp4_rk/nvfp4_qat; #24 pp16K 38,235 [pk 39,238]
     +10.0%, #28 Swift 1M pp64K 37,163 [pk 38,529] & load 19.8s->12s), #2646 zero-spill setmaxnreg double-buffered i8_gemm
     (preserve G11-03 raster=4), #2649 gdn_prompt, #2650 uint4 moe_fp4, #2682 72-line suffix cursor, Doc #1 min(LONG_ORDER,W-1)=7
     suffix bypass (DiffMirror 1,460-1,485 [pk 1,500], 89% DF2 skipped), BASALT_SOLO_DF2_RULE=1 + BASALT_DF2_BLOCK_KEEP=0.7
     + single-launch commit_window + coalesced gr_up_mix_q.
   - DeepSeek-V4.1 (#15): #2468 Q8_0 planes (wo_a 3.0-4.9x), PR #2685 whole-blob aligned NVMe demand reads + per-expert CPU
     overlap (run_reading_cpu) + decay RAM LRU + 1-layer lookahead SSD prefetch (BASALT_NO_PREFETCH=1), PR #2704 8-way
     set-local LRU lazy-slab PleReader, PR #2672 pageable-RAM H2D guard (load 25s->17s [-32%], warm coding 32.1 [+17.6%],
     warm math 37.2, 0.0-0.1% SSD).
   - Serve/Win32 correctness: PR #2519 Inkling-2 thinking-budget empty-answer fix under --max-running 2 (#4 500.2 coding),
     PR #2491 BYIELD+cancel hang fix, 5 RESUME effective-cap fixes, #2395 cumulative 50% WDDM pin cap, #2576 POST /v1/cache/clear,
     PR #2470/#2471 stripped-<think> multi-turn cache hits, Tessera #3102 malformed tool-call JSON recovery, #2540-#2542 O(N)
     streaming, Win32 TCP RST drain + _watch_client DefaultSelector fix + VirtualLock 0-byte guard + multi-round PCIe Gen5 ramp
     probe + flat StringIdMap BPE + SWAR JSON + parallel XXH64 + PR #2618 leave_background_priority().
13. Guardrails:
   - Compile with -DBASALT_MODELS="deepseek41;inkling2;qwen35;qwen4exp" -DBASALT_NATIVE_HOST_AVX2=ON -DCMAKE_CUDA_ARCHITECTURES=120a-real (verify LOCAL:0, STACK:0).
   - G13-02/G14-02/G15-01/G16-01/G16-02: Keep BASALT_SOLO_DF2_RULE=1 default on solo #24; keep BASALT_QSA_UDEPTH32K=0 opt-in (G14-01);
     keep Gumbel coupling OFF (G16-01, -101.7 RealMark); zero beta!=0 cuBLAS calls & explicit cvta.to.shared.u64 on CUDA 13.5 sm_120 (G16-02).
   - G12-01..G12-03: Keep BASALT_MAIN_DEFAULT_PRIO=1 default on Win11 (promoting cs_ to -5 starves side/early streams and
     adds ~55 ms WDDM beat stalls); keep FP32 indexer default on #24 and offer --indexer-fp8 as opt-in for >256K sessions;
     NEVER run nvidia-smi -l 1 during timed Win11 WDDM benchmarks (adds 6-10 ms GPU poll stalls/sec).
   - G11-01..G11-03: NEVER use DownBulk4/Down512 (loses 3 CTAs/SM vs DownEvf), GateUpBulk1/2/K4 (2 warps/SM or breaks 1-ULP
     batch invariance), window_gemm SM120 DSMEM cluster split-K (flat/negative on RTX 5090's 96 MiB L2), or BASALT_I8_RASTER=8/16.
   - G10-01..G10-03: Keep split_d_kernel at PIPE=false in qsa_prompt_union.cu; skip head_topk 56->32 trim; COMP_GENERIC=1
     works on Win11 WDDM (1.27x-4.03x) only for future unquantized BF16 tiers.
   - NEVER use int4_g32 or hi5 as certified screen for top_k=20 on head_i8 (G9-01: 41-100% survivor collapse); use hi6
     and leave head_->i8() untouched for dflash2. Use ld_evf_u4 (.nc), NOT __ldcs, for 128-bit top loads on sm_120a
     and never put .L2::evict_first on .v4.b32 (G9-02). Require full-window pre_k>=max_window()-1 on hot copy-streak
     bypass so DiffMirror never shrinks T=8->T=5 (G9-03: -1.4% regression if pre_k>=4).
   - NEVER use bt=3 on TMA NVFP4 MoE DOWN (119.8 KiB > 99 KiB SMEM), FP8_NB=64 (STACK:288), stages/4 (2x qa reload),
     bitonic sort below 256K, <=256K L2 sel_win clamp, BASALT_LD256_SK=1 (G8-01, -2.4%), kVerifySegMaxT=16 /
     Mega-Graph (G8-02, 36 us gap <0.7%, 2x graph VRAM + spills), or CK=32 GDN prefill (G8-03, REG:137 cliff +
     BF16 solve/mqk parity fail).
   - NEVER leave v0.6.2 default batch_slots=64 (inkling2) or batch_slots=8 (deepseek41) uncapped
     on 32 GiB GPUs: pass --max-running 2 for Inkling Cyber v2 (-46 s startup, -1.33 GiB VRAM)
     and --max-running 1 for DS41 (+1,415 MiB VRAM, +40.1% coding decode 20.7 -> 29.0 tok/s).
   - NEVER default off_card_expert_share() to 0.0 (must stay 1.0 so spilled MoE keeps cost model).
   - Keep --draft-experts <= 32 on 32 GiB VRAM; skip batch ExpertTier promote (c-d5001e12, -4%).
```
