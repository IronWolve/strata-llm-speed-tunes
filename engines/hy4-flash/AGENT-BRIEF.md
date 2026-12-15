# Hy4-Flash — Coding-Agent Porting Brief

```text
Optimize Hy4-Flash (119B-A6.6B SQ-64, 56 MoE x 384 experts, 128K Q8 MLA + Engram + DFly2 Tree-8
+ Splash Suffix Automaton) for single RTX 5090 (sm_120a, 32 GiB) + Ryzen 9 9950X3D (64 GiB DDR5):

1. CUDA Graph PDL + Blackwell sm_120a kernels:
   - Add hy4_pdl.hip.h graph rewriter upgrading kernel->kernel edges (nblk >= 2) to
     cudaGraphDependencyTypeProgrammatic with HY4_PDL_WAIT() (griddepcontrol.wait).
   - CRITICAL (TF1): Define HY4_ACT_RESTRICT empty on CUDA and remove __ldg() on mutable
     predecessor activations (e.g., h2 in skmoe.hip.h) so ptxas cannot hoist non-coherent
     LDG.E.CONSTANT loads above griddepcontrol.wait; hoist static jobs[] loads before wait.
   - Split S1.x 24.6 KB static __shared__ fallback out of k_moe_gu_dec<MT>/k_moe_dn_dec<MT>
     into *_s1 kernels (drops static smem 25,888 B -> 1,056 B, 2x-3x SM occupancy).
   - Raise lin_gemv_max_m() from 4 -> 8 to eliminate M=5..8 verify GEMM cliff (-18-24%).
   - Fix short-context MLA graph recaptures (fix max_keys=2048 below 2K; bucket score_grid).
   - Add intra-expert cp.async.bulk.prefetch.L2.global for down_proj rows during gate+up.
   - Replace the 9-round Hillis-Steele shared-memory prefix scan in k_moe_route with a 16-warp
     __shfl_up_sync scan (41 -> 9 __syncthreads per layer across 56 MoE layers; TensorFold PR #5909).
   - Enable TF5 continuation-consensus ranking + ambiguous short-match yield gate in SuffixDrafter.
2. 4-tier memory & zero-event hybrid coordination:
   - Use single-CTA k_hyb_pack_direct with __threadfence_system() + 64-bit mapped seq doorbell.
   - Gate off CPU software prefetch whenever n_pcie > 0 (prevents DDR5 bus contention).
   - Split 512 MiB pinned DDR5 slabs strictly on whole-expert boundaries with HY4_RAM_BUDGET_GB=35.5
     (68/68 pinned slabs, 0 SSD cold experts on 64 GB host); KEEP the default STRATA_HY4_WDDM_FLOOR_GB=1.074
     on Windows 11 (lowering to 0.4 triggers WDDM eviction/DMA contention and -17.8% decode regression!).
   - Dispatch compact k_moe_route worklists (wl16/32/64/128) on CUDA prefill (H05, +23.2% 5.1K prefill),
     enable STRATA_HY4_REPLY_REUSE=1 (99.7% Turn-2 cache), and omit dead st2 k_l2_set_mark when n_cpu_pairs==0 (H06).
   - Convert Runner::ivg[12] to a 4,096-slot power-of-two ring (-753 MiB VRAM, bit-identical).
   - Add zero-sync hipEventQuery closed-loop PCIe/CPU split + free 1.4 us D2D vcache promotion.
3. Ryzen 9 9950X3D AVX-512 & Win32 I/O:
   - Compile hy4_cpu_k512.cpp in an isolated /arch:AVX512 TU (VBMI vpermb + dual-pipe vpdpbusd).
   - Pin physical cores sorted descending by L3 CacheSize (CCD0 96 MiB first, leaving CCD1/SMT free).
   - Keep persistent 4096-aligned Engram page buffers and thread_local overlapped Win32 HANDLE +
     RAII event (never double-CloseHandle on ColdStore::read_chunk).
4. Multimodal Vision fixes (V25-V28) & Phases 10-11 maya-hy4f upgrades (8f4276a0aa57, 2,067 kernels LOCAL:0):
   - Call vcache_regrow_vram() immediately after venc.unload(); pass scalar rope_delta to DFly2
     and Tree-8 when p0 >= vis->tab_n so post-image generation stays in CUDA graphs; route
     VisionEncoder::gemm through cuBLAS FP16 Tensor Cores; fix Hy4OutputParser </think:opensource>.
   - CUDA 13.5 sm_120 ptxas FP16 scale byte-store fix (d6712de45): use 16-bit uint16_t/__half_raw
     writes instead of byte-sliced stores in s2_expert_grouped.cu.
   - Stage 2 KiB iq2xxs_grid (256 x uint2) into __shared__ uint2 s_grid[256] once per CTA in
     hy4_iq_grouped_kernel<16, Rows> before the persistent tile loop (1-cycle SMEM, 0 occupancy loss).
5. Phases 13-16 maya-hy4f upgrades (fde35bb / 64746fa69433, 2,068 kernels LOCAL:0):
   - Port HY4F_LANE_FLOW=1 barrier-free AVX-512 CPU lane + QPC spin throttle + parallel prefault + #1547 Win11
     hy4f_set_device() skip (50 call sites) + PR #1719 AVX-512 _mm512_dpbusd_epi32 iq1v_rows + ik_llama #3155
     shift-mask IQ1_S/IQ2_S/IQ3_S.
   - Fix hy4f_vision.cu cuBLAS beta=1.0f via k_add_f32 (NVIDIA Bug 6854729, G16-02); port PR #1720 ds4_iq.cuh
     struct-padding fix, PR #1715 compact SuffixDrafter, ik_llama cbccaf3 Win32 batched PrefetchVirtualMemory
     (load 53.0s->45s, -15.1%), and opt-in HY4F_HOST_HUGE=1 Win32 large pages (exllamav3 #684).
6. Verify cuobjdump LOCAL:0 across 100% of kernels; never transcode DFly2 lm_head to FMT_Q8ROW; never force-kill
   maya-hy4f.exe mid-load on Win11 (G15-03).
```
