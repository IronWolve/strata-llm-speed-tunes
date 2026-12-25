# Blackwell (`sm_120a`) CUDA: PDL, Zero-Spill Hygiene & Tensor Cores

Cross-engine GPU engineering patterns verified with **CUDA 13.5 (`V13.5.79`)** on **NVIDIA RTX 5090 (`sm_120a`, 170 SMs, `96 MiB` L2, `128 KB` L1/SM, `99 KB` max dynamic smem/CTA, `1,792 GB/s` GDDR7)**.

---

## 1. Compilation Flags & Zero-Spill (`LOCAL:0`) Discipline

- Target native Blackwell architecture directly so `ptxas` emits `sm_120a` block-scaled MMA, DSMEM cluster, and PDL instructions without PTX JIT overhead:
  - `-DCMAKE_CUDA_ARCHITECTURES=120a-real` (or `120-real` where `a`-specific intrinsics aren't used).
- Verify **0 local memory spills** after every kernel edit:
  ```powershell
  cuobjdump --dump-resource-usage <binary>.exe | Select-String "LOCAL:[1-9]"
  ```
- **Common hidden smem trap (fixed in Hy4 `V04`):** `nvcc` reserves static `__shared__` memory across the *entire* `__global__` kernel body even if an early `if (...) return;` skips the fallback branch. In `skmoe.hip.h`, moving an unused `24.6 KB` `S1.x` static shared array out of the `SQ-64` L1-direct kernel dropped static smem from `25,888 B -> 1,056 B` and register count from `254/255 -> 128/80`, doubling/tripling SM occupancy (`60.7 -> 64.8 tok/s`).
- **CUDA 13.5 `sm_120` `ptxas` FP16 Scale Byte-Store Miscompile Guard (`d6712de45`, Phase 10):** On Blackwell CUDA 13.5 `ptxas`, writing FP16 scales as two `uint8_t` byte stores can be miscompiled; always write 16-bit `uint16_t` / `__half_raw` directly (`fused_gr.cu`, `s2_expert_grouped.cu` across `strata`, `strata-q4-lite`, `strata-maya`, and `maya-hy4f`).
- **CUDA 13.5 Blackwell Safety Audit (Phase 16 — `G16-02`, All 4 Source Trees):**
  1. **NVIDIA cuBLAS Bug `6854729` (`beta != 0` on CUDA 13.5 `sm_120`):** Eliminated `beta=1.0f` cuBLAS calls via separate residual-add kernels (`basalt` `loop_adapter.cu`, `maya-hy4f` `hy4f_vision.cu`) and runtime `cublas_beta_bug_6854729()` fallback (`strata`/`q4-lite` `prefill/{gemm.cu,gemm_mxfp8.cuh}`).
  2. **`ptxas 13.x` `cp.async...L2::cache_hint` UR-Folding Hazard (`TensorFold 4cec39c18`):** Always lower shared pointers via explicit `asm volatile("cvta.to.shared.u64 ...")` before `cp.async.cg.shared.global.L2::cache_hint` (`basalt` `expert_tma.cuh`, `inkling` `ink_attn_verify.cuh` / `ink_dense_l2.cuh`).
  3. **Blackwell `__ldcs` / `L1::no_allocate` L2-Partition Rule (`vLLM-Moet 2e61b30`):** Restrict `__ldcs` strictly to cold streaming weights (never hot activations or KV caches).
- **2 KiB SMEM LUT Staging for Quantized Grouped MoE (`maya-hy4f` Phase 11D-2):** In `hy4_iq_grouped_kernel<16, Rows>`, staging the 2 KiB `iq2xxs_grid` (`256 × uint2`) into `__shared__ uint2 s_grid[256]` once per CTA before the persistent tile loop replaces divergent constant/L1 LUT lookups with 1-cycle SMEM reads at `0` occupancy loss (`LOCAL:0`).

---

## 2. CUDA Graph Programmatic Dependent Launch (PDL) — And the Critical `__restrict__` Coherency Fix

Back-to-back small kernels inside a CUDA Graph pay `1.5–3.0 µs` of inter-kernel tail drain (`× ~500` nodes/step = `0.8–1.2 ms/step`). On `sm_90+` / `sm_120a` with CUDA 13+, you can clone a captured `cudaGraph_t` and rewrite eligible `kernel -> kernel` edges to:
- `from_port = cudaGraphKernelNodePortLaunchCompletion`
- `type = cudaGraphDependencyTypeProgrammatic`

while placing `asm volatile("griddepcontrol.wait;" ::: "memory")` inside downstream kernels *after* static preamble/weight-pointer math (see [`engines/hy4-flash/src/hy4_pdl.hip.h`](../engines/hy4-flash/src/hy4_pdl.hip.h)).

### Critical Bugfix (`TF1`): Never Put `__restrict__` or `__ldg()` on Mutable Predecessor Activations
Under programmatic launch, downstream CTAs begin executing **while the upstream kernel is still writing activation buffers**.
- If a downstream kernel marks a mutable activation pointer `const T* __restrict__` or reads it via `__ldg()`, `nvcc`/`ptxas` lowers those loads to **non-coherent** `LDG.E.CONSTANT` (`.nc`), which can read stale L1/read-only cache lines or hoist loads *above* `griddepcontrol.wait` (`ACQBULK`)!
- **Fix:**
  1. Strip `__restrict__` from mutable activation pointers in PDL-registered kernels (e.g., `#define HY4_ACT_RESTRICT` empty on CUDA).
  2. Replace `__ldg(&act[i])` with normal coherent global loads (`act[i]`).
  3. Keep `__restrict__` / `__ldg` **strictly on immutable weight matrices and lookup tables**, and hoist immutable metadata/weight address calculations *before* `HY4_PDL_WAIT()` so they overlap with the predecessor's tail warps.
- **Guard `min_up >= 2` CTAs:** Skip PDL edge conversion when the upstream kernel launches only 1 CTA, avoiding SM starvation where a large downstream grid crowds out the tiny upstream tail.
- **Upload eagerly:** Call `cudaGraphUpload(exec, stream)` right after `cudaGraphInstantiate` so the first live decode step doesn't pay graph upload latency.

---

## 3. Blackwell Native Block-Scaled Tensor Cores & Tiling

- **`mxf4nvf4.block_scale.m16n8k64` & `mxf8f6f4.block_scale.m16n8k32` (`inkling`):** Native Blackwell FP4/FP8 block-scaled MMAs outperform software-dequantized BF16 WGEMM by `2×–4×` TFLOPS.
- **Dynamic M-aware prefill tile schedule (`inkling` `ink_moe_fp4_sm120`):**
  - `TR=16` (`M <= 192`), `TR=32` (`M = 193..512`, bit-exact), `TR=64` (`M = 513..1023`, bit-exact), and persistent 1-CTA/SM K256 `TR=128` quantized-activation SF4 GEMM (`M >= 1024`) -> **`1.65×`** gate+up prefill speedup (`20.5K -> 24.3K tok/s` @ 4K).
- **Eliminate GEMV-to-GEMM cliffs for speculative verify (`M = 5..8`):**
  - Extending `k_gemv_s` (`RW=1, NW=4`, `<= 16 KB` smem) from `M <= 4` up to `M <= 8` in Hy4 prevented `DFly2` tree-verify steps from falling into `BM=64` GEMM tiles (`87.5%` wasted M-rows), cutting `M=5..7` latency by **`18–24%`**.
- **Row-shared multi-token verify attention (`q35` `k_attn_part4_gqa6_rows`):**
  - Pre-rotate query heads once (`k_fwht_rows`), then score all `RT = 4` verify rows (`24` Q heads) per `(chunk, kvh)` CTA from a single `24 KiB` shared KV decode buffer (`REG:71, LOCAL:0`), cutting GDDR7 KV traffic by `3×–4×` at long context.
- **16-CTA & 4-CTA DSMEM Thread-Block Clusters (`__cluster_dims__`):**
  - Used for Inkling 16-CTA BF16 router + loop controllers (`6.81 µs` cold DRAM at `M=8`, `1.91×` faster) and QFN 4-CTA DSMEM Gated-DeltaNet (`gdn_step_norm_cluster_kernel`, scaling 36 GDN layers `48 -> 192` CTAs across 170 SMs, cutting verify window latency `24–35%`).
- **1-Warp `__match_any_sync` MoE Binning & Multi-Warp `__shfl_up_sync` Route Scans (`TensorFold #5912`, Works on ALL `sm_70+` GPUs!):**
  - Replacing 14-to-41-barrier Hillis-Steele shared-memory scans + `atomicAdd` with 1-warp `__match_any_sync` + 5-step `__shfl_up_sync` (`0` barriers, `0` atomics for `M<=16` in `inkling` [`k_ink_moe_bin_warp.cuh`](../engines/inkling/src/k_ink_moe_bin_warp.cuh)) and 16-warp `__shfl_up_sync` (`41 → 9` barriers/layer in `hy4` [`warp_scan_moe_route.hip.h`](../engines/hy4-flash/src/warp_scan_moe_route.hip.h)) delivered **`+7.2–10.3%`** on Inkling `#1` (`714.6 tok/s` med / `717.1` pk math, `14.06K` prefill) and a **`75.3 tok/s`** peak on Hy4 `#28`.
- **Fused Sibling Same-Input Projections (`TensorFold PR #4664`, Works on ALL CUDA/HIP GPUs!):**
  - Launch sibling projections sharing the same input `xq` (`qkv+z`, `q+k+v`, `q_a+kv_a`, `sh_gate+sh_up`) in one multi-segment CTA grid (`Q8RowSegs` / `RegTcSegs`, [`fused_sibling_projections.cuh`](../engines/q35-dense/src/fused_sibling_projections.cuh)) to keep `xq` hot in L2 across all SMs (`0` extra VRAM, bit-exact).
- **Full-Rate GeForce Blackwell FP8 MMA (`TensorFold PR #5988`):**
  - On GeForce Blackwell (`sm_120a`), `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32...ue8m0` with unit `0x7F7F7F7Fu` scales runs at **`1.983×`** the rate of plain half-rate `e4m3.e4m3` or BF16-upcast MMA (`419` vs `209.5 TFLOPS`). Active in `basalt`, `qfn`, `q4-lite`, and `inkling` `M>16` MoE.
- **Dec 5 Wave 3 Blackwell `sm_120a` Kernel Harvest (`a25df6c`):**
  - **Native `STRATA_LFUSE=1` (`T=1..8`) + Sort-Once `PER=8` `redux.sync` Router (`wavecut b1501da`):** Kills 1/64-rate FP64 `exp((double))` on GeForce Blackwell (`strata-q4-lite`, `strata`, `strata-basalt`) and fuses 80 per-window shared-gate + planner launches.
  - **HC-Down `RPW=1`/`RPW=2` (`#7817`) + Split `gr_finalize_lo_kernel` (`#7834`) + Block-Per-Row Prefill HC (`TensorFold 889b58843`):** `+3%` T=1, `-1.55 ms/step` T=8 Q8 HC, and `4×` fewer prefill branch-output reads (`strata-q4-lite`).
  - **Single-Pass 12-Bit 4096-Bin Shared-Histogram DSA/QSA Top-K (`kindlingai-tessera 0fa6f99`):** Replaces uncoalesced 6-pass / 20-barrier `select_top_pools` across `strata-q4-lite`, `strata-maya`, and `maya-hy4f` (`-25–37%` prefill top-k), paired with **QSA `BC=32`** decode chunks (`Strata-DS b63b3720`, `-31%` @ 131K) and **`#1455` `2.09×` SM120a TC decode indexer** (`strata-basalt`).
  - **Cooperative Launch Deadlock Safety (`project-maya PR #1545`):** Always wrap cross-CTA spin-barrier kernels (`hc3_rows_kernel`/`hc3_kernel`/`hc2_kernel`) in `cudaLaunchCooperativeKernel` with a barrier-free fallback so co-scheduled DFlash2 streams cannot wedge the GPU at 100%.
  - **Tight Pigeonhole Compacted MoE Grid Bound (`TensorFold 64af2f691`) & IEEE Precision Guard (`TensorFold 10702d2ac`):** Clamps `ink_moe_fp4_sm120.cu` grid size strictly to active pigeonhole tiles (`strata-inkling`), and replaces global `--use_fast_math` on `maya-hy4f` with `--ftz=false --prec-div=true --prec-sqrt=true`.
  - **`ik_llama.cpp #3102` MMQ Prefill (`opt_rows`, empty-CTA skip, parallel stream-K) & `FreeToken #967` Single-Read `hc_mixes` + PDL (`strata-basalt` / `maya-hy4f`):** Eliminates `24×` redundant `x` reads in HC mix kernels and accelerates GPU MoE prefill `15–30%`.

---

## 4. Stream Priority, L2 Cache Hints & Prefetching

- **Highest-priority compute stream (`inkling`, `q35`, `hy4` — watch out for concurrent SM side streams!):** Create the main decode/verify stream with `cudaDeviceGetStreamPriorityRange(&least, &greatest)` + `cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, greatest)` so latency-critical graphs preempt utility/copy streams under Windows WDDM. **Guardrail (`#2004` / `G12-01`):** Never elevate the primary stream (`cs_`/`cm_`/`lz_s_`) when concurrent SM side streams or `-5` priority helpers run alongside it (`basalt` `inkling2` `pf_st_`/`ra_st_`/`fl_st_` starved by `-5%..-8.7%`, and `qwen4exp` lost `-3.7%..-10.1%` solo / `-2.7%` 8-slot from losing `-5` separation on `sh_hi_`/`qs_`/`ring_hi_` and starving priority-0 `dflash2::early_`; keep `BASALT_MAIN_DEFAULT_PRIO=1` default).
- **Intra-expert `cp.async.bulk.prefetch.L2.global` (`hy4`):** While warps compute MoE `gate + up`, issue PTX L2 bulk prefetches for that expert's `down_proj` rows into RTX 5090's `96 MiB` L2 cache ahead of `k_moe_dn_dec`.
- **Blackwell `99 KB` dynamic smem hard cap:** Do not port Hopper/datacenter kernels requesting `> 101,376 B` dynamic shared memory per CTA (e.g., `117.7 KB` MoE gate+up tiles fail to launch on `sm_120a`).
- **`L2::evict_first` selectively, never blindly — AND the Phase 10–11 Split Rule:**
  - **Streaming MoE Expert Weights ONLY (`basalt` Phase 11 `T01`, [`moe_tma_evict_first_ks512.cuh`](../engines/basalt/src/moe_tma_evict_first_ks512.cuh)):** Issuing `cp.async.cg.shared.global.L2::cache_hint` with `createpolicy.fractional.L2::evict_first.b64` strictly on cold streaming MoE expert weights (while keeping activations on normal L2 policy and preserving **3 CTAs/SM** on `DownEvf`, paired with `GateUpSmall512` `KS=512, NS=2`) stops 10,240 cold experts from thrashing hot dense/KV/DFlash2 lines in RTX 5090's `96 MiB` L2 (`+1.87%` ABBA struct on `#24`, `1,294.8 → 1,319.0`; `1,336.1` stacked!). **Guardrail (`G11-01`):** Never sacrifice 3-CTA/SM occupancy (`DownBulk4`/`Down512` regressed).
  - **L2-Reused Dense Weights (`basalt` Phase 10 `P10-02a`):** For `dense_sk_kernel` (which reuses weights across windows), `evict_first` regressed `-2.4%` (`G8-01`), whereas `ld.global.cg.v4.u32` preloaded ahead of `pdl_wait()` bypasses L1 while retaining L2 reuse (`+1.40%` conv / `+0.73%` struct).
  - **SM120 Native MXFP4 Sparse Indexer (`basalt` Phase 11D-1, [`ds41_mxfp4_indexer_sm120.cu`](../engines/basalt/src/ds41_mxfp4_indexer_sm120.cu)):** `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64...ue8m0` double-buffered via `cp.async` scores `98,304` DS4.1 compressed KV rows in `78.3 µs` (`234.3 GB/s`, `1.0000` top-k overlap).
  - **Why `window_gemm` DSMEM Cluster Split-K Was Reverted (`G11-02`):** Once MoE `L2::evict_first` protects RTX 5090's `96 MiB` L2, the `~128 KB` split-K workspace is already L2-resident and cluster-8 constrains GPC scheduling on 170 SMs (`6-leg ABBA` flat at `ks<=4`, negative at `ks<=8`).
- **Avoid `M=1` GEMV starvation on 170 SMs:** When running short follow-up turns (`9..64` tokens at `p0 >= 4096` on Q35 `KV_Q4`, `TF2`), switch from standard prefill (`12–64 CTAs` = `7–38%` SM occupancy) to split-K verify attention (up to `8,192 CTAs` across all 170 SMs) for **`5×–12×`** faster follow-up attention.
- **Phases 13–17 & Audit Waves 1–7 Blackwell Kernel Upgrades (`19,656` Main Kernels Audited `LOCAL:0, STACK:0`, `e6023ac`):**
  - **In-Place Bit-Plane `i8p_head` (`-365 MiB` VRAM) + 80-Reg 3-CTA/SM `head_topk` (`basalt` P13–14):** Eliminates the duplicate `hi6` proxy copy while keeping certified `min_p` (`top_k <= 64`) enabled at `0` spill.
  - **Direct-Decode NVFP4 Prefill + 4-CTA/SM Zero-Bank-Conflict `verify_attn_nvfp4` (`basalt` `#2605` + `#2606`, P16):** Fuses BF16→FWHT→NVFP4 KV append, switches QSA prompt layout to BF16 with full `ROT_K`/`ROT_V` parity across `nvfp4`/`nvfp4_rk`/`nvfp4_qat`, and lifts `#24` `pp16K` **`+10.0%`** to **`38,235` (pk `39,238`)** and live 24.8K prefill to **`40,983 t/s`**.
  - **Phase 17 Basalt Kernels (`e6023ac`):** `wavecut #871` **`s8 m16n8k32` INT8 TC QSA prompt** (`#26` Swift `37.95K` 24.8K pp / `887.4` coding), `wavecut #886` 2-pass QSA top-512 (`>24K`), `RX-120` 256T register-resident PLE gate, `RX-188` short QSA skip, `RX-190` GQA tail skip, `RX-124` sampled argmax skip, weight-cached `grouped_up_wide_kernel` + `down_small` bounds guard (`G17-01`), and `copy_from_mapped` 16-CTA cap leaving **154/170 RTX 5090 SMs free** during DS4.1 `#15` CPU-expert return (`38.6` warm coding, `+22.2%`).
  - **Phase 17 Strata / Q4-Lite / QFN / Inkling (`e6023ac`):** Strictly 0-ULP decode stack (`STRATA_HC_SOA128=1`, `STRATA_GDN_PIPE_T8=1`, `STRATA_DENSE_I8_TC_K512/FUSE=1`, `STRATA_DF2_KV_FUSE/ATTN_SPLIT=1`, `STRATA_CUDA_STACK_BYTES=256`) + Free-Half `STRATA_PROMPT_ATTN_P2=3` (`#16` **`628.7–658.4` coding `+8.2–13.3%`**, **`16.51–16.66K` 6.5K pp `+5.9–6.8%`**; `#7` QFN `STRATA_QSA_SPLIT_ATTN=1 + FUSE_Q8=1` **`439.5` warm math `+10.6%` / `239.9` coding `+7.5%`**), `W5-01` `barrier.cluster.arrive.release.aligned` fix, `fused_gr` CUDA 13.5 1-ULP contraction fix, and exact FMA RoPE (`wavecut b665e8700`).
  - **Phase 17 Hy4-Flash & Maya (`e6023ac`):** Single-launch 0-spill **fused decode/verify iHC+RMSNorm (`tessera 9020d7ef`)** on `maya-hy4f` (`#13` **`92.6` warm math `+30.1%` / `98.7` warm coding `+15.2%`**) + Win11 WDDM `__grid_constant__` `write_ints512_kernel` small-H2D elimination (`maya` PR `#1717`).
- **Phase 22 Waves 8–10 + Clean-Room Engram L1 V3 Audit (`11,142` Active / `27,756` Total Main Kernels `LOCAL:0`, `3424f11`):**
  - **Active 4-Engine Zero-Spill Counts (`11,142 / 11,142` `LOCAL:0`):** `strata-basalt.exe` (`a246729e9925`, **`4,975`**), `strata-maya.exe` (`43e66b97e60a`, **`3,452`**), `maya-hy4f.exe` (`d05ca54996db`, **`2,072`**), `strata-inkling.exe` (`868f293147f8`, **`643`**) + 4 archived engines (`16,614`) = **`27,756` total `LOCAL:0`**.
  - **Native `qwen4_engram_graft_kernel` (`REG:48, SHARED:1056, LOCAL:0`):** Fused stream-`s3` post-PLE gated Engram residual injection (`W_key`/`W_val` stacked `Q8_0 [4096, 6144]` via `mmvq`/`pq8::gemm`, `62.7 MiB` total VRAM) running inside solo & batch CUDA graphs on `#11`/`#12`.
  - **Mistral-5 `#4193` + 5× Lossless `#4203` (`basalt`):** Exact signed 512+512 `cut_bin` + multi-block `cut_select_lists` (`>=32K` SDSA fix), vectorized 4-wide `step_rows_v4_kernel`, warp-per-vector `TAPS=4` `gdp_conv_prep_rows4_kernel`, `sdsa_keys` KV-only MTP `mx_slice`, `DrainSide` overlap, and coalesced `uint2` `mx_codes` (strictly rejecting lossy/spilling BF16 `gdp_scan_tc` & 1-ULP `fast_tanh` per `G22-02`).
  - **Glimmer & DS4.1 Blackwell Kernels (`basalt`):** `pr-4323` 1-launch bitonic sorted split sampler (`32 < top_k <= 64`), `pr-4324` single-pass FP4 quant + fused `add_norm_rms_quantize`, `pr-4292` 24/48-row NVFP4 decode windows, `e7e642bb1` `0..512K` single decode graph, `pr-4370` exact-BF16 router (`0-ULP` FP32 acc, `+140 MiB` VRAM), `pr-3793` warp-local index proj (`-37.9 KB` SMEM), `pr-3784` fused routed+shared `hc_post_kernel`, and `475940356` `sdsa_sampled.cuh` `__syncthreads()` Xid 31 fix.
  - **Maya Full `0..128K` Graphed DSA (`strata-maya.exe` Wave 10C):** Device-resident `DsaStepPos` (`set_dsa_step_pos_kernel`) + 4-regime `dsa_regime` full-layer DSA CUDA graph capture (`0` graph invalidations across `0..128K`) paired with `sm_copy` WDDM bypass.
- **Phase 23 Waves 11–12 Blackwell Zero-Spill Kernels (`2bc4e12`, `11,211` active main / `16,464` active w/ vision / `27,825` total main kernels `LOCAL:0`):**
  - **Clean-Room `0-ULP` `BF12 + CSR` Head (`maya-hy4f.exe` Wave 11D-1, `hy4f_bf12_head.cuh`):** 3 coalesced 128B planes per 256-col tile + top-15 exponent codebook (`99.983%` dense, `64,484` CSR entries, `38–48` regs `LOCAL:0`) shrinks `708.00 → 531.71 MiB` (**`-176.29 MiB` VRAM**) with 371M-element `0-ULP` bit-exact startup verification (`HY4F_NO_BF12_HEAD=1` killswitch).
  - **Inter-Layer Fused `kd_ar_tail_ablate_hc` (`maya-hy4f.exe` Wave 12B):** Fuses post-norm + refusal ablation (`42/43` active points, point-0 skip) + pre-norm across all 42 transitions (`-81` launches/step, `-80` `d.X` DRAM round-trips/step, `63–64` regs `LOCAL:0`, `max_q8_diff = 0`, `1.33–1.45×` microbench).
  - **Maya `#2014 vec4_ok` GPU Sampler Pre-Filter (`strata-maya.exe` Wave 12B):** 16B-aligned `sc_logits` + coarse pre-filter cuts shared-memory atomics **~151×** on `V = 154,880` (`REG:40..64`, `LOCAL:0`, `456/456` bit-exact).
  - **Basalt Wave 11A–12A (`strata-basalt.exe` `5,012` kernels `LOCAL:0`):** `after_combine4` PDL2 + `PdlScope` (`record_head.cpp`), `gdn_commit` `STREAM_L2` (`__ldcs`/`__stcs`), single-step pipelined `px::score_tile`, `#3723` `Big16` 16-warp `128×256` `i8_gemm`, discrete 170-SM `dense_sk` (`!integrated && sm >= 128`), lock-free single-GPU `cuda_launch.hpp`, and `84d2c9d37` bounded single-card prompt KV slices (`stage_cells=0`).
