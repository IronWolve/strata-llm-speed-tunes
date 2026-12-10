# Verification Methodology & "Do Not Re-Try" Guardrails

The six CUDA engine profiles passed empirical gating on a single **NVIDIA RTX 5090 (`32,607 MiB` GDDR7, `sm_120a`) + AMD Ryzen 9 9950X3D (`64 GiB` DDR5) + NVMe** workstation running **Windows 11 + CUDA 13.5 (`V13.5.37`) + MSVC 2022**.

A separate [Radeon 8060S Vulkan profile](profiles/amd-vulkan-suffix/README.md) records its hardware, counterexamples, per-request data and scope of verification.

---

## 1. Four Mandatory Acceptance Gates

1. **Zero Register Spills (`LOCAL:0`):**
   Every compiled CUDA binary must report **zero** local-memory spills across 100% of kernels:
   ```powershell
   cuobjdump --dump-resource-usage <engine>.exe | Select-String "LOCAL:[1-9]"
   ```
   Verified clean across all **6 CUDA engines** (`strata-q4-lite.exe`, `strata-inkling.exe`, `strata.exe`, `maya-hy4f.exe` / `strata-hy4.exe`, `strata-maya.exe`, `strata-basalt.exe` built with `-DBASALT_MODELS="deepseek41;inkling2;qwen35;qwen4exp"` — **`18,557` kernels audited, `0` spilling kernels `LOCAL:0`, `0` live PDL races**, build `cdceb91` / launcher `1fb3608`, **25 consolidated Vision-ready live-measured profiles `#1–#25`**, `0` unmeasured, plus **36/36 Basalt CTests + 1,897/1,897 Python `serve/tests` PASS**).
2. **Numerical & Lossless Distribution Parity:**
   - Standalone CUDA/CPU kernel tests against FP32/GGML reference implementations (`0` mismatches on exact paths).
   - Full-vocabulary teacher-forced KL divergence (`mean_kl`, `rms_logit`, top-1 match) against unquantized `FP16 KV + BF16 dense` ground truth whenever quantization or routing changes are introduced.
   - Seeded CPU-vs-GPU rejection sampling parity (`90/90` seeds on Inkling GPU full-vocab sampler; exact residual $(p-q)_+$ sampling on Hy4 Tree-8 and Q35 MTP-4).
3. **Controlled End-to-End A/B Benchmarking:**
   - Warm-up excluded; fixed prompt + sampling parameters (`T`, `top_p`, `top_k`) across short decode, long context (`60K–256K`), cold prefill, multi-turn prefix reuse, and multimodal vision turns.
   - Any optimization behind a heuristic or approximation (e.g., `--kv-last-loop`, `--route-tail-skip`, `MAYA_GLM_DISK_SKIP_W`) is kept strictly opt-in alongside a `0`-skip exact profile.
4. **Runtime Killswitches:**
   - New kernel paths carry a runtime environment toggle (e.g., `HY4_PDL=0`, `STRATA_INK_SM120_PFQ=0`, `STRATA_Q36_NO_PROMPT_SPLITK=1`, `STRATA_Q36_NO_MTP_KV_ONLY=1`) for instant 1-command A/B bisection without recompiling.

---

## 2. Verified Hardware Rooflines (Already Saturated)

Before spending time micro-optimizing kernels in these areas, verify you are not already at the physical hardware ceiling:

| Path | Measured Speed | Physical Limit / Why It's Saturated |
| :--- | :--- | :--- |
| **Inkling `#1` short decode kernels** | `588–645 tok/s` | GDDR7 bandwidth saturated (`1,720–1,800 GB/s` on SF4/MX8 MoE, `1,546–1,574 GB/s` on 256K verify attn). Lower speed on `effort=high` (`451 tok/s`) comes from drafter acceptance on `<think>` tokens, not kernel latency. |
| **Qwen3.8-27B `#20` short decode GEMVs** | `169.6 tok/s` | `22.8 GiB` / pass ÷ `1,792 GB/s` = `12.7 ms` floor (`~79 tok/s` × `2.1` MTP tokens/window). Gains come from reducing bytes read (`HEAD_Q8`, multi-row FP4 attn, GPU Top-64), not GEMV inner-loop tweaks. |
| **AVX-512 MoE expert inner dot loops** (`hy4`, `maya`) | `18.9–22.0 exp/ms` (`0.115 ms/exp`) | `62–72 GB/s` on dual-channel DDR5 (`>10×` compute headroom over DRAM delivery). Wins come from residency hit rate, CCD0 pinning, DDR5/PCIe contention gating, and overlapping NVMe reads. |
| **Signal-2 `#8` direct PCIe host path** | `270–300+ tok/s` | `--pcie-frac 1.0 --pcie-mode direct` already collapses per-layer host overhead to `0.17 ms/window` (`stage 0.00 ms`) with `99.0–99.7%` VRAM hit rate. |

---

## 3. Master "Do Not Re-Try" Guardrails (Empirically Bisected Regressions)

Every item below was actually tested on RTX 5090 (`sm_120a`) + 9950X3D (`64 GiB` DDR5) and either regressed measurably or hit a hardware limit:

### Inkling-2-Mini (`inkling`)
- **`LoopCD` on fixed-3-pass checkpoints:** Trained only on the final pass with pass-specific loop gates and per-pass KV/ShortConv states; skipping passes breaks drafter taps, `LoopCD-Logits` slows decode `18–22%`, and ablations lost `-1.67` pass@1.
- **`STRATA_SPEC_COUPLED=1`:** Measured **`-15%` to `-22%`** regression on `#1`.
- **`STRATA_ADAPT_MID=0`:** Measured **`-3.6%`** regression.
- **Bisected Phase 9 regressions (reverted):** `CONV_U=6` on `wo_ud`, dense PDL across target FP8 projections, `Keys=64` SWA verify tile, SWA `L2::evict_first`, and BF16 prefill loop controllers.
- **NEVER apply `.L1::no_allocate.L2::256B.L2::cache_hint(Evict::first)` to hot SWA / drafter KV rings (`InkDFlash2` `SWA-2048`, `DSpark`, verify `cp.async`):** Phase 5 A/B measured **`-6.7%` to `-10.0%`** short-context regression (`470 -> 423 tok/s`) and **`-2.6%`** math (`711 -> 692`). Reserve `Evict::first` strictly for cold global sweeps exceeding L2 (`> 96 MiB`).
- **Never prune MoE experts (`128 -> 96`) on drafter-paired checkpoints or run coding agents greedy (`temp=0`):** Expert pruning breaks `DFlash 2` alignment (`-13.3%`, `729.6 -> 632.5 tok/s`); greedy `temp=0` loops on Inkling coding agents (drops SWE-bench `75 -> 45–56`).
- **Never replace `InkDFlash2` (`SWA-2048`, `40.3 MiB` flat) with `DSpark` global-KV drafter:** Loses `+67%` at 256K and adds `560 MiB`–`2.2 GiB` KV bloat.
- **Never use unscaled FP8 E4M3 global KV:** Per-token-per-head L2-MSE scaled `FP8` (`KL=0.0096`) / `K8V8` (`0.0112`) / Hybrid `K8V4` (`0.0175`) preserve accuracy without needing `84 MiB` BF16 SWA rings.

### QFN (`Signal-2` / `ISTA` / `Swift`)
- **SMEM `tq_lut_i8` staging in `iq_kernels.cu` mode 8:** Bank conflicts + occupancy drop (`268 → 147–158 tok/s`).
- **`STRATA_VHEAD_BITPLANE=1`:** Steals `381 MiB` from VRAM expert cache (`235 → 147.8 tok/s`).
- **`STRATA_PROMPT_ATTN_IMMA=1`:** Regressed decode (`263 → 232 tok/s`) and prefill.
- **Single-launch QSA atomic self-merge (`STRATA_ATTN_SELFMERGE=1`):** 1 CTA looping 12 heads serially (`219.3` med) loses to 24-CTA parallel `attn_merge_v2_kernel` + PDL (`226.8–258.3`) on 170-SM RTX 5090.
- **`--spec 8` on ISTA `IQ3_S` (`#24`):** **`-7.2%`** slower than `--spec 6` (stick to `K=6` on `IQ3_S` MoEs).
- **NEVER blindly enable `STRATA_GDN_TC=1` / `STRATA_GDN_CONVL2=2` / `STRATA_DMA_BATCH=1` on `IQ3_S` Looped QFN (`#40–#44` historical):** Live 3-way A/B regressed `IQ3_S` Looped decode and prefill; however, on Hadamard-folded **`TQ1_0` Gyro-S v3 Looped `T=2` (`#36`)** paired with `xupremix looped-v3-uncal`, enabling `GDN_TC`/`GDN_CONVL2`/`GDN_CHUNKED`/`DMA_BATCH` **improved** speed from `146.8 → 161.9 tok/s` (`+10.3%`, `81.2%` acc, `4,607 MiB` free). Always drop inert `STRATA_FUSE_CONVAB=1` on CUDA.
- **Noise/slower micro-flags on Signal-2:** `STRATA_DF2_HEAD=native` (`11–14 → 20–24 ms`), `STRATA_L2_PF=1`, `STRATA_DF_PDL=1`, `STRATA_GDN_SPLIT=1`. *(Note: Wave 3 replaced `STRATA_ROUTER_FAST=1` with the 1-warp `redux.sync` router, verified enabled on `#8–#9` & `#36`.)*

### Q35 / Q36 Dense (`Qwen3.8-27B` / `DaisyRose-27B`)
- **SMEM-tiled `sx[NC][1024]` in `k_gemv_bf16_multi`:** Extra `__syncthreads()` + register pressure at 1024 threads/block regressed `169.6 → 162.2 tok/s` (`-4.4%`).
- **1-buffer DMA staging (`STRATA_Q36_STAGE_BUFS=1`) + `--mtp 6` on offload (`#23`):** Regressed to `68.0 tok/s` (loses double-buffered DMA overlap + `44%` acceptance). Use `STRATA_Q36_HEAD_Q8=1` + `59/64` **`2x` double-buffered DMA** + `--mtp 4` (`99.4 tok/s`).
- **Side-stream L2 weight prefetch on 27B dense:** `-3.5%` decode regression (TensorFold `#2014`).
- **Never apply IEEE `e2m1x2` PTX unpack to `q36` `KV_Q4`:** `q36` `KV_Q4` uses Hadamard-rotated uniform signed `INT4 [-8..+7]`, not IEEE `E2M1`.

### Project Maya (`GLM-5.3-Flash 321B` on 32 GiB VRAM + 64 GiB DDR5)
- **NEVER add a redundant consumer `__threadfence()` inside `exl3.cu:pair_last` on CUDA (`M07`):** On NVIDIA `sm_120a`, the producer already issues `__threadfence()` before `atomicAdd` and consumer reads use `*(volatile const float*)` (bypassing L1 coherently). Removing the `#if defined(MAYA_USE_HIP)` guard added a redundant `MEMBAR.GL` per `(gate, up)` pair and regressed `#36` **`-5.2%` to `-13.5%`** across every workload (`43.9 → 41.6` greedy, `51.7 → 47.1` sampled, `35.5 → 30.7` post-pf decode); reverting restored **`44.7` med / `49.5` peak tok/s**.
- **Never copy 256 GB dual-Xeon `recipe.env` defaults onto a 1-socket 32 GB + 64 GB box:**
  - `MAYA_GLM_RAM_RESIDENT=1` assumes all `94.7 GB` fits in RAM (unsafe on 64 GB DDR5).
  - `MAYA_GLM_DFLASH_GPU_STAGE=1` (`-162 MiB` VRAM = `-34` VRAM expert slots), `MAYA_GLM_PROMOTE_MIN=2`, and `MAYA_GLM_WIN_LANES=1` (`-635` pinned DDR5 slots + 24-thread SMT contention) ran `34.8 tok/s` vs **`41.4 tok/s` (`+19.0%`)** with `DFLASH_GPU_STAGE=0 + PROMOTE_MIN=1 + WIN_LANES=0 + WIN_ALLCPU_MAX_T=16 + WIN_CPU_MERGE=1`.
- **Never set `MAYA_GLM_DECODE_CHUNK=4096`:** `-12%` to `-14%` prefill regression on Blackwell L2 (keep `256`).
- **Skip `117.7 KB` dynamic smem `moe_gate_up_kernel` (`#1337`):** Exceeds Blackwell `sm_120a` hardware max dynamic shared memory per CTA (`99 KB` = `101,376 B`).
- **Never replace `DFlash2` with `DSpine` on RTX 5090:** `-14%` to `-19%` regression (TensorFold `#2592`).
- **GLM-5.3 `Maya-M` DFlash2 Drafter A/B Receipt (`#22`, Dec 5):** `Anbeeld` (`33.0 tok/s`, `80.9%` acc) beat `peasantsmith` `2026-11-17` (`31.9 tok/s`, `80.5%` acc) on live RTX 5090 A/B — kept `Anbeeld`.

### Hy4-Flash & Basalt (Incl. Phase 4–5 & Audit Guardrails)
- **NEVER lower `STRATA_HY4_WDDM_FLOOR_GB` from its `1.074 GB` (`1.00 GiB`) default to `0.4` on Windows 11 RTX 5090 (`#28`):** Dropping free VRAM below `1 GiB` triggers WDDM eviction/DMA contention (`miss_dma 4.18 → 5.81 ms`, `gpu_spin 11.01 → 14.33 ms`), regressing `#28` coding **`59.1 → 48.6 tok/s` (`-17.8%`)** and math **`71.0 → 63.0 tok/s` (`-11.3%`)**. Keep the `1.074 GB` default (and note legacy `HY4_PIN_FLOOR_GIB` is a dead/ignored env var).
- **NEVER elevate only Basalt's primary compute stream to `hi_pr` when concurrent SM side streams (`pf_st_`, `ra_st_`, `fl_st_`) run at default priority (`inkling2`):** Preempted/starved side streams by **`-5%` to `-8.7%`** on `#45`. Only elevate the primary stream when no concurrent normal-priority SM compute side streams exist (safe on `inkling`, `q35`, `hy4`).
- **NEVER call `cudaStreamQuery(F->cs)` from Maya's concurrent `fast_service` thread on CUDA WDDM:** Cross-thread `CUcontext` mutex contention dropped `#36` coding **`41.92 → 25.96 tok/s` (`-38.1%`)** and warmup **`-60.8%`**. Flush WDDM streams **only from the same producer thread**!
- **NEVER default `DraftPolicy` `off_card_expert_share()` to `0.0` (`Basalt PR #929`):** Always default to `1.0` (`kShape`) so CPU/SSD-spilled models never get the flat all-VRAM Tensor Core prior (`kResidentRow = 0.14`).
- **NEVER leave Basalt `v0.6.2` default `batch_slots=64` (`inkling2`) or `batch_slots=8` (`deepseek41`) uncapped on a single-user 32 GiB GPU:** Costs `46 s` extra load time (`58.9 → 11.7 s`) on `#46` and `-28.6%` coding (`29.0 → 20.7 tok/s`) on `#38`; always cap with `--max-running 2` (`#45–#46`) and `--max-running 1` (`#37–#39`).
- **Keep `InklingModel::take_room` free-VRAM fast path (`basalt`):** Without checking `room0 >= keep + bytes`, wide prompt chunks evict `266` experts even with `14.2 GiB` free (`-33.8%` prefill regression).
- **Never transcode `hy4` `DFly2` shortlist `lm_head` to `FMT_Q8ROW`:** Routes to scalar `linear_h_ref`, whereas `HY4_INT8_MMA=2` already runs native `m16n8k32` INT8 Tensor Cores on `S_K`.
- **Skip Basalt batch `ExpertTier` promote (`c-d5001e12`):** Upstream PR `#1051` measured `-4%` decode regression.
- **Never raise Basalt `--draft-experts` above `32` on 32 GiB VRAM:** Starves main-model VRAM expert residency.
- **Never cherry-pick `tandem.cpp` PR `#5`:** Regresses real NVMe 16K TTFT by `30–40%`.

### Qwen4-35B-A3B NVFP4 (`strata-q4-lite.exe`), BasinKV, Looped Depth & Dec 3–5 Wave 1–3 Guardrails
- **NEVER use `k8v4` or `q4_0` KV on Qwen4 `512K`/`1M` (`#30–#33`):** BasinKV (`zellige-ai/basinkv`) proved Qwen4 applies `attn_k_norm` to `K` while leaving `V` unnormalized (`6.1×` channel-crest outliers, `pos0_norm = 129.1` vs `8.8`). Synthetic RULER needles pass `100%`, hiding a catastrophic **`83.3% → 33.3%`** 18-turn hidden-`pytest` coding collapse and dragging `#30` (`512K`) to `350.6 tok/s` (`69.0%` acc) and `#32` (`1M`) to `397.1 tok/s`! Always use **BasinKV Rotated `INT8`** (`STRATA_KV_ROT=1`, `--kv int8 --kv-resident 131072`) + `STRATA_KV_PREFETCH=1` + `STRATA_BATCH_QSA_STREAM_OPT=1` → **`720.2 tok/s`** (`#30`), **`754.5 tok/s`** (`#31` 512K+V, **`2.15×`**), **`755.2 tok/s`** (`#32` 1M peak, **`1.90×`**), and **`751.1 tok/s`** (`#33` 1M+V, all `82.4%` acc!).
- **REJECTED: `vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw` (Dec 5 Negative Receipt):** Uses mixed per-expert `K` bit-widths inside single layers (`L00/L01/L09–L13`), which is **hard-refused by Basalt** and incompatible with all 6 compiled CUDA engines; requires private `exllamav3`/`tabbyAPI` forks without CUDA graphs (`~4.5–7×` slower decode); measures **worse quality** (`KLD 0.0290` / `93.70%` Top-1 vs RadixArk NVFP4 W4A8 `KLD 0.0196` / `95.69%` Top-1); and drops DFlash2, Looped `T=3`, `512K–1M` Rotated INT8, and Vision.
- **NEVER enable `--rope-scaling yarn` on Qwen4 `512K`/`1M`:** The `past trained context of 262144` log warning is a false alarm — Qwen4 GGUF is natively trained to `1,048,576` tokens (`rope_type: "default"`). Enabling YaRN corrupts native 1M RoPE.
- **NEVER pass `--no-prefill-borrow` with `--prefill auto`:** `generate.cpp` silently forces chunk size `2048` unless an explicit chunk is passed (`--prefill 8192 --no-prefill-borrow` on text, `4096` on Vision/Looped). Without `--no-prefill-borrow`, Qwen4 falsely borrows `4,490–4,831` expert slots and thrashes **`357 GB/session`** of SSD reads on tiny turns even though all `10,240/10,240` experts fit in VRAM!
- **NEVER omit `delta_rms_match` on Looped Qwen4 `T=3` (`#34–#35`):** Skipping per-stream `delta_rms_match` breaks hidden-state norm calibration across recurrent core passes `p=1..2`. Also prefer native CUDA `loop_adapter.cu` (`419.4` / `435.6+V tok/s`, `79.2–81.2%` DF2 acc, `0` LoRAs) over the Python/vLLM/MLX reference prototype (`jasontitus/loopedqwen`) on Windows RTX 5090.
- **Do NOT replace `strata-q4-lite.exe` with standalone `BasinKV+llama.cpp`, `maya-qwen4moe`, or a duplicate `43.1 GiB` `.basalt` pack (`Qwen4-Basalt-NVFP4`) on tight-disk single-5090 rigs:** `BasinKV+llama.cpp` lacks Blackwell NVFP4/DFlash2 (`~5–7×` slower decode, Windows Experimental); `maya-qwen4moe` v1.2.0 GPU backend is incomplete preview; `Qwen4-Basalt-NVFP4` is strong when disk is unconstrained (and its dynamic 768-row context vocab is worth porting) but duplicates `43.1 GiB` of weights vs `0 GB` extra disk for `strata-q4-lite.exe` (`730.7–755.2 tok/s` / `17.0K` W4A4 prefill).
- **NEVER launch Maya `hc3_rows_kernel`/`hc3_kernel`/`hc2_kernel` without `#1545` cooperative-launch + barrier-free fallback:** Co-scheduling under DFlash2 (`#22`) causes 100%-GPU spin-barrier deadlocks.
- **NEVER compile `maya-hy4f` (`hy4f.cu`) with global `--use_fast_math`:** Introduces precision drift across RMSNorm, RoPE, absorbed MLA softmax, router, and MTP; use `--ftz=false --prec-div=true --prec-sqrt=true` (`TensorFold 10702d2ac`).
- **NEVER set `STRATA_PREFILL_STREAM_MIN=64` on `IQ3_S` models:** It fixes the `3.81×` `<3072`-tok prefill floor on Hadamard-folded `TQ1_0` Gyro-S (`#8–#9`, `#36`) ONLY.


### Dec 6 Waves 1–4 Bisected Guardrails, PDL Audit & WDDM Hardware Probe (`G6-09`–`G6-14`, `B1`, `K10`, `04d3a60`)
- **`G6-09` (NO Hardware L2 Persisting Window ON by default on RTX 5090 — `K1`):** `cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE)` + `ACCESS_POLICY_WINDOW` regressed matched ABBA across all tested profiles (`#22` `-0.6%..-2.7%`, `#9` `-1.1%`, `#13` `40 MiB` `-2.1%`). Shrinking the dynamic `96 MiB` L2 pool hurts MoE/dense reuse more than KV pinning saves. Kept strictly opt-in (`BASALT_L2_PERSIST_MB=0`, `HY4F_L2_PERSIST_MB=0`).
- **`G6-10` (NO `STRATA_NVFP4_LDS_NT8=1` for single-user Qwen4 verify — Wave 3C):** `NT=8` jumps `native_down_lds_kernel` from `64 → 120` registers/thread, halving SM occupancy for `256×8` MoE where an 8-token verify window averages `1.3–2.0` hits/expert: regressed `#16` 8-arm mirrored ABBA **`-4.2%`** (`441.0 → 422.4 t/s`; `-5.3%` with `SCALE_LUT`). `STRATA_NVFP4_SCALE_LUT=1` alone was neutral (`-0.5%`). Both kept opt-in (`0` default).
- **`G6-11` (NO V Rotation on Qwen4 4-bit KV — Use `--kv nvfp4_rk`, NOT `nvfp4` / `nvfp4_qat` — Wave 4A):** Both upstream `--kv nvfp4` (rot K+V) and `--kv nvfp4_qat` (unrot K+V) diverged from FP16 at char 73 (`13.0%` match) due to Qwen4's `6.1×` unnormalized V channel outliers. Keeping K/Q Hadamard-rotated while leaving **V unrotated + fused `gated_merge`/`attn_q8`** (`--kv nvfp4_rk`) restored **`100.0%` exact FP16 char match (`562/562`)**, `100%` 50K dual-needle recall, **`+11.4%` faster decode than INT8 at 50K (`951.5` vs `854.2 tok/s`)**, and **full `1,048,576` (1M) ALL-VRAM residency** (`8,990 MiB` free on RTX 5090).
- **`G6-12` (NO `STRATA_VHEAD_BITPLANE=1` or `STRATA_DENSE_I8_TC_MIN_T < 9` on Qwen4 `#16` — Wave 1 `Z3/Z4`):** 8-arm mirrored ABBA proved:
  - `STRATA_VHEAD_BITPLANE=1`: **`-15.0%` regression** (`447.6 → 380.9 t/s`; `5.42 → 6.56 ms/round` code, `7.44 → 7.79 ms/round` math; Stage-2 tile-survival spikes on Qwen4 outliers).
  - `STRATA_DENSE_I8_TC_MIN_T=2 / 4`: **`+5.0%..+20.7%` SLOWER per verify round** (`7.44 → 7.81/7.94 ms/round` math, `5.47 → 5.89/6.34 ms/round` prose) AND breaks bit-exact greedy parity (which caused a deceptive `+41%` tok/s jump on one code prompt purely from trajectory drift to higher draft acceptance, even while true `ms/round` regressed `5.42 → 6.54 ms/round`!). Keep `MIN_T=9` default.
- **`G6-13` (Basalt `--exp` `Z1–Z2` flags on `#22` — Keep Stock `--ple-io ram`):** `ple_dev=2` verified `0` mismatches (`0.05s` registration on Win11 WDDM), but 8-arm screen + 6-arm mirrored ABBA showed `ple_dev=1` (`-0.5%`), `head_pf=32` (`-0.7%`), `ple_side_ar=1` (`+0.24%`), and the trio (`+0.25%`) — all neutral/negative vs stock.
- **`G6-14` (Win11 WDDM Hardware Capabilities Receipt — `K10`):** Probed RTX 5090 CUDA 13.5 Win11 WDDM (`TccDriver=0`): **`CU_MEM_ALLOCATION_COMP_GENERIC=1` succeeds on 2 MiB VMM (`rc=0, actual=1`)**, `HOST_PINNED` VMM (`gran=2 MiB`), `L2=96 MiB` (`MAX_PERSISTING=60 MiB`), while `CAN_USE_HOST_PTR_FOR_REG_MEM=0`, `CONCURRENT_MANAGED_ACCESS=0`, `PAGEABLE_MEMORY_ACCESS=0`, and `HOST_NATIVE_ATOMIC_SUPPORTED=0` (confirming why Linux `HOST_2M_PTE=uvm/vmm` cannot work on Win11 WDDM).
- **`B1` (SASS PDL Audit — 12,837 Kernels Across 3 Binaries):** `tools/check_pdl_order.py` caught and fixed a **live hoisted `LDG.E.CONSTANT` of `lat` (`p+16`) at `/*0240*/` above `/*03b0*/ ACQBULK`** in `basalt::models::inkling2::head_step_kernel` (`dspark.cu:434`, caused by `__restrict__` on live producer inputs). Fixed by dropping `__restrict__` on `lat`, `approx`, `x`, and `logits`; re-verified `0` live pre-`ACQBULK` loads and `LOCAL:0` across all `18,340` kernels in all 5 rebuilt binaries (`43e5f657ad53`, `c12b40e58836`, `5b3e28655bdc`, `c3d6207c7006`, `bc1d0ff7bd77`).
- **Win11 WDDM `ar_handoff` CPU–GPU Deadlock Fix (`basalt` `execution.cpp`):** Upstream `--kv nvfp4` deadlocked for 60s on its first verify window because `Verifier::run_begin()` called `taps_hook_()` (cold lazy CUDA module load in `dflash2.commit_after`) while `exec_[8]` was already spinning on `wait_flag_ge(h_flag_, 1)` before `ar_handoff()`. Raising `ar_handoff()` right after `cudaStreamQuery(cs_)` and before `early_sample`/`taps_hook_()` completely eliminated the WDDM AB-BA deadlock.
- **3-Term Residual A4 Prompt Experts (`K3` Audit):** `basalt` already runs 2-term residual A4 (`TWO=true`) on `inkling2`/`gemma4` and calibrated 1-term TMA W4A4 on Qwen4 (`34.4K tok/s`, `100.0%` FP16 match, `100%` 50K needle recall) — skipped adding 3-term on Qwen4 to avoid `2–2.5×` prefill regression.

### Dec 7 Phase 7 Bisected Guardrails (`G7-01`–`G7-03`, `a84355a`)
- **`G7-01` (NO `bt=3` 192-tok/block tile on TMA NVFP4 MoE `DOWN`):** `GATE=true` already uses `kGateTiles=3` (`98.3 KiB` SMEM). `DOWN` requires an extra `18.4 KiB` epilogue staging buffer for persistent-CTA overlap (`92.2 KiB` at `bt=2`); `bt=3` needs `119.8 KiB > 99 KiB` hardware SMEM max on `sm_120a`.
- **`G7-02` (NO `FP8_NB=64` or `stages/4` in `block_scores_fp8_kernel`):** `FP8_NB=64` spilled `STACK:288` at `__launch_bounds__(256, 2)` and regressed `pp16K` `32.6K → 28.7K` (`-11.9%`) and `pp512K` `25.4K → 24.1K`; dropping to `FP8_NB=32` cut stack usage to `24 B` (below BF16's `32 B`) and lifted `pp512K` to **`28,070 t/s` (`+6.7%` vs BF16)**. `stages/4` doubled query fragment reloads and cost `-710..-960 t/s`; keep `FP8_NB=32`, `stages/8`, and `reach > 40960` auto crossover (`BASALT_QSA_SCORE_FP8=1`).
- **`G7-03` (NO Bitonic Sort Below `256K` & NO `<=256K` L2 `sel_win` Clamp):** Running 45-barrier bitonic sort at `<=256K` regressed `pp128K–256K` by `-5..-7%`, and clamping `sel_win` on `256K` pools (`m.max_blocks <= 65538`) dropped `#22` `pp64K/128K` by `-4%`. Keeping the 2-barrier bitmap emit for `n_bid <= 65536` + warp-synced bitonic sort for `>256K` and restricting `<=48 MiB` L2 clamping to `m.max_blocks > 65538` gave zero regression on `#22` (`32,386 / 31,913 t/s`) while unlocking **`28,070` @ 512K** and **`24,971` @ 768K** on `#24`.

### Dec 7 Phase 8 Bisected Guardrails (`G8-01`–`G8-03`, `875cb4c`)
- **`G8-01` (NO `BASALT_LD256_SK=1` by Default on `dense_sk_kernel`):** 4-arm 2-rep isolation on `#22` proved `L1/L2::evict_first.v8.b32` on `dense_sk_kernel` regressed **`-2.4%`** when paired with `BASALT_LD256_HEAD=1` (`696.3` vs `709.3`) because `dense_sk` weights reuse L2 across windows unlike the cold `508 MB` LM head. Also on `sm_120a`, `.L2::evict_first` is valid only on 256-bit `.v8.b32`/`.v4.b64` loads, never 128-bit `.v4.u32`. Kept `BASALT_LD256_SK=0` (opt-in).
- **`G8-02` (NO Raising `kVerifySegMaxT` to `16` & NO Mega-Graph Host-Sync Rewrite):** `verify_kernels.cu` holds two live `CommitPre<kVerifySegMaxT> cur, nxt` structs (`128 → 192` FP32 regs/spills at `T=16`), `hc_fused` PTAB / `dec_gdn_rec` / `head_keep_d_` fast paths require `n <= 8`, and solo graph pools would double (`48 → 96 MiB`/session). Meanwhile `DecodeEvents` proved the total verify→draft host gap is only **`36 µs`** (`verify>draft = 22 µs`, `idle = 14 µs`, `<0.7%` of a window), so Mega-Graph host-sync elimination has near-zero ROI.
- **`G8-03` (NO `CK=32` BF16-Control GDN Prefill & NO `.L2::256B` on Strided 64B `V` Loads in `gdn_prompt.cu`):** A hybrid `CK=32` GDN prefill kernel with block-recursive `4→8→16→32` inverse + BF16 `solve`/`mqk` hit `REG:137` (`>128` cliff vs `109` for `CK=16`), dropped ring depth `ST=4→3`, capped prepare to `2` CTAs/SM (`42 KB` SMEM), broke Gate 2 greedy parity via BF16 `solve`/`mqk` rounding, and regressed `64K` prefill (`1,965.5 → 1,978.6 ms`); reverted cleanly (`ninfer` `CK=16` is already only `~3.3%` of prefill time). In `gdn_chunk_kernel`, apply `.L2::256B` (`cp16_256`) ONLY to contiguous `QkTile`/`ControlTile`, keeping strided 64B `V` rows (`16 KB` stride) on plain `cp16` to avoid 4× L2 prefetch overfetch.

### Dec 8 Phase 9 Bisected Guardrails (`G9-01`–`G9-03`, `f0fa34f`)
- **`G9-01` (NO `int4_g32` or `hi5` Certified Screen for `top_k=20` on `head_i8`):** Direct simulation on real `Qwen4-35B-A3B-NVFP4.basalt` `head_i8` weights (`W std=32.23`, `ws median=5.46e-4`) proved `int4_g32` (`98–100%` survivors) and `hi5` (`41–99.7%` survivors) collapse completely on Qwen4's default `top_k=20` sampling. Use **`hi6` (`1536 B/row = 75%`)** with `min(L1, L2)` sound bounds (`0.00–0.29%` survivors at `k=1`, low at `k=20`) and leave `head_->i8()` untouched (`dflash2` reads it directly).
- **`G9-02` (Use `ld_evf_u4` `.nc`, NOT `__ldcs`, for 128-bit `top` Loads on `sm_120a`):** On Blackwell `sm_120a`, `.L2::evict_first` is illegal on `.v4.b32` (`ptxas` requires `.v8.b32`/`.v4.b64`), and A/B proved `ld_evf_u4` (`ld.global.nc.L1::no_allocate.v4.u32`) beat `__ldcs` across `conv`, `prose`, `DiffMirror`, and `JsonCopy`.
- **`G9-03` (Full-Window Gate on Hot Copy-Streak DFlash2 Bypass):** Bypassing DFlash2 on a hot suffix streak with `pre_k >= 4` shrank verify windows from `T=8` to `T=5` and regressed live `DiffMirror` by **`-1.4%`**. Require full-window `pre_k >= max_window() - 1` alongside `sfx_streak_ >= 2 && pre_match >= LONG_ORDER (8) && lookup_rate >= 0.90`.
- **`G9-04` (Audited & Skipped `AlbertCodex/meb-e8-kv` for RTX 5090 `nvfp4_rk` — Future Sub-4-Bit Reference Only):** Bădoiu–Clarkson MEB block pruning drops to **`0.0%` skip on real prompts** (Cauchy–Schwarz ~5× too loose in 256D), algebraic Voronoi $E_8$ decoding (~180–220 ops/8 elems) exceeds Blackwell's FLOP/byte ridge (`~6%` BW), and CUDA Voronoi lacks GPU write/prefill kernels. Keep write-side **unbiased radial K scaling** ($\alpha_K = \|k\|^2 / \langle k, k_q\rangle$) and **per-block $\mu_K$ centering** only if ever building a 2–3 bit K tier for VRAM-starved 8–16 GB GPUs or >2M context.

### Dec 8–9 Phase 10 & Phase 11 Bisected Guardrails (`G10-01`–`G11-03`, `c69c6aa`)
- **`G10-01` (Keep `split_d_kernel` at `PIPE=false` in `qsa_prompt_union.cu`):** Software-pipelining `kf[2]/vf[2]` in `union_attn_kernel` (`__launch_bounds__(256, 1)`) won **`+2.42%`** on `pp64K`, whereas applying it to gather-bound `split_d_kernel` (`__launch_bounds__(256, 2)`, 128-reg budget) showed `-0.26%` noise on `pp256K`; keep `PIPE=true` only in `union_attn_kernel`.
- **`G10-02` (Win11 WDDM `CU_MEM_ALLOCATION_COMP_GENERIC=1` Hardware Receipt — Future Large-BF16 Reference Only):** Direct RTX 5090 Win11 WDDM microbenchmark (`256 MiB` cold-L2 flush `> 96 MiB` L2) proved hardware `COMP_GENERIC=1` yields **`6,435 GB/s` (`4.03×` vs `1,598 GB/s`)** on all-zero pages and **`2,027 GB/s` (`1.27×`) / `1,975 GB/s` (`1.24×`)** on SM-written `12+4` split planes (`98%` / `90%` zero `hi4`). Not wired yet because all shipped profiles quantize large weights (NVFP4/INT8/FP8/Q6_K); ready for any future large-BF16 profile.
- **`G10-03` (Skip `head_topk` `56→32` Column Trim):** `head_topk` is memory-BW bound scanning the `84.6 MiB` INT8 table once for any `<= 64` columns (`<0.03 ms` delta at multi-graph cost).
- **`G11-01` (NO `GateUpBulk1`/`2`/`K4`, `DownBulk4`, or `Down512` in `moe_tile.cu`):** `GateUpBulk1`/`2` drop to 2 warps/SM; `GateUpBulkK4` breaks 1-ULP batch invariance; `DownBulk4` (`2` CTAs/SM: `609.1 / 1295.9 / 476.7`) and `Down512` (`1` CTA/SM: `610.4 / 1291.6 / 475.1`) both lost to **3-CTA/SM `Down`** (`611.9 / 1296.3 / 479.5`) in 6-leg isolation ABBA. Keep `GateUpSmall512` (`KS=512, NS=2`, `EVF_=true`) + 3-CTA/SM `DownEvf` (`KS=256, NS=2`, `EVF_=true`).
- **`G11-02` (NO `window_gemm` SM120 DSMEM Cluster Split-K):** Verified 100% bit-exact (`window_gemm_parity` `T=1..131`), but 6-leg mirrored ABBA (`0-4-8-8-4-0`) was flat at `ks<=4` (`630.8/1336.8/493.5` vs `631.2/1336.3/494.4`) and negative at `ks<=8` (`630.2/1333.7/492.5`) because RTX 5090's `96 MiB` L2 (protected by MoE `L2::evict_first`) already holds the `~128 KB` split-K workspace while cluster-8 constrains GPC scheduling on 170 SMs. Reverted cleanly.
- **`G11-03` (NO `BASALT_I8_RASTER=8/16` Override):** Default rasterization beat both `8` and `16` on `pp65536`; keep default.

### Dec 9 Phase 12 Bisected Guardrails (`G12-01`–`G12-03`, `cdceb91`)
- **`G12-01` (Keep `BASALT_MAIN_DEFAULT_PRIO=1` Default on Windows 11 — `#2004`):** Promoting `cs_`/`cm_`/`lz_s_` to `cs_greatest` (`-5`) in `verify.cpp` (`o.batch > 0`) eliminated priority separation for `sh_hi_`/`qs_`/`ring_hi_` (`QSA q+q-idx` doubled `0.05 → 0.09 ms`), starved priority-0 `dflash2::early_`, and caused repeating ~55 ms Win11 WDDM beat stalls (`T=8` verify med `5.731 → 5.027 ms`, `-3.7%..10.1%` solo & `-2.7%` 8-slot). Keep `cs_prio=0` default (`BASALT_MAIN_DEFAULT_PRIO=0` opt-out).
- **`G12-02` (Keep Default FP32 Indexer on `#24`; Document `--indexer-fp8` as Opt-In Deep-Context Flag):** `--indexer-fp8` (`#1739`/`#1753`) saves **`0.93 GiB`** at 1M (`7.09 → 6.16 GiB`), passes **100%** `98.6K` & `462.2K` dual-needle+sum recall, and boosts **462.2K decode `+7.6%` vs P11 (`643.7` vs `598.4 tok/s`, `+59.6%` vs pre-P8!)**, but trims short-context `struct` acceptance slightly (`93.0%` vs `94.3%`, `-2.1%`). Keep FP32 indexer default for `#24` and offer `--indexer-fp8` as an opt-in flag for heavy `>256K` sessions.
- **`G12-03` (NEVER Run `nvidia-smi -l 1` During Timed Benchmarks on Win11 WDDM):** Polling NVML once per second injects a 6–10 ms WDDM GPU stall every second, skewing bench totals by `~1–2%`. Query `nvidia-smi` only before/after benchmark runs, and use `--logs` `draft.log` clean per-window medians when active desktop GUI apps are open.
