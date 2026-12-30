# Project Maya (`GLM-5.3-Flash` `Maya-S24` & Abliterated `Maya-M`, 321B-A18B 3-Tier)

**Target Models:**
- **`GLM-5.3-Flash Abliterated Maya-M`** (`#19–#22`, `Q4_K` trunk + `IQ2_S` `42 × 288` routed experts + `45L × 3-dir` runtime refusal vector `STRATA_GLM_ABLATE`, `Anbeeld` `DFlash 2 Q4_K_M`, `mmproj-F16` Vision)
- **`GLM-5.3-Flash Maya-S24`** (`94.7 GB` `Q4_K` trunk + `IQ2_XXS_S`/`IQ3_XXS`, historical A/B tuning series `7.5 → 49.5 tok/s` peak)

**Upstream Base:** `project-maya` `v1.1.86+` + `glm53-dflash-opt-v2/v3` + Dec 4–5 Wave 1–3 (`#1545` coop-launch deadlock fix, `c19311d5` Win11 pin-cap margin, `99285227` role-stop, `kindlingai-tessera 0fa6f99` 12-bit DSA top-k, `wavecut cf79f18` warp-ballot DFlash2, `de5ea33`, 36 profiles)  
**Binaries:** `strata-maya.exe` (`aec63ceb19bc`, Phase 17 `e6023ac`) & `strata-maya-vision.exe`  
**Spill Status:** **`LOCAL:0, STACK:0`** (`3,439` kernels, `0` register spills)

---

## Headline Results (Single RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

| Profile | Mode | Measured Speed | Key Telemetry |
| :--- | :--- | :--- | :--- |
| **`Maya-S24` `DFlash 2` (`v3` + 16C `WIN_CPU_MERGE` + `MAY07`)** | Turbo + 3-seg `DFlash 2` | **`44.7–48.9 tok/s`** med / **`49.5 tok/s`** peak warmed C++20 coding (**`6.60×`** vs `7.5` pre-V01!) · **`41.6–42.2 tok/s`** `T=1.0` think (`96.5%` acc) · **`47.2 tok/s`** Short24 (`+25.2%`) · **`1,939 tok/s`** 10.7K prefill (`+6.1%`) | `1.2 s` TTFT, `0.151 ms/exp` 16C physical pool, `#1366` `+370` RAM slots, `MAYA_GLM_SLOT_KEEP=1` |
| **`#22` Abliterated `Maya-M` `DFlash 2` (Dec 5 `de5ea33`)** | `IQ2_S` + 45L ablate + **`#1545` fix** + `Anbeeld` DF2 | **`35.0 tok/s`** math (`97.0%` acc) · **`33.0 tok/s`** coding (`90.3%` acc) · Dec 5 A/B: **`Anbeeld` `33.0` (`80.9%` acc)** > `peasantsmith` `31.9` (`80.5%` acc) | `#1545` cooperative-launch deadlock fix + 12-bit DSA top-k + warp-ballot DFlash2 + `40.95 GiB` pinned DDR5 (kept `Anbeeld`) |
| **`#19` Abliterated `Maya-M` Turbo** (`S24` hist.) | 1-Tok KDA+DSA-FFN Graphs | **`29.4` math / `27.2` code** (`Maya-M` `IQ2_S`) · **`39.8–40.4 tok/s`** (`S24` coding) | `MAYA_GLM_FETCH_EARLY=1`, `SPLIT_SHARED=1`, `MV_BF16_W1=1`, `0` verify clashes |
| **`#20` Exact Lossless** (`S24` hist.) | `0` skipped experts (`100%` exact) | **`11.9–12.9 tok/s`** (`13.3` peak, `S24`) | `76%` pinned (`VRAM + DDR5 = 64.2–64.8 GB`), `0.115 ms/exp` Zen 5 AVX-512 |
| **`#21` Multimodal Vision** (`S24` hist.) | `VLEND` / `VRECLAIM` GPU ViT | **`22.7 tok/s`** GPU vision (`38+` text `S24`) | `0` idle ViT VRAM (`--prefill 16384` shrinks borrowed expert tail) |

<img src="../../charts/maya-1socket-ab.png" alt="Maya #36 DFlash2 1-Socket 9950X3D and AVX-512 A/B Receipts" width="820" />

<img src="../../charts/hybrid-tier-breakdown.png" alt="Hybrid MoE Exact vs Fast Decode and Live Cache Hit Rates" width="820" />

---

## Key Source Optimizations

1. **Wired Unwired 2nd-Gen Zen 5 AVX-512 VBMI+BITALG+VNNI Kernels (`native_expert.cpp`, [`src/maya_avx512_and_window_skip.cpp`](src/maya_avx512_and_window_skip.cpp)):**
   - Hand-written AVX-512 row kernels (`iqv_z512_rows` using `vpshufbitqmb` + `vpdpbusd` for `IQ2_XXS`/`IQ2_S`/`IQ3_XXS`/`IQ4_XS`) were present in upstream but unwired in `pick_rows` / `pick_rows1`; wiring them (with 306-vector bit-exact startup verification + MSVC `__cpuidex`/`_xgetbv` fix) dropped 9950X3D latency to **`0.115 ms/expert`** (faster than PCIe Gen5 x16's `0.134 ms/expert`).
   - Guarded GCC inline-asm barriers in `exl3_cpu.cpp` with `#if defined(__GNUC__) || defined(__clang__)` for clean zero-spill MSVC `/arch:AVX512` `vnni_k8` builds (`0/34,560` differ).
2. **Verify-Window Turbo Skip Fix (`V01`) + `kWinScratch = 32` (`V31`) + 1-Socket `WIN_CPU_MERGE`:**
   - Fixed `glm_window.cu` passing hardcoded `8, 0.0f, 0.0f` into `gf::moe_route(...)` (ignored `F->disk_skip_w` and `F->miss_w` on `#36`), jumping `#36` `DFlash 2` from **`7.5 -> 36.1 -> 42.6 -> 49.5 tok/s` peak (`6.60×`)**!
   - Enlarged per-layer GPU scratch `8 -> 32` slots to eliminate 45-layer `clash` double-executions, and gated `batch_fetch`/`route_fused` on `F->ram_resident` so `94.7 GB` `Maya-S24` runs safely on `64 GiB` DDR5.
   - **1-Socket 9950X3D tuning (`+19.0%`):** Switched from 256 GB Xeon defaults (`WIN_LANES=1`, `DFLASH_GPU_STAGE=1`, `PROMOTE_MIN=2`) to **`WIN_LANES=0 + WIN_CPU_MERGE=1 + WIN_ALLCPU_MAX_T=16 + DFLASH_GPU_STAGE=0 + PROMOTE_MIN=1`** (`+34` VRAM slots, `+635` pinned DDR5 slots, `34.8 -> 41.4 tok/s`).
3. **`DFlash 2` `v2` Fused Kernels & 3-Segment CUDA Graphs (`glm_dflash.cu`, `glm_window.cu`):**
   - Fuses `qkv_rope_norm`, `gate_up_swiglu`, `rmsnorm_add`, `argmax` (`-180` launches/round), batches KDA (`4T -> 2` launches, `144` `(H, T)` CTAs) + DSA prep (`5T -> 5`), exact `T=9` GEMV, `MV_BF16_W1=1`, and CUDA-graph-safe concurrent shared-expert side stream (`MAYA_GLM_SPLIT_SHARED=1`).
4. **All-GPU `INT8` MLA (`E10`) + Prefill & `Second-Sight` NVMe Cache (`V02`, `TF4`):**
   - `--kv-streaming off` keeps all 11 DSA layers (`1.05 GiB` @ 128K) in VRAM, freeing `+5.9–6.6 GiB` of host pinning for DDR5 experts (`76%` total pinned residency) and unlocking batched Tensor-Core `mla_attend_batch`.
   - `MAYA_GLM_CKPT_EVERY=32768` + `MAYA_GLM_PREFILL_MIN=96` (`48` on Exact) halves cold-prompt SSD sweeps and cuts short follow-up TTFT **`3.1–3.3 s -> 1.3–1.7 s` (`0` VRAM eviction)**.
   - **`TF4` (`Second-Sight` + `16 MiB` pinned H2D restore):** `0` cold SSD write stalls + `3×–5×` faster repeated-prefix NVMe restore.
   - **`V17`/`V18`:** `seq_cst` worker wakeup, Windows CCD0 affinity (`MAYA_GLM_CPU_PIN=1`), `8000 µs` spin, and overlapped NVMe reads + CPU expert compute.

5. **Phase 4–5 `v3` & Dec 4–5 Wave 1–3 (`a25df6c`):**
   - Ported **`B1` (`MmSystemCacheWs`)**, **`Basalt PR #584` (`SetThreadGroupAffinity`)**, **`TF5`**, **`Basalt PR #929`**, **`Basalt PR #1082`**, `MV12_OPT`, `KDA_CONV_V4`, `MAYA_GLM_PREFILL_ATTN=mma64`, `#1337` 1-pass DSA, `#1366` DXGI pin cap (`+370` DDR5 slots), `MAYA_GLM_SLOT_KEEP=1`, isolated `/arch:AVX512` EXL3 CPU TU (`M12`), and `MAY07` short-gen window clamp (`+25.2%` Short24).
   - **Dec 4–5 Critical Stability & Kernel Upgrades:**
     - **P0 Deadlock Fix (`project-maya PR #1545`):** Wrapped `hc3_rows_kernel`/`hc3_kernel`/`hc2_kernel` in `cudaLaunchCooperativeKernel` + barrier-free `hc_kernel` fallback, fixing 100%-GPU spin-barrier deadlocks when co-scheduled during DFlash2 (`#21`).
     - **Win11 Pin-Cap Margin (`c19311d5`):** Added `max(1.5 GB, 3%)` WDDM safety margin + post-refusal `cudaMalloc` liveness step-down against GPU context wedges on 64 GiB DDR5.
     - **Single-Pass 12-Bit Shared-Histogram DSA Top-K (`kindlingai-tessera 0fa6f99`) + Warp-Ballot Top-16 DFlash2 (`wavecut cf79f18`) + `dflash.logit_scale` / transposed codebook compat (`RustingStrata d676b1fbf`) + lifted V100-only `major==7 && minor==0` gate in `glm_window.cu` + `#1417/#1565/#1547` + shared CUDA runtime.**
     - **Serve:** `MAYA_GLM_REPLY_REUSE=1` (`#1526`), `99285227` opt-in role-stop, `2eeaf2e6` / `#1529`, graceful `QUIT` reload (`bc3b273d`), stray `<tool_call>` rescan, and UTF-16 surrogate/CRLF sanitization (`7035440f`).

---

## Do Not Re-Try (32 GiB VRAM + 64 GiB DDR5 Guardrails)

- **NEVER add a redundant consumer `__threadfence()` inside `exl3.cu:pair_last` on CUDA (`M07`):** On NVIDIA `sm_120a`, the producer already issues `__threadfence()` before `atomicAdd` and consumer reads are `*(volatile const float*)` (bypassing L1 coherently). Removing `#if defined(MAYA_USE_HIP)` added a redundant `MEMBAR.GL` per `(gate, up)` pair and regressed `#36` **`-5.2%` to `-13.5%`** across every workload (`43.9 → 41.6` greedy, `51.7 → 47.1` sampled, `35.5 → 30.7` post-pf decode); reverting restored **`44.7` med / `49.5` peak tok/s**.
- **NEVER call `cudaStreamQuery(F->cs)` from Maya's concurrent `fast_service` thread on CUDA WDDM (`glm_fast_path.cu:5856`):** Live RTX 5090 A/B measured a **`-38.1%`** coding regression (`41.92 → 25.96 tok/s`) and **`-60.8%`** warmup drop (`24.81 → 9.72 tok/s`) from cross-thread `CUcontext` mutex contention against main-thread graph launches. Keep strictly `#if defined(_WIN32) && defined(MAYA_USE_HIP)`.
- **`MAYA_GLM_RAM_RESIDENT=1`:** Unsafe on 64 GB DDR5 (`Maya-S24` is `94.7 GB`).
- **`MAYA_GLM_DFLASH_GPU_STAGE=1`, `WIN_LANES=1`, `PROMOTE_MIN=2`:** `-19%` slower on 1-socket 9950X3D + 32 GB RTX 5090.
- **`MAYA_GLM_DECODE_CHUNK=4096`:** `-12%` to `-14%` prefill regression on Blackwell L2 (keep `256`).
- **`117.7 KB` dynamic smem `moe_gate_up_kernel` (`#1337`):** Exceeds Blackwell's `99 KB` hardware limit.
- **`DSpine` over `DFlash 2`:** `-14%` to `-19%` regression on RTX 5090.
- **Never force-kill mid-load on Win11 (`G15-03`):** Allow generous startup timeouts and stop gracefully.

---

## Dec 11–16 Phases 13–17 & Audit Wave 6 Receipts (`e6023ac` / `aec63ceb19bc`, `3,439` Kernels, `LOCAL:0, STACK:0`)

1. **Phases 13–16 (`#1547`, `#1717`, `#1719`, `exllamav3 #764`):** Replaced 202 single-GPU `cudaSetDevice` calls with `glm_set_device()` (cold math `23.8 → 30.3`), added `__grid_constant__` `write_ints512_kernel` small-H2D elimination (`#1717`), restored AVX-512 `_mm512_dpbusd_epi32` VNNI (`#1719` + `ik_llama #3155`), and excluded prefill from decode expert hotness (`exllamav3 #764`).
2. **Audit Wave 6 (`W6-05/06`) Hardening (`ea6743e`):** Fixed Win32 IOCP `DirectFile` UAF (`CancelIoEx`/drain on close + `kNudgeKey` loop), `min_p > 1.0` OOB & `sample_verify` empty-history crash, capped `LayerGraphs` LRU (`512` entries, fixing unbounded `cudaGraphExec_t` VRAM leaks), and fixed quadratic `buf.find('\n')` stdin scanning — jumping `#14` to **`31.6` cold / `59.0 tok/s` warm math**.
3. **Phase 17 Track 2 Zen5 Dual-CCD Barrier, LPT MoE, FMA RoPE & Atomic Shutdown (`e6023ac`):**
   - Ported `ik_llama #2988/#3000` **2-level CCD-grouped barrier + LPT largest-expert-first CPU MoE** for Ryzen 9 9950X3D, `wavecut b665e8700` exact FMA RoPE in `native_rope.cu`, and Track 0 atomic `_SPAWN_LOCK`/`_ENDING` shutdown latch (`0.5`), lifting `#14` to **`32.9` cold math (`+4.1%` vs W7, `+38.2%` vs P13) / `63.1 tok/s` warm math (`+6.9%` vs W7, `+80.3%` vs P13, `96.6%` acc!) / `42.2 tok/s` warm coding**!
   - Also implemented opt-in Windows unpinned overflow RAM tier (`MAYA_GLM_UNPIN_RAM_GB`), early-layer `disk_skip` exemption + weight renorm (`MAYA_GLM_DISK_SKIP_LAYER`), and demand-preempted NVMe lookahead — kept **opt-in (`0` default)** on 64 GiB DDR5 per guardrail **`G17-02`** (enabling them together by default regressed cold math `31.6 → 15.8 t/s`).

---

## Dec 20 Tier-2 Upgrades (`a5448a6` / `f47860ae7797`, `3,439` Kernels, `LOCAL:0, STACK:0`)

- Ported **`project-maya#2007` Zen5 AVX-512 `vpmovqd` sign-packing** (`iq1v_rows.cpp`, `iq2v_rows.cpp`), `glm_event_wait.hpp` Windows wait oversleep/spin overflow fix (`16c9b478`/`142afcc8`), MCP `::` tool-name HTTP 400 fix (`fbff62e5`), `#1794` multi-tool batch `loop_guard` (`ccb009bd`), cached `DS4_IQ_AVX2` (`c3ca271b`), and Hy4 warmup bounds (`178fdab0`).
- **Live `#14` Tier-2 Receipt (`strata-maya.exe` `f47860ae7797` + `strata-maya-vision.exe` `08aa27a2caf7`, `5,223` vision kernels `LOCAL:0`):** Warm OS-cache load dropped **`28s → 14s` (`-50.0%`)**, exact `1591` verified (`15.0` cold / `29.8` warm wall, `17.7` coding engine at `91.2%` hit after `#13` eviction).

---

## Dec 22–23 Phase 21 Waves 3B + 5C: `project-maya v1.2.35` + `#2070` / `#2071` (`ba56d38`, `31e8c85c906f`, `3,445` Kernels `LOCAL:0`)

1. **Wave 3B (`v1.2.35` sync + Win11 EcoQoS `0x1|0x4` + high-res waitable timer):** Rebased `strata-maya.exe` onto `mw00/project-maya v1.2.35` (`12+` merged Blackwell/Zen-5 PRs), lifting `#3` GLM-5.3-Flash 321B warm math from `60.3 → 70.8 tok/s` (**`+17.4%`**, **`9.44×`** vs pre-V01 `7.5`).
2. **Wave 5C (`#2070` + `#2071` CUDA Kernels, `3,445` kernels `LOCAL:0`):** Surgically ported `#2070` (bank-conflict-free 32 KB XOR-swizzled SMEM `recon_rows_kernel`, `3 blocks/SM`) and `#2071` (strict-FP32 `mla_attn_mma64_kernel` deferred `Lat8Raw` Q8 dequant + software-pipelined `ldmatrix` + warp-skip rescale, plus opt-in `MAYA_GLM_KDA_WARP=1|4|8`), cutting 7.3K uncached prefill mixer windows **`1,947 → 1,717 ms (-11.8%)`** and lifting post-7.3K decode **`22.7 → 25.2 tok/s (+11.0%)`**.

---

## Dec 23–24 Phase 22 Waves 8C–10C (`3424f11`, `43e66b97e60a`, `3,452` Kernels `LOCAL:0`)

Upgraded live profile **`#3` GLM-5.3-Flash 321B (`strata-maya.exe`, SHA-256 `43e66b97e60a`, companion `strata-maya-vision.exe` `25c9af22dbd3`, `3,452 / 3,452` kernels `LOCAL:0`)** across Waves 8C, 9C, and 10C:
- **Wave 8C (9 patches):** `#2024` smooth affine Dinkelbach `DraftPolicy`, `#1765` `NG=8` staging + GGUF `W16` prefill cache, `1d704192` `iq1v_rows`, `#1696` `8d7f81de` + mandatory `16c9b478` (`MAYA_GLM_KDA_BAK_PARALLEL` + Win32 yield-only `poll_event_wait`), `#2095` stale `DONE`, `#2098` `MAYA_START_TIMEOUT_S`, `#2109` per-request `thinking_budget`, and `#2155` `loop_guard` answer-penalty leak fix + long-period loop detector.
- **Wave 9C (`pr-2072` + `pr-2154`):** Full 9-file zero-VRAM `pdsa` scratch + `carve_dsa` warm-chunk fix (**reclaimed `+350 MiB` VRAM directly into the GLM-5.3 expert pool**, `18.67 → 19.00 GiB` VRAM experts) + sticky-CUDA fault auto-reload in `serve/{models,server}.py`.
- **Wave 10C (`_CallCloser` `#11505` + `sm_copy` WDDM bypass + full `0..128K` graphed DSA):** Stateful `_CallCloser` protecting `<arg_value>`/`<parameter=...>` spans from premature `</tool_call>` splits; Win11 WDDM `sm_copy` bypass (`MAYA_NO_SM_COPY=1` killswitch) + `cudaHostAllocMapped` in DFlash2/verify loops; and device-resident `DsaStepPos` (`set_dsa_step_pos_kernel`) + 4-regime `dsa_regime` full-layer DSA CUDA graph capture across `0..128K` (`MAYA_GLM_DSA_MIXER_GRAPH`, default ON).
- **Verified Live `#3` Results:** Warm math holds **`70.8 t/s`** (`9.44×` vs pre-V01), while live 256-tok code jumped **`8.4 → 13.4 t/s` (W9C, `+59.5%`) / `12.5 t/s` (W10C, `+48.8%`)** with **`0` DSA graph invalidations across `0..128K`**, `1,443 MiB` free VRAM, `35.0 GB` RAM pin, smoke `17*23 → 391` PASS.

---

## Dec 24 Phase 23: Waves 11B + 12B (`2bc4e12`, `82ab505489ba`, `3,453` + `5,223` vis Kernels `LOCAL:0`)

- **Wave 12B `mw00/project-maya#2014` `vec4_ok` GPU Sampler Pre-Filter (`src/kernels/cuda/sampler.cu` + 16B `sc_logits` align in `glm_model.cu`):** Cuts shared-memory atomics **~151×** on `#3` GLM-5.3's `V = 154,880` logits across single-token decode and DFlash2 verify rows (`T=1.0, top_p=0.95`). Verified `LOCAL:0` (`REG:40..64`) and **`456/456` bit-exact parity tests PASS** (376 coarse fast-path + 80 radix fallback).
- **Wave 11B CPU/Hybrid/Safety Stack + Purged Hidden Win11 Anti-Pattern (`G23-02`):**
  - Purged legacy `MAYA_GLM_WIN_PRIO` (`SetThreadPriority(+1)`) from `src/core/glm_fast_path.cu` that starved the CUDA host submission thread on Windows 11.
  - Ported `#1880` AVX-512 `Q8_K` (`400× memcmp` bit-exact), `#630` `MAYA_GLM_ROUTE_ONE`, `#1748` `MAYA_GLM_CPU_DISK_OVERLAP` + `EVICT_USAGE_TIE`, `#960` `MAYA_GLM_DEMOTE=all`/`ADMIT=all`, `#2200` (`30/30` C++ tests), NaN-safe `fclamp.hpp`, and 9 `serve/` PRs (`#2155/#2164/#2154/#2098/#2109/#2143/#1828/#1704/#1956`, `72/72` unit tests PASS; `_CallCloser` preserved; all 10 GLM CUDA files audited barrier-clean).
- **Verified Clean Idle Live `#3` Results:** **`33.0s` boot**, live 256-tok code jumped **`12.5–13.4 → 17.5` cold (`+30.6%`) / `21.0` warm greedy (`+56.7%` vs W10, `+150%` vs pre-W8 `8.4`!) / `18.6` sampled `top_p=0.95` t/s** (`58.0%` VRAM hit, `92.5%` DFlash2 acc, `0` DSA graph invalidations across `0..128K`, `1,267 MiB` free VRAM, smoke `17*23 → 391` PASS).

---

## Dec 29–30 Phase 24: Wave 14C P0 Fixes, Zero-VRAM `PROMPT_DSA`, State-Keyed Cache & `float4` Combine (`14c941c`, `e41a56404db2`, `3,461` + `5,223` vis Kernels `LOCAL:0`)

- **P0 `#2398` Token-Only `</think>` Close:** Prevents literal `</think>` text emitted inside code/prose from prematurely terminating reasoning mode (verified live).
- **Lossless `#2071/#2072` & `#2400`:** `hc_update_mix4` 32 KB SMEM (3 CTAs/SM), zero-VRAM external `MAYA_GLM_PROMPT_DSA` scratch (`0` VRAM stolen during prefill), `ev_route` CPU–GPU overlap, compact prefill buffers, and `#2400` state-keyed `GMPCACH3` prompt cache (**`1,279 / 1,375` tokens cached on Turn 2 with `STRATA_GLM_ABLATE` active**). Confirmed `STRATA_GLM_ABLATE` works cleanly with fused HC.
- **Cross-Engine & Serve:** Ported `Niko1221/Strata #12166` `0-ULP float4` MoE combine, `#2380/#2381/#2384` strict parsing, and `6b2dee31` `/tokenize`.
- **Verified Live `#3` Results:** **`25s` boot (`-13%` vs W13 `28.9s`)**, `129 pp/s` 1.3K prefill (`0` VRAM stolen), DF2 `97.2%` greedy / `62.6%` sampled acc, `70.8` math peak, `17.5–21.0` @ 40.5 GiB RAM tier (`10.4–15.8` @ 25.2 GiB), smoke `391` & literal `</think>` PASS.
