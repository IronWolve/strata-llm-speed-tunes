# Hy4-Flash (`119B SQ-64` & `220B Uncensored IQ2_XXS`, Hybrid `sm_120a` + Zen 5 AVX-512)

**Target Models:**
- **`Hy4-Flash Uncensored 220B IQ2_XXS`** (`#13`, `maya-hy4f.exe` `1277620509a7`, `2,072` kernels `LOCAL:0, STACK:0`, Phase 17 `e6023ac` — AngelSlim `Q3_K` trunk + AtomicChat `IQ2_XXS` experts + embedded `Q3_K` MTP + Win32 `O_DIRECT` `QD=64` NVMe Engram + `43`-point `HY4F_ABLATE` refusal vector + `BF16` ViT, `256K` `Q8` MLA)
- **`Hy4-Flash 119B-A6.6B SQ-64`** (historical `strata-hy4.exe` receipt series — `63.1 GB` `S2_K..S6_K` `.strata` pack, `56` MoE layers × `384` experts, 128K elastic `Q8` MLA + `DFly2` Tree-8 + `Splash` Suffix Automaton + SigLIP2 ViT)

**Upstream Base:** Strata `v0.2.21` (`d46f5f268f8ed797e83a5c63a69bffbd7a581cf6`) + `maya-hy4f` (`project-maya` Win32 port) + Phases 10–11 (`c69c6aa`)  
**Binaries:** `maya-hy4f.exe` (`#13`, `1277620509a7`, `2,072` kernels `LOCAL:0, STACK:0`) & `strata-hy4.exe`  
**Spill Status:** **`LOCAL:0, STACK:0`** (`0` register spills, CUDA 13.5 `120a-real` + isolated `/arch:AVX512`)

---

## Headline Results (RTX 5090 32 GiB + 9950X3D 64 GiB DDR5, `0` SSD Cold Experts)

| Workload | Measured Speed | Key Telemetry |
| :--- | :--- | :--- |
| **Uncensored 220B `IQ2_XXS` (`#17`, `maya-hy4f.exe`)** | **`88.4 tok/s`** peak thinking · **`64.8 tok/s`** coding · **`63.3 tok/s`** math (`50.7` cold smoke `83.3%` acc) | `9,995/21,504` experts in VRAM (`86.7%` hit) + `15`-thread AVX-512 CPU lane (`0.356 ms/req`, Win32 `50 ms` spin fix) + Dec 5 IEEE math fix + 12-bit DSA top-k + single-read `hc_mixes` |
| **Uncensored 220B Vision (`#18`, `maya-hy4f.exe`)** | **`61.6 tok/s`** text math · **`52.4 tok/s`** GPU Vision | `73–75%` MTP acc, `98.9 tok/s` img prefill, `3,234 MiB` free VRAM (`BF16` mmproj) |
| Sampled math (`SQ-64` 119B, 16-warp `k_moe_route` + 35-reg scorer) | **`75.3 tok/s`** peak · **`71.0 tok/s`** canonical (`38.3 ms/it`) | **`1.39×`** vs `54.0` baseline, `-4.5%` faster/step vs P4, `41 → 9` barriers/layer, `0` SSD spill |
| Multi-turn / greedy coding (`SQ-64` 119B, `128K`) | **`59.1–74.4 tok/s`** (`35.7 ms/it`) | **`181 ms` Turn-2 TTFT (`99.7%` `STRATA_HY4_REPLY_REUSE=1`)**, `71.0%` VRAM hit, `0` SSD experts |
| Cold `5.1K` prefill (`SQ-64`, `H05` compact worklists) | **`2,377.7 tok/s`** (`3.82 s` wall vs `5.44 s`) | **`+23.2%`** prefill speedup (dispatches compact `wl16/32/64/128` grids; `21.3×` fewer empty CTAs) |
| Multimodal GPU Vision (`SQ-64`) | **`54.4–61.6 tok/s`** text · **`52.9 tok/s`** vision | Tensor-Core SigLIP2 ViT + `V25` post-image `vcache` regrowth + `V26` M-RoPE `pos.delta` fix (`62.7%` `DFly2` acc) |

<img src="../../charts/hybrid-tier-breakdown.png" alt="Hybrid MoE Exact vs Fast Decode and Live Cache Hit Rates" width="820" />

---

## Key Source Optimizations

1. **4-Tier Memory Hierarchy With `0` SSD Expert Spill on 64 GiB DDR5:**
   - **Tier 0 (`25.78 GB` VRAM):** `5.54 GB` trunk + `6,135` frequency-pinned hot experts (`embed_tokens` `0.38 GB` mapped in host RAM).
   - **Tier 1 (`~3.0 GB` adaptive `vcache`):** `64 MiB` slab granularity, **`-753 MiB` reclaimed (`V29`)** via 4,096-slot power-of-two `ivg[12]` ring, `V25` post-image `vcache` regrowth, free `1.4 µs` D2D opportunistic promotion, and prefill slot protection -> **`71.0%`** live VRAM hit rate.
   - **Tier 2 (`35.80 GB` pinned DDR5):** `68/68` `512 MiB` expert-boundary-aligned slabs (`HY4_RAM_BUDGET_GB=35.5`, keeping the default `STRATA_HY4_WDDM_FLOOR_GB=1.074`) -> `0` split experts, `0` bounce buffers, `0` experts spilled to SSD.
2. **Zero-Event Mapped Doorbell & Dual-Engine Cold Execution:**
   - `k_hyb_pack_direct` partitions hits/misses, casts `FP32->FP16`, writes mapped pinned host memory, runs `__threadfence_system()`, and bumps a 64-bit monotonic `seq` doorbell (`0` Copy-Engine races, `0` `cudaEventQuery` calls).
   - Simultaneously streams `n_pcie` misses over PCIe Gen5 x16 (`32.7 GB/s`) while 9950X3D AVX-512 computes `n_cpu` misses (`18.9–22.0 exp/ms`), with an explicit **DDR5 contention gate** disabling CPU software prefetch whenever `n_pcie > 0`.
   - Zero-sync `hipEventQuery` closed-loop makespan controller (`V34`).
3. **Blackwell `sm_120a` Kernels & PDL Coherency (`TF1`, `V04`, `V05`):**
   - **CUDA Graph PDL Rewriter ([`src/hy4_pdl.hip.h`](src/hy4_pdl.hip.h)):** Rewrites captured graph edges (`nblk >= 2`) to `cudaGraphDependencyTypeProgrammatic` + `HY4_ACT_RESTRICT` (empty on CUDA) to stop `nvcc`/`ptxas` from hoisting non-coherent `LDG.E.CONSTANT` loads above `griddepcontrol.wait` (`+4–6.8%` decode).
   - **Phase 4–5 & Audit — 16-Warp `__shfl_up_sync` Route Scan ([`src/warp_scan_moe_route.hip.h`](src/warp_scan_moe_route.hip.h)), 35-Reg Coalesced Scorer, `H05` Worklists & `H06`:** Replaced Hillis-Steele shared-mem scans in `k_moe_route` (`41 → 9` barriers/layer), cut `k_idx_score_dec`/`tree` registers `148 → 35/36`, added `STRATA_HY4_REPLY_REUSE=1` (`99.7%` Turn-2 cache, `181 ms` TTFT), dispatched compact `wl16/32/64/128` CUDA prefill grids (`H05`, **`+23.2%`** 5.1K prefill), removed dead `st2` `k_l2_set_mark` barriers when `n_cpu_pairs == 0` (`H06`), tracked dirty `d_zcpu` rows (`H01`), and doubled `h_bounce` ring depth (`H07`/`H08`) — hitting `35.7 ms/it` greedy (`59.1` tok/s) and `38.3 ms/it` math (`71.0–75.3` tok/s).
   - **Zero-Smem L1-Direct `M=2..8` MoE (`V04`):** Split `S1.x` static `24.6 KB` smem fallback into separate `*_s1` kernels (`SHARED: 25,888 B -> 1,056 B`, `REG: 254/255 -> 128/80`, `2×–3×` occupancy).
   - **Eliminated `M=5..8` GEMV Cliff:** Raised `lin_gemv_max_m()` from `4 -> 8` (`-18%` to `-24%` verify latency).
   - **Intra-Expert `cp.async.bulk.prefetch.L2.global`:** Prefetches `down_proj` rows into `96 MiB` L2 during `gate + up`.
   - **Zero Short-Context MLA Graph Recaptures (`V05`):** Fixed `max_keys = 2048` below 2K so graph capture stops firing every 64 tokens.
4. **Ryzen 9 9950X3D AVX-512 + Win32 I/O Hygiene (`V03`, [`src/vcache_ccd_pinning.cpp`](src/vcache_ccd_pinning.cpp)):**
   - Asymmetric CCD0 (`96 MiB` V-Cache) physical-core pinning + isolated `/arch:AVX512` VBMI/dual-pipe VNNI SQ-64 GEMV (`hy4_cpu_k512.cpp`) + sleeper-guarded lock-free atomic worker pool.
   - Replaced per-call `VirtualAlloc(64 MiB)` and per-chunk `CreateFileW`/`CloseHandle` storms with persistent 4096-aligned `page_buf_[2]` + `thread_local` overlapped handle/event (fixing the double-`CloseHandle` bug `V03`).
   - Async `ConvCache::park()` cut park stalls **`705 ms -> 256 ms` (`2.8×`)**.
5. **Dec 4–5 Wave 1–3 (`maya-hy4f.exe`, `a25df6c`):**
   - **IEEE Precision Fix (`TensorFold 10702d2ac`):** Replaced global `--use_fast_math` on `hy4f.cu` (`98-maya-hy4f.cmake`) with `--ftz=false --prec-div=true --prec-sqrt=true` to eliminate RMSNorm/RoPE/MLA softmax precision drift.
   - **Single-Pass 12-Bit Shared-Histogram DSA Top-K (`kindlingai-tessera 0fa6f99`):** Replaces uncoalesced 6-pass / 20-barrier `select_top_pools` in `dsa_topk.cuh`.
   - **Single-Read `x` `k_hc_mix` (`FreeToken #967`):** Eliminates redundant `24×` input reads in `hy4f_kern.cuh`.
   - **Win32 & Serve Hardening:** Shared CUDA runtime (`basalt d3a06b4c`), graceful `QUIT` reload (`bc3b273d`), stray `<tool_call>` inner-opener rescan (`TensorFold 339665212`), lone UTF-16 surrogates/CRLF (`7035440f`), and UTF-8 streams (`647054a8`).
6. **Dec 8–9 Phases 10–11 (`maya-hy4f.exe` `8f4276a0aa57`, `2,067` Kernels, `LOCAL:0`):**
   - **CUDA 13.5 `sm_120` `ptxas` FP16 Scale Byte-Store Miscompile Fix (`d6712de45`):** Replaced byte-sliced `uint16_t` FP16 scale writes in `s2_expert_grouped.cu` with native 16-bit `uint16_t`/`__half_raw` stores so Blackwell CUDA 13.5 `ptxas` never corrupts scale bytes.
   - **Track 11D-2 2 KiB SMEM `iq2xxs_grid` Staging (`iq_kernels.cu`):** Stages the 2 KiB `iq2xxs_grid` (`256 × uint2`) into `__shared__ uint2 s_grid[256]` once per CTA in `hy4_iq_grouped_kernel<16, Rows>` before the persistent tile loop, replacing divergent constant/L1 LUT lookups with 1-cycle SMEM reads at `0` occupancy loss (`LOCAL:0`, live `#13` smoke `54.6 tok/s`, exact `1610`).

---

## Do Not Re-Try

- **NEVER lower `STRATA_HY4_WDDM_FLOOR_GB` from its `1.074 GB` (`1.00 GiB`) default to `0.4` on Windows 11 RTX 5090 (`#28`):** Dropping free VRAM below `1 GiB` triggers WDDM eviction/DMA contention (`miss_dma 4.18 → 5.81 ms`, `gpu_spin 11.01 → 14.33 ms`), regressing `#28` coding **`59.1 → 48.6 tok/s` (`-17.8%`)** and math **`71.0 → 63.0 tok/s` (`-11.3%`)**. Keep the `1.074 GB` default (and note legacy `HY4_PIN_FLOOR_GIB` is a dead/ignored env var).
- **Never transcode `DFly2` shortlist `lm_head` to `FMT_Q8ROW`:** Falls back to scalar `linear_h_ref`; keep `HY4_INT8_MMA=2` native `m16n8k32` Tensor Core path.
- **Never force-kill `maya-hy4f.exe` mid-load on Win11 (`G15-03`):** Can leave a spin thread holding ~28 GiB VRAM and locking the binary; allow generous startup timeouts and stop gracefully.

---

## Dec 11–16 Phases 13–17 & Audit Wave 6 Receipts (`e6023ac` / `1277620509a7`, `2,072` Kernels, `LOCAL:0, STACK:0`)

1. **Phases 13–16 (`HY4F_LANE_FLOW=1`, `#1547`, `#1719`, `cbccaf3`, `hy4f_vision` cuBLAS fix):** Barrier-free CPU lane flow + Win11 `hy4f_set_device` skip + AVX-512 `_mm512_dpbusd_epi32` VNNI + Win32 batched `PrefetchVirtualMemory` + `hy4f_vision.cu` cuBLAS `6854729` fix cut load time **`53.0s → 45s` (`-15.1%`)** and pushed warm math up to `103.2 tok/s`.
2. **Audit Wave 6 (`W6-01`–`W6-04`) Huge MSVC x64 SIMD Sampling & Safety Fix (`ea6743e`):**
   - **`W6-01` MSVC x64 `__SSE2__` Fix:** MSVC x64 never defines `__SSE2__`, previously compiling out SIMD sparse sampling across all 131,072 vocab logits on every sampled token! Upgrading to **AVX2 8-wide SIMD sparse sampling** jumped sampled coding (`T=0.7`) from `45.3 →` **`51.8` cold / `85.7 tok/s` warm**!
   - Also fixed SWA `rewind()` `hw_` tracking (`W6-02`), direct `encode_rgb` eliminating 4× Vision PPM copies (`W6-03`), and atomic temp-replace `routing-stats.txt` writes (`W6-04`, preventing seed-file truncation on graceful exit).
3. **Phase 17 Track 2 Fused iHC+RMSNorm + Zen5 Dual-CCD Barrier & LPT MoE (`e6023ac`):**
   - Ported single-launch 0-spill **fused decode/verify iHC pre-mix + RMSNorm (`tessera 9020d7ef`)**, **Zen5 2-level CCD barrier + LPT CPU MoE (`ik_llama #2988/#3000`)**, and bare `</think>` fallback close (`0.2`, stopping answers/tool calls from getting trapped inside `reasoning_content`).
   - **Phase 17 Live `#13` Receipts (Busy Desktop GPU):** Warm greedy math **`71.2 → 92.6 tok/s` (`+30.1%` vs W7!)** and sampled coding (`T=0.7`) **`51.8 / 85.7 → 52.4` cold / `98.7 tok/s` warm (`+15.2%` vs W7, `91.4%` MTP acc!)**.

---

## Dec 20 Tier-2 Upgrades (`a5448a6` / `eee5f7dc5d7f`, `2,072` Kernels, `LOCAL:0, STACK:0`)

- Ported **`project-maya#2007` Zen5 AVX-512 `vpmovqd` sign-packing** (`iq1v_rows.cpp`, `iq2v_rows.cpp`), `glm_event_wait.hpp` Windows spin/sleep overflow fix (`16c9b478`/`142afcc8`), MCP `::` tool-name HTTP 400 fix (`fbff62e5`), `#1794` multi-tool batch `loop_guard` (`ccb009bd`), and MCP `max_rounds` answer (`af92ff8b`).
- **Live `#13` Tier-2 Receipt:** C++20 coding reached **`59.4 tok/s` engine (`51.8` wall, `+31.1%` vs P16's `45.3 t/s`)** and warm math held **`101.2 tok/s` engine (`100.8` wall, exact `1591`)**.

---

## Dec 23–24 Phase 22 Waves 8C–10C (`3424f11`, `d05ca54996db`, `2,072` Kernels `LOCAL:0`)

Updated live profile **`#2` Hy4-Flash 220B Uncensored (`maya-hy4f.exe`, SHA-256 `d05ca54996db`, `2,072 / 2,072` kernels `LOCAL:0`)** across Waves 8C, 9C, and 10C:
- **Wave 8C:** `#1252` AVX-512 `dot_rows_nt` 4→16-token register reuse, `1d704192` `iq1v_rows` drop `volatile`, `#2024` smooth affine Dinkelbach `DraftPolicy`, and `9a783539` compact 4 MiB grow/shrink `SuffixDrafter`.
- **Wave 9C:** `3657d454` copy-draft locus-continuity guard (`hy4f_prompt_lookup.hpp`).
- **Wave 10C:** Safe Win11 WDDM non-pageable `MEM_LARGE_PAGES` budget guard (`HY4F_HUGE_HEADROOM_GB=10`) + opt-in Win32 `RelationCache` Dual-CCD L3 dispatch (`HY4F_LANE_CCD=0` default after live A/B caught `0.548 → 0.738 ms/req` CPU-lane tail imbalance vs shared work-stealing — see `G22-03`).
- **Verified Live `#2` Results:** Boot dropped **`64.7s → 49.6s` (`-23.3%`)**, live 256-tok code rose **`48.1 → 52.1 t/s` (W9C, `+8.3%`) / `51.3 t/s` (W10C)** (`in VRAM 0.753`), warm math held **`80–101 t/s`**, smoke `17*23 → 391` PASS.

---

## Dec 24 Phase 23: Waves 11B + 11D-1 + 12B (`2bc4e12`, `6d8061796a6c`, `2,087` Kernels `LOCAL:0`)

- **Wave 11D-1 Clean-Room `0-ULP` `BF12 + CSR` `output.weight` (`src/hy4f/hy4f_bf12_head.cuh`):** Top-15 exponents cover **`99.983%`** (`64,484` CSR entries) of Hy4-Flash's `708.00 MiB` `BF16` head (`[3072, 120832]`), packing into 3 coalesced 128-byte planes (**`531.71 MiB`**, saving **`176.29 MiB` VRAM**, 100% 371M-element `0-ULP` bit-exact verified at load, `38–48` regs `LOCAL:0`, opt-out `HY4F_NO_BF12_HEAD=1`). Lifted live VRAM expert residency from **`0.753 → 0.839` (`+8.6 pp`)** and cut CPU lane busy time `-34.5%`.
- **Wave 12B Inter-Layer Fused `kd_ar_tail_ablate_hc<HasAr, WriteQ8>` + Point-0 Skip (`42/43` active refusal points):** Profile `#2` runs with `Hy4-flash-refusal-directions.bin` (`abl_k=2`), which previously disabled inter-layer `fuse_ok()` (`!abl_k`) across all 42 transitions. Fusing post-norm + refusal projection + pre-norm eliminates **`-81` kernel launches/step** and **`-80` full `d.X` DRAM round-trips/step** (`LOCAL:0`, `63–64` regs, live RTX 5090 parity **`max_q8_diff = 0`**, CUDA-graph microbench **`1.33×–1.45×`**, `-0.264 ms/step`).
- **Wave 12B `PolyStrata#1101` `0-ULP` `O(V)` Fast `top_p` (`top_k == 0`, `hy4f_serve.cpp`):** Default ON (`HY4F_NO_FAST_TOPP=1` opt-out); **`518/518` bit-exact (`memcmp == 0`)** at `V = 120,832`, **`1.86×–6.51×` faster sampling** at `top_k=0, top_p=0.95`.
- **Wave 11B + 12B Serve & CPU:** Ported `#1880` AVX-512 `Q8_K` (`400×` bit-exact), `#2189` (`-86` no-op `kd_push_seq` launches/step at `S=1`), `#2200` (`21/21` C++ tests), and 7 `serve/` PRs (`#2155/#2164/#2154/#2098/#2109/#2143/#1956`, `178/178` Python tests PASS).
- **Verified Clean Idle Live `#2` Results:** Boot dropped **`49.6s → 45.8s` (`-29.2%` vs pre-W8 `64.7s`)**, live 256-tok code hit **`59.9` cold (`+16.8%`) / `88.0` warm greedy (`+72%`, `90.8` W11 pk) / `65.4` sampled `top_p=0.95` t/s**, VRAM hit **`0.839`**, smoke `17*23 → 391` PASS.

---

## Dec 29–30 Phase 24: Hy4.1-Flash Maya-S Upgrade + Waves 14A & 14D Part 2 (`14c941c`, `maya-hy4.exe` `d10a2bffe5db`, `2,282` Kernels `LOCAL:0`)

Upgraded profile **`#2`** from legacy `Hy4-Flash` (`maya-hy4f.exe`) to **`Hy4.1-Flash Uncensored Maya-S`** (`maya-hy4.exe`, `maya-hy4-repo` branch `wave14a-hy4` @ `b949c780`, `2,282 / 2,282` CUDA kernels `LOCAL:0`):
- **Upstream `v1.2.43 → v1.2.47` Fast-Forward (`8c9921ba`, +72 commits) + Wave 14A (`b2786bb9`):**
  - Ported PRs `#2352` (M-RoPE vision), `#2382` (slot `pics`), and `#2380/#2381/#2384` (strict CLI/config parsing + fixed upstream `#2381` `--chunk`/`--tp` double-`next()` bug, `G24-03`).
  - Ported Wave 12B **fused `--ablate` HC kernels (`HY4_ABLATE_FUSE=1`, `0.000000` layer parity)** and **`PolyStrata #1101` exact `O(V)` CPU `top_p`**.
  - Enabled **`HY4_LEND=1`** (+900 lent VRAM experts → **`8,157 / 20,992` experts in VRAM**, `73–78%` hit), **`HY4_ENGRAM_LRU_MB=256`**, and **`HY4_LANE_WAVE=1`** in `#2` env.
- **Wave 14D Part 2 Cross-Engine Port (`b949c780`):**
  - Ported **`maya-repo #1880` Zen-5 AVX-512 bit-exact `Q8_K` activation quantizer** (`MAYA_Q8K_FAST=1` default, `400× memcmp` `0-ULP` exact parity, `+7.4%` IQ2_XXS K=4 T=8 CPU lane microbench, `+3.4%` IQ3_XXS T=32, 100% SHA-256 bit-identical live outputs).
- **Verified Live `#2` Hy4.1-Flash Results (`--seed 42`, `3.0×` speedup vs Wave 13 `26.2 tok/s`!):**
  - **Warm Boot:** `23s →` **`17s` (`-26%`)**
  - **Warm Code:** `26.2 →` **`76.1–78.9 tok/s`** (**`99.0` burst**, **`+201% / 3.0×`** overall, **`+9.8%` paired** from AVX-512 `Q8_K` alone)
  - **Warm JSON:** `39.4 →` **`72.1–77.7 tok/s`** (**`+97%`**, **`+8.0%` paired**)
  - **High-Effort Thinking:** `21.2 →` **`38.2–39.8 tok/s`** (**`+88%`**, **`+14.4%` paired**)
  - **3.6K Warm Prefill:** `598 →` **`1,022 pp/s` (`+71%`)**, smoke `17*23 → 391` PASS.
