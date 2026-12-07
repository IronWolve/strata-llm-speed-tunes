# Basalt `v0.6.2+` (`Qwen3.8-27B QUASAR` `#10`, `Inkling Unbound v3.1` `#7`, `Cyber v2` `#26–#27` & `DeepSeek-V4.1-Flash` `#23–#25`)

**Target Models (`-DBASALT_MODELS="deepseek41;inkling2;qwen35"`, rebuilt Dec 5 `de5ea33`, `LOCAL:0`):**
- **NEW `Qwen3.8-27B QUASAR NVFP4` `.basalt`** (`#10`, `jesdga/Qwen3.8-27B-Basalt`, `basalt_arch=qwen35` — `16.00 GiB` `QUASAR-QAT` NVFP4 + FP8 head + `8.92 GiB` full `256K` **`INT8`** KV pool `283K` slots + embedded `z-lab/Qwen3.8-27B-DFlash2` + `Suffix-3` + dynamic `BF16` ViT; `KLD = 0.0259` / `92.89%` top-1 vs BF16)
- **UPGRADED `Inkling-2-Mini Unbound v3.1 DFlash2` `.basalt`** (`#7`, `Chriserer/Inkling-2-Mini-Unbound-v3.1-DFlash2-Basalt` — `16.57 GiB` ModelOpt NVFP4 + embedded DFlash2 NVFP4 planes `-158.9 MiB` + `data/draft-vocab/inkling2-dflash2.txt` + `--spec 12 --suffix-draft 3` + dynamic `BF16` ViT; slashes loop-prone prompt loops **`44.3% → 13.6%` (`-30.7 pp`)**)
- **`Inkling-2-Mini Cyber v2` `.basalt`** (`#26–#27`, `16.48 GiB` `NVFP4` + `Q8_0` all-GPU, `256K` `FP8` & **`1M` Hybrid `FP8` SWA + `NVFP4` Global** elastic VMM KV + embedded `DSpark` + `Suffix-3` + dynamic `BF16` ViT)
- **`DeepSeek-V4.1-Flash-1017` `.basalt`** (`#23–#25` Uncensored `UD-IQ2_XXS` & historical `242.1 GiB` `UD-IQ1_M` tuning series — 40L MLA + Compressor + 2L Indexer, `40 × 384` routed experts + 2L IOCP Engram + embedded `2.44 GiB` `DSpark` + dynamic `BF16` ViT)

**Upstream Base:** `jesdga95/basalt` **`v0.6.2+`** (`68f775b3`) + 17+ PRs + **`InklingModel::take_room` fix** + Dec 4–5 Wave 1–3 (`#1469`, `27dc0beb`, `51303567`, `fc16f1da`, `#1356`, `6da1a103`, `cce2964d`, `#1432`, `#1455`, `ik_llama #3102` MMQ, `FreeToken #967` single-read `hc_mixes` + PDL, `wavecut` `redux.sync` router, `de5ea33`, `deepseek41;inkling2;qwen35`)  
**Binaries:** `strata-basalt.exe` & `basalt-vision.exe`  
**Spill Status:** **`LOCAL:0`** (`0` register spills across all 3 compiled model families)

---

## Headline Results (Single RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

| Profile | Model / Mode | Measured Throughput | Key Telemetry |
| :--- | :--- | :--- | :--- |
| **NEW `#10` `Qwen3.8-27B` QUASAR NVFP4** (`--max-running 1`) | `16.0 GiB` NVFP4 + `256K` **`INT8`** KV + `DFlash 2` (`spec=8`) | **`368.1 tok/s`** combined math (`299.6` think `56.5%` acc / **`470.3 tok/s` answer `91.1%` acc** `51/56`) — **`2.5×–3.3×`** vs GGUF Q6_K MTP-4 & **`7.09×`** (`9.06×` ans) vs stock `51.9`! | **`10.2 s` load**, **`11,177 MiB` free VRAM** (`20.7 GiB` active), `KLD 0.0259` (`92.89%` top-1), dynamic BF16 ViT |
| **UPGRADED `#7` Inkling Unbound v3.1 DF2** (`--max-running 2`) | `16.57 GiB` NVFP4 + `256K` `FP8` + `DFlash 2` (`spec=12`) | **`456.1 tok/s`** combined math (`418.2` think `76.5%` acc / **`640.3 tok/s` answer `95.1%` acc** `39/41`) | **`11.7 s` load**, **`11,715 MiB` free VRAM**, `100%` GPU expert hit, **`-30.7 pp`** loop reduction (`44.3% → 13.6%`), `data/draft-vocab/inkling2-dflash2.txt` |
| **`#27` Inkling Cyber v2 `1M`** (`--max-running 2`) | `16.5 GiB` `NVFP4` + `1M` Hybrid `FP8`/`NVFP4` KV | **`446.8 tok/s`** math (`+9.0%`) · **`442.5–445.0 tok/s`** C++20 coding (`+13.4%`) · **`20.89–21.66K tok/s`** cold prefill (**`+51%` via `take_room`**, `581.7` post-pf decode) · **`283.6–300.4 tok/s`** Vision | **`9–11.7 s` load** (`5.0–5.5×` faster vs `58.9 s`), `99.93%` Turn-2 cache (`7 ms`), `0` evictions |
| **`#26` Inkling Cyber v2 `256K`** (`--max-running 2`) | `16.5 GiB` `NVFP4` + `256K` `FP8` KV | **`468.5 tok/s`** high-effort math (`+6.0%` vs P4 via `A02`; **`454.2 tok/s`** Dec 5 smoke) · **`415.7–433.8 tok/s`** coding · **`21.72–22.14K tok/s`** 9.9K prefill | **`8 s` load**, `13,691 MiB` free, `100%` GPU hit, live `reasoning_effort: "off"` → `none` verified |
| **`DS-V4.1` `UD-IQ1_M` 242G Fast** (`--max-running 1`) | `242.1 GiB` (`--route-prior 0.1 --route-tail-skip 3`) | **`50.6 tok/s`** `T=1.0` thinking (**`2.30×` / `+130%`** vs `22.0` pre-tune!) · **`28.9–33.2 tok/s`** coding (`2.24 s` TTFT) · **`632.4 tok/s`** 11.7K prefill | `+1,415 MiB` VRAM vs 8-slot, `99.7%` Turn-2 cache (`#1178`), `79.4–86.1%` cache hit |
| **`#23–#25` `DS-V4.1` Uncensored `UD-IQ2_XXS`** (Dec 4–5) | `MACaQ-R` + Engram + ViT (`Fast` `#24` / `Turbo` `#23` / `Exact` `#25`) | **`35.7 tok/s`** math / **`21.3 tok/s`** Vision (`#24` Fast) · **`22.9–25.2 tok/s`** math (`#23` Turbo; `10.5` cold smoke `84.6%` DSpark acc) · `20.3` exact (`IQ1_M`) | Dec 5 Wave 3: **Win 9950X3D CCD pinning**, `-1.25 GiB` scratch aliasing, direct RAM-tier NVMe reads, lossless `drawn_drafts`, `2.09×` TC indexer, `ik_llama #3102` MMQ |

<img src="../../charts/phase4-gains.png" alt="Phase 4 Cross-Engine & Basalt v0.6.2+ Measured Speedups" width="820" />

<img src="../../charts/hybrid-tier-breakdown.png" alt="Hybrid MoE Exact vs Fast Decode and Live Cache Hit Rates" width="820" />

---

## Key Source Optimizations

1. **Critical Windows 11 `MemAvailable`, Privileges & Standby Reclaim (`B1`, `+60–82%` decode & `0` multi-turn aborts):**
   - **[`src/win_mem_available_and_reclaim.cpp`](src/win_mem_available_and_reclaim.cpp):** Queries `NtQuerySystemInformation(21 /*SystemFileCacheInformation*/)` minus `512 MiB` safety margin + trims sparse `242 GiB` mapped view pages via `SetProcessWorkingSetSizeEx(..., -1, -1, 0)` — unlocking **`+8.4 GiB`** (`75 -> 103` experts/layer) of DDR5 tier capacity (`157/384` = `41%` hottest experts resident across VRAM + pinned DDR5 -> `73.9–79.4%` live hit rate!) and eliminating `30 s` `RAM low` waits and Turn-2 `RAM critical` aborts.
   - **[`src/win_privileges_and_lock_resident.cpp`](src/win_privileges_and_lock_resident.cpp):** Activates `SeIncreaseWorkingSetPrivilege` + `SeLockMemoryPrivilege` (`AdjustTokenPrivileges`), raises hard working-set minimum, and runs chunked `VirtualLock` (plus 2 MiB `MEM_LARGE_PAGES` when "Lock pages in memory" is granted in Windows Local Security Policy — see [`techniques/windows-os-acls-privileges-and-loader.md`](../../techniques/windows-os-acls-privileges-and-loader.md)).
2. **Continuation-Consensus `Suffix-3` Band Ranking & Ambiguous Short-Match Yield Gate (`TF5`, [`src/suffix_drafter_consensus.cpp`](src/suffix_drafter_consensus.cpp)):**
   - Ranks suffix matches by length band (`>=32`, `>=16`, `>=8`, `<8`) + next-token consensus votes across `WAYS` slots, and defers to neural `DSpark` (`return 0`) whenever a short match (`len < 5`) has `< 50%` agreement across `>= 3` occurrences -> **`86–94%`** coding draft acceptance.
3. **Phase 4 `v0.6.2+` Upgrade, `InklingModel::take_room` Fix & 10 Open PRs:**
   - **[`src/take_room_vmm_fastpath.cpp`](src/take_room_vmm_fastpath.cpp):** Fixes upstream `v0.6.2` unconditionally demoting `1,136 MiB` (`266` experts) during wide prompt chunks even with `14.2 GiB` VRAM free (`+51.0%` solo `#46` prefill `14.3K → 21.7K tok/s`, `0` expert evictions).
   - **10 merged Phase 4 PRs:** `#711` (overlapped Win32 `pread` + TLS event, `61 µs -> 3–5 µs`), `#584` (`SetThreadGroupAffinity` L3-ordered pinning, `+20–27%`), `#822` (WDDM NVML discrete free-VRAM fallback), `#929` (all-VRAM `kResidentRow = 0.14` prior with safe `off_card_share = 1.0` default), `#970` (register-cached prompt router rows `kXregTok=4`), `#1040` (`ExpertTier` RAM-guard view + WDDM stream flushes), `#1082` (raw image SHA-256 cache before PIL normalize + `compress_level=1`), `#1125` (MSVC AVX-512 `NVFP4` `__mmask64`), `#1146` (single-pass `mhc_plain`), and `#1175` (`inkling2` SWA ring `visit_row_bytes(true)` fix for `--kv nvfp4`).
4. **Phase 5 & Post-Audit Speedups (`#1100`, `#1148`, `#1178`, `#1190`, `A02`, `B04`, `B09`, `C05`):**
   - **Phase 5 PRs:** `#1100` (MMQ), `#1148` (32× smaller grammar bitmask), `#1178` (multi-turn cache fix: **`99.7%`** Turn-2 hit on `#38` and **`99.93%`** `7 ms` on `#45/#46`), `#1190` (`>8K` multi-chunk Engram prefill: `632.4 tok/s` 11.7K on `#38`), and Win11 EcoQoS opt-out.
   - **Audit fixes (`A01–A03`, `B04`, `B09`, `C05`):** Fixed `sampler.cu` 32× redundant FP64 `exp()` (`++i → i += 32`, pushing `#25` high-effort math to **`468.5 tok/s`**, `+6.0%` vs P4), batched DeepSeek-V4.1 `embedding_rows` prefill (`B04`, **`+6.1%`** 5.2K prefill & **`+30.1%`** post-pf decode; **`50.6 tok/s`** thinking!), hoisted `pooled_kv` stream sync out of per-array loops (`B09`), and stopped `conversation_cache::drain()` from wiping the parked tier on async disk spill (`C05`).
5. **Dec 5 Wave 1–3 Blackwell, Win11, 9950X3D & `qwen35`/DFlash2 Package (`de5ea33`):**
   - **Added `qwen35` Model Family + `inkling2-dflash2.txt` Draft Vocab (`de5ea33`):** Recompiled `strata-basalt.exe` with `-DBASALT_MODELS="deepseek41;inkling2;qwen35"` (`LOCAL:0`) and deployed `data/draft-vocab/inkling2-dflash2.txt`, unlocking **#10 `Qwen3.8-27B QUASAR NVFP4`** (`368.1` comb / **`470.3 tok/s` ans**, `256K` INT8 KV, `11,177 MiB` free) and **#7 `Inkling-2-Mini Unbound v3.1 DFlash2`** (`456.1` comb / **`640.3 tok/s` ans**, `95.1%` ans acc, `-30.7 pp` loops).
   - **Windows 9950X3D Thread Pinning Fix (`27dc0beb`, `cpu.cpp`):** Fixed `--pool-affinity auto` previously acting as a silent no-op on Windows (`SetThreadGroupAffinity`), stopping 15 worker threads from thrashing across both 9950X3D CCDs on DS41's 84 DDR5 CPU experts.
   - **WDDM & Memory Safety (`#1469`, `pin-vmmretry`, `51303567`, `a72a49ec`, `3a47ccc3`, `d3a06b4c`):** Unconditional NVML `nvml_free` on paged WDDM drivers, 20× `cuMemSetAccess` retry on transient `CUDA_ERROR_NOT_READY`, DS41 `kv_valid_`/slot-0 restore fix, Inkling2 `routed_ids_` spill-slot indexing + `grid.y=65535` 1M split, and shared CUDA runtime.
   - **DS41 VRAM, NVMe & Speculative Boosts (`fc16f1da`, `#1356`, `6da1a103`, `cce2964d`, `#1432`, `#1455`):** **`-1.25 GiB`** disjoint prefill scratch aliasing (`19*n → 11*n`), direct RAM-tier NVMe reads (`+4.2–6%`), 1-GPU inter-layer `pump()`, lock-free/spin PLE IOCP reader, **lossless `drawn_drafts` DSpark sampling** (`+4.85%` tok/s, `+4.62 pp` acc at `T=1.0`, `84.6%` smoke acc), and **`2.09×` faster SM120a TC decode indexer**.
   - **Blackwell Kernel Harvest:** `ik_llama.cpp #3102` CUDA MoE MMQ (`opt_rows`, empty-CTA skip, parallel stream-K), `FreeToken #967` single-read `x` `hc_mixes` + SM120 PDL on `mhc.cu`/`row_norm.cu`, and `wavecut` `redux.sync` router (kills FP64).
   - **Cache, Grammar & Serve:** Fixed `--max-running 1` parked-cache eviction (`e8e7e858..0b319831`), `30 s` low-RAM stall (`5d157a96`), nested JSON unordered keys infinite loop (`d031a19d`), dangling `$ref` (`04b9840e`), `#1465`/`#1474`/code-fence/tool-call recovery, and live `POST /settings {"reasoning_effort": "off"}` → `none`.

---

## Do Not Re-Try (Phase 4–5 & Audit Guardrails)

- **NEVER elevate only Basalt's primary compute stream to `hi_pr` when concurrent SM side streams (`pf_st_`, `ra_st_`, `fl_st_`) run at default priority (`inkling2`):** Preempted/starved side streams by **`-5%` to `-8.7%`** on `#45`. Keep equal-priority streams on `basalt` `inkling2`.

- **NEVER leave Basalt `v0.6.2` default `batch_slots=64` (`inkling2`) or `batch_slots=8` (`deepseek41`) uncapped on a single-user 32 GiB GPU:** Default 64 slots on `#46` adds `46 s` to startup (`58.9 s` vs `11.7 s`) and wastes `1.33 GiB` VRAM; default 8 slots on `#38` costs `1,415 MiB` VRAM and drops coding **`29.0 → 20.7 tok/s` (`-28.6%`)**. Always pass `--max-running 2` (`#45–#46`) and `--max-running 1` (`#37–#39`).
- **NEVER default `ModelSession::off_card_expert_share()` to `0.0` (`PR #929`):** Keep default `1.0` so CPU/SSD-spilled models never get the flat all-VRAM Tensor Core prior.
- **Never cherry-pick `c-d5001e12` (batch `ExpertTier` promote):** Upstream PR `#1051` measured `-4%` decode regression.
- **Never raise `--draft-experts` above `32` on 32 GiB VRAM:** Starves main-model VRAM expert tier.
- **Never skip Windows Defender exclusions:** `WdFilter.sys` kills 4 KiB overlapped IOCP Engram/expert reads.


---

## Dec 6 Waves 1–4 Breakthroughs (`04d3a60`, `6,029` Kernels, `LOCAL:0`)

1. **NEW `#22` `Qwen4-35B-A3B NVFP4` Basalt 256K (`1,167.8 tok/s` Peak Struct / `875.0` Weighted / `34.4K` 16K Prefill):**
   - Compiled with `-DBASALT_MODELS="deepseek41;inkling2;qwen35;qwen4exp"`: all `10,240/10,240` NVFP4 experts in VRAM (`16.9 GiB`, 0 spill) + per-row INT8 dense/head + FP8 HC + persistent `mid_chain_a3b` + `10.7 GiB` `IQ4_NL` PLE pinned in DDR5 (`--ple-io ram`, **`+7.3%` weighted / `+5.3%` struct** vs `--ple-io direct`) + embedded DFlash2 (`8,717 MiB` free VRAM).
2. **NEW `#23` Zero-LoRA `Looped-Qwen4-35B-A3B T=3` in Basalt (`657.7` Struct / `602.9` Math / `484.6` Weighted):**
   - Ported zero-LoRA `--loop-adapter` (`72` effective layers, `54` GDN + `18` QSA slots) directly into `qwen4exp`: **`+38.4%` faster math (`602.9` vs `#19` `435.6`)**, **`+58.5%` faster weighted (`484.6` vs `305.8`)**, and **`-4.7 GiB` less VRAM (`23.3 GiB`, `8,298 MiB` free)** with `0%` regression on `#22`.
3. **NEW `#24` `1M` All-VRAM `--kv nvfp4_rk` + Critical Win11 WDDM Deadlock Fix (`1,038.5` Math / `951.5` @ 50K):**
   - Implemented `--kv nvfp4_rk` (Hadamard-rotated K/Q, **unrotated V** + fused `gated_merge`/`attn_q8`, zero output FWHT): delivers **`100.0%` exact FP16 character parity (`562/562`)** vs `13.0%` for rotated-V `nvfp4`/`nvfp4_qat`, **`+11.4%` faster post-50K decode than INT8 (`951.5` vs `854.2`; `927.1` = `+8.5%` at full 1M cap)**, and **`1,048,576` cells ALL-VRAM + `100%` GPU experts + `8,990 MiB` free**.
   - Fixed upstream 60s Win11 WDDM CPU–GPU deadlock in `Verifier::run_begin()` (`execution.cpp`) by raising `ar_handoff()` before `taps_hook_()` / `dflash2.commit_after`.
4. **Wave 3A DeepSeek-V4.1 (`#15`) Layer-Major Multi-Chunk Prefill (`BASALT_LAYER_MAJOR=1` Auto, `0` Extra VRAM):**
   - Carves `d_out`/`d_xq` out of existing `2.5 GiB` `rows_` buffer and streams off-card NVMe/DDR5 experts once across all chunks: **`pp32768`: `1,006 → 1,377–1,463 t/s` (`+40.9%..+45.4%`)**, **`pp65536`: `1,270 → 1,830–2,019 t/s` (`+44.1%..+59.0%`)**, `pp16384`: `724 → 743 t/s` (no regression), `100%` 23.8K dual-needle + sum recall (`1,251 t/s`).
5. **`#9` `Qwen3.8-27B` `RecTreeMode` GDN Spill Fix + `B1` Live `inkling2` PDL Race Fix + `B2` Win11 `SubmitRetry`:**
   - Templated `rec_block` on `RecTreeMode` (`STACK: 192 → 0 B`), lifting `#9` struct `788.4 → 801.6` (`+1.7%`), greedy conv `232.9 → 256.1` (`+10.0%`), and live conv `247.2 → 286.6` (`+15.9%`).
   - SASS PDL audit (`check_pdl_order.py`) caught and fixed a live hoisted `LDG.E.CONSTANT` of `lat` (`p+16`) above `ACQBULK` in `inkling2::head_step_kernel` (`dspark.cu:434`).
   - Ported Win11 `FILE_FLAG_NO_BUFFERING` `SubmitRetry` (`direct_file.cpp`/`file.cpp`) and kept L2 persisting window opt-in (`BASALT_L2_PERSIST_MB=0`, measured `-0.6..-2.7%` ON).
