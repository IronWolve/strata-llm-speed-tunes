# Basalt `v0.7.3+` (`Qwen4-35B` `#22–#25`, `Swift-Qwen4 + --lora hermes` `#26–#28`, `Qwen3.8-27B QUASAR` `#9`, `Inkling Unbound v3.1` `#4`, `Cyber v2` `#5–#6` & `DeepSeek-V4.1-1214 Uncensored` `#15`)

**Target Models (`-DBASALT_MODELS="deepseek41;inkling2;qwen35;qwen4exp"`, rebuilt Dec 16 `e6023ac`, `6,285` kernels, `LOCAL:0, STACK:0`, `0` live PDL races):**
- **`Qwen4-35B-A3B NVFP4` `.basalt`** (`#22` 256K INT8, `#23` Zero-LoRA Looped `T=3` 256K, `#24` 1M All-VRAM `--kv nvfp4_rk`, `#25` Looped `T=3` 1M All-VRAM `--kv nvfp4_rk` — `10,240/10,240` all-GPU NVFP4 experts with `GateUpSmall512` + `L2::evict_first` [w/ `ptxas 13.x` `cvta.to.shared.u64`], **in-place bit-plane `i8p_head` (`-365 MiB`)**, **Phase 16 `#2605+#2606` direct-decode NVFP4 prefill + fused BF16→FWHT→NVFP4 KV append + 4-CTA/SM zero-bank-conflict `verify_attn_nvfp4`**, `#2646` `setmaxnreg` `i8_gemm`, `#2649` `gdn_prompt`, `#2650` `uint4` `moe_fp4`, `#2682` suffix cursor, `BASALT_SOLO_DF2_RULE=1` + `BASALT_DF2_BLOCK_KEEP=0.7` + single-launch DF2 `commit_window`, **load-time PEFT `--lora`**, opt-in `--kv k8v5` & `--indexer-fp8`, `loop_adapter.cu` cuBLAS `6854729` fix, and dynamic AVX2 `BF16` ViT)
- **NEW `Swift-Qwen4-35B-A3B NVFP4 + --lora hermes` `.basalt`** (`#26` 256K INT8, `#27` 512K INT8, `#28` 1M All-VRAM `nvfp4_rk` — `ukisai/Swift-Qwen4-35B-A3B-Basalt`, GPTQ NVFP4 `KLD 0.0656`, `-28..54%` thinking tokens, `+7.0 pp` Terminal-Bench 2.1, zero-VRAM load-time `--lora hermes`, `12s` load, `37.2K` [pk `38.5K`] pp64K, `865–867` live coding)
- **`Qwen3.8-27B QUASAR NVFP4` `.basalt`** (`#9`, `jesdga/Qwen3.8-27B-Basalt`, `basalt_arch=qwen35` — `16.00 GiB` `QUASAR-QAT` NVFP4 + `256K` `INT8` KV + `+947 MiB` free VRAM + graphed `T>0` DFlash2 + `d0392782e` tool wrapping + `5.1s` load)
- **`Inkling-2-Mini Unbound v3.1 DFlash2` `.basalt`** (`#4`, `Chriserer/Inkling-2-Mini-Unbound-v3.1-DFlash2-Basalt` — `16.57 GiB` ModelOpt NVFP4 + embedded DFlash2 + graphed `T>0` DFlash2 + **Phase 16 PR `#2519` thinking-budget empty-answer fix under `--max-running 2`** + `500.2` tok/s coding)
- **`Inkling-2-Mini Cyber v2` `.basalt`** (`#5–#6`, `16.48 GiB` `NVFP4` + `Q8_0` all-GPU, `256K` `FP8` & `1M` Hybrid `FP8`/`NVFP4` VMM KV)
- **UPGRADED `DeepSeek-V4.1-Flash-1214 Uncensored` `.basalt`** (`#15` AtomicChat `1214` Uncensored GSQ-RCO `IQ2_XXS` `240.8 GiB` spliced w/ `IQ4_NL` Engram + `Q8_0` DSpark + `BF16` ViT — **Phase 14 `#2468` Q8_0 planes (`wo_a` `3.0–4.9×`)**, **Phase 16 PR `#2685` whole-blob aligned NVMe demand reads + per-expert CPU overlap `run_reading_cpu` + decay RAM LRU + 1-layer lookahead SSD prefetch + `#2704` 8-way LRU lazy-slab `PleReader` + `#2672` pageable-RAM H2D guard** → **`17s` load (`-32%`), `32.1` warm coding (`+17.6%`), `37.2` warm math, `0.0–0.1%` SSD!**)

**Upstream Base:** `jesdga95/basalt` **`v0.7.3+`** (Phases 6–17 + Audit Waves 1–7 `e6023ac` / `bb8ca0f50526`, `-DBASALT_MODELS="deepseek41;inkling2;qwen35;qwen4exp"`)  
**Binaries:** `strata-basalt.exe` (`bb8ca0f50526`), `strata-basalt-bench.exe` & `basalt-vision.exe`  
**Spill Status:** **`LOCAL:0, STACK:0`** (`0` register spills across all `6,285` kernels, `0` live PDL races; **`23/23` `test_wave2_fixes.py` + `18/18` `test_phase17_fixes.py` + `1,990/1,990` & `268/268` upstream tests PASS**)

---

## Headline Results (Single RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

| Profile | Model / Mode | Measured Decode Throughput | Key Telemetry & Prompt Prefill |
| :--- | :--- | :--- | :--- |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (ALL-VRAM, **Phase 11–12**) | Rot-K/Q + unrot-V `nvfp4_rk` (`1M` ALL-VRAM) + **P11 `GateUpSmall512`+`L2::evict_first` + TC `verify_attn<6>` + `Exact-Seed-1`/`min_p` `hi6` vhead + Leviathan DF2** + **P12 host-mapped DF2/embed + `#2004` `cs_prio=0` + opt-in `--indexer-fp8` + `#1514`/`#1397` batch** | **`1,336.1` E2E / `1,346.8` P12 clean med** struct (`p10 1,379.2`, `94.3%` acc, `6.81` dl) · **`628.1`** (`624–633`) conv · **`490.0`** (`490–491`) prose · **`671.7`** @ `98.6K` · **`598.4` FP32 / `643.7` `--indexer-fp8`** @ `462.2K` (**`+48.3%` / `+59.6%`** vs pre-P8!) · **`DiffMirror 1,273.4`** · **`JsonCopy 1,196.1`** | **`36,252`** pp16K (record) · **`35,435`** pp64K · **`33,153`** pp256K · **`28,070`** pp512K · **`24,971`** pp768K · **`100%` `462.2K` dual-needle recall** (`6.16 GiB` 1M KV w/ `--indexer-fp8`) · **8-slot `178 MiB` graphs (`-44%`), `24/24` needles @ `188K` (`#1397`), `1,955` wall / `2,278` pk** · **64-slot `2,919` wall / `3,988` pk** · **`9,764–10,045 MiB` free (`+690..+971 MiB`!)** |
| **`#22` Qwen4-35B NVFP4 256K** (`--ple-io ram`) | `16.9 GiB` GPU experts + `10.7 GiB` DDR5 PLE + `256K` `INT8` KV + CUDA-graphed `DFlash 2` + P8–10 `LD256`/`hi6`/`SuffixStreak`/`ld.global.cg` | **`1,228.2 tok/s`** struct pk (`1,190.7` P10, `94.7%` acc) · **`511.3`** conv · **`465.8–469.7`** prose | **`35,406`** pp16K (`+5.5%` vs P9) · **`32,386`** pp64K · **`31,913`** pp128K · `8,351 MiB` free · `15 s` load |
| **`#23` Qwen4-35B Looped `T=3`** (72 eff. L) | Zero-LoRA `--loop-adapter` (`54` GDN + `18` QSA slots) + CUDA-graphed `DFlash 2` + P8–11 optimizations | **`691.4 tok/s`** struct · **`332.0`** conv · **`265.4`** prose · `602.9` live math (`+38.4%` vs `#19`) | **`17,156`** pp16K · **`16,721`** pp64K · **`15,666`** pp128K · **`-4.7 GiB` VRAM** vs `#19` (`7,932 MiB` free) |
| **`#25` Qwen4-35B Looped `T=3` 1M** (`nvfp4_rk`) | Zero-LoRA Looped `T=3` (`72L`) + `1M` ALL-VRAM `nvfp4_rk` KV + P8–11 optimizations | **`667.3 tok/s`** struct (`93.9%` acc) · **`310.1`** conv · **`348.1`** @ `98.6K` · **`310–324`** @ `462.2K` · `DiffMirror 639.2` / `JsonCopy 586.0` | **`17,190`** pp128K (`+9.7%` vs `#23` INT8!) · **`16,049`** pp256K · **`14,194`** pp512K · **`100%` `462.2K` dual-needle recall** · `8,823 MiB` free |
| **`#9` `Qwen3.8-27B` QUASAR NVFP4** (`RecTree`, **P12D**) | `16.0 GiB` NVFP4 + `256K` `INT8` KV + decode-only scratch sizing + `DFlash 2 (16)` + `Suffix-5` | **`801.6 tok/s`** struct (**`15.4×`** vs `51.9` stock) · **`708.6`** code · **`699.4`** P12 live smoke · **`286.6`** live conv (**`+15.9%`** RecTree) | `STACK: 192 → 0 B` · **`12,257 MiB` free (`+947 MiB`!)** · **`316,792` KV slots (`+33.8K`)** · `KLD 0.0259` · `959–999` copy/repeat |
| **`#4` Inkling Unbound v3.1 DF2** (`+B1` PDL, **P12D**) | `16.57 GiB` NVFP4 + `256K` `FP8` + dense arena packing + `DFlash 2 (12)` | **`456.1 tok/s`** comb math (`640.3` ans `95.1%` acc) · `634.9` `community-1` · `442.3` P12 live smoke | `8–11.7 s` load · **`12,238 MiB` free (`+523 MiB`!)** · `B1` `head_step_kernel` PDL race fixed · `-30.7 pp` loops |
| **`#5–#6` Inkling Cyber v2 `256K` / `1M`** | `16.5 GiB` `NVFP4` + `256K` `FP8` / `1M` Hybrid VMM KV | **`468.5 tok/s`** high-effort math (`#5`) · **`446.8`** math / `445.0` coding (`#6` 1M) | **`21.7–22.1K tok/s`** cold prefill · `99.93%` Turn-2 hit (`7 ms`) · `13.2–13.7 GiB` free |
| **`#15` `DeepSeek-V4.1-Flash` Fast** (`UD-IQ2_XXS`, **P11D**) | `156 GiB` (`103 GiB` SSD + `53 GiB` VRAM/DDR5) + **SM120 MXFP4 TC Indexer + Split-K FP16 TC MQA + 2-bank `fetch_scratch`** + Layer-Major | **`28.1–38.2 tok/s`** decode (`UD-IQ2_XXS`; `50.6` historical `242G` `IQ1_M` Fast) · `21.3` Vision | **SM120 MXFP4 TC Indexer:** `1.0000` overlap, `78.3 µs` Full / `52.2 µs` L2 · **TC MQA:** `14.8 µs` T=4 · **Layer-Major prefill:** `pp32K` `1,006 → 1,463` (`+45.4%`), `pp64K` `1,270 → 2,019` (`+59.0%`) |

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

---

## Dec 7 Phase 7 MiaAI-Lab / TensorFold Audit & SM120a / 1M / DFlash2-Graph / Shadow-Suffix Breakthroughs (`a84355a`, `6,039` Kernels, `LOCAL:0`)

1. **Zero-Patch `DFlash2` CUDA Graphs + Device Sliding-Window `row_base(r)` ([`src/dflash2_cuda_graph_and_row_base.cpp`](src/dflash2_cuda_graph_and_row_base.cpp)):**
   - Fixed `gqa_attn.cu` hardcoding `r.base = 0` whenever `pos_dev != nullptr` by adding device `row_base(r)`, then captured solo `Dflash2Drafter::draft()` (~65 kernels) and `commit(lane=0, row0=0, n<=16)` into per-session zero-patch CUDA graphs (`BASALT_DF2_GRAPH=0` killswitch).
   - **Isolated A/B (`BASALT_DF2_GRAPH=1` vs `0`, bit-exact `accept %` & `draft len`, `100.0%` exact char parity past `window=1024`):**
     - **`#22` (256K INT8):** `tg struct` `1,080.5 →` **`1,228.2` (`+13.7%`)**, `conv` `444.8 →` **`510.3` (`+14.7%`)**, `prose` `410.6 →` **`455.0` (`+10.8%`)**.
     - **`#24` (1M `nvfp4_rk`):** `tg struct` `1,079.3 →` **`1,209.9` (`+12.1%`)**, `conv` `501.3 →` **`559.5` (`+11.6%`)**, `prose` `386.9 →` **`439.9` (`+13.7%`)**.
     - **`#23` (Looped `T=3` 72L):** `tg struct` `656.4 →` **`691.4` (`+5.3%`)**, `conv` `307.3 →` **`325.2` (`+5.8%`)**, `prose` `236.4 →` **`265.4` (`+12.3%`)**.
2. **`KvFmt::Fp4` (`nvfp4_rk`) in `qsa_prompt_union` + 2M-Uncapped `qsa_topk_part` + L2 Compact `sel_stride` + Auto FP8 Blackwell QSA Scorer:**
   - Added SM120a inline `cvt.rn.f16x2.e2m1x2` + `cvt.rn.f16x2.e4m3x2` `KvFmt::Fp4` path and unchanged-max softmax rescale skip to `qsa_prompt_union.cu`; added 8-way `mid_merge_kernel` (`128` parts = `2M` ctx) + hybrid 2-barrier bitmap (`<=256K`) / warp-synced 512+1 bitonic sort (`>256K`) in `qsa_topk_part.cu`; added `<=48 MiB` L2 compact `sel_stride` for `>256K` pools; added `block_scores_fp8_kernel` (`FP8_QT=64`, `FP8_NB=32`, `REG:128 STACK:24`, auto `reach > 40960` blocks, killswitch `BASALT_QSA_SCORE_FP8=0`).
   - **`#24` (`1M nvfp4_rk`) Prefill Explosion:** `pp16K` `22.4K →` **`32.4K` (`+44.6%`)**, `pp64K` `23.2K →` **`33.9K` (`+46.1%`)**, `pp128K` `22.8K →` **`33.2K` (`+45.4%`)**, `pp256K` `21.9K →` **`31.7K` (`+44.9%`, `+43.1%` faster than 96G RTX PRO 6000!)**, `pp512K` `19.1K →` **`28.1K` (`+47.1%`)**, **`pp768K`: `25.0K t/s`** (`799K` tok in `32.0s`), with **`100%` dual-needle+sum recall at `98.6K` (`3.28 s`) and `462.2K` (`28.7K` pp, `16.58 s` total!)**.
3. **Full-Rate Blackwell `mxf8f6f4` FP8 HC MMA + Pure-FP32 `RopeDekker32` ([`src/rope_dekker32.hpp`](src/rope_dekker32.hpp)):**
   - Fixed half-rate FP8 MMA in `gr_up_mix_q_kernel<true>` to `mma.sync.aligned.kind::mxf8f6f4...m16n8k32` (unit scale `0x7Fu`, `2×` TC rate) and replaced FP64/Payne-Hanek RoPE across prefill/decode/indexer with `RopeDekker32` (`REG:21 STACK:0`, `<5e-7 rad` to `16M`).
4. **Lazy `DiffMirror` + `JsonCopy` Shadow Suffix Proposers ([`src/suffix_shadow_diff_json.cpp`](src/suffix_shadow_diff_json.cpp)):**
   - Zero-alloc incremental cue scanner (`0 B`, `<10 ns/tok` on prose) + thread-safe lazy 16K shadow indices with automatic independent backoff (`BASALT_SUFFIX_SHADOW=0` killswitch).
   - **Live `#24` isolated A/B (`T=0`, `seed=42`, `100%` exact SHA-256 parity):** Unified diff (`1,314` tok): `873.7 →` **`1,103.6 tok/s`** (`+26.3%` P7) → **`1,126.7 tok/s`** (`+29.0%` engine / `wall 953.8 t/s`, `1.38s` with P8); JSON code copy (`1,238` tok): `656.1 →` **`1,066.6 tok/s` (`+62.6%` engine / `+54.8%` wall)**.

---

## Dec 7 Phase 8 `qwen4_fast` + `sylph` Audit & SM120a `LD256` / 1M 8-CTA QSA Top-K / DFlash2 Fast-Path Breakthroughs (`875cb4c`, `6,060` Kernels, `LOCAL:0`)

1. **SM120a 256-Bit `ld_evf_u8` W8A8 LM-Head + PDL Overlap ([`src/ld256_head_pdl.cuh`](src/ld256_head_pdl.cuh)):**
   - Added `gemv_kernel_fast2048<T>` (`62–64` regs, `LOCAL:0`, XOR-swizzled SMEM `j^((j>>3)&1)`) using SM100+/SM120a `ld.global.nc.L1::evict_first.L2::evict_first.v8.b32` preloaded before `pdl_wait()`, wired `pdl_launch_dependents()` in `w8a8_quantize_kernel`, and eliminated the wasted `hc_up_q8`/`q8_1` launch when `use_i8_head` is active (`BASALT_LD256_HEAD=0` killswitch).
   - **Isolated 4-arm `#22` A/B (`SK=0, HEAD=1` vs `0`, 100% bit-exact):** **`+3.1%` mean** across `conv/struct/prose` (`688.3 → 709.3`: `483→491`, `1,146→1,188`, `436→449`). Kept `BASALT_LD256_SK=0` opt-in (`G8-01`: `-2.4%` when paired with `HEAD=1`).
2. **1M-Context 8-CTA Cluster QSA Top-K SMEM Cap + Bit-Exact Zero-Bin-Skip ([`src/qsa_cluster_topk_zero_skip.cu`](src/qsa_cluster_topk_zero_skip.cu)):**
   - Fixed the silent `131 KB > 99 KB` SMEM overflow on 1M pools (`max_blocks=262,145`) by capping SMEM key caching at `kClKeysCap=16384` (`64 KB`, enabling 8-CTA clusters through `1M+` context), and added bit-exact zero-bin-skip (`k==0x80000000u`) + `__match_any_sync` warp aggregation to both cluster (`REG:62`) and wide (`REG:59`) kernels (`BASALT_QSA_TOPK_FAST=0` killswitch).
   - **`#24` 1M `nvfp4_rk` isolated A/B (`256/256` bit-exact @ 262K & `100%` exact `462.2K` dual-needle+sum recall):**
     - `262K` QSA `q+q-idx`: **`1.35 → 0.34 ms/window` (`4.0×` faster!)**, GPU verify `6.12 → 4.99 ms/win` (**`+22.6%`**), `262K` decode **`+19.7%`** (`1,333.4 → 1,113.5 ms`), `262K` prefill **`+5.4%`** (`30.1K → 31.7K`).
     - **Matched live HTTP `462,244`-tok decode:** `403.4 →` **`493.0 tok/s` (`+22.2%`!)** (`484.2–493.0 t/s`).
3. **DFlash2 Fast Path: On-Load In-Place NVFP4 MLP + Fused `Epilogue::SwiGLU` + Fused `dyn_conv2_add_norm_pack` ([`src/dflash2_nvfp4_mlp_and_fused_norm.cpp`](src/dflash2_nvfp4_mlp_and_fused_norm.cpp)):**
   - Converts all 15 DFlash2 MLP `Q8_0` matrices (`gate`/`up`/`down`, keeping attention `q/k/v/o` & `fc_` in `Q8`) to `NVFP4_PLANES` in place (`200.5 → 112.8 MB`, `-87.7 MB/draft`, `0` extra VRAM), fuses `gate+up+SiLU+BF16 pack` into `wg::gemm(Epilogue::SwiGLU, act_out=g_)` (`-5` launches), and fuses all 10 `dyn_conv2_add` + `wg::norm_pack` pairs into 1 PDL kernel (`REG:62 STACK:0 LOCAL:0`, `-10` launches, 100% bitwise-identical).
   - **RTX 5090 `DecodeEvents` & Mirrored ABBA (`1,024/1,024` exact greedy target parity, `sha 9780a44638803b32`):** Cuts GPU draft latency **`0.547/0.567 → 0.453/0.463 ms/win` (`-17.2%` median / `-18.3%` mean)**; `BASALT_DF2_FUSE=1` adds `+1.6%` bit-exact (`693.0 → 704.3`) and `BASALT_DF2_MLP_NVFP4=1` stacks **`+3.42%` prose** (`438.5 → 453.5`; `+4.0%` matched `#22` P8 ON vs OFF `430→447`, `469.7` peak!).
4. **Targeted `.L2::256B` `cp.async` Prefetch Upgrades:** Applied to `head_topk.cu`, `window_gemm.cuh`, and contiguous `QkTile`/`ControlTile` in `gdn_prompt.cu` (keeping strided 64B `V` rows on plain `cp16` per `G8-03`).

---

## Dec 8 Phase 9 `kindlingai/tessera` (`v0.6.5`) Audit & Certified `hi6` W8A8 Screened LM Head / Suffix Copy-Streak / DS41 Shortlist (`f0fa34f`, `6,080` Kernels, `LOCAL:0`)

1. **Certified `hi6` Two-Stage Screened W8A8 LM Head ([`src/w8a8_vhead_hi6.cu`](src/w8a8_vhead_hi6.cu)):**
   - Packs `head_i8` (`248,320 × 2048`) once at startup into `365.6 MiB` (`1536 B/row = 75%`: `1024 B` nibbles via 256-bit `ld_evf_u8` + `512 B` top-2-bit via 128-bit `ld_evf_u4` + `float2 {w_scale, err_l2}` = `1.99 MB`) while leaving `head_->i8()` untouched for `dflash2`/`mtp`.
   - Pass 1 (`REG:79`, `LOCAL:0`) hoists `hi6` unpack outside the `NC`-column loop (`8×` fewer bitwise ops), evaluates sound `min(L1, L2)` interval bounds (`1.001x + 32`), and determines the `keep`-th threshold via a 1024-bin histogram; Pass 2 (`REG:74`, `LOCAL:0`) skips `s_act` staging on 0-survivor CTAs and rescores only surviving `(row, col)` pairs with exact `w8a8_i8_value` (`BASALT_I8_VHEAD=0` killswitch).
   - **Isolated `#22` ABBA (`STREAK=0`, identical accept % & draft len):** `struct 1,139.2 →` **`1,175.5` (`+3.18%`)**, `conv 479.8 →` **`486.3` (`+1.35%`)**, `prose 443.2 →` **`448.2` (`+1.14%`)**, GPU head **`0.34 → 0.30 ms/win` (`-11.8%`)**.
   - **Live `#24` 1M `nvfp4_rk` HTTP (`100.000%` bit-exact SHA parity across all 5 modes):** `PARITY +1.24%` (`954.2→966.0`), `DiffMirror +1.55%` (`1,115.8→1,133.1`), `JsonCopy +0.86%`, `sampled_k20 +0.63%`, **`98.6K` gen `586.0` (`+12.7%` vs P8)**, **`462.2K` gen `529.1` (`+7.3%` vs P8, `+31.2%` vs pre-P8 `403.4`!, `100%` recall, `9,074 MiB` free)**.
2. **Self-Output `min_match+2` Gate + Full-Window Hot Copy-Streak Bypass ([`src/suffix_copy_streak_gate.cpp`](src/suffix_copy_streak_gate.cpp)):**
   - Requires `min_match_ + 2 = 5` for matches inside the model's own generated output (`p >= prompt_len`) while keeping `3` for prompt & shadow matches, and skips the `0.453 ms` GPU DFlash2 launch when `sfx_streak_ >= 2 && pre_match >= LONG_ORDER (8) && pre_k >= max_window() - 1 && lookup_rate >= 0.90` (`BASALT_SUFFIX_STREAK=0` killswitch).
   - Lifts `#22` struct acceptance `94.0% → 94.7%` (`6.77 → 6.80` dl) and stacks with `P9-02` to **`+2.95%` ABBA struct (`1,159.8 → 1,194.0`)** on `#22` and **`+2.28%` struct / `+1.50%` conv / `+0.86%` prose** on `#24`.
3. **DS41 DSpark Top-256 Shortlist Fused Markov Walk ([`src/dspark_shortlist_walk.cu`](src/dspark_shortlist_walk.cu)):**
   - Extracts Top-256 `(id, logit)` candidates per draft row via a 12-bit shared histogram + sub-histogram (`k_dspark_base_topk256`, `REG:40 LOCAL:0`), then walks all `n` Markov steps + fused sigmoid confidence + greedy or exact FP64 Philox sampling in a single 512T CTA (`k_dspark_shortlist_walk`, `REG:40/52 LOCAL:0`, `0` extra VRAM reusing `sample_ws`, `BASALT_DSPARK_SHORTLIST=0` killswitch).
   - **48/48 deterministic bit-exact parity** (`32/75` identical draft acceptances), `1.59 → 1.56 ms` draft block on RTX 5090 (fuses `25 → 2` stochastic launches and cuts `330 MB` DRAM/draft on GPUs with `< 66 MiB` L2).

---

## Dec 8 Phase 10, 10.1 & 10.2 Multi-Slot 64-Agent Hardening, `ld.global.cg` PDL Preload & Pipelined `union_attn` (`c265080ac2b3` → `cfb4d27d9565`, `6,167` Kernels, `LOCAL:0`)

1. **Multi-Slot Resident 4-Bit KV Batched Verify + `P10-01` Batch Gap Elimination:**
   - Implemented segmented 4-bit batched verify (`attn_chunk_v2<6, true>` `REG:122 LOCAL:0`) + scaled `kSoloSets = min(max(4, batch), 16)` (eliminating `13–15×` multi-agent serial collapse on `nvfp4_rk`), then added `cm_` commit graphs, `early_` DFlash2 commit, draft-before-emit + single `fflush`, and **1-pass zero-patch `draft_batch_graphs_[1..64]`** (`BASALT_BATCH_GAP_OPT=0` killswitch).
   - **Phase 10 `#24 --max-running 8`:** `between windows` **`2.26 → 1.52 ms` (`-32.7%`)**, `draft` CPU launch **`0.28 → 0.03–0.05 ms` (`~9×`)**, **`1,955.1 tok/s` wall / `2,278 tok/s` live peak** (`8/8` solo-vs-batch exact parity `1,600/1,600` tok, `max |Δlogprob|=0.000000`, `8 × 31.6K = 252.6K` zero-leak isolation).
2. **Phase 10.1 & 10.2 — 64-Slot Win11 WDDM Hardening (`+56%` Wall, `0` Solo Impact):**
   - Fixed the `10240 → 10239` expert eviction cliff (`ver.refresh_residency()`, `kv_fit()` yielding to idle-park/preemption while `resident_peers(s) > 0`), removed the `kPassRows=320` cap for 1-pass 64-slot graphed DFlash2 (`draft` launch `0.74 → 0.07 ms`, `10.6×`), added 4-pass convergence trimming (`0` mid-run un-warmed batch captures), added batch-only Win11 WDDM headroom/idle-reclaim (`+512 MiB` hard floor `1,324 MiB` + `+512 MiB` cushion + 1 s post-wave reclaim), and fixed the upstream infinite idle disk-cache livelock (`BSlot::disk_spilled`).
   - **Back-to-Back 64×8192 Stress (`#24 --max-running 64`):** Wave 1 **`2,888.6 tok/s`** wall (`+56%` vs `1,849` pre-fix) → Wave 2 **`2,919.3 tok/s`** wall, **`+0 MiB` WDDM `shr` spill**, `10,240/10,240` experts preserved 100%, live peak **`3,988 tok/s`** (`4,013–5,499 tok/s` active GPU rate), GPU idle at `1%` after `539 ms` reclaim.
3. **`P10-02a` `ld.global.cg` L2-Cached PDL Weight Preload (`dense_sk.cu`) & `P10-03` Double-Buffered Pipelined `union_attn_kernel`:**
   - Preloading `dense_sk` weights ahead of `pdl_wait()` via `ld.global.cg.v4.u32` (bypassing L1 while preserving L2 reuse, unlike `G8-01` `.nc`+`evict_first`) pushed `#24` solo to `1,234.8 struct / 569.3 conv / 446.9 prose` (`BASALT_PDL_CG_LOAD=0` killswitch).
   - Software-pipelining `kf[2][4]`/`vf[2][4]` in `union_attn_kernel` (keeping `split_d_kernel` at `PIPE=false` per `G10-01`) lifted `#24` prefill to **`36,107` pp64K (`+2.42%`)**, **`35,709` pp16K**, **`33,511` pp256K** (`BASALT_UNION_PIPE=0` killswitch).

---

## Dec 9 Phase 11 Solo `#24` Kernel Breakthroughs & `#15` DS4.1 SM120 Upgrades (`c69c6aa` / `22757273eb9a`, `6,173` Kernels, `LOCAL:0`)

1. **`T01` NVFP4 MoE `GateUpSmall512` + `L2::evict_first` on Streaming Expert Weights ([`src/moe_tma_evict_first_ks512.cuh`](src/moe_tma_evict_first_ks512.cuh)):**
   - Added `EVF_` template parameter + `cp_async16_evf` (`cp.async.cg.shared.global.L2::cache_hint` with `evict_first_policy()`) strictly on streaming MoE expert weights (keeping activations cached in RTX 5090's `96 MiB` L2!), paired with `GateUpSmall512` (`KS=512, NS=2`, 2× wider 288 B pieces, half mbarrier roundtrips) + **3-CTA/SM `DownEvf`** (`KS=256, NS=2`, avoiding `G11-01` `DownBulk4`/`Down512` occupancy drop).
   - Isolated ABBA: `struct 1,294.8 → 1,319.0 (+1.87%)`, 100% bit-exact `moe_ffn_parity` (`BASALT_MOE_KS512=0` killswitch).
2. **`T02 Step 2` Blackwell FP16 Tensor-Core `verify_attn<KV_MODE=6>` for `nvfp4_rk` QSA Decode ([`src/qsa_verify_attn_fp4_tc.cuh`](src/qsa_verify_attn_fp4_tc.cuh)):**
   - Replaced scalar chunk attention on `nvfp4_rk` (`KV_MODE=6`) with FP16 Tensor-Core `mma.m16n8k16` + 2-stage async `VSTG_WIDE_FP4=2` fitting 2 CTAs/SM inside `35.8 KB` SMEM (`qsa_verify_attn_parity`: 8/8 shapes PASS, 100% bitwise row invariance, rel RMS `2.68e-4..4.50e-4`; `BASALT_QSA_FP4_TC=0` killswitch).
   - **Live `#24` Deep-Context Dual-Needle+Sum Recall (100% exact `A+B+SUM=True`):** **`98,611` tok: `586.0 → 671.7 tok/s` (`+14.6%`, `34,721` pp, `3.04s`)**; **`462,244` tok: `529.1 → 598.4 tok/s` (`+13.1%` vs P9, `+48.3%` vs pre-P8 `403.4`!, `30,232` pp, `15.58s`)**.
3. **`T07` `Exact-Seed-1` + Certified `min_p` on `hi6` W8A8 Head ([`src/w8a8_vhead_hi6.cu`](src/w8a8_vhead_hi6.cu)) + CUDA-Graphed Lossless Leviathan DFlash2:**
   - **Part A (`Exact-Seed-1` + Certified `min_p`):** Last CTA computes exact int8 dot on the top hi6 lower-bound `seed_row` (closing the `0.125`-logit histogram bin gap on `k=1` and `min_p`) and encodes `min_p` thresholds in 1-byte `keep = 65..255` (`top_p >= 1.0 && min_p > 0`). **5/5 100.000% bit-exact HTTP SHA parity (`VHEAD=1` vs `0`):** `#24` **`1,336.1` struct (`+8.2%` vs P10.2, `1,337.4` pk)**, **`628.1` conv (`+10.3%`, `631.3` pk)**, **`490.0` prose (`+9.6%`, `494.8` pk)**, **`36,252` pp16K (record)**, **`DiffMirror 1,273.4 gen / 1,142.9 wall`** (`+13.5%` vs P9), **`JsonCopy 1,196.1 gen / 1,086.4 wall`** (`+14.7%` vs P9).
   - **Part B (CUDA-Graphed Lossless Leviathan DFlash2):** Upgraded `candidate_walk_kernel` with `const CandidateDraw* draw_dev` so BOTH solo `draft_graphs_` and batch `draft_batch_graphs_` stay 100% CUDA-graph captured (`sampler_parity --drawn` PASS all 8 configs, TV `0.0008–0.0027`; `#24` sampled `T=1.0, k=20, p=0.95` **`conv 591.0 → 617.6 tok/s`, `+4.5%`**; `--exp df2_draw_temp=0` killswitch).
4. **Track 11D-1 (`#15` DS4.1 SM120 MXFP4 TC Indexer + Split-K FP16 TC Sparse MQA + 2-Bank `fetch_scratch`, [`src/ds41_mxfp4_indexer_sm120.cu`](src/ds41_mxfp4_indexer_sm120.cu)):**
   - Ported `basalt#1800` native Blackwell `mma.m16n8k64.ue8m0` MXFP4 TC sparse indexer (`1.0000` top-k overlap, `78.30 µs` Full / `52.21 µs` L2, `0/24,576` prefill diff), `d3b5198ac` split-K FP16 TC sparse MQA (`14.77 µs` T=4, rms_rel `3.16e-4`), and `5e3506f9e` zero-slot-loss 2-bank `fetch_scratch` + `kBusShareMax=0.85` + `B14c` telemetry (`17s` live load, exact `1610`).

---

## Dec 9 Phase 12 Basalt Deep Gap Sync — Tracks 12A–12D, `#2004` `cs_prio=0`, `--indexer-fp8`, `#1514` & `#1397` (`cdceb91` / `58861a06e292`, `6,246` Kernels, `LOCAL:0`)

1. **Track 12A (Core Correctness, Serve & Full Test Suite Compliance):**
   - Ported upstream slot-save/restore `commit_settle`, `slot_copy_cells`, `zero_slot` `solo_bound_` PLE clear, `slot_cancel` race fix, shared finite `q8_group_quant`, Win32 `pipe_eof`/UTF-8 fixes, `serve/` thinking-budget wrap, `passage_loop.py`, frontend validation, and grammar/`tool_choice` fixes — **36/36 CTests PASS** and **1,897/1,897 Python `serve/tests` PASS**.
2. **Track 12B (`#24` 1M Host-Mapped VRAM, Opt-In `--indexer-fp8` & `#2004` Default `cs_prio=0` Fix):**
   - **Host-Mapped DFlash2 Codebooks (`242.5 MiB` pinned RAM, `40,282` shortlist rows in VRAM) + Host-Mapped `Q8_0` Token Embeddings (`515 MiB` RAM, first `8,192` rows in VRAM) + Incremental ConvCache Segment Reuse + `park_prefault`:** Lifts **`#24 --max-running 1` free VRAM from `9,074 → 9,764–10,045 MiB` (`+690..+971 MiB`!)** with `98.6K` disk ConvCache restore in `171.5 ms`.
   - **`#2004` Default `cs_prio=0` (`BASALT_MAIN_DEFAULT_PRIO=1` default in `lifecycle.cpp` + `o.batch > 1` in `verify.cpp`):** Preserves `-5` priority separation for `sh_hi_`/`qs_`/`ring_hi_` and prevents priority-0 `dflash2::early_` starvation and ~55 ms Win11 WDDM beat stalls — beats `PRIO=0` by **`+3.72%..+10.1%` solo** and **`+2.7%` 8-slot** (`T=8` verify med `5.027 ms`, clean per-window medians **`struct 1,346.8`** [`p10 1,379.2`, `94.3%` acc, `6.81` dl], **`conv 624.2–633.2`**, **`prose 489.7–491.4`**; **5/5 100.0% bit-exact HTTP SHA parity**).
   - **Opt-In `--indexer-fp8` (`#1739`/`#1753`):** Compresses 1M `nvfp4_rk` KV pool **`7.09 → 6.16 GiB` (`-0.93 GiB`)**, passes **100% `98.6K` & `462.2K` dual-needle+sum recall**, and hits **`643.7 tok/s` gen @ `462.2K` (`30,359` pp, `+7.6%` vs P11 `598.4`, `+59.6%` vs pre-P8 `403.4`!)**. Kept opt-in (`G12-02`) because short-context `struct` acceptance trims slightly (`93.0%` vs `94.3%`).
3. **Track 12C (Multi-Slot Batch Upgrades — `#1514`, `#1397`, `#1479`):**
   - **`#1514` Bucketed Zero-Doorbell Batch Graphs (`1..32`, step 8 to `64`, step 16 past `64`, masked `slot=-1` padding):** Cuts batch graphs **`64 → 36`** (`316 → 178 MiB`, **`-44%` VRAM**, `0.2 s` warm) and boosts `#24 --max-running 8` free VRAM **`8,261 → 9,178 MiB` (`+917 MiB`!)**.
   - **`#1397` 8192-Row Chunked Prefill Between Decode Windows + `#1479` Short-Prompt Folding + Zero-Drain `KvArena::unmap_bytes`:** Eliminates decode pauses during long concurrent prompt admissions — verified **`8/8` solo-vs-batch exact SHA (`1,600/1,600` tok, `max |Δlogprob|=0.000000`)**, **`8/8` (`24/24` needles @ `188K` total KV across all 3 prefill chunks, `0` leaks)**, and **`8/8` strict JSON schema + tool calling (`0.89 s`, `0` crashes)**.
4. **Track 12D (Secondary Models `#9`, `#4`, `#15`):**
   - **`#9` Qwen3.8-27B (`241012701` decode-only scratch sizing):** Free VRAM **`11,310 → 12,257 MiB` (`+947 MiB`!)**, KV pool **`283K → 316,792` slots (`+33.8K`)**, **`699.4 tok/s`** live smoke.
   - **`#4` Inkling2 Unbound v3.1 (dense weight arena packing):** Free VRAM **`11,715 → 12,238 MiB` (`+523 MiB`!)**, `442.3 tok/s` live smoke.
   - **`#15` DeepSeek-V4.1 (`b23b8ec28`):** Fused QKV + prefill scratch reuse + FP8/INT8 KV fix + fused decode attention (`16.6s` load, exact `1610`).

---

## Dec 11–14 Phases 13–16 Full Upstream Sync, PEFT `--lora`, Swift-Qwen4 `#26–#28`, CUDA 13.5 Safety & `#2605/#2606/#2685` (`fde35bb` / `88c01d3e2a2a`, `6,266` Kernels, `LOCAL:0, STACK:0`)

1. **Phase 13 (`v0.7.3+`, In-Place `i8p_head`, PEFT `--lora`, `--kv k8v5` & `BASALT_SOLO_DF2_RULE=1`):**
   - Replaced the `365.6 MiB` duplicate `hi6` proxy with **in-place bit-plane `i8p_head` (`-365 MiB` VRAM)** + 80-reg 3-CTA/SM `head_topk` + `head_exact_again` fix (`071a77177`), added `BASALT_SOLO_DF2_RULE=1` (`#2323`, `+8.0%` conv), 1-exchange FWHT + `NV4_SROW=160` + `VSmem<6,1>`, **load-time PEFT `--lora`** (`dense_i8` in-place merge in `521 ms`, **`0 MiB` VRAM delta**, `0%` speed penalty), and opt-in **`--kv k8v5`** (`10.52 GiB` all-VRAM @ 1M).
   - `#22` 256K `int8` jumped **`struct 1,191 → 1,314` (r2 `1,343`, med `1,351`, p10 `1,411`, `+10.4%`)**, `pp16K 36,623`, `pp64K 34,669`.
2. **Phase 14 (Doc #1 Suffix `min(LONG_ORDER, W-1)=7`, `min_p+i8p_vhead`, DS4.1 `#2468`, Graphed `T>0` DF2):**
   - Full-window suffix bypass (`min(8, 8-1)=7`) skipped **`122/137 (89%)`** of DFlash2 launches on `#24` `DiffMirror` → **`1,460–1,485 tok/s` (pk `1,500`, 100% bit-exact SHA)**, and `#24` load dropped **`20.2s → 12.8s` (`-36.7%`)**; `#22` reached **`37,900` pp16K / `1,329–1,341` struct / `492.1` prose**; unlocked `i8p_vhead` when `min_p > 0` (`-4.0%` med verify ms, bit-exact SHA); DS4.1 `#2468` Q8_0 planes (`wo_a` `3.0–4.9×`, `2,731 GB/s`, `+13.0%` cold math); Inkling2 `#4` & Qwen3.8-27B `#9` graphed `T>0` DFlash2 (`5.1s` load on `#9`).
3. **Phase 15 (Swift-Qwen4 `#26–#28` + `--lora hermes`, `BLOCK_KEEP=0.7`, Single-Launch `commit_window` & Serve Hardening):**
   - First live receipts for **`#26–#28` Swift-Qwen4-35B + `--lora hermes`**: `#26` (256K) `1,245 struct / 36.9K pp16K`, `#27` (512K) `1,265 struct / 36.2K pp16K`, `#28` (1M `nvfp4_rk`) **`865–867` live coding (`0%` LoRA penalty, shorter `<think>`, `8.3 GiB` free)**.
   - Added `BASALT_DF2_BLOCK_KEEP=0.7` (`#22` `+4.5%` conv while keeping `G14-02`/`G15-01` `BASALT_SOLO_DF2_RULE=1` default for solo `#24`), single-launch all-slot `Dflash2Drafter::commit_window`, coalesced `gr_up_mix_q`, `#2395` cumulative 50% WDDM pin cap, `#2576` `POST /v1/cache/clear`, PR `#2470/#2471` stripped-`<think>` multi-turn cache hits, Tessera `#3102` malformed tool-call JSON recovery, `#2540–#2542` O(N) streaming, and `#2270` AVX2 vision worker pool (`1,990/1,990` `serve/tests` PASS).
4. **Phase 16 (CUDA 13.5 Safety Fixes, Qwen4 `#2605+#2606/#2646/#2682`, DS4.1 `#2685/#2704` & Inkling-2 `#2519`):**
   - **CUDA 13.5 Safety (`G16-02`, [`src/cuda135_cublas_and_ptxas_safety.cuh`](src/cuda135_cublas_and_ptxas_safety.cuh)):** Fixed `loop_adapter.cu` cuBLAS `beta=1.0f` (Bug `6854729`, doubled `d_tmp` + `add_f32_inplace_kernel`) and `expert_tma.cuh` `cp_async16_evf` explicit `asm volatile("cvta.to.shared.u64 ...")` (`ptxas 13.x` UR-folding hazard).
   - **Qwen4 Prefill & 1M KV (`#2605+#2606`, `#2646`, `#2649`, `#2650`, `#2682`):** Direct-decode NVFP4 prefill + BF16 QSA layout + fused BF16→FWHT→NVFP4 KV append + 4-CTA/SM zero-bank-conflict `verify_attn_nvfp4` (full `ROT_K`/`ROT_V` parity), zero-spill `setmaxnreg` double-buffered `i8_gemm`, `gdn_prompt`, `uint4` `moe_fp4`, and 72-line suffix cursor. Even under ~24% busy desktop GPU load: **`#24` `pp16384 = 38,235 ± 968` (pk `39,238`, `+10.0%` vs P15!)**, live `pp24.8K = 37,423`, coding `922–944`, verbatim edit `1,248.5`; **`#28` Swift-Qwen4 1M load `19.8s → 12s` (`-39.4%`) & `pp65536 = 37,163` (pk `38,529`, `+10.3–14.4%` vs P14 idle!)**.
   - **DeepSeek-V4.1-1214 Uncensored (`#15`, PR `#2685` + `#2704` + `#2672`):** Whole-blob aligned NVMe demand reads, per-expert CPU overlap (`run_reading_cpu`), decay RAM LRU, 1-layer lookahead SSD prefetch (`BASALT_NO_PREFETCH=1` killswitch), 8-way set-local LRU lazy-slab `PleReader`, and single-GPU pageable-RAM H2D guard → **load `25s → 17s` (`-32%`), warm coding `27.3 → 32.1 tok/s` (`+17.6%`, `89%` acc, `0.1%` SSD), warm math `37.2 tok/s` (`0.0%` SSD)**.
   - **Inkling-2 & Core Serve (`#2519`, `#2491`, 5 `RESUME` fixes, Win32 & tokenizer):** PR `#2519` fixed Inkling-2 thinking-budget empty answers under `--max-running 2` (live PASS on `#4`, coding **`500.2 tok/s`**, `+18.1%` vs P14); fixed `BYIELD`+cancel hang, 5 `RESUME` cap bugs, Win32 TCP RST drain, `_watch_client` busy-spin, `VirtualLock` 0-byte guard, PCIe Gen5 ramp probe, `StringIdMap` BPE + SWAR JSON + parallel XXH64, and PR `#2618` `leave_background_priority()` (`268/268` Python unit tests PASS).

---

## Dec 15–16 Audit Waves 1–7 & Phase 17 Upgrades (`e6023ac` / `bb8ca0f50526`, `6,285` Kernels, `LOCAL:0, STACK:0`)

1. **Audit Wave 3 & Wave 7 Hardening (`ea6743e`):**
   - Verified live `/health images=true` (`W1-02`), `POST /v1/cache/clear` zeroing live KV (`W3-06`), DS4.1 `-160 MiB` scratch trim (`W3-04`), and clean shutdown (`W3-01/03`) — idle Wave 7 receipts hit **`#24` `1,012–1,038` coding / `1,386.5` copy-edit / `40,983` live 24.8K prefill (`9,318 MiB` free)** and **`#15` DS4.1 `60.5` warm math / `286.4` 2.7K prefill (`3,410 MiB` free)**.
2. **Phase 17 Track 1A & 1B Kernels & Serving (`e6023ac`, `23/23` `test_wave2_fixes.py` + `18/18` `test_phase17_fixes.py` PASS):**
   - **`wavecut #871` `s8 m16n8k32` INT8 Tensor-Core QSA Prompt Attention (`#22, #26, #27`):** Lifted `#26` Swift-Qwen4 256K INT8 + `--lora hermes` to **`887.4 tok/s` coding (`+2.5%`)** and **`37,950 tok/s` 24.8K INT8 prefill (`+2.9%`)** with `0%` LoRA penalty.
   - **`tessera #3325` Multi-Span Guided JSON Spec-Decode (`walk_ff`) + `wavecut #886` 2-Pass QSA Top-512 (`>24K`) + `RX-120` 256T PLE Gate + `RX-188`/`RX-190`/`RX-124` + `>4 GiB` Disk ConvCache Streaming:** Verified **`8/8` valid guided JSON items at `839.1 tok/s`** on `#24`, weight-cached `grouped_up_wide_kernel` + `down_small` bounds guard (`G17-01`), `O(1)` LUT pre-tokenizers (`#4–#6, #15`), and Track 0 serving fixes (DS4.1 unclosed `</｜DSML｜invoke>` flush `0.1`, PNG `eXIf` orientation `0.3`, SSE error/`[DONE]` flush `0.4`, `O(N)` streaming `0.6`, Anthropic `count_tokens` media + `thinking.display` + Responses `agent_message` `0.7`).
   - **DeepSeek-V4.1 (`#15`, `basalt 739f1159d`):** Capping `copy_from_mapped` to `16` CTAs (**154/170 RTX 5090 SMs free!**) + coalesced `gather_q8` MMQ + DS4.1 unclosed `invoke` fix jumped `#15` coding to **`24.1` cold (`+4.3%`) / `38.6 tok/s` warm (`+22.2%`, `91.4%` DSpark acc, `0.1%` SSD, `3,635 MiB` free)**.

---

## Dec 18–20 Phase 18 + Tier-2 Upgrades (`a5448a6` / `567d4e46d3ab`, `6,382` Kernels, `LOCAL:0, STACK:0`)

1. **Phase 18 Qwen4 & Swift-Qwen4 Speedups (`2d3949012759`, `10–13s` load):**
   - **`#24` Qwen4-35B 1M `nvfp4_rk`:** Hit **`1,418.7 tok/s` struct / `712.6` conv / `529.8` prose / `39,895` pp16K / `41,326` pp64K** (`+16–24%` decode, `+23%` pp64K vs Phase 14/16).
   - **`#22` Qwen4-35B 256K INT8:** Hit **`1,352.9` struct / `711.9` conv / `513.9` prose / `38,602` pp16K / `36,866` pp64K** (`10s` load).
   - **`#28` Swift-Qwen4 1M + `--lora hermes`:** Hit **`1,390.9` struct / `625.6` conv / `506.7` prose / `39,800` pp16K / `38,132` pp64K** (`12s` load).
2. **Tier-2 66-File Cross-Family Port + Windows 11 System-Managed Pagefile Fix (`567d4e46d3ab`, `6,382` Kernels `LOCAL:0`):**
   - Ported 13 Qwen4/Qwen3.8/Inkling-2 PRs (`#3786–#3820`, incl. `#3801` INT8 GQA, `#3803` FP4 GQA, `#3794` `fp4_dense`), DS4.1 LUT Engram + L1 overlap + 1× embed GPU broadcast (`ed48b252d`/`a5cca2f97`) + compact CPU D2H (`2f3e47f9d`) + `#3772`/`#3784`/`#3793`/`#3817`, and cross-family P0s (`26e45634b` 8s Windows conv-switch stall, Inkling-2/DS4.1/Qwen3.5 fixes).
   - **Critical Windows 11 `MemoryWatchdog`/`ram_guard` Fix (`G18-01`):** Gated `capped_commit_available(..., ms.ullAvailPageFile)` in `src/platform/memory.cpp` strictly to systems with no active pagefile (`ullTotalPageFile <= ullTotalPhys`), preventing false-positive OOM kills/aborts during transient Windows 11 system-managed pagefile growth with 26+ GiB physical RAM free.
   - **Verified Live Tier-2 Receipts:** **`#24` 1M `tg conv` jumped to `755.2 tok/s` (`+6.0%` vs P18, `+29.5%` vs P16)** (`struct 1,347.3`, `pp64K 38,485`, zero RAM-guard aborts); **`#9` Qwen3.8-27B QUASAR dropped load `5.1s → 4.0s` (`-21.6%`) and jumped `conv` to `276.9 tok/s` (`+9.8–13.9%` vs P14, `struct 794.5`, `pp16K 14,144`)**.


---

## Dec 21–22 Phase 19: Basalt `v0.10.0` Engine (`#7` Glimmer, `#8` Mistral-5) + Basalt C++/PLE/DS4.1/Parser Wave (`#4–#6`, `c82723c`)

### 1. New 9th CUDA Engine — `strata-basalt-v10.exe` (`01fa892aee4a`, `2,619` Kernels `LOCAL:0`)
- Synced `basalt-v10-repo` from `c411390` → `origin/main` (`8d6c007`) while preserving the Win11 system-managed pagefile `memory_available.cpp` fix (`G18-01`), and stacked 6 verified open PRs:
  - **PR `#4007`** (`museglimmer`): +16% prompt attention kernel (12 compute warps, bit-identical) → `#7` `pp16384 11,878 → 13,018 (+9.6%)`, `struct 1,010.7 → 1,651.6 (+63.4%, 30.21 dl)`, `conv 288.7 → 314.0 (+8.8%)`, `prose 205.9 → 221.1 (+7.4%)`, **`3s` ready**.
  - **PR `#3759`** (`mistral5`): defer `learn()` when file-backed SSD experts are active — eliminates host-memory data race causing non-finite logits / `<unk>` loops under SSD spill.
  - **PR `#3842`** (`mistral5`): evict stale CUDA graphs & trim graph pool under VRAM pressure.
  - **PR `#4001`** (`mistral5`: system message after tool result), **PR `#3570`** (narrower chunk retry before dropping extra), **PR `#3996`** (`--kv-host-vmm` opt-in for 13 global KV layers).
  - **`#8` Mistral-5-Nano-95B (`256K` INT8 KV, `--spec 8`, `20s` ready):** `struct 895.5 → 951.7 (+6.3%, 6.94× vs nemochonk)`, `prose 190.4 → 196.1 (+3.0%)`, `pp16384 16,254 → 17,194 (+5.8%)`, `pp65536 16,957 → 18,711 (+10.3%, 13.2× vs nemochonk)`.

### 2. `strata-basalt.exe` C++ Speedups & Safety Fixes (`707e200e6a17`, `6,382` Kernels `LOCAL:0`)
- **`61a5d094a` Solo DFlash2 PLE Anchor Prefetch (8 lines in `qfn_solo.cpp`):** Prefetches the anchor token's 16 PLE rows right after `commit_flush()` before waiting on `dflash2.take()`. On `#6` Qwen4-35B Unbound v1.4 Q8 (`--ple-io direct`), surged **`conv 438.7 → 573.0 (+30.6%)`**, **`struct 983.9 → 1,331.9 (+35.4%)`**, **`prose 386.9 → 459.7 (+18.8%)`**; `--ple-io auto` jumped **`pp16384 21,462 → 41,074 (+91.4%)`**, **`prose 413.4 → 509.8 (+23.3%)`**, **`conv 568.5 → 601.4 (+5.8%)`**, **`struct 1,310.6 → 1,383.2 (+5.5%)`**.
- **DS4.1 IQ2_XXS & AVX2/VNNI Kernels + ABBA-Confirmed `BASALT_NO_PREFETCH=1` (`#4`):** Ported `61857997e` (`gu2.cuh` 4 IQ2_XXS blocks/SM at 5120 inputs) + `555adadbe` (`#2536` spill-free AVX2 `Q8_K`), `19a5ea4a8` (`#2259` single-pass `NT=5..8` `q2_avx2`), `5a940254b` (`#2535` 8-tok AVX2/VNNI `IQ1_S`/`IQ1_M`). Verified `conv 25.6 → 27.3 (+6.6%)` from kernels alone, plus **`27.2 → 29.0 tok/s avg (+6.6% more, +13.3% total)`** from `BASALT_NO_PREFETCH=1` confirmed in both forward (`27.3 → 29.3`) and reversed (`28.7 → 27.1`) ABBA runs; enabled on `#4` in `profiles.json`.
- **Correctness & Memory Hardening:** `c9dfe786c` (turn-end anchor checkpoint retained across tool calls — fixes `#2885` 584K re-prefill), `59b6c3a7e` (chunk non-reservoir `ElasticArray` VMM extents at 8 MiB so partial `trim()` reclaims tail KV VRAM), `559bbe58b` (atomic `ExpertPool::mode_`), DS4.1 `conversation_identity()` override hashing `route.prior`/`route.tail_skip` (preventing cross-routing cache collisions), grammar fixes (`2773fd4cb`, `02d37c45f`, `6ddef3bdb`), and 10 Python parser/serve fixes (`4d8e2389f`, `bff8784e8`, `b61c7b57a`, `dcd5f7470`, PR `#3963`, `maya d1e42a02`, `fe169674d`, `698aa98b0`, PR `#3988`, `38e3d7f8e`).

---

## Dec 22 Phase 20: Unified Basalt `v0.10.0` Wave 1 + Wave 2 (`6bdf8d4`, `31ed061b983f`, `4,913` Kernels `LOCAL:0`)

Retired the legacy split `strata-basalt.exe` (`v0.7.3`) + `strata-basalt-v10.exe` pair and unified all 4 active Basalt model families (`deepseek41;qwen4exp;museglimmer;mistral5`) onto a **single `run\strata-basalt.exe` (`v0.10.0`, `origin/main 313fe4163` + 31 upstream PRs + custom ports, `4,913` kernels audited `LOCAL:0`)**, plus Strata `#10919` (`Cf` invisible Unicode tool-name normalization, `117/117` serve patch hunks):

1. **Wave 1 (`b818aa0ad`, 25 Tier-S PRs + Custom Ports):**
   - Ported load-time PEFT `--lora` (`hermes`/`omp`), `--ple-io auto`, `--kv nvfp4_rk -> nvfp4` alias before `model::check_kv()`, Win11 pagefile `memory_available.cpp` (`G18-01`), `E01`/`E03`, `D02`, `P02`, `V01`, `S01`/`S02`, and **`D01` (`DropPromptRoom`) reordered BEFORE `#4112`'s `copy_bytes()` teardown** (`G20-01`) — eliminating 7× mid-reply 3.9 GiB decode-copy teardowns on `#8` Mistral-5 and jumping `struct 952 -> 1,323` (`+39.0%`, `94.0%` VRAM hit, `62.9 GB/s` CPU pool).
   - Integrated 25 upstream PRs across all 4 families: `#4001`, `#3842`, `#3570`, `#3759`, `#3438`, `#3805`, `#4090`, `#4066` (direct `verify_attn_nvfp4`), `#4020`, `#4021` (512-thread split-N/D prompt union), `#4022` (L2-sliced HC prefill + `__ldcs`), `#4023`, `#3354`, `#4075`, `#3719`, `#3890`, `#3817`, `#3413`, `#3736`, `#3961`, `#4064`, `#3896`, `#4035`, `#4079`, `#4112`, `#4028`, `#4111`, `#4095`, `#3496`.
2. **Wave 2 Batch A — Glimmer (`#3687`, `#3519`), Mistral-5 (`#3749`, `#3852`), Stability (`#4097`):**
   - **`#7` Muse-Glimmer-1.5-30B (`512K`, `--seed 42` A/B, 5/5 wins):** `#3687` (skip unreachable prompt-chunk drafter/last-layer work) + `#3519` (adaptive solo verification tree sizing `>=8K`) lifted `pp16384 13,226 → 14,142 (+6.9%)`, `pp65536 9,329 → 9,954 (+6.7%)`, `conv 315.4 → 323.6 (+2.6%)`, `struct 1,658.1 → 1,690.8 (+2.0%)`, `prose 226.9 → 228.4 (+0.7%)`.
   - **`#8` Mistral-5-Nano-95B (`256K`, same-session A/B):** `#3749` (early `DraftNeed` MTP stop) + `#3852` (lossless stochastic `drawn_drafts`) + `#4097` (scoped atomics & mapped doorbell ordering) lifted `conv 230.3 → 234.0–251.8 (+1.6–9.1%)`, `struct 1,275.2 → 1,291.6 (+1.3%, 93.9% VRAM hit)`, `prose 268.3 → 281.1–284.2 (+4.8–5.9%)`, `pp65536 18,397 → 18,835 (+2.4%)`.
3. **Wave 2 Batch B — Qwen4 `#4057` 12-Commit Stack (Merged Cleanly with `#4066`/`#4021`/`#4022`):**
   - Preserved `#4066`'s direct `verify_attn_nvfp4`, `#4021`'s 512-thread split-N/D prompt union (adding `#4057`'s `page_size==4` fast path & Q8 sync barrier), and `#4022`'s L2-sliced HC prefill + `__ldcs` (adding `#4057`'s `bf16_direct` tap path), while integrating `#4057`'s BF16 taps, solo/commit DFlash2 graphs, `hi6` head screening, fused router+plan/combine, and 8-row compact HC decode tiles (+83 new fused kernels, `4,913` total `LOCAL:0`).
   - **`#6` Qwen4-35B Unbound Q8 (`--ple-io auto --lora hermes`, `--seed 42` A/B, 5/5 wins):** `conv 638.3 → 693.6 (+8.7%)`, **`struct 1,322.0 → 1,522.6 (+15.2%!)`**, **`prose 489.1 → 542.4 (+10.9%!)`**, `pp16384 37,643 → 38,073 (+1.1%)`, `pp65536 38,198 → 39,094 (+2.3%)`.
   - **`#5` Swift-Qwen4-35B Heretic (`--ple-io ram --lora hermes`, `--seed 42` A/B, 5/5 wins):** **`conv 815.8 → 847.2 (+3.8%)`**, **`struct 1,408.5 → 1,512.9 (+7.4%)`**, `prose 529.4 → 549.6 (+3.8%)`, `pp16384 37,900 → 37,986`, `pp65536 38,198 → 38,418`, `14s` ready.
   - **`#4` DeepSeek-V4.1-1214 Uncensored (`IQ2_XXS`):** `conv 31.5 → 32.7 tok/s (+3.8% vs Wave 1, +12.8% vs P19 29.0, 16s ready)`.

---

## Dec 22–23 Phase 21: Unified Basalt `v0.11.0` Waves 3–6 (`ba56d38`, `4f04a205d9c7`, `4,939` Kernels `LOCAL:0`)

Upgraded unified `strata-basalt.exe` from `v0.10.0` to **`v0.11.0` (`origin/main 14a54d723`)** with strictly lossless (`KL = 0.0`, `LOCAL:0`) cross-engine ports:

1. **Upstream Sync & PR Stack:** Merged `v0.11.0` + `#3086` (opt-in Mistral-5 Hadamard `--kv nvfp4` + quantized MTP KV cutting KV `528 → 288 B/tok/layer` while keeping `--kv int8` default), `#3426` (wider BF16 multi-row & router tiles), `#4111` (Mistral-5 long-prompt key filter), `#4028` (short-read hybrid GPU/CPU split), `#4141` (irregular prompt IDs in repeating rows), and `#4112` + `#4079` + `#4021–#4023`.
2. **Lazy Unified-Diff Shadow Proposer (`TensorFold#11366` `DiffMirror`):** Wired `include/basalt/spec/diff_mirror.hpp` into `SessionRequest::lookup_window` / `observe_policy` (`BASALT_DIFF_MIRROR=1` default, `KL = 0.0`, zero overhead on non-diff traffic; live `#5` 451-tok unified diff hit `715.8 tok/s` wall in `0.63s`).
3. **Mistral-5 Streaming Tool-Call Recovery (`TensorFold#11272`) & Glimmer Tree-Scale Sweep:** Ported streaming-safe unclosed-`[THINK]` `[TOOL_CALLS]` recovery to `serve/models/mistral5.py` and verified `BASALT_GLIMMER_TREE_SCALE=0.60` as the exact 6-point `--seed 42` optimum (`334.2` conv).
4. **Verified Wave 3–6 Peak Numbers (`4,939` kernels `LOCAL:0`, `--seed 42`):**
   - **`#5` Swift-Qwen4 35B (`1M + --lora hermes`, load-time merged `0` runtime overhead):** `conv 915.4–924.3` / `struct 1,594.8–1,602.7` / `prose 591.8` / `pp16K 41,483–41,580` (`10–11s` ready).
   - **`#6` Qwen4 Unbound Q8 (`1M + Q8_0 PLE + --lora hermes`):** `conv 719.6–730.5` / `struct 1,589.2` / `prose 568.0` / `pp16K 41,483` (`15s` ready).
   - **`#7` Muse-Glimmer-1.5-30B (`512K INT8`):** `conv 334.2` / `struct 1,684–1,718.4` / `prose 231–237.9` / `pp16K 14,458` / `pp64K 10,606` (`3s` ready).
   - **`#8` Mistral-5-Nano-95B (`256K INT8`, opt-in `--kv nvfp4`):** `conv 272.8–279.3` / `struct 1,308.7–1,411.4` / `prose 285.5–294.0` / `pp64K 18,335–19,100`.
   - **`#4` DeepSeek-V4.1-1214 (`128K IQ2_XXS`):** `conv 35.3–36.6` (`+11.9%` vs Wave 2 `32.7`, `+43.0%` vs pre-P19 `25.6`).

---

## Dec 23–24 Phase 22: Waves 8A–10A + Clean-Room Engram L1 V3 (`#9–#12`) + `0-ULP` Runtime Overhaul & Q8_0 PLE RAM (`3424f11`, `a246729e9925`, `4,975` Kernels `LOCAL:0`)

Upgraded `strata-basalt.exe` (`basalt-v10-repo@c16a873f9`, SHA-256 `a246729e9925`, companion `strata-basalt-bench.exe` `c0a37dea0cab` & `basalt-vision.exe` `be55498c259b`) across **Waves 8A–10A** plus native `qwen4exp`/`museglimmer`/`mistral5` Engram L1 V3 and a **`0-ULP` Engram runtime overhaul**, verified at **`4,975 / 4,975` CUDA kernels `LOCAL:0`**.

1. **Waves 8A–10A (`+61` atomic commits across all 4 model families):**
   - **P0 Win11 / CUDA Race / Stability:** `475940356` (`sdsa_sampled.cuh` missing `__syncthreads()` Xid 31 fix), `#4161` Win11 `DirectFile` IOCP concurrency `1 → MAXDWORD`, `#4249` commit-bounded RAM sizing, `#3646` `PinMapping::SingleVmm`, `#3658` `__fdiv_rn` rounding under CUDA 13.5, `aktor-lab db8d96244` per-request grammar failure isolation, `#4379` long-doc parking (`41.9×` TTFT), `#4220` byte-identical text KV prefix on first image, and `#4385–#4387` PDF/video timing.
   - **Muse-Glimmer (`#7`/`#9`):** `#4323` 1-launch bitonic sorted sampler for `32 < top_k <= 64`, `#4324` single-pass FP4 quant + fused `add_norm_rms_quantize`, `#4292` 24/48-row NVFP4 decode windows, `e7e642bb1` `0..512K` single decode graph (kills 10 recaptures), `#4383` opt-in periodic prompt checkpoints → **`#7` new base high `1,727` struct / `14,630` pk `pp16K` / `328` conv / `237` prose**.
   - **Mistral-5 (`#8`/`#10`):** `pr-4329` dense arena packing (**`+8` VRAM experts/layer -> `211/512`** on `#8`, `+6`/layer on `#10`), `#4193` bit-exact signed 512+512 `>=32K` SDSA cutoff fix, 5× lossless `#4203` (`step_rows_v4`, `gdp_conv_prep_rows4`, `sdsa_keys` MTP `mx_slice`, `Session::settle` `DrainSide` overlap, coalesced `uint2` `mx_codes` + exact `tanhf`) + `#4290` `grow_start()` VRAM clamp, `DiffMirror` v2 (`ShadowIndex` line/JSON/diff views), `sm_copy` WDDM bypass, and `mistral5.py` null-tool & post-assistant `system` hardening → **`#8` `pp8K 10,073 → 12,879 (+27.9%)`, `pp32K 18,551`, `struct 1,122 → 1,309 (+16.7%)`, `conv 219 → 248 (+13.2%)`, `prose 254 → 291 (+14.6%)`**.
   - **DeepSeek-V4.1 (`#4`):** `pr-4370` exact-BF16 router freeing **`+140 MiB` VRAM** (`56/384` experts, `1,200` copy slots), `pr-3793` warp-local index proj (`-37.9 KB` SMEM), `pr-3784` fused routed+shared `hc_post_kernel`, `#4219` spill-hit scratch staging, and `sm_copy` dropping drafter block time **`1.32 → 1.18 ms (-10.6%)`** (`live 256-tok code 14.0 → 15.4 t/s`, `+10.0%`).
   - **Qwen4 (`#5`/`#6`):** `#3054` 170-SM `gdn_commit_lazy`, `#3794` `hc_fp8_mix` warp reuse, `#3724` 2-CTA/SM 3-stage `gdn_prompt`, `#3093` tiled 1M QSA scratch, and switching `#6` Qwen4 Unbound Q8 (`20.3 GiB` `Q8_0` PLE) to `--ple-io ram` → **`pp16K 22,875 → 40,973 (+79.1%)`, `struct 1,509 → 1,607 (+6.5%, NEW HIGH)`, `conv 581 → 658 (+13.3%)`, `prose 491 → 590 (+20.2%)`**.
2. **Clean-Room RTX 5090 Qwen4-35B Engram L1 V3 (`#11`/`#12`) + Native `qwen4_engram_graft_kernel` (`REG:48, LOCAL:0`):**
   - Reads DeepSeek-V4.1's `IQ4_NL` Layer-1 Engram directly from existing local `.basalt` section `[10]` (`0` extra donor GB); targets `layers[1]` post-PLE dominant mHC stream `s3` (`0.1089` RMS vs `0.0095–0.0193`); `48.04 MiB` adapter (`62.7 MiB` VRAM), `tau=0.95 alpha=10.0` achieves **`-0.1900 NLL` at `876×` selectivity** (`act_s = 0.0081%`, `0.0 max Δlogit` at `alpha=0.0`, `0/16` shuffled diffs, `16/16` true hits).
3. **`2026-12-24` `0-ULP` Engram Runtime Overhaul (`c16a873f9`, 22 files):**
   - Raised `core::sm_upload_mapped` cutoff `256 → 512 KiB` (`T=11..16` DFlash2 verify stays off WDDM copy engine); lock-free `Tokenizer::encode_with_scratch(..., parse_special=false)` + 8-thread persistent `WorkerPool` + L1D stack-buffered `IQ4_NL` dequant + FP64 `norm_e` RMSNorm; `PleReader` `QD=1024` + `kEngramPromptTile=512` 4-tile async prefill ring (zero `cudaStreamSynchronize` drains); lazy `cache_rows` tuned per profile (`64M` `#9`, `32M` `#11/#12`, `1M` `#10`).
   - **Verified `--seed 42` Before → Cold / Warm Results:**
     - **`#9` Muse-Glimmer Engram V3 (`64M`):** `pp16K 6,701 → 11,317 / 14,227 (+112.3%)`, **`struct 1,638 → 1,706 / 1,857 (+13.4%, NEW OVERALL RECORD beating base #7!)`**, `conv 262 → 280 / 323 (+23.1%)`, `prose 176 → 183 / 214 (+21.6%)`, `3s` boot.
     - **`#10` Mistral-5 Engram V3 (`1M`):** `pp8K 6,652 → 8,162 / 12,223 (+83.7%)`, `struct 1,066 → 1,135 / 1,209 (+13.4%)`, `conv 222 → 246 cold (+10.6%) / 233 warm`, `prose 249`.
     - **`#11` Swift-Qwen4 Engram V3 (`32M`):** `pp16K 19,436 → 18,674 / 38,160 (+96.3%)`, `struct 1,326 → 1,338 / 1,575 (+18.8%)`, **`conv 785 → 827 / 973 (+23.9%, 74.4% acc vs base 68.7%, BEATS BASE #5!)`**, **`prose 475 → 455 / 610 (+28.5%, BEATS BASE #5!)`**.
     - **`#12` Qwen4 Unbound Q8 Engram V3 (`ram`+`32M`):** `pp16K 14,073 → 23,065 / 37,474 (+166.3%)`, `struct 1,384 → 1,429 / 1,559 (+12.6%)`, **`conv 543 → 566 / 739 (+36.1%, 56.3% acc vs base 50.4%, BEATS BASE #6!)`**, `prose 422 → 432 / 574 (+36.1%)`.

<img src="../../charts/engram-l1-v3-overhaul.png" alt="Phase 22 Clean-Room Engram L1 V3 (#9–#12), Q8_0 PLE RAM (#6) & 0-ULP Runtime Overhaul" width="840" />

---

## Dec 24 Phase 23: Waves 11A–12A + Spellbreak Mistral-5 (`2bc4e12`, `cfde1acfb294`, `5,012` + `30` vis Kernels `LOCAL:0`)

Upgraded `strata-basalt.exe` (`basalt-v10-repo@a625a64ae`, SHA-256 `cfde1acfb294`, companion `basalt-vision.exe` `80a0a898bf60`) across **Wave 11A + Wave 12A** (`5,012/5,012` + `30/30` kernels `LOCAL:0`, `104/104` Python tests + `5/5` static checks PASS):

1. **Wave 11A + Post-11A Blackwell/Win11 Fixes (`494019c51..dda505cff`):**
   - **P0 Core & WDDM Safety:** `#4553` (`qsa_dec_attn_body_chunk.inc` PDL `__ldg` hoist fix), `#4508` (`moe_mxfp8.cu` UE8M0 `0xFF` mask), Win11 host-VMM cap (`bf5c7b816+b741b9dba+9849d44c0`), `ElasticArray` OOM (`490a1ff9b`), fail-closed `init_sparse_down`, TensorFold NaN-propagating SwiGLU/ReLU² clamps, `#4530+#4510` Mistral-5 Win11 vision lend retry, Qwen4 RGBA over-white, Glimmer grammar/tool guard suite (`d715dd319..af5d4754a`), and `#4227` bounded `ConversationStore` locks.
   - **Boot & Memory Breakthroughs:** **`#4484` single host-VMM range + async `HostSpan` backing** (halved Mistral-5 `#8/#10` boot **`21–22s → 10–11s`** and DS4.1 `#4` boot **`20s → 11.9s`**!), **`#4422` DS4.1 DSpark `Q8_0 markov_w2` + mapped `w1`** (reclaimed **`92.7 MiB` VRAM -> `2.80 GiB` DSpark, `57/384` VRAM experts, `3,066 MiB` free**, drafter head **`0.73 → 0.46 ms`, `-37%`**), `#3676` exp-decay `heat_` + hysteresis, `5bb7dcc21` 4-panel SDSA, `#1880` AVX-512 `Q8_K`, `#4314` multi-col `SuffixDrafter`.
   - **Blackwell Discrete High-SM Fixes (`G23-03`):** Added lock-free single-GPU (`cudaGetDeviceCount == 1`) fast path in `cuda_launch.hpp` across all 12 hot launchers, restored `RowsOnX=true` + `128×32 st4` on discrete high-SM GPUs (`!integrated && sm >= 128`) in `dense_sk.cu` (`pp16K 38.7K → 40,476`), and templated `thin_kernel<F16, HasExtra>` to drop dead `ex_acc` registers.
2. **Wave 12A (`a9bff9024..a625a64ae`):**
   - **Qwen4 (`#5/#6/#11/#12`):** `Verifier::PleAsync` overlap for single-GPU `ar_on()` + `after_combine4` PDL2 + `PdlScope` in `record_head.cpp`, `gdn_commit` `STREAM_L2` (`__ldcs`/`__stcs`), single-step pipelined `px::score_tile`, `#3723` `Big16` 16-warp `128×256` `i8_gemm` (`LOCAL:0`), `#3536` `cublasLt` width-invariance, `#4251` DFlash2 `mean_layers`.
   - **Mistral-5 (`#8/#10` Spellbreak Zero-SFT Bounded-IPO `KL=0.00001`):** `#4330` demand-staged single-bank prompt path for medium prompts (`129..1024`, `chunk_from 320→128`), `#4376` opt-in `--late-edit-checkpoint`, `397483e56` `draft_rows` unfused fallback.
   - **Muse-Glimmer (`#7/#9`) & Sampler:** `84d2c9d37` bounded single-card quantized prompt KV slices (`stage_cells=0`), `#4301` `row_seed(p, t)` fix, `#4576` preserve rejected tool text/logprobs on retry cutoff.
3. **Verified Clean Idle-GPU Wave 12A Results (`--seed 42 -r 2`):**
   - **`#4` DeepSeek-V4.1-1214:** **`11.9s` boot (`-40.5%`)**, drafter `1.21 ms` (`0.46 ms` head), live idle **`25.0` cold / `33.8` warm / `48.9` peak t/s (`3.18×` vs W10 `15.4`)**, `57/384` VRAM experts, `3,066 MiB` free.
   - **`#5` Swift-Qwen4 1M:** **`struct 1,629.1` warm RECORD**, **`prose 644.3` warm (`+12.1%` RECORD)**, `conv 879–956`, `pp16K 40,476`.
   - **`#6` Qwen4 Unbound Q8 RAM:** **`conv 734` warm (`+11.6%` RECORD)**, **`struct 1,611.1` RECORD**, `prose 593.9`, `pp16K 39.8–40.5K`.
   - **`#8` Mistral-5 Spellbreak 256K:** **ALL-TIME RECORDS** — **`11s` boot (`2.0×`)**, **`pp8K 12,946` (`+8.3%`)**, **`struct 1,401.4` (`97.9%` acc, `+19.1%` vs W10)**, **`conv 257.8`**, **`prose 288.3` (`+10.0%`)**.
   - **`#9` Muse-Glimmer + Engram V3:** **`pp16K 14,301` RECORD**, **`prose 215.4` RECORD**, `conv 331.3`, `struct 1,850` (`3s` boot).
   - **`#10` Mistral-5 Spellbreak + Engram V3:** **`10s` boot (`2.2×` RECORD)**, `pp8K 11.5–12.3K`, `struct 1,277–1,321`, **`conv 238.0` RECORD**, `prose 258.8`.
   - **`#11` Swift-Qwen4 + Engram V3:** **ALL-TIME RECORDS ON ALL 4 METRICS** — `pp16K 21,942` cold / **`38,336` warm**, **`struct 1,597.4`**, **`conv 1,146.5` (`79.2%` acc — crushes `#5`!)**, **`prose 639.6`**.
   - **`#12` Qwen4 Unbound Q8 + Engram V3:** **`struct 1,604.7` (`96.3%` acc, RECORD)**, **`prose 587.5` RECORD**, `conv 694.1`, `pp16K 37,390`.

<img src="../../charts/waves11-12-breakthroughs.png" alt="Phase 23 Waves 11–12 Breakthroughs" width="840" />

---

## Dec 29–30 Phase 24: Waves 13–14B + 14D Cross-Engine Ports, `512K INT8` Qwen4 & `qjet` SVD Draft Head (`14c941c`, `4d6f6265e27c`, `5,090` + `30` vis Kernels `LOCAL:0`)

Upgraded `strata-basalt.exe` (`basalt-v10-repo@89b3a4fbc`, SHA-256 `4d6f6265e27c`, companion `basalt-vision.exe` `bc59740f8c5a` & `strata-basalt-bench.exe` `f96da55cd678`) across **Wave 14B + Wave 14D** (`5,090/5,090` + `30/30` kernels `LOCAL:0`, `0` odd `desc[UR*]` registers in CUDA 13.5 SASS, strict `KL = 0.0` / `0-ULP` target math):

1. **Wave 14B Core & Per-Model Speedups (`ba51f5ee3..1e89c0ff8`):**
   - **P0 Python & C++/CUDA Fixes:** PR `#5338`, `#5285` `console_flags()`, DS4.1 DSML / Mistral-5 scores / Glimmer ATEM / `O(N)` Qwen parser / lone surrogates / `Niko1221#12269` ATEM recovery; C++/CUDA `#5350/#5383`, `#5365`, `#5398`, `#5044`, `#5378`, Win11 `DirectFile`/`FileReads`/`PleReader`/Philox/grammar fixes.
   - **DeepSeek-V4.1 (`#4` OpenUncensored `288.9 GiB` w/ `Q5_K` Engram):** `#4653` INT8 TC `moe_iq` prefill + final-layer prompt skip.
   - **Muse-Glimmer (`#7`/`#9`):** 4K prompt chunk, 96 MiB solo slack, `#5204` alias, `#4528` INT8 KV pipeline, PR `#5024` 170-SM tail + `ldsm4` DB + SMEM quantize.
   - **Mistral-5 (`#8`/`#10` Spellbreak):** `#4626` `gdp_scan_tc`, `#4874` `kv_ensure`, `2c766dbe8` `mx_pk_loop` + `stream_step`, `32c94d56b` PDL, PR `#5095` `moe_merge_combine` + L2 warm + MTP `route_first`, PR `#5396` prompt layout credit.
   - **Qwen4 (`#5/#6/#11/#12`, switched to `512K --kv int8` + Unbound v2.0 Q8):** Streaming QSA (`589737324` + `#5027`), `#5280`, `#5135`, `#5399` Vision scratch `3.22 → 0.98 GiB`, `#5405`, live `--kv int8` QSA `expand()` `__syncthreads()` race fix (`d54b10809`, `G24-04`), and **2-branch DFlash2 fork on `--kv int8`** (`bdd143409`). Preserved `--lora hermes`, `--engram-graft`, live `dense_sk.cu`, and `mid_chain.cu` without `OUT_DB` (`G24-01`).
2. **Wave 14D Deferred Basalt PRs & Cross-Engine Lossless Ports (`a70c888a5..89b3a4fbc`):**
   - **Deferred Basalt PRs:** `#5335` Win11 `FileCache::Bypass` unbuffered large-piece spilling reads + 4K RAM align, `#5356` DS4.1 `host.stage[1]` prefetch during attention, `7d00b435a` in-place `hc_post` + bounded Engram scratch (`-1.25 GiB`), `f0c2f8516`/`26b3e1d9a` RAM tier retention, `ab7517c29` QSA visible tail fix, `#5158` retain last user/tool turn as prompt-cache checkpoint.
   - **Cross-Engine Ports (`KL = 0.0`):**
     - **`qjet 68596fb` Muse-Glimmer 512-Dir SVD Draft LM Head (`fbae380de` + `89b3a4fbc`):** Screens 202,048-vocab draft logits in 512-dim SVD space (`glimmer-basis-512.bin`, `3.4 MiB` disk / `62 MiB` VRAM, `kBins=256 / kKeep=24`) then rescores with exact NVFP4 LM head — `100% KL = 0.0` target parity.
     - **`Tessera #4956` (`921ac2fc1`):** `gdn_prompt` `PrepareShared` SMEM union lifting occupancy `2 → 4` CTAs/SM.
     - **`Wavecut #1613` (`34f5fb889`) + `222043b6e/701d1c5ca` (`53274a46d`):** `+32 B` QSA radix histogram bank-conflict pad + `IQ1/IQ2/Q2_K/Q3_K` MMQ 0-conflict SMEM tile-store swizzles.
     - **`Niko1221/Strata #12166` (`5f37749a6`):** `0-ULP` `float4` vectorized DSpark MoE combine (`k_combine_f4`).
     - **`ik_llama 319e6da6` + `TensorFold da541932cd` (`d849ea812`):** 4-block Zen-5 AVX-512 `quantize_row_q8_1` + draft token ID bounds validation.
   - **Reverted (`89b3a4fbc`, `G24-02`):** Caught and reverted `Wavecut af035dfd8` FTZ `sigmoid_approx` in target `fp8_tma/common.cuh` & `mistral5/kernels/streams.cu` (`1–3 ULP` drift dropped `#6` struct `1,700.7 → 1,623.6`), restoring `0-ULP` target parity and all-time highs.
3. **Verified All-Time Record Wave 14D Results (`--seed 42 -r 2`, all 9 Basalt profiles `#4–#12` set new highs):**
   - **`#4` DeepSeek-V4.1-1214 OpenUncensored (`288.9 GiB`):** **`9s` boot (`-33%`)**, **`211.7 pp/s` 2K (`+38.9%`)**, **`20.8` cold / `42.5` warm JSON (`46` peak, `+69.3%` vs W13)**.
   - **`#5` Swift-Qwen4 (`512K INT8`):** **`pp16K 38,602` / `struct 1,707.0` (`+7.0%`) / `conv 897.9` / `prose 668.3` (`+11.6%`)**.
   - **`#6` Qwen4 Unbound v2.0 Q8 (`512K INT8`):** **`pp16K 38,248` / `struct 1,700.7` (`+11.7%`) / `conv 783.1` (`+26.7%`) / `prose 631.6` (`+9.8%`)**.
   - **`#7` Muse-Glimmer-1.5 (+ SVD):** **`pp16K 15,278` (`+10.3%`) / `struct 1,776.7` (`+9.5%`) / `conv 358.5` (`+13.1%`) / `prose 253.9` (`+12.3%`)**.
   - **`#8` Mistral-5 Spellbreak:** **`10s` boot / `pp8K 13,966` (`+10.9%`) / `struct 1,494.4` (`+6.8%`) / `conv 310.3` (`+14.9%`) / `prose 318.3` (`+12.9%`)**.
   - **`#9` Muse-Glimmer + `Q5_K` Engram (+ SVD):** **`pp16K 14,642` / `struct 1,867.8` (`+7.0%`, ALL-TIME RECORD!) / `conv 325.2` (`+12.1%`) / `prose 251.6` (`+9.4%`)**.
   - **`#10` Mistral-5 + `Q5_K` Engram:** **`pp8K 13,510` (`+16.7%`) / `struct 1,450.9` (`+3.5%`) / `conv 285.2` (`+12.7%`) / `prose 297.0` (`+13.8%`)**.
   - **`#11` Swift-Qwen4 + `Q5_K` Engram (`512K INT8`):** **`pp16K 35,557` / `struct 1,635.9` (`+10.3%`) / `conv 1,034.7` (`+13.1%`) / `prose 646.6` (`+12.8%`)**.
   - **`#12` Unbound v2.0 Q8 + `Q5_K` Engram (`512K INT8`):** **`pp16K 34,033` / `struct 1,681.7` (`+14.8%`) / `conv 729.3` (`+13.4%`) / `prose 626.5` (`+15.0%`)**.

<img src="../../charts/waves13-14-breakthroughs.png" alt="Phase 24 Waves 13–14 Breakthroughs" width="840" />
