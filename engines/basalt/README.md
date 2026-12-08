# Basalt `v0.7.0+` (`Qwen4-35B` `#22–#25`, `Qwen3.8-27B QUASAR` `#9`, `Inkling Unbound v3.1` `#4`, `Cyber v2` `#5–#6` & `DeepSeek-V4.1-Flash` `#15`)

**Target Models (`-DBASALT_MODELS="deepseek41;inkling2;qwen35;qwen4exp"`, rebuilt Dec 8 `f0fa34f`, `6,080` kernels, `LOCAL:0`, `0` live PDL races):**
- **`Qwen4-35B-A3B NVFP4` `.basalt`** (`#22` 256K INT8, **`#23` Zero-LoRA Looped `T=3` 256K**, **`#24` 1M All-VRAM `--kv nvfp4_rk`**, **`#25` Looped `T=3` 1M All-VRAM `--kv nvfp4_rk`** — `10,240/10,240` all-GPU NVFP4 experts + per-row INT8 dense/head with **P9 certified `hi6` two-stage screened LM head** + FP8 HC + `10.7 GiB` pinned DDR5 `IQ4_NL` PLE + embedded `DFlash 2` + `SuffixStreak` + dynamic `BF16` ViT)
- **`Qwen3.8-27B QUASAR NVFP4` `.basalt`** (`#9`, `jesdga/Qwen3.8-27B-Basalt`, `basalt_arch=qwen35` — `16.00 GiB` `QUASAR-QAT` NVFP4 + FP8 head + `256K` `INT8` KV + embedded `DFlash 2` (`spec=16`) + `Suffix-5` + `RecTreeMode` zero-stack GDN + dynamic `BF16` ViT)
- **`Inkling-2-Mini Unbound v3.1 DFlash2` `.basalt`** (`#4`, `Chriserer/Inkling-2-Mini-Unbound-v3.1-DFlash2-Basalt` — `16.57 GiB` ModelOpt NVFP4 + embedded DFlash2 + `B1` `head_step_kernel` PDL fix + `--spec 12 --suffix-draft 3` + dynamic `BF16` ViT)
- **`Inkling-2-Mini Cyber v2` `.basalt`** (`#5–#6`, `16.48 GiB` `NVFP4` + `Q8_0` all-GPU, `256K` `FP8` & `1M` Hybrid `FP8`/`NVFP4` VMM KV + embedded `DSpark` + `Suffix-3` + dynamic `BF16` ViT)
- **`DeepSeek-V4.1-Flash-1017` `.basalt`** (`#15` Uncensored `UD-IQ2_XXS` `156 GiB` & historical `242.1 GiB` `UD-IQ1_M` tuning series — 40L MLA + 20L Compressor + 2L Indexer, `40 × 384` routed experts + 2L IOCP Engram + embedded `DSpark` with **P9-01 Top-256 Shortlist Fused Markov Walk** + Wave 3A Layer-Major prefill + dynamic `BF16` ViT)

**Upstream Base:** `jesdga95/basalt` **`v0.7.0+`** (`7e84cb351` + Dec 6–8 Waves 1–4 & Phase 7–9 `f0fa34f`, `-DBASALT_MODELS="deepseek41;inkling2;qwen35;qwen4exp"`)  
**Binaries:** `strata-basalt.exe` & `basalt-vision.exe`  
**Spill Status:** **`LOCAL:0`** (`0` register spills across all `6,080` kernels, `0` live PDL races)

---

## Headline Results (Single RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

| Profile | Model / Mode | Measured Decode Throughput | Key Telemetry & Prompt Prefill |
| :--- | :--- | :--- | :--- |
| **`#22` Qwen4-35B NVFP4 256K** (`--ple-io ram`) | `16.9 GiB` GPU experts + `10.7 GiB` DDR5 PLE + `256K` `INT8` KV + CUDA-graphed `DFlash 2` + P8 `LD256`/DF2 Fast + **P9 `hi6` vhead & `SuffixStreak`** | **`1,228.2 tok/s`** struct pk · **`510.3`** conv · **`469.7`** prose (`P9-02` isolated `+3.18%` struct / `-11.8%` head ms; stacked ABBA **`+2.95%` `1,194.0`**, `94.7%` acc!) | **`33,553`** pp16K · **`32,386`** pp64K · **`31,913`** pp128K · `8,351 MiB` free · `15 s` load |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (ALL-VRAM) | Rot-K/Q + unrot-V `nvfp4_rk` (`1M` ALL-VRAM) + `KvFmt::Fp4` union + FP8 QSA + P8 8-CTA 1M Top-K + **P9 `hi6` vhead & `SuffixStreak`** | **`1,209.9 tok/s`** struct pk (`P9` matched `+2.28%` struct / `+1.50%` conv / `+0.86%` prose) · **`586.0`** @ `98.6K` · **`529.1`** @ `462.2K` (**`+31.2%`** vs pre-P8!) · **`DiffMirror 1,133.1`** · **`JsonCopy 1,066.6`** | **`33,867`** pp64K (`+46.1%`) · **`33,210`** pp128K · **`31,746`** pp256K (`+44.9%`, **`+43.1%` vs 96G PRO 6000!**) · **`28,070`** pp512K (`+47.1%`) · **`24,971`** pp768K · **`100%` `462.2K` dual-needle recall** · `9,074 MiB` free |
| **`#23` Qwen4-35B Looped `T=3`** (72 eff. L) | Zero-LoRA `--loop-adapter` (`54` GDN + `18` QSA slots) + CUDA-graphed `DFlash 2` + P8 `LD256`/DF2 Fast + **P9 `hi6` vhead** | **`691.4 tok/s`** struct · **`332.0`** conv · **`265.4`** prose · `602.9` live math (`+38.4%` vs `#19`; `P9` matched `+0.65%` struct) | **`17,156`** pp16K · **`16,721`** pp64K · **`15,666`** pp128K · **`-4.7 GiB` VRAM** vs `#19` (`7,932 MiB` free) |
| **`#25` Qwen4-35B Looped `T=3` 1M** (`nvfp4_rk`) | Zero-LoRA Looped `T=3` (`72L`) + `1M` ALL-VRAM `nvfp4_rk` KV + P8 8-CTA Top-K + **P9 `hi6` vhead & `SuffixStreak`** | **`667.3 tok/s`** struct (`93.9%` acc) · **`310.1`** conv (`P9` `+0.96%`) · **`348.1`** @ `98.6K` · **`310–324`** @ `462.2K` · `DiffMirror 639.2` / `JsonCopy 586.0` | **`17,190`** pp128K (`+9.7%` vs `#23` INT8!) · **`16,049`** pp256K · **`14,194`** pp512K · **`100%` `462.2K` dual-needle recall** · `8,823 MiB` free |
| **`#9` `Qwen3.8-27B` QUASAR NVFP4** (`RecTree`) | `16.0 GiB` NVFP4 + `256K` `INT8` KV + `DFlash 2 (16)` + `Suffix-5` | **`801.6 tok/s`** struct (**`15.4×`** vs `51.9` stock) · **`708.6`** code · **`286.6`** live conv (**`+15.9%`** RecTree) | `STACK: 192 → 0 B` · `11,177 MiB` free VRAM · `KLD 0.0259` · `959–999` copy/repeat |
| **`#4` Inkling Unbound v3.1 DF2** (`+B1` PDL) | `16.57 GiB` NVFP4 + `256K` `FP8` + `DFlash 2 (12)` | **`456.1 tok/s`** comb math (`640.3` ans `95.1%` acc) · `634.9` `community-1` | `11.7 s` load · `11,715 MiB` free · `B1` `head_step_kernel` PDL race fixed · `-30.7 pp` loops |
| **`#5–#6` Inkling Cyber v2 `256K` / `1M`** | `16.5 GiB` `NVFP4` + `256K` `FP8` / `1M` Hybrid VMM KV | **`468.5 tok/s`** high-effort math (`#5`) · **`446.8`** math / `445.0` coding (`#6` 1M) | **`21.7–22.1K tok/s`** cold prefill · `99.93%` Turn-2 hit (`7 ms`) · `13.2–13.7 GiB` free |
| **`#15` `DeepSeek-V4.1-Flash` Fast** (`UD-IQ2_XXS`) | `156 GiB` (`103 GiB` SSD + `53 GiB` VRAM/DDR5) + Layer-Major | **`28.1–35.7 tok/s`** decode (`UD-IQ2_XXS`; `50.6` historical `242G` `IQ1_M` Fast) · `21.3` Vision | **Prompt prefill (Layer-Major, `0` extra VRAM):** `pp32K` `1,006 → 1,463` (`+45.4%`), `pp64K` `1,270 → 2,019` (`+59.0%`, `61.7K` tok in `30.5s`) |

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
