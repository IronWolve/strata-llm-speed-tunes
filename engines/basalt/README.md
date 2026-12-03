# Basalt `v0.6.2+` (`DeepSeek-V4.1-Flash` `242.1 GiB` & `Inkling-2-Mini Cyber v2` `NVFP4` `256K` / `1M`)

**Target Models (`-DBASALT_MODELS="deepseek41;inkling2"`):**
- **`DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt`** (`#37–#39`, `242.1 GiB` `BASALTMF` v2, 40L MLA + Compressor + 2L Indexer, `40 × 384` routed experts + 2L IOCP Engram + embedded `2.41 GiB` `DSpark` + dynamic BF16 ViT)
- **`Inkling-2-Mini Cyber v2` `.basalt`** (`#45–#46`, `16.48 GiB` `NVFP4` + `Q8_0` all-GPU, `256K` `FP8` & **`1M` Hybrid `FP8` SWA + `NVFP4` Global** elastic VMM KV + embedded `DSpark` + `Suffix-3` + dynamic BF16 ViT)

**Upstream Base:** `jesdga95/basalt` **`v0.6.2`** (`68f775b3`) + 10 PRs (`#584, #711, #822, #929, #970, #1040, #1082, #1125, #1146, #1175`) + **`InklingModel::take_room` free-VRAM fast path fix** + `TensorFold` `TF5` + Windows 11 `B1` fix  
**Binaries:** `strata-basalt.exe` & `basalt-vision.exe`  
**Spill Status:** `3,121` CUDA kernels, **`LOCAL:0`** (`0` register spills)

---

## Headline Results (Single RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

| Profile | Model / Mode | Measured Throughput | Key Telemetry |
| :--- | :--- | :--- | :--- |
| **`#46` Inkling Cyber v2 `1M`** (`--max-running 2`) | `16.5 GiB` `NVFP4` + `1M` Hybrid `FP8`/`NVFP4` KV | **`446.8 tok/s`** math (`+9.0%`) · **`442.5–445.0 tok/s`** C++20 coding (`+13.4%`) · **`20.89–21.66K tok/s`** cold prefill (**`+51%` via `take_room` fix**, `581.7 tok/s` post-pf decode) · **`283.6–300.4 tok/s`** Vision | **`9–11.7 s` load** (`5.0–5.5×` faster vs `58.9 s` 64-slot default), `99.93%` Turn-2 cache (`7 ms`), `0` evictions |
| **`#45` Inkling Cyber v2 `256K`** (`--max-running 2`) | `16.5 GiB` `NVFP4` + `256K` `FP8` KV | **`468.5 tok/s`** high-effort math *(new high! **`+6.0%`** vs P4 via `A02` 32× sampler fix)* · **`415.7–433.8 tok/s`** coding · **`21.72–22.14K tok/s`** 9.9K prefill (`573.6–620.7 tok/s` post-pf decode) · **`256–300 tok/s`** Vision | **`8 s` load**, `99.93%` Turn-2 cache (`7 ms`), `100%` GPU hit |
| **`#38` DeepSeek-V4.1 Fast** (`--max-running 1`) | `242.1 GiB` `UD-IQ1_M` (`--route-prior 0.1 --route-tail-skip 3`) | **`50.6 tok/s`** `T=1.0` thinking *(new high! **`+17.4%`** vs P5 `43.1`, **`+46%`** vs P4, **`+130%`** vs `22.0` pre-tune!)* · **`28.9–33.2 tok/s`** coding (**`2.24 s` TTFT** vs `4.8 s` P4) · **`492.5`** (`+6.1%` `B04`) 5.2K / **`632.4 tok/s`** 11.7K prefill (`#1190`) | `+1,415 MiB` VRAM vs 8-slot, **`99.7%`** Turn-2 cache (`#1178`, `2.6 s` TTFT), `79.4–86.1%` cache hit |
| **`#37` DeepSeek-V4.1 Turbo** (`--max-running 1`) | `242.1 GiB` `UD-IQ1_M` (`--route-tail-skip 5`) | **`24.0–31.4 tok/s`** coding (`92%` acc) · **`22.8–27.4 tok/s`** thinking · **`16.5 tok/s`** GPU vision | `3.4 s` TTFT, `0` idle ViT VRAM |
| **`#39` DeepSeek-V4.1 Exact** (`--max-running 1`) | **`0` skipped experts (`100%` exact)** | **`20.3 tok/s`** `T=1.0` thinking · **`13.0–14.1 tok/s`** C++20 coding (`81%` acc) | Unmodified exact top-6 routing |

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
   - **Audit fixes (`A01–A03`, `B04`, `B09`, `C05`):** Fixed `sampler.cu` 32× redundant FP64 `exp()` (`++i → i += 32`, pushing `#45` high-effort math to **`468.5 tok/s`**, `+6.0%` vs P4), batched DeepSeek-V4.1 `embedding_rows` prefill (`B04`, **`+6.1%`** 5.2K prefill & **`+30.1%`** post-pf decode, `-2.14 s` wall; **`50.6 tok/s`** thinking on `#38`!), hoisted `pooled_kv` stream sync out of per-array loops (`B09`), and stopped `conversation_cache::drain()` from wiping the entire parked tier on async disk spill (`C05`).

---

## Do Not Re-Try (Phase 4–5 & Audit Guardrails)

- **NEVER elevate only Basalt's primary compute stream to `hi_pr` when concurrent SM side streams (`pf_st_`, `ra_st_`, `fl_st_`) run at default priority (`inkling2`):** Preempted/starved side streams by **`-5%` to `-8.7%`** on `#45`. Keep equal-priority streams on `basalt` `inkling2`.

- **NEVER leave Basalt `v0.6.2` default `batch_slots=64` (`inkling2`) or `batch_slots=8` (`deepseek41`) uncapped on a single-user 32 GiB GPU:** Default 64 slots on `#46` adds `46 s` to startup (`58.9 s` vs `11.7 s`) and wastes `1.33 GiB` VRAM; default 8 slots on `#38` costs `1,415 MiB` VRAM and drops coding **`29.0 → 20.7 tok/s` (`-28.6%`)**. Always pass `--max-running 2` (`#45–#46`) and `--max-running 1` (`#37–#39`).
- **NEVER default `ModelSession::off_card_expert_share()` to `0.0` (`PR #929`):** Keep default `1.0` so CPU/SSD-spilled models never get the flat all-VRAM Tensor Core prior.
- **Never cherry-pick `c-d5001e12` (batch `ExpertTier` promote):** Upstream PR `#1051` measured `-4%` decode regression.
- **Never raise `--draft-experts` above `32` on 32 GiB VRAM:** Starves main-model VRAM expert tier.
- **Never skip Windows Defender exclusions:** `WdFilter.sys` kills 4 KiB overlapped IOCP Engram/expert reads.
