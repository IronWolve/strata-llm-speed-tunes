# Basalt (`DeepSeek-V4.1-Flash-1017`, `242.1 GiB` `UD-IQ1_M .basalt`)

**Target Model:** `DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt` (`242.1 GiB` `BASALTMF` v2 pack, 40L MLA + Compressor + 2L Indexer, `40 × 384 = 15,360` routed experts top-6 + shared, 2L IOCP Engram, embedded `2.41 GiB` `DSpark` drafter + dynamic zero-idle-VRAM BF16 ViT)  
**Upstream Base:** `jesdga95/basalt` `v0.6.0` (`b691f4ac`) + PRs `#584, #711, #797, #822, #937, #970, #971` + post-`v0.6.0` commits `c-36557d30, c-3bade338, c-d975dd0b, c-db6859fb, c-ce7c648a` + `TensorFold` `TF5` + Windows 11 `B1` fix  
**Binaries:** `strata-basalt.exe` & `basalt-vision.exe`  
**Spill Status:** `2,744` CUDA kernels, **`LOCAL:0`** (`0` register spills)

---

## Headline Results (Single RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

| Profile | Routing Mode | Measured Throughput | Key Telemetry |
| :--- | :--- | :--- | :--- |
| **`#38` Fast (`--route-prior 0.1 --route-tail-skip 3`)** | Speculative sweet spot | **`39.9 tok/s`** `T=1.0` thinking (**`51.1 tok/s` answer phase**) · **`29.1–33.2 tok/s`** C++20 coding (`94%` acc) | `3.3 s` TTFT, `79.4%` cache hit, `2.6–4.6%` SSD |
| **`#37` Turbo (`--route-tail-skip 5`)** | Lighter tail skip | **`24.0–31.4 tok/s`** coding (`92%` acc) · **`22.8–27.4 tok/s`** thinking · **`16.5 tok/s`** GPU vision | `3.4 s` TTFT, `0` idle ViT VRAM |
| **`#39` Exact Lossless** | **`0` skipped experts (`100%` exact)** | **`20.3 tok/s`** `T=1.0` thinking · **`13.0–14.1 tok/s`** C++20 coding (`81%` acc) | Unmodified exact top-6 routing |

<img src="../../charts/hybrid-tier-breakdown.png" alt="Hybrid MoE Exact vs Fast Decode and Live Cache Hit Rates" width="820" />

---

## Key Source Optimizations

1. **Critical Windows 11 `MemAvailable`, Privileges & Standby Reclaim (`B1`, `+60–82%` decode & `0` multi-turn aborts):**
   - **[`src/win_mem_available_and_reclaim.cpp`](src/win_mem_available_and_reclaim.cpp):** Queries `NtQuerySystemInformation(21 /*SystemFileCacheInformation*/)` minus `512 MiB` safety margin + trims sparse `242 GiB` mapped view pages via `SetProcessWorkingSetSizeEx(..., -1, -1, 0)` — unlocking **`+8.4 GiB`** (`75 -> 103` experts/layer) of DDR5 tier capacity (`157/384` = `41%` hottest experts resident across VRAM + pinned DDR5 -> `73.9–79.4%` live hit rate!) and eliminating `30 s` `RAM low` waits and Turn-2 `RAM critical` aborts.
   - **[`src/win_privileges_and_lock_resident.cpp`](src/win_privileges_and_lock_resident.cpp):** Activates `SeIncreaseWorkingSetPrivilege` + `SeLockMemoryPrivilege` (`AdjustTokenPrivileges`), raises hard working-set minimum, and runs chunked `VirtualLock` (plus 2 MiB `MEM_LARGE_PAGES` when "Lock pages in memory" is granted in Windows Local Security Policy — see [`techniques/windows-os-acls-privileges-and-loader.md`](../../techniques/windows-os-acls-privileges-and-loader.md)).
2. **Continuation-Consensus `Suffix-3` Band Ranking & Ambiguous Short-Match Yield Gate (`TF5`, [`src/suffix_drafter_consensus.cpp`](src/suffix_drafter_consensus.cpp)):**
   - Ranks suffix matches by length band (`>=32`, `>=16`, `>=8`, `<8`) + next-token consensus votes across `WAYS` slots, and defers to neural `DSpark` (`return 0`) whenever a short match (`len < 5`) has `< 50%` agreement across `>= 3` occurrences -> **`86–94%`** coding draft acceptance.
3. **Essential Windows 11 + `sm_120a` PRs & Post-`v0.6.0` Hardening:**
   - **PR `#711`:** Overlapped Win32 `pread` + `thread_local` event (`61 µs -> 3–5 µs` on `token_embd.weight`).
   - **PR `#584`:** Win32 `SetThreadGroupAffinity` physical-core L3-ordered pinning (`+20–27%` 9950X3D CPU expert throughput).
   - **PR `#822` + `#797` + `c-36557d30` (`MemV2`):** NVML `nvmlDeviceGetMemoryInfo_v2` excludes ~550 MiB of Windows WDDM driver-reserved memory (`+120–320` VRAM expert slots) + WDDM host-pin quota accounting.
   - **PR `#937` + `#970` + `#971`:** Closed-loop `ExpertTier` controller, `admit_margin = 2`, `--suffix-draft 3`, zero-copy MMQ prefill.
   - **`c-3bade338`, `c-d975dd0b`, `c-db6859fb`, `c-ce7c648a`:** Clean Win32 Ctrl+C interrupt handler, `ckd_finish()` teardown drain, BOS `root_boundary` fix, Windows `open_file_utf8`, GGUF 64-bit wraparound & `PplGate`/`BusyScope` safety hardening.

---

## Do Not Re-Try

- **Never cherry-pick `c-d5001e12` (batch `ExpertTier` promote):** Upstream PR `#1051` measured `-4%` decode regression.
- **Never raise `--draft-experts` above `32` on 32 GiB VRAM:** Starves main-model VRAM expert tier.
- **Never skip Windows Defender exclusions:** `WdFilter.sys` kills 4 KiB overlapped IOCP Engram/expert reads.
