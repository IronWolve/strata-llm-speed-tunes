# Hybrid VRAM / DDR5 / NVMe Tiering & Windows 11 WDDM Hardening

Running `63 GB`–`242 GiB` MoE models at `30–74 tok/s` on a single **32 GiB RTX 5090 + 64 GiB DDR5 + NVMe** workstation under **Windows 11 WDDM** requires solving four systems bottlenecks that rarely show up on Linux datacenter servers:
1. GPU↔CPU synchronization overhead under WDDM CUDA Graphs
2. DDR5 memory-controller contention between PCIe Gen5 DMA and AVX-512 cores
3. Windows 11 memory & VRAM accounting bugs (`ullAvailPhys` vs `MmSystemCacheWs`, `cudaMemGetInfo` vs NVML `MemV2`)
4. NVMe & Windows Defender I/O stalls

---

## 1. Zero-Event Mapped GPU→CPU Doorbell (`hy4`)

**Problem:** Standard hybrid engines copy routed expert IDs to host via `cudaMemcpyAsync(D2H)` on a second stream and poll `cudaEventQuery`. Under Windows WDDM CUDA Graph replay, the Copy Engine can race ahead/behind SM compute (stale routing IDs -> gibberish) or burn `15–25 µs/layer` (`~1.2 ms/step`) in WDDM driver calls.

**Solution (`k_hyb_pack_direct`):**
1. A single-CTA kernel on the main compute stream partitions routed `(expert, token)` slots into `VRAM-hit` vs `cold (PCIe + CPU)` lists directly in shared memory/registers.
2. Fuses the `FP32 -> FP16` activation cast for cold experts inside the same CTA.
3. Writes the cold list straight into `cudaHostAllocMapped` pinned host memory, executes **`__threadfence_system()`**, and atomically increments a **64-bit monotonic mapped `seq` doorbell** polled by CPU workers with `_mm_pause()`.

**Result:** Sub-microsecond GPU→CPU wakeup, `0` Copy-Engine races, `0` `cudaEventQuery` calls on the hot path, and full CUDA Graph compatibility.

---

## 2. Calibrated PCIe Gen5 + CPU Split & DDR5 Contention Gate

- **Simultaneous Dual-Engine Cold Execution:** Instead of sending all cold misses to CPU *or* all over PCIe, run **PCIe Gen5 x16 H2D DMA** (`32.7–55.0 GB/s`) and **9950X3D AVX-512** (`18.9–22.0 exp/ms`) **in parallel**, splitting misses via a calibrated cost ratio (`L / (L + kR)` or zero-sync `cudaEventQuery(fetch_ev_)` closed-loop controller adjusting `bus_share ±= 0.005`).
- **Small-Burst All-GPU Threshold (`allgpu_max`):** When a layer only has a few cold misses (`<= 14` at `T=1`, `<= 6` at `T>=2`), stream 100% over PCIe Gen5 to avoid any CPU synchronization barrier.
- **DDR5 Memory-Controller Contention Gate (CRITICAL):** Dual-channel DDR5 (`~85–90 GB/s`) feeds *both* PCIe Gen5 H2D DMA and AVX-512 loads. Issuing software `_mm_prefetch` for next-layer CPU experts *while* `st2` H2D DMA is actively saturating DDR5 stalls both buses. **Gate off CPU software prefetch whenever `n_pcie > 0`.**
- **Expert-Boundary Pinned Slab Splitting:** Split `512 MiB` pinned DDR5 slabs strictly on whole-expert byte boundaries (`off == 0` or `e_end`). Zero split experts = zero CPU bounce buffers (`100%` direct zero-copy DMA and AVX-512 reads).
- **Free `1.4 µs` D2D Opportunistic Promotion (`hy4`):** When a cold expert is *already* in the GPU DMA staging ring for this step, promote it into a victim `vcache` slot via device-to-device copy (`1,792 GB/s`, `1.4 µs`) instead of re-fetching `3.3 MB` over PCIe (`100 µs`).

---

## 3. Windows 11 WDDM Memory & VRAM Fixes (Must-Have on Windows)

### Fix A — `MemAvailable` Missing `MmSystemCacheWs` (`basalt` `B1`, `+60–82%` decode & `0` aborts)
- **Root Cause:** Unlike Linux `/proc/meminfo` `MemAvailable`, Windows `MEMORYSTATUSEX::ullAvailPhys` counts `Zero + Free + Standby` pages and **excludes** active System File Cache working-set pages (`MmSystemCacheWs`, `~6–8 GiB` of clean `.basalt` SSD pages cached by Windows). Worse, `VirtualUnlock` stops at the first non-resident PTE in a sparse `242 GiB` `MapViewOfFile` view and fails to release scattered faulted pages.
- **Fix (see [`engines/basalt/src/win_mem_available_and_reclaim.cpp`](../engines/basalt/src/win_mem_available_and_reclaim.cpp)):**
  1. Query `NtQuerySystemInformation(21 /*SystemFileCacheInformation*/)` via `ntdll.dll` and add `max(0, current_size - 512 MiB)` to `os_available_memory()`.
  2. Trim unlocked mapped view pages back to the Standby List via `SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1, 0)` (leaves `VirtualLock` and CUDA Host-VMM pinned expert tiers untouched).
- **Impact:** Unlocked `+8.4 GiB` (`75 -> 103` experts/layer) of DDR5 tier capacity and eliminated false `30 s` `RAM low` stalls and Turn-2 `RAM critical` aborts.

### Fix B — NVML `MemV2` Physical Free VRAM Accounting, Unconditional WDDM `nvml_free` & `cuMemSetAccess` Retry (`q35`, `basalt`, `strata`, `q4-lite`)
- **Root Cause:** Under Windows 11 WDDM, `cudaMemGetInfo` reports a virtualized per-process budget (which can over-report into shared system RAM when paged, OR under-report discrete free VRAM), and `cuMemSetAccess` transiently returns `CUDA_ERROR_NOT_READY` (err 600) near 32 GiB VRAM. Exceeding physical free VRAM silently triggers WDDM system-RAM demotion (`110 tok/s -> 8 tok/s`!).
- **Fix:**
  1. Query `nvmlDeviceGetMemoryInfo_v2` (matching by PCI bus ID) and **use `nvml_free` unconditionally on paged WDDM drivers** (`basalt PR #1469`, avoiding the backwards `nvml_free > *free_bytes` guard that allowed oversubscription).
  2. Enforce an `800–1,450 MiB` WDDM safety floor (and `max(1.5 GB, 3%)` pin-cap margin + post-refusal `cudaMalloc` liveness step-down in `maya c19311d5`).
  3. Wrap `cuMemSetAccess` in a **20× retry loop** (`1 ms × 10`, `10 ms × 10`; `unslothai/llama.cpp origin/pin-vmmretry`) across `strata`, `strata-q4-lite`, and `strata-basalt`.
  4. **Dec 5 DS41 & Streamed KV Upgrades (`a25df6c`):** Alias disjoint DS41 prefill scratch (`19*n → 11*n`, **`-1.25 GiB`** VRAM, `basalt fc16f1da`), enable direct RAM-tier NVMe reads (`basalt PR #1356`, `+4.2–6%`), 1-GPU inter-layer `pump()` (`6da1a103`), lock-free PLE IOCP submit + `2 ms` `SpinWait` collect (`cce2964d`), `STRATA_KV_PREFETCH=1` + SM-scaled `4*sm_count` `kv_stream.cu` UVA copy (`BasinKV 1c80405`), and Windows `PrefetchVirtualMemory` zero-copy GGUF experts (`strata PR #8076`).

### Fix C — Overlapped Win32 I/O & Persistent Page Buffers (`hy4`, `maya`, `basalt`, `q4-lite`)
- Replace per-read `CreateFileW` + `CloseHandle` and `VirtualAlloc(64 MiB)` + `VirtualFree` storms with a **`thread_local` cached overlapped `HANDLE`** (`FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS`) + **`thread_local` RAII `OVERLAPPED` event** (never double-`CloseHandle`!) + persistent 4096-aligned page buffers (`61 µs -> 3–5 µs`).
- Overlap NVMe chunk reads (`workers`) concurrently with AVX-512 CPU expert compute (`cpu_pool`) -> `max(disk, CPU)` instead of `disk + CPU`.

### Fix D — `Second-Sight` Prompt Cache + Pinned `16 MiB` Restore (`maya` `TF4`)
- Replace MSVC's 4-KiB `std::ifstream::read` + pageable staging buffer with 4 MiB buffered `FILE*` (`_fseeki64`/`fread`) into a `16 MiB` `cudaHostAlloc` pinned buffer (`3×–5×` faster NVMe restore).
- Record lightweight block hashes in RAM on the *first* sight of a prefix (`0 B` SSD writes, `0 ms` stall); only write multi-hundred-MB `.bin` states to NVMe once a prefix is seen a **second time** (`MAYA_GLM_PROMPT_CACHE_SECOND_SIGHT=1`).

### Fix E — SSE `TCP_NODELAY` & Windows Defender Exclusions
- **SSE Nagle Fix (`V11`):** Set `disable_nagle_algorithm = True` (`TCP_NODELAY`) on Python `StreamRequestHandler` HTTP servers so high-speed (`170–645 tok/s`) per-token SSE chunks don't hit 40 ms Nagle + Windows delayed-ACK stalls.
- **Windows Defender (`WdFilter.sys`):** Exclude model/pack/cache directories and engine executables so real-time AV scanning never intercepts 4 KiB overlapped IOCP Engram/expert reads:
  ```powershell
  Add-MpPreference -ExclusionPath "<MODELS_DIR>", "<WORK_DIR>", "<CACHE_DIR>"
  Add-MpPreference -ExclusionProcess "strata.exe", "strata-q4-lite.exe", "strata-inkling.exe", "strata-hy4.exe", "maya-hy4f.exe", "strata-maya.exe", "strata-basalt.exe"
  ```

### Fix F — Win11 WDDM 64-Slot Batch Headroom, Idle VRAM Reclaim & Disk-Cache Livelock Fix (`basalt` Phase 10.1–10.2, `+56%` Wall, `0` Solo Impact)
- **Win11 WDDM Shared-RAM Paging Cliff (`~31,435 MiB` on 32 GiB RTX 5090):** Under heavy `--max-running 32..64` batch waves, crossing `~31.4 GiB` dedicated VRAM spills a `256 MiB` slab into WDDM shared system RAM (`+1.4–2.7 GiB` `shr`), slowing batch verify windows `3–4×` (`17–22 → 76–94 ms`). Guard strictly for `o.batch > 1 && gpu_memory_pages()` (zero impact on `--max-running 1` or Linux):
  1. Reserve `+512 MiB` hard WDDM batch headroom (`BASALT_BATCH_WDDM_HEADROOM_MIB`, hard floor `1,324 MiB`) + `+512 MiB` soft idle-eviction cushion (`BASALT_BATCH_WDDM_CUSHION_MIB`, `1,836 MiB` soft floor) + 1 s post-wave idle reclaim (keeps newest `>=4` slots hot, evicts oldest extra slots back to `reserve + 5 GiB` free in `~540–650 ms`).
  2. Never shrink an all-VRAM expert cache (`10,240 → 10,239`) while `resident_peers(s) > 0`: return `kv_short = true` in `kv_fit()` so idle-conversation parking and swap preemption run cleanly without breaking `zero_doorbell()`, and always call `ver.refresh_residency()` after `res_upload()`.
  3. **Fix Infinite Idle Disk-Cache Livelock:** Track a per-idle-spell `disk_spilled` bit per slot and sort batch idle spills newest-first capped to `disk.budget()` so excess idle slots (`> 4 GiB` disk budget) stop endlessly LRU-evicting each other at `22%` idle GPU / `76 W`.
- **Impact (`#24 --max-running 64`, back-to-back `64×8192`):** Wave 1 **`2,888.6`** → Wave 2 **`2,919.3 tok/s`** sustained wall (`+56%` vs `1,849` pre-fix), **`3,988 tok/s`** live peak (`4,013–5,499` active GPU rate), **`+0 MiB` WDDM `shr` spill**, `10,240/10,240` experts preserved 100%, GPU settles to `1%` idle.
- **DS4.1 Zero-Slot-Loss 2-Bank `fetch_scratch` (`basalt` Phase 11D-1, `5e3506f9e`):** Carves 2-way overlapped PCIe H2D `fetch_scratch` without shrinking VRAM expert slot count, pairs with `T>=4/lv>0` LRU guard and `kBusShareMax=0.85`.
- **Phase 12 Host-Mapped Cold Tables, Bucketed Batch Graphs, Interleaved Prefill & `#2004` Stream Priority (`basalt` `cdceb91`):**
  1. **Host-Mapped DFlash2 Codebooks & Q8_0 Token Embeddings (`+690..+971 MiB` VRAM on `#24`):** Keeping cold `242.5 MiB` DFlash2 codebooks (only `40,282` shortlist rows in VRAM) and `515 MiB` Q8_0 token embeddings (first `8,192` rows in VRAM) in pinned DDR5 raised `#24` free VRAM to **`9,764–10,045 MiB`** (and decode-only scratch / dense arena packing added **`+947 MiB`** on `#9` `12,257 MiB` and **`+523 MiB`** on `#4` `12,238 MiB`).
  2. **Bucketed Zero-Doorbell Batch Graphs (`#1514`, `-44%` VRAM) & 8192-Row Interleaved Prefill (`#1397`):** Bucketing `draft_batch_graphs_` (`1..32`, step 8 to `64`, step 16 past `64`, masked `slot=-1`) shrank 64-slot graphs **`64 → 36` (`316 → 178 MiB`, `0.2 s` warm)** and freed **`+917 MiB`** on 8-slot (`9,178 MiB` free), while `#1397` interleaves 8192-row prefill chunks between decode windows (`8/8` = `24/24` needles @ `188K` KV, `0` leaks).
  3. **Win11 WDDM Stream-Priority Separation (`#2004`, `BASALT_MAIN_DEFAULT_PRIO=1`):** Keeping `cs_`/`cm_`/`lz_s_` at default `prio=0` preserves `-5` priority for `sh_hi_`/`qs_`/`ring_hi_` and eliminates ~55 ms WDDM beat stalls (`+3.7–10.1%` solo, `+2.7%` 8-slot). Also avoid `nvidia-smi -l 1` during timed WDDM benchmarks (`G12-03`).

### Fix G — Phases 13–16 Win11 WDDM Pin Caps, `set_device` Skip, Overlapped NVMe Startup & DS4.1 Demand Overlap (`fde35bb`)
1. **Cumulative 50% WDDM Host-VMM Pin Cap (`basalt #2395`) & DXGI `shared_system` Pin Ceiling (`strata` `infernix e3ed1934e`, `STRATA_PIN_CEILING`):** Prevents cumulative host-pinned allocations from crossing Win11's WDDM non-local paging threshold, paired with `basalt #2373/#2462` Windows elastic-KV shrink hardening, `VirtualLock` zero-byte guard (`c3a8b12e7`), and multi-round PCIe Gen5 ramp-up probe (`2bd6bc5fb`).
2. **Win11 WDDM `cudaSetDevice` Skip (`maya`/`hy4f #1547`) & Constant-Param Small-H2D SM Writes (`maya #1717`):** Skipping redundant single-GPU `cudaSetDevice` calls across 252 call sites (`glm_set_device`/`hy4f_set_device`) + replacing tiny per-step H2D copies with `__grid_constant__` `write_ints512_kernel` boosted `#14` GLM-5.3 cold math **`+27.3%`** (`23.8 → 30.3`, warm **`47.1`**) and `#13` Hy4-Flash coding **`+4.36%`**.
3. **DeepSeek-V4.1 Whole-Blob Aligned NVMe Demand Reads, Per-Expert CPU Overlap & 8-Way LRU `PleReader` (`basalt` PR `#2685` + `#2704` + `#2672`, P16):** Overlapping per-expert CPU execution (`run_reading_cpu`) with aligned whole-blob NVMe demand reads, decay RAM LRU, 1-layer lookahead SSD prefetch (`BASALT_NO_PREFETCH=1` killswitch), and an 8-way set-local LRU lazy-slab Engram reader cut `#15` load **`25s → 17s` (`-32%`)** and jumped warm coding **`27.3 → 32.1 tok/s` (`+17.6%`, `0.1%` SSD even with `4.1 GiB` less free RAM)** and warm math to **`37.2 tok/s` (`0.0%` SSD)**.
4. **Faster Windows Startup Across Engines (`strata` PR `#9798`, `maya-hy4f` `ik_llama cbccaf3` + `HY4F_HOST_HUGE=1`):** Unbuffered overlapped whole-layer startup fill in Strata/Q4-Lite (`#9798`), Win32 batched `PrefetchVirtualMemory` + opt-in large pages (`HY4F_HOST_HUGE=1`, `exllamav3 #684`) cutting `#13` Hy4-Flash load **`53.0s → 45s` (`-15.1%`)**, and `exllamav3 #764` excluding prefill from GLM-5.3 decode expert hotness by default.
5. **Graceful Shutdown Rule (`G15-03`):** Never force-kill 220B/321B hybrid engines mid-load on Win11 (`taskkill /F` can leave a spin thread holding ~28 GiB VRAM and locking the `.exe`); allow generous startup timeouts and shut down cleanly.

### Fix H — Phase 22 Win11 WDDM `sm_copy` 512 KiB Bypass, `Q8_0` PLE RAM Mode & `0-ULP` Engram I/O Overhaul (`3424f11`)
1. **Win11 WDDM `sm_copy` 512 KiB Bypass (`basalt` `sm_copy.{hpp,cu}` & `maya` `MAYA_NO_SM_COPY=1`):** Replaces small per-step `cudaMemcpyAsync` H2D/D2H transfers (which hit the Windows WDDM copy-engine submission queue) with SM-driven `__grid_constant__` `sm_upload_inline`, `__ldcv` `sm_upload_mapped`, and `__ldcg` `sm_store_mapped` over `cudaHostAllocMapped` memory. Raising `core::sm_upload_mapped`'s cutoff from **`256 KiB → 512 KiB`** keeps `T=11..16` DFlash2 verify windows (`384 KiB`) off the WDDM copy engine (`#4` DS4.1 drafter `1.32 → 1.18 ms`, `-10.6%`; eliminates `cudaMemcpyAsync` stalls on `#9` Muse-Glimmer Engram & `#3` GLM-5.3).
2. **`Q8_0` PLE Resident DDR5 RAM Mode (`#6` / `#12` `--ple-io ram`):** Hosting Qwen4 Unbound's `20.3 GiB` `Q8_0` PLE table directly in `64 GiB` DDR5 RAM instead of `--ple-io direct` NVMe reads jumped `#6` **`pp16384 22,875 → 40,973 (+79.1%)`**, **`struct 1,509 → 1,607 (+6.5%)`**, **`conv 581 → 658 (+13.3%)`**, and **`prose 491 → 590 (+20.2%)`** (`17s` boot) with zero VRAM increase.
3. **`0-ULP` Engram L1 V3 Runtime I/O Overhaul (`basalt-v10-repo@c16a873f9`, `#9–#12`):**
   - **High-QD Async Prefill Ring:** Raised `PleReader` NVMe queue depth **`256 → 1024`**, doubled `kEngramPromptTile` **`256 → 512`** with a **4-slot mapped pinned ring (`kEngramPromptRing = 4`)**, removed all `cudaStreamSynchronize(s)` drains inside `apply_prompt_chunk`, and overlapped Layer 0 + Layers `2..N-1` of the prior chunk with async Engram prefetch.
   - **8-Thread Lock-Free Host Pipeline:** Added `Tokenizer::encode_with_scratch(..., parse_special=false)` (preserving donor type-4 literal tokens) + 8-thread normal-priority persistent `WorkerPool` + L1D stack-buffered `IQ4_NL` dequant + exact FP64 `norm_e` RMSNorm (killing `6.3 MiB` `std::fill` zeroing & pinned readbacks).
   - **Per-Profile Lazy Row Cache Sizing (`G22-06`):** `64M` rows on `#9` Muse-Glimmer (`pp16K +112.3%`, **`1,857` struct record**), `32M` rows (`256 MiB` eager / `4.5 GiB` max lazy) on `#11/#12` Qwen4 (`pp16K +96.3% / +166.3%`, **`973`/`739` conv beating base `#5`/`#6`!**), and **`1M` rows on `#10` Mistral-5** (`pp8K +83.7%`) so zero DDR5 RAM experts are displaced.
4. **Win11 WDDM IOCP, VMM, Pinning & VRAM Hardening (`Waves 8–10`):**
   - **`#4161` Win11 `DirectFile` IOCP Concurrency `1 → MAXDWORD` (`basalt`):** Eliminates 20 s `"verify: timed out"` stalls under heavy direct NVMe spill.
   - **`#11087` Win11 WDDM VMM+CUDA Graph Freeze Fix (`inkling` `b52af08e7`):** Calls `cudaSetDevice`, `cudaDeviceSynchronize()`, and `drop_all_graphs()` before `kv_vmm_map_all()` (plus post-map sync).
   - **VRAM & Huge-Page Recovery:** `basalt pr-4329` dense arena (`+8` VRAM experts/layer -> `211/512` on `#8`), `basalt pr-4370` BF16 router (`+140 MiB` on `#4`), `maya pr-2072` zero-VRAM `pdsa` (`+350 MiB` -> `19.00 GiB` VRAM experts on `#3`), `basalt #3646` `PinMapping::SingleVmm` (removes duplicate `3,072 MiB` host-VMM deduction), and `maya-hy4f` safe non-pageable `MEM_LARGE_PAGES` budget guard (`HY4F_HUGE_HEADROOM_GB=10`).
   - **Phase 23 Waves 11–12 Host-VMM, VRAM Residency & WDDM Scheduling (`2bc4e12`):**
     - **Basalt `#4484` Single Host-VMM Range + Async `HostSpan` Backing:** Halved cold load times on hybrid MoE profiles — Mistral-5 `#8` **`21s → 11s` (`2.0×`)**, `#10` **`22s → 10s` (`2.2×`)**, and DeepSeek-V4.1 `#4` **`20s → 11.9s` (`1.7×`)**.
     - **Basalt `#4422` `Q8_0 markov_w2`/Mapped `w1` & `Verifier::PleAsync` Overlap:** Reclaimed **`92.7 MiB` VRAM** on DS4.1 (`2.80 GiB` DSpark, `57/384` VRAM experts, `3,066 MiB` free, live `25.0` cold / `33.8` warm / `48.9` peak t/s), and overlapped single-GPU `ar_on()` PLE `gather_batch` + `ar_handoff()` with `cudaGraphLaunch` & Layer 0 on Qwen4 (`#5` `644` prose, `#11` `1,147` conv!).
     - **Hy4-Flash `0-ULP` `BF12+CSR` Head (`-176.29 MiB` VRAM -> `0.839` VRAM Hit) & Purged Maya `MAYA_GLM_WIN_PRIO`:** Freed `176.29 MiB` for extra VRAM experts on `#2` (`45.8s` boot, `59.9` cold / `88.0` warm t/s), and removing hidden `SetThreadPriority(+1)` in `maya-repo` unblocked CUDA submission threads on Win11 (`#3` `17.5` cold / `21.0` warm t/s).
