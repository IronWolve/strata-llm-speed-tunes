# AMD Ryzen 9 9950X3D (Zen 5): 3D V-Cache Pinning & AVX-512 MoE Kernels

On hybrid GPU+CPU MoE workloads (`119B` Hy4-Flash, `321B` GLM-5.3-Flash, `242 GiB` DeepSeek-V4.1-Flash), the **Ryzen 9 9950X3D** is not a slow fallback—properly pinned and vectorized, it computes cold DDR5 experts at **`0.115 ms/expert`** (`18.9–22.0 experts/ms`, `62–72 GB/s`), **outpacing PCIe Gen5 x16 DMA (`0.134 ms/expert`)** and doubling effective cold-expert throughput by running in parallel with PCIe!

<img src="../charts/maya-1socket-ab.png" alt="Ryzen 9 9950X3D Single-Expert Latency and 1-Socket A/B Receipts" width="820" />

---

## 1. Asymmetric CCD0 (`96 MiB` 3D V-Cache) Physical-Core Pinning on Windows

The Ryzen 9 9950X3D has two asymmetric Core Complex Dies (CCDs):
- **CCD0:** 8 physical cores sharing **`96 MiB` 3D V-Cache L3**
- **CCD1:** 8 physical cores sharing **`32 MiB` standard L3**

Without explicit topology pinning, the Windows scheduler migrates MoE worker threads across CCDs and schedules pairs onto SMT siblings, causing cross-CCD Infinity Fabric latency spikes and L1/L2 thrashing (in live Maya logs, unpinned CPU experts degraded from `0.115 ms/exp` at startup to `0.200–0.215 ms/exp` — **`1.8×` slower**!).

### Exact Windows Implementation Pattern
1. Call `GetLogicalProcessorInformationEx(RelationProcessorCore, ...)` to enumerate **physical cores** (taking **one** logical processor per physical core; leave SMT siblings free for OS/NVMe/HTTP service threads).
2. Call `GetLogicalProcessorInformationEx(RelationCache, ...)` filtering `Level == 3` to match each physical core's `GroupMask` against its backing L3 `CacheSize`.
3. Sort physical cores **descending by L3 `CacheSize`** so all 8 CCD0 (`96 MiB`) physical cores come first, followed by the 8 CCD1 (`32 MiB`) physical cores.
4. Bind worker thread `i` with `SetThreadSelectedCpuSets` / `SetThreadGroupAffinity` (or `SetThreadAffinityMask`).

See concrete implementations in:
- [`engines/hy4-flash/src/vcache_ccd_pinning.cpp`](../engines/hy4-flash/src/vcache_ccd_pinning.cpp)
- [`engines/maya/HOWTO.md`](../engines/maya/HOWTO.md) (`MAYA_GLM_CPU_PIN=1`)
- **Dec 5 Critical Windows Pinning Bugfix (`basalt 27dc0beb`, `cpu.cpp`):** Previously `--pool-affinity auto` in Basalt was a **silent no-op on Windows**, letting 15 DS41 worker threads thrash across both 9950X3D CCDs while computing 84 DDR5 CPU experts/layer. Implementing `SetThreadGroupAffinity` fixes CCD pinning natively on Windows.
- **Dec 5 Inverted SIMD Guard Fix (`strata` `ngram.cpp:147` + `PR #7930`):** Fixed `#if defined(__AVX__) && !defined(__AVX2__)` that silently disabled AVX2/AVX-512 host PLE dequant on Zen 5, plus restored `PrefetchVirtualMemory` on unlocked `--ple-io ram`.

---

## 2. Isolated `/arch:AVX512` VBMI + BITALG + VNNI Expert Kernels (MSVC 2022)

Zen 5 implements full-width **512-bit** AVX-512 data paths (no clock-downclocking penalty) including `AVX512F`, `BW`, `VL`, `VBMI`, `VBMI2`, `BITALG`, and `VNNI`.

### Build Strategy on MSVC + CUDA
- Compile host control & CUDA-host translation units with **`/arch:AVX2`** (`-Xcompiler=/arch:AVX2`) instead of baseline SSE2 (`V24`) so host sampling, routing histograms, and copy loops use 256-bit FMA/AVX2 without risking NVCC host-compiler AVX-512 codegen quirks.
- Compile dedicated CPU MoE expert kernel TUs (`hy4_cpu_k512.cpp`, `native_expert.cpp`, `exl3_cpu.cpp`, `iq_avx512.cpp`) in **isolated `/arch:AVX512` translation units**.
- **MSVC gotchas we fixed:**
  1. **Runtime CPUID detection:** Ensure MSVC uses `__cpuidex` + `_xgetbv(0)` (checking XCR0 bits `0xE6` for ZMM/opmask OS state) so AVX-512 dispatchers actually fire on Windows!
  2. **Unwired 2nd-gen kernels (`maya`):** Check your dispatch tables! In upstream Maya `native_expert.cpp`, hand-written VBMI+BITALG+VNNI kernels (`iq2v::rows` with `vpshufbitqmb` + `vpdpbusd`, `iq3v::rows_iq3xxs`, `iq3v::rows_iq4xs`) existed in the file but weren't wired into `pick_rows` / `pick_rows1`. Wiring them dropped single-expert latency to **`0.115 ms/exp`**.
  3. **GCC inline-asm register barriers (`exl3_cpu.cpp`):** Guard `asm volatile("" : "+r"(...))` barriers with `#if defined(__GNUC__) || defined(__clang__)` so MSVC `/arch:AVX512` builds cleanly with zero ZMM spills (`0/34,560` differ vs reference).

### Kernel Micro-Patterns That Matter
- **VBMI + Dual-Pipe VNNI (`hy4_cpu_k512.cpp`):** Unpack 2/3/4/5/6-bit weights in registers via `_mm512_permutexvar_epi8` (`vpermb`) and accumulate **2 rows simultaneously (`2-row × 4-group` tree reduction)** using `_mm512_dpbusd_epi32` (`vpdpbusd`) to hide pipeline latency.
- **`constexpr` Reciprocal Scale LUTs (`inv255_lut[256]`, `inv15p5_lut[256]`):** Eliminate FP divides in inner dequant loops.

---

## 3. Worker Pool Synchronization: Sleeper Guards, Spin Budgets & `seq_cst`

Hybrid MoE decode calls the CPU worker pool **40–56 times per token** (every `~300 µs` to `2.7 ms`). Kernel condvar wakeups (`WakeByAddressAll` / `notify_all`) destroy throughput:

1. **Sleeper-guarded `WaitOnAddress`:** Track parked threads in `std::atomic<int> sleepers_`. Workers spin with `_mm_pause()` for `SPIN_US` (`2,000–8,000 µs` across NVMe gaps) before incrementing `sleepers_` and parking. The dispatcher skips `WakeByAddressAll` completely when `sleepers_.load() == 0` (**`0` Win32 syscalls** on hot paths).
2. **Prevent x86 Store-Load Reorder Missed Wakeups (`V17`):** When publishing a new `gen_` epoch before checking `sleeping_`, use **`std::memory_order_seq_cst`** (not `release` + `acquire`) so x86 store buffering cannot let a worker park *after* the dispatcher saw `sleeping_ == 0` and miss a batch.
3. **Wait-free `alignas(64) BatchSlot`:** Cache-line-isolate epoch/job descriptors to eliminate false sharing across 16 cores.

---

## 4. Single-Socket 9950X3D vs. Dual-Socket Xeon Traps (`maya` `#36`)

Multi-socket server recipes (e.g., 256 GB dual-Xeon) often split verify-window CPU work into **2 concurrent lanes** (`MAYA_GLM_WIN_LANES=1` = 24 threads across NUMA nodes). On a single-socket 16-core 9950X3D + 64 GB DDR5:
- Two concurrent lanes caused SMT contention across 24 threads and consumed `635` pinned DDR5 expert slots in extra scratch (`34.8 tok/s`).
- Setting **`MAYA_GLM_WIN_LANES=0` + `MAYA_GLM_WIN_CPU_MERGE=1` + `MAYA_GLM_WIN_ALLCPU_MAX_T=16`** deduplicates shared experts across all `T=9` verify tokens and executes them on the single 16-physical-core pinned pool (`0.151 ms/exp`), jumping live C++20 coding throughput **`34.8 -> 41.4 tok/s` (`+19.0%`)**!

---

## 5. Phases 13–17 & Audit Wave 6 Zen 5 AVX-512 & Windows CPU Scheduler Upgrades (`e6023ac`)

- **Zen 5 2-Level CCD-Grouped Barrier + LPT CPU MoE (`ik_llama #2988/#3000`, P17):** Replaced flat cross-CCD atomic barriers in `ExpertPool` with a 2-level CCD-grouped barrier tailored to the 9950X3D's dual-CCD topology + LPT largest-expert-first CPU MoE scheduling across both `strata-maya` (`#14` **`32.9` cold / `63.1` warm math, `42.2` warm coding**) and `maya-hy4f` (`#13` **`92.6` warm math `+30.1%` / `98.7` warm coding `+15.2%`**).
- **MSVC x64 AVX2 8-Wide SIMD Sparse Sampling (`W6-01`, `ea6743e`):** Fixed MSVC x64 never defining `__SSE2__` (which previously silently compiled out SIMD sparse sampling across all 131,072 vocab logits in `maya-hy4f`), upgrading to AVX2 8-wide SIMD sparse sampling (`#13` sampled coding `T=0.7` jumped `45.3 → 85.7` in W6 → **`98.7 tok/s`** in P17!).
- **Barrier-Free CPU Lane Flow (`maya-hy4f` P13, `HY4F_LANE_FLOW=1` + `8b0c4937` QPC spin throttle + `ik_llama 3fb19c5` parallel prefault):** Eliminates redundant CPU barriers between routed expert chunks on `#13` Hy4-Flash 220B (`100%` bit-exact SHA; cold math `21.4 → 44.2 tok/s` in P13 ABBA, rising to `92.6–103.2` warm math in P16–17).
- **Restored AVX-512 `_mm512_dpbusd_epi32` + Shift-and-Mask IQ Kernels (`maya`/`hy4f` P15 PR `#1719` + `ik_llama #3155`):** Restores VNNI `_mm512_dpbusd_epi32` with templated `FA` and non-volatile `mul_exact` in `iq1v_rows.cpp`, paired with shift-and-mask `IQ1_S/IQ2_S/IQ3_S` dequant across both `strata-maya` and `maya-hy4f`.
- **8-Token AVX-VNNI IQ/IQ4_NL/MXFP4/EXL3 + Persistent AVX2 Vision Pool (`basalt` P15 `#2249/#2268/#2270`):** Biased `+12` `vpdpbusd` MXFP4, `kq_avx2_vnni`, `exl3_avx2_vnni`, and a persistent CPU worker pool with fused FFN bias+GELU & AVX2 bicubic resampler for `basalt-vision.exe`.
- **Windows Task Scheduler Background Priority Opt-Out (`basalt` P16 PR `#2618` `leave_background_priority()`):** Prevents Windows Task Scheduler or background launcher sessions from silently pinning inference workers into `PROCESS_MODE_BACKGROUND_BEGIN` / low-I/O priority.
- **Wave 11A–11B Cross-Engine AVX-512 `Q8_K` Activation Quant (`#1880` across Basalt, Maya & Hy4-Flash) & Purged Win11 `WIN_PRIO` (`G23-02`):** Vectorized `quantize_row_q8_K_avx512` (`400× memcmp` bit-exact across all 3 engines) + purging legacy `SetThreadPriority(+1)` in `maya-repo` (which starved CUDA host submission per `G21-03`) lifted `#3` GLM-5.3 live code to `17.5` cold / `21.0` warm t/s and `#2` Hy4-Flash to `59.9` cold / `88.0` warm t/s. Also confirmed per `G23-01` that single-threaded `BASALT_PLE_MT_MIN=1024` beats multi-threaded `96/64` on Zen-5 resident RAM PLE gathers (`1,611.1` vs `1,527.6` struct).
