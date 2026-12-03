# Project Maya (`GLM-5.3-Flash Maya-S24`, 321B-A18B `94.7 GB` 3-Tier)

**Target Model:** `GLM-5.3-Flash Maya-S24` (`94.7 GB` `Q4_K` trunk + `IQ2_XXS_S`/`IQ3_XXS` `42 × 288` routed experts, 34 KDA recurrent + 11 NoPE-MLA sparse layers, `DFlash 2 Q4_K_M` `665 MB` drafter, `mmproj-F16` `1.14 GB` Vision)  
**Upstream Base:** `project-maya` `v1.1.86` + `glm53-dflash-opt-v2` (`c3cd5983`, patches `0001..0039`) + commits `#1016, #1018, #1147, #1226, #1412` + `llama.cpp` ggml `3cf03257f219afbe7334045ff7c6a06ac68c627d` + `TensorFold` `TF4`  
**Binaries:** `strata-maya.exe` & `strata-maya-vision.exe`  
**Spill Status:** `3,426` CUDA kernels, **`LOCAL:0`** (`0` register spills)

---

## Headline Results (Single RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

| Profile | Mode | Measured Speed | Key Telemetry |
| :--- | :--- | :--- | :--- |
| **`#36` `DFlash 2` (`v3` + 16C `WIN_CPU_MERGE` + `MAY07`)** | Turbo + 3-seg `DFlash 2` | **`44.7–48.9 tok/s`** med / **`49.5 tok/s`** peak warmed C++20 coding (**`6.60×`** vs pre-V01; `40.5` cold single-shot) · **`41.6–42.2 tok/s`** `T=1.0` thinking (**`96.5%` acc**) · **`47.2 tok/s`** Short24 (**`+25.2%`** `MAY07`) · **`1,939 tok/s`** 10.7K prefill (`+6.1%`, `49.8–52.6` post-pf decode) | `1.2 s` TTFT, `0.151 ms/exp` 16C physical pool, `#1366` `+370` RAM slots, `MAYA_GLM_SLOT_KEEP=1` |
| **`#33` 1-Tok KDA+DSA-FFN Graphs** | Turbo (`SPLIT_SHARED` + `MV_BF16_W1`) | **`39.8–40.4 tok/s`** C++20 coding · **`38.0 tok/s`** `T=1.0` thinking | `83.1%` VRAM hit, `1.3 s` TTFT, `0` verify clashes |
| **`#34` Exact Lossless** | `0` skipped experts (`100%` exact) | **`11.9–12.9 tok/s`** (`13.3` peak) | `76%` pinned (`VRAM + DDR5 = 64.2–64.8 GB`), `0.115 ms/exp` Zen 5 AVX-512 |
| **`#35` Multimodal Vision** | `VLEND` / `VRECLAIM` GPU ViT | **`38+ tok/s`** text · **`22.7 tok/s`** GPU vision | `0` idle ViT VRAM (`--prefill 16384` shrinks borrowed expert tail) |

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

5. **Phase 4–5 `v3` & Audit Ports (`2026-12-02`):**
   - Ported **`B1` (`MmSystemCacheWs` `SystemFileCacheInformation=21`)**, **`Basalt PR #584` (`SetThreadGroupAffinity`)**, **`TF5` consensus `SuffixDrafter`**, **`Basalt PR #929`**, and **`Basalt PR #1082`** (`176/176` server tests pass).
   - **Phase 5 `v3` + `MAY07`:** Enabled `MV12_OPT`, `KDA_CONV_V4`, `MAYA_GLM_PREFILL_ATTN=mma64`, `MAYA_GLM_PRESTAGE_PROP=1`, `MAYA_GLM_HC_FUSE=1`, `#1337` 1-pass DSA, `#1366` DXGI pin cap (`+370` DDR5 slots), `MAYA_GLM_SLOT_KEEP=1` (persists all 4 slots across restarts), isolated `/arch:AVX512` EXL3 CPU TU (`M12`), and **`MAY07` short-gen window clamp** (`max_new - produced - 1`, **`+25.2%`** on Short24: `37.7 → 47.2 tok/s`) — pushing `#36` to **`44.7–48.9` med / `49.5` peak tok/s** warmed coding and **`1,939 tok/s`** cold 10.7K prefill (`+6.1%`, `49.8–52.6` post-pf decode)!

---

## Do Not Re-Try (32 GiB VRAM + 64 GiB DDR5 Guardrails)

- **NEVER add a redundant consumer `__threadfence()` inside `exl3.cu:pair_last` on CUDA (`M07`):** On NVIDIA `sm_120a`, the producer already issues `__threadfence()` before `atomicAdd` and consumer reads are `*(volatile const float*)` (bypassing L1 coherently). Removing `#if defined(MAYA_USE_HIP)` added a redundant `MEMBAR.GL` per `(gate, up)` pair and regressed `#36` **`-5.2%` to `-13.5%`** across every workload (`43.9 → 41.6` greedy, `51.7 → 47.1` sampled, `35.5 → 30.7` post-pf decode); reverting restored **`44.7` med / `49.5` peak tok/s**.
- **NEVER call `cudaStreamQuery(F->cs)` from Maya's concurrent `fast_service` thread on CUDA WDDM (`glm_fast_path.cu:5856`):** Live RTX 5090 A/B measured a **`-38.1%`** coding regression (`41.92 → 25.96 tok/s`) and **`-60.8%`** warmup drop (`24.81 → 9.72 tok/s`) from cross-thread `CUcontext` mutex contention against main-thread graph launches. Keep strictly `#if defined(_WIN32) && defined(MAYA_USE_HIP)`.
- **`MAYA_GLM_RAM_RESIDENT=1`:** Unsafe on 64 GB DDR5 (`Maya-S24` is `94.7 GB`).
- **`MAYA_GLM_DFLASH_GPU_STAGE=1`, `WIN_LANES=1`, `PROMOTE_MIN=2`:** `-19%` slower on 1-socket 9950X3D + 32 GB RTX 5090.
- **`MAYA_GLM_DECODE_CHUNK=4096`:** `-12%` to `-14%` prefill regression on Blackwell L2 (keep `256`).
- **`117.7 KB` dynamic smem `moe_gate_up_kernel` (`#1337`):** Exceeds Blackwell's `99 KB` hardware limit.
- **`DSpine` over `DFlash 2`:** `-14%` to `-19%` regression on RTX 5090.
