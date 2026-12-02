# Hy4-Flash (`119B-A6.6B`, 4-Tier Hybrid `sm_120a` + Zen 5 AVX-512)

**Target Model:** `Hy4-Flash 119B-A6.6B` (`63.1 GB` `SQ-64` `S2_K..S6_K` `.strata` pack, `56` MoE layers × `384` experts + `2` dense layers + Engram Q8 + 128K elastic Q8 MLA + SigLIP2 Vision)  
**Upstream Base:** Strata `v0.2.21` (`d46f5f268f8ed797e83a5c63a69bffbd7a581cf6`) + cross-pollinations from `hy4-flash-exlr8-gr8`, `TensorFold` (`TF1`), `project-maya` (persistent Engram/ColdStore Win32 I/O), and `basalt` PR `#937`  
**Binary:** `strata-hy4.exe`  
**Spill Status:** `LOCAL:0` (`0` register spills, CUDA 13.5 `120a-real` + isolated `/arch:AVX512`)

---

## Headline Results (RTX 5090 32 GiB + 9950X3D 64 GiB DDR5, `0` SSD Cold Experts)

| Workload | Measured Speed | Key Telemetry |
| :--- | :--- | :--- |
| Sampled math (`#28`, Phase 4 16-warp `k_moe_route`) | **`75.3 tok/s`** *(new peak!)* | `71.5%` `DFly2` acc (`256/358`), `233 ms` TTFT, `0` SSD spill (`41 → 9` barriers/layer) |
| Multi-turn coding (`#28`, `128K`) | **`65.1–74.4 tok/s`** | `184–289 ms` Turn-2 TTFT (`ConvCache`), `71.0%` VRAM hit, `0` SSD experts |
| Stochastic thinking (`temp=0.9`, `#28`) | **`61.9–64.5 tok/s`** | Exact probabilistic `DFly2` Tree-8 + `Splash` 128K Suffix Automaton |
| `no_think` (`#28`) | **`54.6 tok/s`** | `219 ms` TTFT, `68/68` pinned `512 MiB` DDR5 slabs (`35.8 GB`) |
| Multimodal GPU Vision (`#29`) | **`54.4–61.6 tok/s`** text · **`52.9 tok/s`** vision | Tensor-Core SigLIP2 ViT + `V25` post-image `vcache` regrowth + `V26` M-RoPE `pos.delta` fix (`62.7%` post-image `DFly2` acc) |

<img src="../../charts/hybrid-tier-breakdown.png" alt="Hybrid MoE Exact vs Fast Decode and Live Cache Hit Rates" width="820" />

---

## Key Source Optimizations

1. **4-Tier Memory Hierarchy With `0` SSD Expert Spill on 64 GiB DDR5:**
   - **Tier 0 (`25.78 GB` VRAM):** `5.54 GB` trunk + `6,135` frequency-pinned hot experts (`embed_tokens` `0.38 GB` mapped in host RAM).
   - **Tier 1 (`~3.0 GB` adaptive `vcache`):** `64 MiB` slab granularity, **`-753 MiB` reclaimed (`V29`)** via 4,096-slot power-of-two `ivg[12]` ring, `V25` post-image `vcache` regrowth, free `1.4 µs` D2D opportunistic promotion, and prefill slot protection -> **`71.0%`** live VRAM hit rate.
   - **Tier 2 (`35.80 GB` pinned DDR5):** `68/68` `512 MiB` expert-boundary-aligned slabs (`HY4_RAM_BUDGET_GB=35.5`, `HY4_PIN_FLOOR_GIB=0.4`) -> `0` split experts, `0` bounce buffers, `0` experts spilled to SSD.
2. **Zero-Event Mapped Doorbell & Dual-Engine Cold Execution:**
   - `k_hyb_pack_direct` partitions hits/misses, casts `FP32->FP16`, writes mapped pinned host memory, runs `__threadfence_system()`, and bumps a 64-bit monotonic `seq` doorbell (`0` Copy-Engine races, `0` `cudaEventQuery` calls).
   - Simultaneously streams `n_pcie` misses over PCIe Gen5 x16 (`32.7 GB/s`) while 9950X3D AVX-512 computes `n_cpu` misses (`18.9–22.0 exp/ms`), with an explicit **DDR5 contention gate** disabling CPU software prefetch whenever `n_pcie > 0`.
   - Zero-sync `hipEventQuery` closed-loop makespan controller (`V34`).
3. **Blackwell `sm_120a` Kernels & PDL Coherency (`TF1`, `V04`, `V05`):**
   - **CUDA Graph PDL Rewriter ([`src/hy4_pdl.hip.h`](src/hy4_pdl.hip.h)):** Rewrites captured graph edges (`nblk >= 2`) to `cudaGraphDependencyTypeProgrammatic` + `HY4_ACT_RESTRICT` (empty on CUDA) to stop `nvcc`/`ptxas` from hoisting non-coherent `LDG.E.CONSTANT` loads above `griddepcontrol.wait` (`+4–6.8%` decode).
   - **Phase 4 — 16-Warp `__shfl_up_sync` MoE Route Scan ([`src/warp_scan_moe_route.hip.h`](src/warp_scan_moe_route.hip.h)):** Replaced both 9-step Hillis-Steele shared-mem scans in `k_moe_route` with 16-warp shuffle scans (`41 → 9` barriers/layer, bit-exact, `LOCAL:0`), hitting a new **`75.3 tok/s`** peak on `#28`.
   - **Zero-Smem L1-Direct `M=2..8` MoE (`V04`):** Split `S1.x` static `24.6 KB` smem fallback into separate `*_s1` kernels (`SHARED: 25,888 B -> 1,056 B`, `REG: 254/255 -> 128/80`, `2×–3×` occupancy).
   - **Eliminated `M=5..8` GEMV Cliff:** Raised `lin_gemv_max_m()` from `4 -> 8` (`-18%` to `-24%` verify latency).
   - **Intra-Expert `cp.async.bulk.prefetch.L2.global`:** Prefetches `down_proj` rows into `96 MiB` L2 during `gate + up`.
   - **Zero Short-Context MLA Graph Recaptures (`V05`):** Fixed `max_keys = 2048` below 2K so graph capture stops firing every 64 tokens.
4. **Ryzen 9 9950X3D AVX-512 + Win32 I/O Hygiene (`V03`, [`src/vcache_ccd_pinning.cpp`](src/vcache_ccd_pinning.cpp)):**
   - Asymmetric CCD0 (`96 MiB` V-Cache) physical-core pinning + isolated `/arch:AVX512` VBMI/dual-pipe VNNI SQ-64 GEMV (`hy4_cpu_k512.cpp`) + sleeper-guarded lock-free atomic worker pool.
   - Replaced per-call `VirtualAlloc(64 MiB)` and per-chunk `CreateFileW`/`CloseHandle` storms with persistent 4096-aligned `page_buf_[2]` + `thread_local` overlapped handle/event (fixing the double-`CloseHandle` bug `V03`).
   - Async `ConvCache::park()` cut park stalls **`705 ms -> 256 ms` (`2.8×`)**.

---

## Do Not Re-Try

- **Never transcode `DFly2` shortlist `lm_head` to `FMT_Q8ROW`:** Falls back to scalar `linear_h_ref`; keep `HY4_INT8_MMA=2` native `m16n8k32` Tensor Core path.
