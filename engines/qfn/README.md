# QFN Engine (`Signal-2` `TQ1_0`, `ISTA` / `Swift` `IQ3_S`, Looped Flash-Next `T=2/3/4 LoopCD`)

**Target Models:**
- `Signal-2-Flash-Next Gyro-S` (`TQ1_0` Hadamard MoE, `55.5 GiB`, 256K)
- `ISTA GSQ-RCO` (`IQ3_S` MoE, `77.9 GiB`, 256K) & `Swift 1.5 Heretic V2` (`IQ3_S`, `85 GiB`, 256K)
- `Looped Flash-Next` `T=2`, `T=3 LoopCD`, and `T=4 LoopCD` Abliterated (`IQ3_S` + `210–490` LoRA hooks + `omega=0.15` + Huihui cvec, `64–96` effective layers)

**Upstream Base:** Strata `v0.2.21` (`d46f5f268f8ed797e83a5c63a69bffbd7a581cf6`)  
**Binary:** `strata.exe --engine qfn` (+ on-demand `strata-vision.exe` subprocess)  
**Spill Status:** `LOCAL:0` (`0` register spills, CUDA 13.5 `120a-real`)

---

## Headline Results (RTX 5090 32 GiB + 64 GiB DDR5 PCIe Gen5 x16)

| Model / Profile | KV (GPU Window) | Drafter | Measured Throughput & Telemetry |
| :--- | :--- | :--- | :--- |
| **Signal-2 Gyro-S (`TQ1_0`)** | Streamed `INT8` (32K) | TC `DFlash 2` (`K=8`) | **`270.4 tok/s`** short (`292.2` w/ `Q4_0` 64K win) · **`8,106 tok/s`** full 261K prefill (`32.2 s`) · **`126.8 tok/s`** @ 261K (`99.0%` VRAM hit, `0` SSD reads) |
| **ISTA GSQ-RCO (`IQ3_S`, 77.9G)** | Streamed `INT8` (32K) | TC `DFlash 2` (`K=6`) | **`143.4 tok/s`** greedy · **`141.6 tok/s`** sampled coding (`77%` acc, `auto:4096` prefill, `8 GiB` SSD spill) |
| **Looped Flash-Next `T=2`** (64 eff. L) | Streamed `INT8` (32K) | TC `DFlash 2` (`K=6`) | **`58.5–64.0 tok/s`** sampled coding (`67.6–71.4%` acc, `97.9%` VRAM hit) · **`66.2 tok/s`** greedy math |
| **Looped Flash-Next `T=3 LoopCD`** (80 eff. L) | Streamed `INT8` (32K) | TC `DFlash 2` (`K=6`) | **`52.7 tok/s`** sampled coding (`66.6%` acc, `LoopCD omega=0.15`) |
| **Looped Flash-Next `T=4 LoopCD`** (96 eff. L) | Streamed `INT8` (32K) | TC `DFlash 2` (`K=6`) | **`48.6 tok/s`** sampled coding (`+9.5%` vs P4, `99.1%` VRAM hit) · **`51.7 tok/s`** greedy math (`76.7%` acc) · **`1,151.2 tok/s`** 5.2K prefill (`+18.8%`) · **`46.6 tok/s`** post-image / `27.8 tok/s` GPU Vision |

<img src="../../charts/q35-qfn-scaling.png" alt="QFN MoE and Looped Flash-Next Depth Scaling" width="820" />

<img src="../../charts/kv_256k_chart.png" alt="QFN 256K KV Quantization Comparison" width="820" />

<img src="../../charts/tradeoff_chart.png" alt="Signal-2 256K Memory vs Speed Trade-off" width="820" />

---

## Key Source & Config Optimizations

1. **4-CTA Thread-Block Cluster DSMEM Gated-DeltaNet (`verify_kernels.cu`):**
   - `gdn_step_norm_cluster_kernel` (`__cluster_dims__(4, 1, 1)`, `mapa.u64`, `barrier.cluster`, `STRATA_GDN_CLUSTER=1` default on `sm_90+`) scales 36 GDN layers from `48 -> 192` CTAs across RTX 5090's 170 SMs, with `griddepcontrol.wait` overlapping state preload behind conv/ab PDL triggers -> cuts verify window latency **`24–35%`** (`w6: 21->10 ms`, `w8: 26->13 ms`).
2. **Dead 4th-Load Removal in `TQK6` (`iq_kernels.cu`):**
   - `if constexpr (K != 6)` skips the unused 4th 16-bit VRAM load in `tq_states4<145>` (`-25%` gate/up weight traffic) + PDL triggers in mode-8 `native_gu_fused_kernel` and `native_down_lds_kernel`.
3. **Decode-Path PDL + Fused Q8_1 + Direct PCIe 5.0 UVA:**
   - PDL `griddepcontrol.launch_dependents` across `fused_gr.cu`, `qsa_decode_attn.cu`, `dense_i8_tc.cu`, `dflash2.cu`, and `native_router.cu`.
   - `--pcie-frac 1.0 --pcie-mode direct` + `STRATA_DMA_BATCH=1` (`cudaMemcpyBatchAsync` single WDDM interrupt) + `STRATA_QFUSE=1` + `STRATA_QFUSE_HC=1` (`+8.9–9.9%` short decode median, `0.17 ms` per-layer host overhead).
4. **Source Bugfixes, RustingStrata Ports & Looped/Steering Overlays (`V07`, `V08`, `P3–P8`):**
   - **`V07` & `V08` ([`src/qfn_hotpath_fixes.cpp`](src/qfn_hotpath_fixes.cpp)):** Stopped clamping explicit `--prefill auto:4096` up to `8192` across 4 sites (`1,737 -> 1,274` borrowed slots), wired `--conversation-spill-dir`, made `STRATA_VERIFY_TIMEOUT_S` `static const` (eliminated `48–96×` CRT `getenv` locks/window), and enabled opt-in `STRATA_DF2_GEMM_TC=1` on ISTA/Looped profiles.
   - **Bounded-Probe `SuffixDrafter` + Unanimous `n=3` ([`src/suffix_drafter_unanimous_n3.cpp`](src/suffix_drafter_unanimous_n3.cpp)):** Clean-room port from `RustingStrata P4` (`O(1)` 64-probe eviction on 256K–1M prompts + low-false-positive unanimous trigram drafts).
   - **Windows Platform Hardening ([`src/win_memory_nvml_dxgi_smb.cpp`](src/win_memory_nvml_dxgi_smb.cpp)):** DXGI non-local pin budget, NVML physical free VRAM, `DRIVE_REMOTE`/UNC SMB readahead guard (`P8`), and post-load Working-Set trim (`P7`).
   - **Phase 5 & Audit — `#7142` Native Dense Arena + `#6813` 1-Event Ring + `Q02` Looped Safety:** `STRATA_NATIVE_DENSE_ARENA=1` frees `+96–127` VRAM expert slots (`99.1–99.3%` VRAM hit on `#43`, **`48.6` coding / `51.7` math / `1,151.2 tok/s` 5.2K prefill `+18.8%`**); raised `loop_adapter` `kCublasMinTok = 17` (`> DraftPolicy::kMaxT=16`) with GPU event stream handoff (`Q02`), fixed Windows `DirectFile::wait` IOCP overrun (`ST13`), PLE `gather_batch` TDR hang (`C01`), and built CUDA 13.5 `strata-vision.exe`.
   - **Looped Flash-Next (`T=2/3/4 LoopCD omega=0.15`) + Control Vectors (`cvec`):** See [`techniques/looped-transformers-loopcd-and-cvec.md`](../../techniques/looped-transformers-loopcd-and-cvec.md).

---

## Do Not Re-Try (Bisected Guardrails)

- **SMEM `tq_lut_i8` staging in `iq_kernels.cu` mode 8:** Bank conflicts (`268 -> 147–158 tok/s`).
- **`STRATA_VHEAD_BITPLANE=1`:** Steals `381 MiB` VRAM (`235 -> 147.8 tok/s`).
- **`STRATA_ATTN_SELFMERGE=1`:** 1-CTA serial merge (`219.3`) loses to 24-CTA `attn_merge_v2_kernel` + PDL (`226.8–258.3`).
- **`--spec 8` on ISTA `IQ3_S`:** `-7.2%` slower than `--spec 6`.
- **NEVER blindly enable `STRATA_GDN_TC=1` / `STRATA_GDN_CONVL2=2` / `STRATA_DMA_BATCH=1` on Looped `IQ3_S` (`#40–#44`):** Live 3-way A/B regressed Looped `#40` decode/prefill; keep those flags restricted to Signal-2 `TQ1_0`, and remove inert `STRATA_FUSE_CONVAB=1` on CUDA.
- **`STRATA_ROUTER_FAST=1`**, **`STRATA_PROMPT_ATTN_IMMA=1`**, **`STRATA_DF2_HEAD=native`**, **`STRATA_DF_PDL=1`**, **`STRATA_L2_PF=1`**.
