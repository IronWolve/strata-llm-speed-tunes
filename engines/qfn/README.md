# QFN Engine (`Qwen3.8 Gyro-S v3` `TQ1_0`, `Swift` `IQ3_S`, Looped Flash-Next `T=2` + `xupremix looped-v3-uncal`)

**Target Models:**
- `Qwen3.8-Flash-Next Gyro-S v3` (`#8–#9` pruned to best text + best Vision, `TQ1_0` Hadamard MoE, `256K`)
- `Swift 1.5 Heretic V2` (`#15–#16`, `IQ3_S-85G` MoE, `256K`, text & Vision)
- **`Looped Qwen3.8-Flash-Next Gyro-S v3 T=2`** (`#36`, UPGRADED Dec 5 `de5ea33` — `sliderforthewin` `T=2` `64` eff. layers, `210` LoRA hooks with fixed tiled value-head permutation + **`xupremix` `DFlash2-looped-v3-uncal`** + `GDN_TC`/`GDN_CONVL2`/`GDN_CHUNKED`/`DMA_BATCH`)
- *(Historical receipts preserved for `Signal-2 Gyro-S`, `ISTA GSQ-RCO`, and `Looped Flash-Next T=2/T=3/T=4 LoopCD` `64–96` eff. layers)*

**Upstream Base:** Strata `v0.2.21` (`d46f5f268f8ed797e83a5c63a69bffbd7a581cf6`) + Dec 3–5 Wave 1–3 (`de5ea33`, 36 profiles)  
**Binary:** `strata.exe --engine qfn` (+ on-demand `strata-vision.exe` subprocess)  
**Spill Status:** `LOCAL:0, STACK:0` (`3,612` kernels, `21d4c37dd870`, Phase 17 `e6023ac`, CUDA 13.5 `120a-real`)

---

## Headline Results (RTX 5090 32 GiB + 64 GiB DDR5 PCIe Gen5 x16)

| Model / Profile | KV (GPU Window) | Drafter | Measured Throughput & Telemetry |
| :--- | :--- | :--- | :--- |
| **Gyro-S v3 (`TQ1_0`, `#8–#9`)** | Streamed `INT8` (32K) | TC `DFlash 2` (`K=8`) | **`322.1 tok/s`** greedy math (`73.7%` acc, `4,246 MiB` free) · **`3,150.4 tok/s`** 1.7K prefill (**`3.81×`** via `STRATA_PREFILL_STREAM_MIN=64`) · `STRATA_DF_PLE=1` + `STRATA_ROUTER_FAST=1` |
| **Looped QFN Gyro-S v3 `T=2` (`#36`, UPGRADED Dec 5)** | Streamed `INT8` (32K) | **`xupremix` `looped-v3-uncal`** | **`161.9 tok/s`** greedy math (**`81.2%` acc `181/223`**, **`100%` GPU expert hit**, `4,607 MiB` free, `64` eff. L — **`+10.3%` & `+6.3 pp`** over `v3-universal` `146.8 tok/s` & **`2.45×`** over Dec 1 `IQ3_S` `T=2` `66.2 tok/s`!) |
| **Signal-2 Gyro-S (`TQ1_0`, Hist.)** | Streamed `INT8` / `Q4_0` (32K–64K) | TC `DFlash 2` (`K=8`) | **`270.4 tok/s`** (`INT8`) / **`292.2 tok/s`** (`Q4_0` 64K win) · **`8,106 tok/s`** full 261K prefill (`32.2 s`) · **`126.8 tok/s`** @ 261K (`99.0%` VRAM hit) |
| **Swift Heretic (`IQ3_S-85G`, `#15–#16`)** | Streamed `INT8` (32K) | Built-in `MTP-4` | **`107 tok/s`** median / **`138 tok/s`** max · **`4.75–5.0K tok/s`** 134K prefill |
| **Looped `IQ3_S` `T=2 / T=3 / T=4` (Hist.)** | Streamed `INT8` (32K) | TC `DFlash 2` (`K=6`) | `66.2 tok/s` (`T=2` 64L) · `52.7 tok/s` (`T=3` 80L) · **`48.6` code / `51.7 tok/s` math** (`T=4` 96L `LoopCD omega=0.15`, `99.1%` hit, `1,151.2` 5.2K pf) |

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
   - **Phase 5 & Dec 4–5 Wave 1–3 (`de5ea33`):**
     - `STRATA_NATIVE_DENSE_ARENA=1` (`#7142`) frees `+96–127` VRAM expert slots; `STRATA_PREFILL_STREAM_MIN=64` on Gyro-S `TQ1_0` (`#8–#9`, `#36`) fixes slow `2.2–7.5 s` prefill on `<3072`-tok prompts (**`3.81×` faster** 1.7K prefill at `3,150.4 tok/s`!).
     - **CRITICAL Looped Quality Fix (`alesha-pro/Strata PR #4`):** Fixed tiled GDN value-head LoRA permutation (`46` of `48` value heads previously received wrong LoRA weights, dropping error from `3.3e-2` → `3.1e-15`!) plus `<think>`-gated `loop_cd_hidden` & `--loop-adapter` crash fix.
     - **Wave 3 Kernels & Safety:** Fixed DFlash2 `defer_rows` ring-wrap overflow, `#7929/#7927` stream race, `TensorFold 9c4a30abc` async-park DMA UAF, `#7961` MXFP8 HC cache poisoning, Win11 `cuMemSetAccess` 20× retry, `#8076` Win `PrefetchVirtualMemory` zero-copy GGUF experts, `#8212` `kvg_trim`, `#8213` Knapsack hits/MiB, `STRATA_DF_PLE=1`, `STRATA_ROUTER_FAST=1` (1-warp `redux.sync` router), warp-ballot top-16 DFlash2, QSA `BC=32`, and **profile `#36` Looped Gyro-S v3 `T=2` upgraded to `xupremix looped-v3-uncal` + `GDN_TC`/`GDN_CONVL2`/`GDN_CHUNKED`/`DMA_BATCH` hitting `161.9 tok/s`** (`81.2%` acc `181/223`, `4,607 MiB` free, **`+10.3%` & `+6.3 pp`** over `v3-universal` `146.8 tok/s` and **`2.45×`** over `IQ3_S` `T=2`!)!
   - **Looped Flash-Next (`T=2/3/4`) + Control Vectors (`cvec`):** See [`techniques/looped-transformers-loopcd-and-cvec.md`](../../techniques/looped-transformers-loopcd-and-cvec.md).

---

## Do Not Re-Try (Bisected Guardrails)

- **SMEM `tq_lut_i8` staging in `iq_kernels.cu` mode 8:** Bank conflicts (`268 -> 147–158 tok/s`).
- **`STRATA_VHEAD_BITPLANE=1`:** Steals `381 MiB` VRAM (`235 -> 147.8 tok/s`).
- **`STRATA_ATTN_SELFMERGE=1`:** 1-CTA serial merge (`219.3`) loses to 24-CTA `attn_merge_v2_kernel` + PDL (`226.8–258.3`).
- **`--spec 8` on ISTA `IQ3_S`:** `-7.2%` slower than `--spec 6`.
- **NEVER blindly enable `STRATA_GDN_TC=1` / `STRATA_GDN_CONVL2=2` / `STRATA_DMA_BATCH=1` on `IQ3_S` Looped QFN (`#40–#44` historical):** Live 3-way A/B regressed `IQ3_S` Looped decode/prefill; however, on Hadamard-folded **`TQ1_0` Gyro-S v3 Looped `T=2` (`#36`)** paired with `xupremix looped-v3-uncal`, enabling `GDN_TC`/`CONVL2`/`CHUNKED`/`DMA_BATCH` **boosted** decode to **`161.9 tok/s`** (`+10.3%`, `81.2%` acc). Still do **NOT** set `STRATA_PREFILL_STREAM_MIN=64` on `IQ3_S` DFlash2 models.
- **`STRATA_PROMPT_ATTN_IMMA=1`**, **`STRATA_DF2_HEAD=native`**, **`STRATA_DF_PDL=1`**, **`STRATA_L2_PF=1`**. *(Note: `STRATA_ROUTER_FAST=1` was updated in Wave 3 to the 1-warp `redux.sync` router and is now verified enabled on Gyro-S v3 `#8–#9` & `#36`!)*

---

## Dec 11–16 Phases 13–17 & Audit Wave 5 Upgrades (`e6023ac` / `21d4c37dd870`, `3,612` Kernels, `LOCAL:0, STACK:0`)
- **Phases 13–16 & Wave 5:** Runtime **CUDA 13.5 cuBLAS `6854729` guard**, **PR `#8738` INT8 TC prompt kernels for 6 i-quant `down` projections** (`#12` Swift `IQ3_S`), **PR `#9798` Win32 overlapped startup** + `W5-04` single-pass QFN NVMe load (`19.4s` on `#7`), `W5-01` `sm_120a` cluster barrier release fix, **PR `#9395` contiguous DFlash2 VRAM arena**, **PR `#9729` `<8K` sys-prompt checkpoint**, and atomic `ConversationCache::put` (`#9486`).
- **Phase 17 Track 3 Live `#7` QFN Breakthrough (Same-Session A/B + Beats W7 Idle!):**
  - Enabling `STRATA_DENSE_I8_TC_K512=1`, `STRATA_DENSE_I8_TC_FUSE=1`, `STRATA_GDN_PIPE_T8=1`, `STRATA_DF2_KV_FUSE=1`, `STRATA_DF2_ATTN_SPLIT=1`, **`STRATA_QSA_SPLIT_ATTN=1`**, **`STRATA_QSA_FUSE_Q8=1`**, and `STRATA_CUDA_STACK_BYTES=256` jumped `#7` Qwen3.8-Flash-Next Gyro-S v3 in same-session A/B from `245.8 / 397.4 / 223.2` to **`269.2` cold math (`+9.5%`) / `439.5` warm math (`+10.6%`) / `239.9 tok/s` coding (`+7.5%`)** — beating even Wave 7 idle (`435.2 / 231.5`) while freeing **`+280 MiB` VRAM (`4,526 MiB` free)**!
  - Also adds `<think>`-gated `LoopCD` + per-request `loop_passes=1` bypass (`#8`), CUDA Green Contexts (`-40.4%` max freeze), opt-in `--kv e8`, and `verify.cpp` stack overflow / `fused_gr` CUDA 13.5 1-ULP contraction fixes.
