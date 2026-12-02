# Hardware Portability Guide (Beyond RTX 5090 / Blackwell)

While our headline benchmark receipts were measured on a single **RTX 5090 (`sm_120a`, 32 GiB) + Ryzen 9 9950X3D (64 GiB DDR5)**, **~80% of the optimizations in this repository are hardware-agnostic** and apply directly to **Ampere (`sm_80/86`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_120a`/`sm_121`), ROCm/HIP (RDNA3/CDNA), Metal/Vulkan, and AVX2 / AVX-VNNI / AVX-512 / ARM NEON CPUs** across **8 GB–96 GB VRAM** setups.

---

## 1. Universal vs. Hardware-Specific Transfer Map

| Optimization Class | Works On **Any** GPU / OS? | Hardware Requirement / Notes |
| :--- | :---: | :--- |
| **Speculative decoding logic:** `SuffixDrafter` (`match>=8` + unanimous `n=3` + 64-probe eviction), `Splash` 128K Suffix Automaton, `Suffix-3` consensus gate, pure-SWA `DFlash 2` live partitions & lookahead preservation, `MTP-4` KV-only prompt absorption (`TF3`), `--draft-model` & `EAGLE3`, `short_oob > 4` CJK escape hatch, GPU Top-64 gather (`2.56 KB` D2H), prefix-causal width scheduler | **YES (100% Universal)** | Pure algorithmic/scheduling wins. Often give even bigger relative speedups on slower-bandwidth GPUs (RTX 3060/3090/4090, 12–24 GB cards, Apple Silicon, RDNA3). |
| **KV-cache compression & multi-turn caching:** Multi-clip L2-MSE `K8V8` / Hybrid `SWA-K8V8 + Global-K8V4` (`2.8×` lower KL), FWHT rotated 4-bit KV, `ivg[12]` ring buffer (`-753 MiB`), dual `prompt_ckpt` + `turn_ckpt` (`99.98%` reuse), `--preserve-thinking`, `--kv-streaming off` on sparse-attention MoEs, `STRSESS` / `Second-Sight` NVMe prompt cache | **YES (100% Universal)** | Especially valuable on **12–24 GB GPUs**, where freeing `750 MiB`–`2 GiB` of KV directly increases VRAM expert residency or doubles usable context. |
| **Hybrid VRAM + RAM + NVMe tiering:** Expert-boundary slab splitting, exclusive VRAM↔RAM cache, `admit_margin=2`, `--route-prior 0.1` / `--route-tail-skip`, closed-loop PCIe/CPU split, DDR5 prefetch contention gating, interleaved double-buffered async layer DMA (`2.35×–2.68×` vs UVA), zero-idle-VRAM `VLEND`/`VRECLAIM` GPU vision | **YES (Any Single/Multi-GPU + Host RAM)** | Calibrate `allgpu_max`, `WIN_LANES`, and `PROMOTE_MIN` to your PCIe gen (Gen4 vs Gen5), CPU socket count (1-socket vs 2-socket), and RAM size (`32/64/128/256 GB`). |
| **Serving, grammar & tool safety:** `<tool_call>` penalty exemption, DRY, bounded DoS-safe GBNF, `TCP_NODELAY` SSE, `/tokenize` & `/detokenize`, SSRF guard, `Hy4OutputParser` fix, `MIN_GAIN=1.02` noise gate | **YES (100% Universal)** | Zero GPU architecture dependence. |
| **Looped transformers & steering:** `Looped Flash-Next T=2/3/4`, `LoopCD omega=0.15`, multi-pass LoRA hooks, abliteration `cvec` | **YES (100% Universal)** | Works on any GPU/backend that supports the base MoE/dense architecture. |
| **Windows OS & loader hardening:** Model/cache ACLs (`icacls`), Defender exclusions, `SeLockMemoryPrivilege` + 2 MiB Large Pages, `MmSystemCacheWs` (`B1`), post-load Working-Set trim, NVML `MemV2` + DXGI non-local budget, `TdrDelay`, `DRIVE_REMOTE` SMB guard, `thread_local` overlapped Win32 I/O | **YES (All Windows 10/11 GPUs & CPUs)** | Linux equivalents: `ulimit -l` + `mlock`, `MADV_HUGEPAGE` / `MADV_COLLAPSE` (`Linux >= 6.1`), `O_DIRECT`, `/proc/meminfo` `MemAvailable`. |
| **CPU MoE SIMD & topology:** Physical-core L3-ordered pinning, sleeper-guarded wait-free pools, `seq_cst` wakeup, isolated SIMD TUs | **YES (All x86_64 & ARM64 CPUs)** | Auto-dispatches `AVX-512` (Zen 4/5, Ice/Sapphire/Granite) → `AVX-VNNI` (Alder/Raptor/Arrow Lake) → `AVX2+FMA` (Zen 1–3, Haswell+) → `ARM NEON dotprod` (Apple/DGX Spark/Graviton). Override via `STRATA_CPUEXP_KERNEL`. |
| **Precomputed RoPE (`k_q36_rope_cs`), GQA multi-row KV sharing (`k_attn_part4_gqa6_rows`), split-K follow-up attn (`TF2`), zero-smem `S1.x` split (`V04`), `STACK:128` constant-mem fix** | **YES (CUDA `sm_80+` & HIP)** | Works on Ampere (`sm_80/86`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_120/121`), and ROCm HIP. |
| **Programmatic Dependent Launch (PDL) & DSMEM Thread-Block Clusters (`__cluster_dims__`)** | **Hopper (`sm_90+`) & Blackwell (`sm_120+`)** | Guard with `__CUDA_ARCH__ >= 900` + `cudaFuncGetAttributes`; falls back cleanly to standard ordered graph launches & global-memory reduction on Ampere/Ada (`sm_80/89`). |
| **Native block-scaled Tensor Cores (`mxf4nvf4.m16n8k64`, `mxf8f6f4.m16n8k32`), `cvt.rn.f16x2.e2m1x2`, `99 KB` smem cap** | **Blackwell (`sm_120a`/`sm_121`) Only** | Package architecture-specific cubins (`120a-real`) alongside `sm_80/89/90` FP16/BF16/INT8 fallbacks; note `sm_120` has **no `tcgen05`/TMEM** (unlike `sm_100` B200) and `99 KB` dynamic smem (unlike Hopper's `227 KB`). |

---

## 2. Sizing Quick-Rules for Other Hardware Tiers

| Your Hardware | What to Adjust vs. Our Reference Profiles |
| :--- | :--- |
| **16–24 GiB GPU (RTX 4080 / 3090 / 4090) + 64 GiB RAM** | Prefer `Hybrid K8V4` (`--kv k8v4`) or `FP4` KV to maximize VRAM expert slots; use `MAYA_GLM_DFLASH_GPU_STAGE=0` and `--draft-experts 16..24` on Basalt; keep `--dense-ram-mode dma` (`2x` double-buffered) on 27B dense models. |
| **48–96 GiB GPU (RTX PRO 6000 / A6000) + 128–256 GiB RAM** | Flip `MAYA_GLM_DFLASH_GPU_STAGE=1` (`+160 MiB` VRAM is negligible on 96 GB), set `MAYA_GLM_RAM_RESIDENT=1` when `model_size < free_ram`, and enable dual-lane `MAYA_GLM_WIN_LANES=1` on dual-socket Xeon/EPYC systems (`126–130+ tok/s` on Maya EXL3). |
| **PCIe Gen4 x16 vs. Gen5 x16** | PCIe Gen4 delivers `~24–26 GB/s` (half of Gen5's `~50–55 GB/s`). The closed-loop `cudaEventQuery` / `dec_cal` controller automatically shifts more cold experts to your CPU worker pool; lower `allgpu_max` on Gen4 if CPU throughput beats PCIe. |
| **Linux x64 / ARM64 (DGX Spark `sm_121`)** | Enable `STRATA_CPUEXP_COLLAPSE=1` (`MADV_COLLAPSE`, Linux >= 6.1) for 2 MiB transparent huge pages on CPU expert arenas, set `ulimit -l unlimited` for `mlock`, and note NVIDIA Linux driver `615.71.09+` is required (earlier 615 builds caused infinite reply loops). |
| **AMD ROCm / HIP (`RDNA3` / `CDNA`)** | Keep `MAYA_GLM_WIN_BATCH=0` on RDNA3 APUs (Halo APUs' token-by-token RDNA3 kernels beat generic batched kernels: `26.7` vs `22.7 tok/s`), and keep `HY4_ACT_RESTRICT` as `__restrict__` on non-PDL HIP builds. |
