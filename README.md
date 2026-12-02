# `strata-llm-speed-tunes`

This is a collection of LLM engine tunes I've collected from multiple LLM engines for my own use.

I used Gemini to implement the tunes on a modified Strata engine for myself.

Ask AI to implement them on whatever engine you use.

I recommend https://github.com/Niko1221/Strata


---

Cross-engine performance tuning playbooks, extracted CUDA/AVX-512/Win32 source code, zero-rebuild flag recipes, and coding-agent porting briefs for running dense, looped, and massive MoE LLMs (`26B` to `321B` / `242 GiB`) fast on consumer and workstation hardware — **applicable across NVIDIA Ampere/Ada/Hopper/Blackwell, AMD ROCm/HIP, x86 AVX2/AVX-512 & ARM CPUs, and both Windows & Linux** (with primary benchmark receipts measured on a single **RTX 5090 32 GiB + Ryzen 9 9950X3D + 64 GiB DDR5 + NVMe** workstation).

> **Why This Repo Exists:** Covers all **6 tuned inference engines (44 profiles)** plus clean-room algorithmic/systems ports from **`RustingStrata v1.3.6` (Rust GGUF engine)**, **`TensorFold`**, **`atlas-ingine`**, **`hy4-flash-exlr8-gr8`**, **`Strata-DS`**, and **`tandem.cpp`**. Because custom multi-engine conversions diverge too far for clean upstream PRs, every verified tune is organized here across **three layers**:
> 1. **Zero-Rebuild How-Tos (`HOWTO.md` + `profiles/`)** — exact CLI flags, env vars, OS ACL/privilege setup, and VRAM/RAM sizing rules.
> 2. **Extracted Source & Kernels (`src/`, 13 verbatim files)** — self-contained, annotated CUDA / C++ / AVX-512 / Win32 code ready to inspect or adapt.
> 3. **Coding-Agent Porting Briefs (`AGENT-BRIEF.md`)** — copy-paste specifications you can hand to an AI coding agent to apply any optimization cleanly onto a diverged fork.

---

## Reference Hardware & Toolchain

| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5090 — `32,607 MiB` GDDR7 @ `1,792 GB/s`, Blackwell `sm_120a`, 170 SMs, `96 MiB` L2, Gen 5 Tensor Cores |
| **Interconnect** | PCIe Gen5 x16 (`~63 GB/s` theoretical, `32.7–55.0 GB/s` sustained zero-copy H2D streaming) |
| **CPU** | AMD Ryzen 9 9950X3D — 16C / 32T Zen 5 (**CCD0: 8C + `96 MiB` 3D V-Cache**, **CCD1: 8C + `32 MiB` L3**, native 512-bit AVX-512F/BW/VL/VBMI/BITALG/VNNI) |
| **RAM / Storage** | `64 GiB` DDR5 (`63.68 GiB` usable; up to `35.8–40.7 GiB` pinned expert slabs) + NVMe SSD |
| **Toolchain** | Windows 11 + **CUDA 13.5 (`V13.5.37`)** (`-arch=sm_120a`) + MSVC 2022 (`14.44`, `/arch:AVX2` host + isolated `/arch:AVX512` expert TUs) |
| **Spill Gate** | **`0` spilling kernels (`LOCAL:0`)** verified via `cuobjdump --dump-resource-usage` across all 5 compiled CUDA engines |

---

## Master Engine & Speed Matrix

| Engine Folder | Target Models & Quantization | Context / KV | Speculative Path | Measured RTX 5090 + 9950X3D Results |
| :--- | :--- | :--- | :--- | :--- |
| **[`engines/inkling/`](engines/inkling/)** | **Inkling-2-Mini** 26.4B-A5.4B (`SQ-20` SF4/MX8, 3× looped core = 48 visits) + BF16 ViT | **256K** (`FP8`/`K8V8`), **512K** (`--kv-last-loop`), **1M** (`Hybrid K8V4` all-VRAM) | 5L `SWA-2048` `DFlash 2` (`40.3 MiB` flat KV, `72.4%` acc) / `DSpark` | **`644.9 tok/s`** short (`697.2` peak, **`3.00×`** stock) · **`420.3 tok/s`** @ 256K (**`8.25×`**) · **`24.3K tok/s`** 4K prefill (`TR=128`) · **`99.98%`** 220K multi-turn KV reuse |
| **[`engines/qfn/`](engines/qfn/)** | **Signal-2 Gyro-S** (`TQ1_0`), **ISTA** (`IQ3_S`), **Swift** (`IQ3_S`), **Looped Flash-Next** `T=2/3/4 LoopCD` | **256K** streamed (`INT8`/`K8V4`/`Q4_0`/`FP16`, 32K–64K GPU win) | TC `DFlash 2` (`K=6..8`) / `MTP-4` | **`270–300+ tok/s`** Signal-2 (`8.1K tok/s` 261K prefill) · **`143.4 tok/s`** ISTA `IQ3_S` · **`58.5–66.2 tok/s`** Looped `T=2` · **`44.4–47.5 tok/s`** Looped `T=4` (96 eff. layers) |
| **[`engines/q35-dense/`](engines/q35-dense/)** | **Qwen3.8-27B** & **DaisyRose-27B** (`Q6_K` / `UD-Q6_K_XL`, 64L Dense) + elastic ViT | **256K** all-VRAM `FP4` (`nvfp4`) | Sampled `MTP-4` (`98K` shortlist + 2.56 KB GPU Top-64) | **`169.6 tok/s`** short · **`146.5 tok/s`** sampled coding (`HEAD_Q8`) · **`119.2 tok/s`** @ 256K · **`99.4 tok/s`** 59/64 NVML auto-DMA |
| **[`engines/hy4-flash/`](engines/hy4-flash/)** | **Hy4-Flash** 119B-A6.6B (`SQ-64` 63.1 GB, 384 experts, 4-tier hybrid) + SigLIP2 ViT | **128K** elastic `Q8` MLA (`0.24→1.94 GB`, `-753 MiB` `ivg` ring) | `DFly2` Tree-8 + `Splash` 128K Suffix Automaton | **`65.1–74.4 tok/s`** multi-turn coding (`184 ms` Turn-2 TTFT) · **`61.9–64.5 tok/s`** `T=0.9` thinking (`71%` VRAM hit, `0` SSD experts) · **`52.9 tok/s`** GPU vision |
| **[`engines/maya/`](engines/maya/)** | **GLM-5.3-Flash Maya-S24** 321B-A18B (`94.7 GB`, 3-tier VRAM + DDR5 + NVMe) + `VLEND` ViT | **128K** all-GPU `INT8` NoPE-MLA (`1.05 GiB`) + 34L KDA | `DFlash 2` (`v2` 3-seg graphs + 16C `WIN_CPU_MERGE`) / 1-tok KDA graphs | **`41.4–42.6 tok/s`** C++20 coding (`93.4%` acc) · **`38.0 tok/s`** `T=1.0` thinking · **`12.9–13.3 tok/s`** 100% exact (`0` skips) · `0.115 ms/exp` Zen 5 AVX-512 |
| **[`engines/basalt/`](engines/basalt/)** | **DeepSeek-V4.1-Flash-1017** `UD-IQ1_M .basalt` (`242.1 GiB`, 3-tier + IOCP Engram) + ViT | **128K** `FP8` + `E2M1` MLA/Indexer (`920 B/tok`, `0.12 GiB`) | Embedded `DSpark` (`2.41 GiB`) + consensus `Suffix-3` | **`29.1–33.2 tok/s`** multi-turn coding (`94%` acc) · **`39.9 tok/s`** `T=1.0` thinking (**`51.1 tok/s`** answer) · **`20.3 tok/s`** 100% exact (`0` skips) |

<img src="charts/all-engines-overview.png" alt="All 6 Tuned Engines Throughput and Memory Tier Placement on RTX 5090 + 9950X3D" width="860" />

<img src="charts/before-after-speedups.png" alt="Before vs After Optimization Speedup Receipts Across All 5 CUDA Engines" width="860" />

```text
Engine / Model                     Before -> After (tok/s)      Gain
Inkling-2-Mini 26B (Short)         215.0  -> 644.9 (697 pk)     3.00x
Inkling-2-Mini 26B (256K)           51.0  -> 420.3 (476 pk)     8.25x
Signal-2 Gyro-S TQ1_0 (256K)         —    -> 270.4 / 292.2 Q4   99.0% VRAM hit
Qwen3.8-27B Dense (256K Code)       51.9  -> 146.5 (169.6 sh)   2.82x / 3.27x
Qwen3.8-27B 59/64 DMA Offload       26.3  ->  99.4              3.78x
Hy4-Flash 119B (SQ-64, 0 SSD)       54.0  ->  74.4 (64.5 thk)   +38% (0 skips)
GLM-5.3 Maya 321B (#36 DFlash2)      7.5  ->  42.6 (38.0 thk)   5.68x (+19% 1-sock)
DeepSeek-V4.1 242G (#38 Fast)       22.0  ->  39.9 (51.1 ans)   +81% (B1 + TF5)
```

---

## Cross-Engine Technique Playbooks (`techniques/`, 10 Guides)

Roughly **80% of the wins in this repository are hardware-agnostic** (applicable to any 8–96 GB GPU, CPU, and OS), while the rest document targeted Blackwell (`sm_120a`), Zen 5 (`AVX-512`), and Windows 10/11 internals:

| Playbook | Scope | Highlights |
| :--- | :---: | :--- |
| **[`gpu-portability-beyond-blackwell.md`](techniques/gpu-portability-beyond-blackwell.md)** | **All GPUs & OSes** | Transfer map across Ampere/Ada/Hopper/Blackwell/RDNA3/ARM64/AVX2/AVX-512 + sizing rules for 16–96 GB GPUs & PCIe Gen4/Gen5 |
| **[`rustingstrata-clean-room-ports.md`](techniques/rustingstrata-clean-room-ports.md)** | **All GPUs & OSes** | How the **`RustingStrata v1.3.6` (Rust)** audit improved our engines across all **8 clean-room MIT ports (`P1–P8`)** + 8 anti-steals |
| **[`windows-os-acls-privileges-and-loader.md`](techniques/windows-os-acls-privileges-and-loader.md)** | **All Windows Hosts** | NTFS model/cache **ACLs (`icacls`)**, Defender exclusions, **`SeLockMemoryPrivilege` + 2 MiB Large Pages**, `MmSystemCacheWs` (`B1`), post-load Working-Set trim (`12–33 MiB`), NVML `MemV2` + DXGI budget, `TdrDelay`, `DRIVE_REMOTE` SMB guard |
| **[`speculative-decoding-and-kv-quantization.md`](techniques/speculative-decoding-and-kv-quantization.md)** | **All GPUs** | Pure-SWA `DFlash 2`, `DFly2` Tree-8 + `Splash` Suffix Automaton, unanimous `n=3` `SuffixDrafter`, `Suffix-3` consensus gate, `--draft-model`/`EAGLE3`, `short_oob>4`, GPU Top-64 (`2.56 KB` D2H), KV-only MTP, Hybrid `SWA-K8V8 + Global-K8V4`, FWHT 4-bit KV, `ivg` ring |
| **[`hybrid-vram-ddr5-nvme-and-windows-wddm.md`](techniques/hybrid-vram-ddr5-nvme-and-windows-wddm.md)** | **16–48 GB + RAM/NVMe** | 3-tier & 4-tier MoE tiering, zero-event mapped doorbells (`__threadfence_system()`), expert-boundary slabs, DDR5 prefetch-vs-PCIe contention gate, `Second-Sight` 16 MiB pinned NVMe cache, interleaved `2x` dense layer DMA |
| **[`looped-transformers-loopcd-and-cvec.md`](techniques/looped-transformers-loopcd-and-cvec.md)** | **All GPUs** | Fixed-depth (`Inkling`) vs variable-depth (`Looped Flash-Next T=2/3/4`, 64–96 eff. layers), `LoopCD omega=0.15`, multi-pass LoRA hooks, and runtime abliteration control vectors (`--cvec-mode` / `--cvec-dir`) |
| **[`multimodal-vision-and-zero-idle-vram.md`](techniques/multimodal-vision-and-zero-idle-vram.md)** | **All GPUs** | All 5 zero-idle-VRAM GPU Vision designs: lazy BF16 ViT + phase-union scratch + `ImageEmbedCache`, `VLEND`/`VRECLAIM`, Tensor-Core SigLIP2 + `vcache` regrowth + M-RoPE `pos.delta` CUDA-graph preservation |
| **[`serving-grammar-tool-safety-and-telemetry.md`](techniques/serving-grammar-tool-safety-and-telemetry.md)** | **All GPUs & OSes** | `<tool_call>` penalty exemption, DRY, bounded DoS-safe `json_schema -> GBNF`, `--preserve-thinking`, `Hy4OutputParser` fix, SSRF DNS-pinned guard, `TCP_NODELAY` SSE, `/tokenize` & `/detokenize`, Go TUI + 7-view Monitor |
| **[`blackwell-sm120a-pdl-and-zero-spill.md`](techniques/blackwell-sm120a-pdl-and-zero-spill.md)** | **Hopper / Blackwell** | `120a-real` block-scaled MMA, `LOCAL:0` zero-spill hygiene, CUDA Graph PDL rewriter + `TF1` `__restrict__`/`__ldg` coherency fix, DSMEM clusters, `L2::evict_first`, `99 KB` smem cap |
| **[`zen5-9950x3d-vcache-and-avx512.md`](techniques/zen5-9950x3d-vcache-and-avx512.md)** | **x86 & ARM CPUs** | Asymmetric CCD0 (`96 MiB` V-Cache) Windows pinning, isolated `/arch:AVX512` VBMI/BITALG/VNNI (`0.115 ms/exp`) + AVX2/AVX-VNNI/NEON auto-dispatch, wait-free pools (`seq_cst`), 1-socket vs dual-Xeon traps |

---

## Methodology, Guardrails & Sanitized Templates

- **[`METHODOLOGY.md`](METHODOLOGY.md)** — Verification gates (`LOCAL:0`, KL/unit-test parity, A/B discipline) and the complete **"Do Not Re-Try" / Bisected Regression Ledger** (saves hours of re-testing dead ends on RTX 5090 + 9950X3D).
- **[`profiles/profiles.template.json`](profiles/profiles.template.json)** — All 44 tuned profile definitions with machine-local paths replaced by `<MODELS_DIR>`, `<STRATA_DATA_DIR>`, `<CACHE_DIR>`, and `<WORK_DIR>`.
- **[`charts/`](charts/)** — 11 dark-theme benchmark & quality charts (`all-engines-overview.png`, `before-after-speedups.png`, `hybrid-tier-breakdown.png`, `q35-qfn-scaling.png`, `maya-1socket-ab.png`, plus the original `progression.png`, `drafters.png`, `kv-quality.png`, `context-scaling.png`, `kv_256k_chart.png`, `tradeoff_chart.png`).

---

## Attribution & License Note

All source excerpts in `engines/*/src/` cite their original upstream project, file path, and base commit SHA. This repository publishes **focused optimization snippets, configuration templates, and engineering playbooks**—not full redistributions of upstream inference engines. Please respect the respective licenses of each upstream project when integrating snippets.
