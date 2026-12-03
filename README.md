# `strata-llm-speed-tunes`

This is a collection of LLM engine tunes I've collected from multiple LLM engines for my own use.

I used Gemini to implement the tunes on a modified Strata engine for myself.

Ask AI to implement them on whatever engine you use.

I recommend https://github.com/Niko1221/Strata


---

Cross-engine performance tuning playbooks, extracted CUDA/AVX-512/Win32 source code, zero-rebuild flag recipes, and coding-agent porting briefs for running dense, looped, and massive MoE LLMs (`26B` to `321B` / `242 GiB`) fast on consumer and workstation hardware — **applicable across NVIDIA Ampere/Ada/Hopper/Blackwell, AMD ROCm/HIP, x86 AVX2/AVX-512 & ARM CPUs, and both Windows & Linux** (with primary benchmark receipts measured on a single **RTX 5090 32 GiB + Ryzen 9 9950X3D + 64 GiB DDR5 + NVMe** workstation).

> **Why This Repo Exists:** Covers all **6 tuned inference engines (46 profiles)** plus clean-room algorithmic/systems ports from **`RustingStrata v1.3.6` (Rust GGUF engine)**, **`Basalt v0.6.2+` (10 open PRs)**, **`TensorFold` (`#2638–#6038`)**, **`atlas-ingine`**, **`hy4-flash-exlr8-gr8`**, **`Strata-DS`**, and **`tandem.cpp`**. Because custom multi-engine conversions diverge too far for clean upstream PRs, every verified tune is organized here across **three layers**:
> 1. **Zero-Rebuild How-Tos (`HOWTO.md` + `profiles/`)** — exact CLI flags, env vars, OS ACL/privilege setup, and VRAM/RAM sizing rules.
> 2. **Extracted Source & Kernels (`src/`, 17 verbatim files)** — self-contained, annotated CUDA / C++ / AVX-512 / Win32 code ready to inspect or adapt.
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
| **Spill Gate** | **`0` spilling kernels (`LOCAL:0`)** verified via `cuobjdump --dump-resource-usage` across all **`10,804`** compiled CUDA kernels (5 engines) |

---

## Master Engine & Speed Matrix (`46` Profiles)

| Engine Folder | Target Models & Quantization | Context / KV | Speculative Path | Measured RTX 5090 + 9950X3D Results (`2026-12-02`) |
| :--- | :--- | :--- | :--- | :--- |
| **[`engines/inkling/`](engines/inkling/)** | **Inkling-2-Mini** 26.4B-A5.4B (`SQ-20` SF4/MX8, 3× looped core = 48 visits) + BF16 ViT | **256K** (`FP8`/`K8V8`), **512K** (`--kv-last-loop`), **1M** (`Hybrid K8V4` all-VRAM) | 5L `SWA-2048` `DFlash 2` (`40.3 MiB` flat KV, `72.4%` acc) / `DSpark` | **`714.6 tok/s`** med (**`716.1–717.1`** pk) high-effort math (`+7.2%` vs P3) · **`477.1 tok/s`** SPSC coding · **`644.9 tok/s`** short (**`3.00×`**) · **`420.3 tok/s`** @ 256K (**`8.25×`**) · **`14.06K / 24.3K tok/s`** prefill (`+10.3%`) · **`99.98%`** 220K KV reuse |
| **[`engines/qfn/`](engines/qfn/)** | **Signal-2 Gyro-S** (`TQ1_0`), **ISTA** (`IQ3_S`), **Swift** (`IQ3_S`), **Looped Flash-Next** `T=2/3/4 LoopCD` | **256K** streamed (`INT8`/`K8V4`/`Q4_0`/`FP16`, 32K–64K GPU win) | TC `DFlash 2` (`K=6..8`) / `MTP-4` | **`270–300+ tok/s`** Signal-2 (`8.1K tok/s` 261K prefill) · **`143.4 tok/s`** ISTA `IQ3_S` · **`58.5–66.2 tok/s`** Looped `T=2` · **`48.6`** code / **`51.7 tok/s`** math Looped `T=4` (96 eff. L, `99.1%` VRAM hit, `1,151` 5.2K pf via `#7142` arena) |
| **[`engines/q35-dense/`](engines/q35-dense/)** | **Qwen3.8-27B** & **DaisyRose-27B** (`Q6_K` / `UD-Q6_K_XL`, 64L Dense) + elastic ViT | **256K** all-VRAM `FP4` (`nvfp4`) | Sampled `MTP-4` (`98K` shortlist + 2.56 KB GPU Top-64) | **`169.6 tok/s`** short · **`146.5 tok/s`** sampled coding · **`140.3 tok/s`** canonical math (`Q18` `+3.7%` samp+pen, `Q23` `+7.0%` PP) · **`119.2 tok/s`** @ 256K · **`99.4 tok/s`** 59/64 NVML auto-DMA |
| **[`engines/hy4-flash/`](engines/hy4-flash/)** | **Hy4-Flash** 119B-A6.6B (`SQ-64` 63.1 GB, 384 experts, 4-tier hybrid) + SigLIP2 ViT | **128K** elastic `Q8` MLA (`0.24→1.94 GB`, `-753 MiB` `ivg` ring) | `DFly2` Tree-8 + `Splash` 128K Suffix Automaton | **`75.3 tok/s`** pk / **`71.0 tok/s`** (`38.3 ms/it`, `-4.5%`/step) math · **`59.1–74.4 tok/s`** coding (`35.7 ms/it`, `181 ms` Turn-2 `99.7%` reuse, `0` SSD) · **`2,378 tok/s`** 5.1K pf (`+23.2%` `H05`) · **`52.9 tok/s`** GPU vision |
| **[`engines/maya/`](engines/maya/)** | **GLM-5.3-Flash Maya-S24** 321B-A18B (`94.7 GB`, 3-tier VRAM + DDR5 + NVMe) + `VLEND` ViT | **128K** all-GPU `INT8` NoPE-MLA (`1.05 GiB`) + 34L KDA | `DFlash 2` (`v3` 3-seg graphs + 16C `WIN_CPU_MERGE` + `MAY07`) / 1-tok KDA graphs | **`44.7–48.9`** med / **`49.5 tok/s`** pk warmed coding (**`6.60×`** vs pre-V01) · **`41.6–42.2 tok/s`** `T=1.0` think (`96.5%` acc) · **`47.2 tok/s`** Short24 (`+25.2%` `MAY07`) · **`1,939 tok/s`** 10.7K pf (`+6.1%`) · **`12.9–13.3 tok/s`** exact |
| **[`engines/basalt/`](engines/basalt/)** | **DeepSeek-V4.1-Flash** (`242.1 GiB` `UD-IQ1_M`) & **Inkling Cyber v2** (`16.5 GiB` `NVFP4`, `#45–#46`) | **128K** `FP8/E2M1` (`920 B/tok`) · **256K / 1M** Hybrid `FP8`/`NVFP4` VMM | Embedded `DSpark` (`B=8`) + consensus `Suffix-3` | **Inkling Cyber (`#45/#46`):** **`468.5 tok/s`** math (`+6.0%` `A02` 32× sampler) · **`442.5–445.0`** 1M code · **`21.7–22.1K tok/s`** pf (`+51%`, `9–11.7 s` load) · **DS41 242G (`#38`):** **`50.6 tok/s`** `T=1.0` think (**`+130%`** vs pre-tune!) · **`28.9–33.2`** code (`2.24 s` TTFT, `+6.1%` `B04` pf) |

<img src="charts/all-engines-overview.png" alt="All 6 Tuned Engines Throughput and Memory Tier Placement on RTX 5090 + 9950X3D" width="860" />

<img src="charts/before-after-speedups.png" alt="Before vs After Optimization Speedup Receipts Across All 5 CUDA Engines" width="860" />

<img src="charts/phase4-gains.png" alt="Phase 4 to Phase 5 and Post-Audit Cross-Engine Optimization Gains" width="860" />

```text
Engine / Model                       Before -> After (tok/s)      Gain
Inkling-2-Mini 26B (High-Eff Math)   666.7  -> 714.6 med (717 pk) +7.2% (14.06K pf +10.3%)
Inkling-2-Mini 26B (Short / 256K)    215/51 -> 644.9 / 420.3      3.00x / 8.25x
Inkling Cyber v2 (#45 / #46 1M)      442/14K-> 468.5 / 21.7–22.1K +6.0% (A02) / +51% pf / 5x load
Signal-2 Gyro-S TQ1_0 (256K)           —    -> 270.4 / 292.2 Q4   99.0% VRAM hit
Looped Flash-Next T=4 96L (#43)      44.4   ->  48.6 code / 51.7  +9.5% (#7142 arena, 99.1% hit)
Qwen3.8-27B Dense (256K Code / DMA)  52/26  -> 146.5 / 99.4       2.82x / 3.78x (140.3 math, Q18/Q23)
Hy4-Flash 119B (SQ-64, 0 SSD)        54.0   ->  75.3 pk / 71.0    +39% (35.7/38.3ms/it, H05 +23% pf)
GLM-5.3 Maya 321B (#36 DFlash2)       7.5   ->  44.7 med / 49.5pk 6.60x (+16% pk vs P4, 47.2 MAY07)
DeepSeek-V4.1 242G (#38 Fast)        22.0   ->  50.6 thk / 28.9+  +130% thk (+46% vs P4, 2.24s TTFT)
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
- **[`profiles/profiles.template.json`](profiles/profiles.template.json)** — All 46 tuned profile definitions with machine-local paths replaced by `<MODELS_DIR>`, `<STRATA_DATA_DIR>`, `<CACHE_DIR>`, and `<WORK_DIR>`.
- **[`charts/`](charts/)** — 12 dark-theme benchmark & quality charts (`all-engines-overview.png`, `before-after-speedups.png`, `phase4-gains.png`, `hybrid-tier-breakdown.png`, `q35-qfn-scaling.png`, `maya-1socket-ab.png`, plus `progression.png`, `drafters.png`, `kv-quality.png`, `context-scaling.png`, `kv_256k_chart.png`, `tradeoff_chart.png`).

---

## Attribution & License Note

All source excerpts in `engines/*/src/` cite their original upstream project, file path, and base commit SHA. This repository publishes **focused optimization snippets, configuration templates, and engineering playbooks**—not full redistributions of upstream inference engines. Please respect the respective licenses of each upstream project when integrating snippets.
