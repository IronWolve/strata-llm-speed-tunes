# `strata-llm-speed-tunes`

This is a collection of LLM engine tunes I've collected from multiple LLM engines for my own use.

I used Gemini to implement the tunes on a modified Strata engine for myself.

Ask AI to implement them on whatever engine you use.

I recommend https://github.com/Niko1221/Strata


---

<img src="charts/tunes-hero-progression.png" alt="Strata-Port Continuous Speed Tuning Progression — Stock Baselines to Dec 5 Wave 3 Across 6 CUDA Engines" width="940" />

Cross-engine performance tuning playbooks, extracted CUDA/AVX-512/Win32 source code, zero-rebuild flag recipes, and coding-agent porting briefs for running dense, looped, and massive MoE LLMs (`26B` to `321B` / `242 GiB`) fast on consumer and workstation hardware — **applicable across NVIDIA Ampere/Ada/Hopper/Blackwell, AMD ROCm/HIP, x86 AVX2/AVX-512 & ARM CPUs, and both Windows & Linux** (with primary benchmark receipts measured on a single **RTX 5090 32 GiB + Ryzen 9 9950X3D + 64 GiB DDR5 + NVMe** workstation).

> **Why This Repo Exists:** Covers all **6 tuned CUDA 13.5 `sm_120a` engines (`36` verified live-measured profiles `#1–#36`, commit `de5ea33`, `0` unmeasured, `0` register spills `LOCAL:0`)** plus cross-engine harvests from **`Niko1221/Strata`**, **`zellige-ai/basinkv`**, **`jasontitus/loopedqwen`**, **`jesdga95/basalt`**, **`Maxrio9/project-maya`**, **`ashhart/TensorFold`**, **`RustingStrata`**, **`kindlingai/tessera`**, **`iamwavecut/ninfer-all`**, **`ik_llama.cpp`**, **`Noir-Lime/Strata`**, **`Strata-DS`**, **`atlas-ingine`**, **`hy4-flash-exlr8-gr8`**, **`FreeToken`**, and **`ggml-org/llama.cpp`**. Because custom multi-engine builds diverge too far for clean upstream PRs, every verified tune is organized across **three layers**:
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
| **RAM / Storage** | `64 GiB` DDR5 (`63.68 GiB` usable; up to `35.8–42.2 GiB` pinned expert slabs) + Gen5 NVMe SSD |
| **Toolchain** | Windows 11 + **CUDA 13.5 (`V13.5.37`)** (`-arch=sm_120a`) + MSVC 2022 (`14.44`, `/arch:AVX2` host + isolated `/arch:AVX512` expert TUs) |
| **Spill Gate** | **`0` spilling kernels (`LOCAL:0`)** verified via `cuobjdump --dump-resource-usage` across all **6 compiled CUDA engines** (`strata-q4-lite.exe`, `strata-inkling.exe`, `strata.exe`, `maya-hy4f.exe`, `strata-maya.exe`, `strata-basalt.exe`) |

---

## Continuous Stock → Wave 3 Progression Across All 6 CUDA Engines (`36` Profiles)

<img src="charts/continuous-speed-timeline.png" alt="Continuous Stock-to-Latest Speed Progression Across All 6 Tuned CUDA Engines" width="900" />

| Engine Folder | Binary (`#` Profiles) | Target Models & Quantization | Context / KV | Speculative Path | Stock / Init → Tuned Results (`2026-12-05`, `de5ea33`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **[`engines/q4-lite/`](engines/q4-lite/)** | `strata-q4-lite.exe` (`#28–#35`) | **Qwen4-35B-A3B NVFP4** (`40L`, `10,240` all-GPU experts + FP8 PLE) & **Looped `T=3`** (`72` eff. L, `delta_rms_match`) | **256K / 512K / 1M** **BasinKV Rotated `INT8`** (`128K–256K` VRAM + DDR5) | Causal block-input `DFlash 2` (`106K` subset head, warp-ballot, `DF_PLE=1`) | **1M (`#32/#33`):** `397.1` (`Q4_0`) → **`755.2 tok/s`** (**`1.90×`**, `82.4%` acc, **ALL-TIME PEAK!**; `#33`+V `751.1`) · **512K (`#30/#31`):** `350.6` (`K8V4`) → **`720.2–754.5 tok/s`** (**`2.05×–2.15×`**) · **256K (`#28`):** `402.5 →` **`730.7 tok/s`** (`17.02K` W4A4 pf **`2.60×`**) · **Looped `T=3` (`#34/#35`):** **`419.4 / 435.6+V tok/s`** (`72L`, `81.2%` acc, `+18.3 pp` LCB v6) |
| **[`engines/inkling/`](engines/inkling/)** | `strata-inkling.exe` (`#1–#6`) | **Inkling-2-Mini** 26.4B-A5.4B (`SQ-20` SF4/MX8, `3×` looped core = `48` visits) + BF16 ViT *(see Basalt `#7` for Unbound v3.1)* | **256K** (`FP8`/`K8V8`), **512K** (`--kv-last-loop`), **1M** (`Hybrid K8V4`) | 5L `SWA-2048` `DFlash 2` (`40.3 MiB` flat KV, `72.4%` acc) / `DSpark` | **Short / Math (`#1`):** `215.0 → 644.9` (**`3.00×`**) / **`714.6 tok/s`** med math (**`3.32×`**, `717.1` pk) · **256K:** `51.0 →` **`420.3 tok/s`** (**`8.25×`**) · **BF16 Dense (`#5`):** **`415.4 tok/s`** (`65.4%` acc, `8,952 MiB` free) · **`14.06K / 24.3K`** pf · **`99.98%`** 220K KV reuse |
| **[`engines/basalt/`](engines/basalt/)** | `strata-basalt.exe` (`#7`, `#10`, `#23–#27`) | **`Qwen3.8-27B QUASAR NVFP4`** (`#10`), **`Inkling Unbound v3.1 DF2`** (`#7`), **`Inkling Cyber v2 NVFP4`** (`#26–#27`), **`DeepSeek-V4.1-Flash`** (`#23–#25` Uncens. `UD-IQ2_XXS` & `242G` `IQ1_M`) | **256K `INT8`** (`#10` `8.92 GiB`), **256K/1M** `FP8`/`NVFP4` VMM, **128K** MLA | Embedded **`DFlash 2`** (`#7` `spec=12`, `#10` `spec=8`) / **`DSpark`** (`#1432`) + **`Suffix-3`** | **NEW `#10` QUASAR 27B:** **`368.1` comb / `470.3 tok/s` ans** (`91.1%` acc, **`7.09×`** vs stock `51.9`, `2.5–3.3×` vs GGUF Q6_K, `11.2 GiB` free, KLD `0.0259`) · **UPGRADED `#7` Unbound v3.1:** **`456.1` comb / `640.3 tok/s` ans** (`95.1%` acc, `-30.7 pp` loops) · **Cyber v2 (`#26/#27`):** **`468.5`** math / **`21.7–22.1K`** pf (`+51%` via `take_room`) · **DS41:** `22.0 →` **`50.6`** `IQ1_M` thk (**`2.30×`**) / `35.7` `#24` IQ2 |
| **[`engines/qfn/`](engines/qfn/)** | `strata.exe` (`#8–#9`, `#15–#16`, `#36`) | **Qwen3.8 Gyro-S v3** (`TQ1_0`, best text+vision), **Swift** (`IQ3_S-85G`), **Looped Gyro-S `T=2`** (`64L`, `v3-uncal` + `GDN_TC`/`DMA_BATCH`) | **256K** streamed `INT8` (32K GPU win) | TC `DFlash 2` / **`xupremix` `DFlash2-looped-v3-uncal`** / `MTP-4` | **Gyro-S v3 (`#8`):** `270.4 →` **`322.1 tok/s`** (`3.81×` 1.7K pf via `STREAM_MIN=64`) · **UPGRADED Looped `T=2` (`#36`):** `66.2` (`IQ3_S`) → `146.8` (`v3-univ`) → **`161.9 tok/s`** (**`2.45×`**, **`81.2%` acc**, `+10.3%` & `+6.3 pp` vs `v3-univ`, `100%` hit!) · Swift `107–138 tok/s` |
| **[`engines/q35-dense/`](engines/q35-dense/)** | `strata.exe` (`#11–#14`) & Basalt (`#10`) | **Qwen3.8-27B Dense** GGUF (`#11–#14` `Q6_K` / `UD-Q6_K_XL`, `64L`) + **NEW `#10` QUASAR NVFP4 Basalt** (`256K INT8 KV`) | **256K** all-VRAM `FP4` (GGUF) / **`INT8`** (`#10` Basalt) | Sampled `MTP-4` (`98K` shortlist) / **`DFlash 2`** (`#10`) | **NEW `#10` QUASAR NVFP4:** **`368.1` comb / `470.3` ans** (**`7.09×`** vs stock `51.9`) · **GGUF All-VRAM (`#11`):** `51.9 → 119.2 → 146.5` code / **`169.6`** short (**`3.27×`**, `Q36_CHUNK=1024` `2×` pf) · **59/64 DMA (`#14`):** `26.3 →` **`99.4 tok/s`** (**`3.78×`**) |
| **[`engines/hy4-flash/`](engines/hy4-flash/)** | `maya-hy4f.exe` (`#17–#18`) / `strata-hy4.exe` | **Hy4-Flash** Uncensored `220B IQ2_XXS` (`#17–#18`) & `119B SQ-64` (4-tier, `0` SSD) + ViT | **256K / 128K** elastic `Q8` MLA (`-753 MiB` `ivg` ring) | Embedded `Q3_K` MTP / `DFly2` Tree-8 + `Splash` Suffix | **Uncens. 220B (`#17`):** **`88.4 tok/s`** peak think · **`64.8`** code · **`63.3`** math (`86.7%` VRAM hit, Dec 5 IEEE math fix + 12-bit DSA + single-read `hc_mixes`) · **SQ-64 119B:** `54.0 →` **`75.3 tok/s`** pk (**`1.39×`**) · `2,378` 5.1K pf (`+23.2%`) |
| **[`engines/maya/`](engines/maya/)** | `strata-maya.exe` (`#19–#22`) | **GLM-5.3-Flash** Abliterated `Maya-M` (`#19–#22`, 45L ablate) & `Maya-S24` (`321B-A18B`, 3-tier) + `VLEND` ViT | **128K** all-GPU `INT8` NoPE-MLA (`1.05 GiB`) + 34L KDA | `DFlash 2` (`v3` 3-seg graphs + 16C `WIN_CPU_MERGE` + **`#1545`** coop fix) | **`Maya-S24` DF2:** `7.5 → 34.8 → 42.6 →` **`44.7–48.9` med / `49.5 pk`** (**`6.60×`**) · `1,939` 10.7K pf · **`Maya-M` (`#22`):** **`35.0`** math (`97.0%` acc) / `33.0` code (Dec 5 A/B: `Anbeeld` `33.0` `80.9%` > `peasantsmith` `31.9` `80.5%` — kept `Anbeeld`) |

---

## Qwen4 NVFP4, BasinKV Rotated INT8 & All-Engine Visual Receipts

<img src="charts/qwen4-basinkv-looped-progression.png" alt="Qwen4-35B-A3B NVFP4 Waves, BasinKV Rotated INT8 Discovery and Recurrent-Depth Looping" width="880" />

<img src="charts/all-engines-overview.png" alt="All 6 Tuned CUDA Engines Throughput and Memory Tier Placement on RTX 5090 + 9950X3D" width="880" />

<img src="charts/before-after-speedups.png" alt="Stock vs Tuned Speedup Receipts Across All 6 CUDA Engines" width="880" />

<img src="charts/phase4-gains.png" alt="Phase 4-5 to Dec 3-5 Wave 2-3 Cross-Engine Speedup Jumps and Cold Prefill" width="880" />

```text
Engine / Model                           Stock / Init -> Tuned (tok/s)    Gain
Qwen4-35B NVFP4 1M (#32/#33, BasinKV)    397.1 (Q4_0) -> 755.2 (751.1+V)  1.90x (82.4% acc, PEAK!)
Qwen4-35B NVFP4 512K (#30/#31, BasinKV)  350.6 (K8V4) -> 720.2 / 754.5+V  2.05x-2.15x (+13.4 pp acc)
Qwen4-35B NVFP4 256K (#28, W4A4 pf)      402.5 / 6.5K -> 730.7 / 17.02K   1.82x dec / 2.60x pf
Looped Qwen4 T=3 72L (#34/#35+V)         (New Dec 5)  -> 419.4 / 435.6+V  +18.3 pp LCB v6 (81.2%acc)
Inkling-2-Mini 26B (#1 Short / Math*)    215.0        -> 644.9 / 714.6*   3.00x / 3.32x* (#5 BF16 415)
Inkling-2-Mini 26B (#1 256K Deep)         51.0        -> 420.3 (476 pk)   8.25x
Inkling Unbound v3.1 DF2 (#7 Basalt)     (Upgraded)   -> 456.1 / 640 ans  95.1% ans acc (-30.7pp loop)
Inkling Cyber v2 NVFP4 (#26 / #27 1M)    394 / 14.3K  -> 468.5 / 22.14K   1.19x dec / +51% 1M pf
Qwen3.8-27B QUASAR NVFP4 (#10 Basalt)     51.9 (GGUF) -> 368.1 / 470 ans  7.09x comb (9.06x ans, 256K!)
Qwen3.8-27B GGUF (#11 VRAM / #14 DMA)    51.9 / 26.3  -> 169.6 / 99.4     3.27x / 3.78x
Qwen3.8 Gyro-S v3 TQ1_0 (#8)             270.4        -> 322.1 (3.15K pf) 3.81x short prefill
Looped QFN T=2 64L (#36 v3-uncal+GDN)     66.2 (IQ3S) -> 161.9 (81.2%acc) 2.45x (+10.3% vs v3-univ)
Hy4-Flash (SQ64 119B / #17 Uncens 220B)   54.0        -> 75.3 / 88.4 pk   1.39x (+23.2% 5.1K pf)
GLM-5.3 Maya 321B (S24 DF2 / #22 M)        7.5        -> 44.7-49.5 / 35.0 6.60x peak (Anbeeld > ps)
DeepSeek-V4.1 242G (IQ1_M / #24 IQ2)      22.0        -> 50.6 / 35.7      2.30x (+130%, CCD+MMQ)
```

---

## Cross-Engine Technique Playbooks (`techniques/`, 10 Guides)

Roughly **80% of the wins in this repository are hardware-agnostic** (applicable to any 8–96 GB GPU, CPU, and OS), while the rest document targeted Blackwell (`sm_120a`), Zen 5 (`AVX-512`), and Windows 10/11 internals:

| Playbook | Scope | Highlights |
| :--- | :---: | :--- |
| **[`gpu-portability-beyond-blackwell.md`](techniques/gpu-portability-beyond-blackwell.md)** | **All GPUs & OSes** | Transfer map across Ampere/Ada/Hopper/Blackwell/RDNA3/ARM64/AVX2/AVX-512 + sizing rules for 16–96 GB GPUs & PCIe Gen4/Gen5 |
| **[`rustingstrata-clean-room-ports.md`](techniques/rustingstrata-clean-room-ports.md)** | **All GPUs & OSes** | Clean-room MIT ports (`P1–P8`) + 8 anti-steals |
| **[`windows-os-acls-privileges-and-loader.md`](techniques/windows-os-acls-privileges-and-loader.md)** | **All Windows Hosts** | NTFS model/cache **ACLs (`icacls`)**, Defender exclusions, **`SeLockMemoryPrivilege` + 2 MiB Large Pages**, `MmSystemCacheWs` (`B1`), post-load Working-Set trim (`12–33 MiB`), NVML `MemV2` + DXGI budget, `TdrDelay`, `DRIVE_REMOTE` SMB guard |
| **[`speculative-decoding-and-kv-quantization.md`](techniques/speculative-decoding-and-kv-quantization.md)** | **All GPUs** | **BasinKV Rotated `INT8` vs V4 trap (`755.2 tok/s` @ 1M / `754.5` @ 512K)**, **QUASAR NVFP4 + DFlash2 (`#10` `470` ans)**, **Unbound v3.1 DF2 (`#7` `640` ans)**, Qwen4 causal block-input `DFlash 2` + 106K subset + warp-ballot + `DF_PLE=1`, Basalt `#1432` lossless `drawn_drafts`, Pure-SWA `DFlash 2`, `DFly2` Tree-8 + `Splash`, GPU Top-64, Hybrid `SWA-K8V8 + Global-K8V4` |
| **[`hybrid-vram-ddr5-nvme-and-windows-wddm.md`](techniques/hybrid-vram-ddr5-nvme-and-windows-wddm.md)** | **16–48 GB + RAM/NVMe** | 3-tier & 4-tier MoE tiering, Basalt `#1469` unconditional WDDM `nvml_free`, `cuMemSetAccess` 20× retry, `-1.25 GiB` DS41 scratch aliasing, `#1356` direct RAM-tier NVMe reads, `STRATA_KV_PREFETCH=1`, lock-free/spin PLE IOCP, zero-event mapped doorbells, `Second-Sight` |
| **[`looped-transformers-loopcd-and-cvec.md`](techniques/looped-transformers-loopcd-and-cvec.md)** | **All GPUs** | **Looped Qwen4 `T=3` (`72L`, `delta_rms_match`, `419.4 / 435.6+V tok/s`, `+18.3 pp` LCB v6)**, **Looped QFN `T=2` (`#36`, `64L`, `xupremix looped-v3-uncal` + `GDN_TC`/`DMA_BATCH`, `161.9 tok/s`, `81.2%` acc)**, `alesha-pro PR #4` GDN vheads LoRA fix, `LoopCD omega=0.15`, runtime `cvec` steering |
| **[`multimodal-vision-and-zero-idle-vram.md`](techniques/multimodal-vision-and-zero-idle-vram.md)** | **All GPUs** | Zero-idle-VRAM GPU Vision across all 6 engines: lazy BF16 ViT + `ImageEmbedCache`, `VLEND`/`VRECLAIM`, Tensor-Core SigLIP2 + `vcache` regrowth + M-RoPE `pos.delta`, Qwen4 `951 MiB` on-demand `SafeVision` (`754.5` @ 512K+V / `751.1` @ 1M+V / `435.6` @ Looped+V) |
| **[`serving-grammar-tool-safety-and-telemetry.md`](techniques/serving-grammar-tool-safety-and-telemetry.md)** | **All GPUs & OSes** | Live `POST /settings {"reasoning_effort": "off"}` → `none`, stray `<tool_call>` inner-opener rescan, Qwen4 `StormDetector`/`#8215`/`#8073`/`#7546`, UTF-8 Windows streams & UTF-16 surrogate safety, `<tool_call>` penalty exemption, DoS-safe GBNF, `TCP_NODELAY` SSE, 36-profile Go TUI + 7-view Monitor |
| **[`blackwell-sm120a-pdl-and-zero-spill.md`](techniques/blackwell-sm120a-pdl-and-zero-spill.md)** | **Hopper / Blackwell** | `120a-real` block-scaled MMA, `LOCAL:0` zero-spill, native `STRATA_LFUSE=1`, `RPW=1/2`, `PER=8` `redux.sync` router, 12-bit shared-histogram DSA/QSA top-k, `#1455` `2.09×` TC indexer, `#1545` cooperative-launch deadlock fix, `ik_llama #3102` MMQ, `FreeToken #967` single-read `hc_mixes`, Inkling pigeonhole tile bound, PDL `TF1` coherency |
| **[`zen5-9950x3d-vcache-and-avx512.md`](techniques/zen5-9950x3d-vcache-and-avx512.md)** | **x86 & ARM CPUs** | Asymmetric CCD0 (`96 MiB` V-Cache) Windows pinning, **Basalt `27dc0beb` Win `SetThreadGroupAffinity` fix**, Strata `#7930` AVX PLE dequant fix, isolated `/arch:AVX512` VBMI/BITALG/VNNI (`0.115 ms/exp`), wait-free pools (`seq_cst`), 1-socket vs dual-Xeon traps |

---

## Methodology, Guardrails & Sanitized Templates

- **[`METHODOLOGY.md`](METHODOLOGY.md)** — Verification gates (`LOCAL:0`, KL/unit-test parity, A/B discipline) and the complete **"Do Not Re-Try" / Bisected Regression Ledger** (including BasinKV Qwen4 V4 coding collapse, `SAGE-REXL3-4.65bpw` mixed-per-expert-`K` rejection, `#22` Anbeeld vs peasantsmith A/B, `--no-prefill-borrow` + `--prefill auto` trap, `--rope-scaling yarn` trap, `#1545` cooperative-launch deadlock, and architectural tradeoffs vs standalone `Qwen4-Basalt-NVFP4` / `loopedqwen` / `BasinKV+llama.cpp`).
- **[`profiles/profiles.template.json`](profiles/profiles.template.json)** — All **36 verified live-measured tuned profiles (`#1–#36`, `de5ea33`, `0` unmeasured)** with machine-local paths replaced by `<MODELS_DIR>`, `<STRATA_DATA_DIR>`, `<CACHE_DIR>`, and `<WORK_DIR>`.
- **[`profiles/amd-vulkan-suffix/`](profiles/amd-vulkan-suffix/README.md)** — Community Radeon 8060S (Ryzen AI Max+ 395 / Mesa RADV Vulkan) confirmed-suffix drafting benchmark (`Laguna-S 2.1 Q5 + DFlash`, `56.2 → 100.2 tok/s` copy, `53.2 → 76.2 tok/s` one-line edit) by `@Mainkill1` ([PR #1](https://github.com/IronWolve/strata-llm-speed-tunes/pull/1)), with stdlib `replay.py` fixtures and side-by-side RTX 5090 CUDA `sm_120a` replication (`959–999 tok/s` copy/repeat, `805.5 tok/s` 7.1K long-edit).
- **[`charts/`](charts/)** — **15 dark-theme charts**: 3 new continuous progression showcases (`tunes-hero-progression.png`, `continuous-speed-timeline.png`, `qwen4-basinkv-looped-progression.png`), 6 updated multi-engine charts (`all-engines-overview.png`, `before-after-speedups.png`, `phase4-gains.png`, `hybrid-tier-breakdown.png`, `q35-qfn-scaling.png`, `maya-1socket-ab.png`), plus 6 legacy deep-dive charts (`progression.png`, `drafters.png`, `kv-quality.png`, `context-scaling.png`, `kv_256k_chart.png`, `tradeoff_chart.png`).

---

## Attribution & License Note

All source excerpts in `engines/*/src/` cite their original upstream project, file path, and base commit SHA. This repository publishes **focused optimization snippets, configuration templates, and engineering playbooks**—not full redistributions of upstream inference engines. Please respect the respective licenses of each upstream project when integrating snippets.
