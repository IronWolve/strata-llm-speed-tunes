# `strata-llm-speed-tunes`

This is a collection of LLM engine tunes I've collected from multiple LLM engines for my own use.

I used Gemini to implement the tunes on a modified Strata engine for myself.

Ask AI to implement them on whatever engine you use.

I recommend https://github.com/Niko1221/Strata


---

### Live 1.0× Real-Time 8-Agent Parallel Coding Demo (`#22` Qwen4-35B-A3B NVFP4 Basalt on Single RTX 5090)


https://github.com/user-attachments/assets/8bcc56fb-ed4c-459c-955d-70035714c171


*[Direct video: [media/bench-2k.mp4](media/bench-2k.mp4) (`2.3 MB`, H.264/AAC, `1.0×` real-time capture — 8 simultaneous coding agents streaming on `q4-lite-nvfp4-basalt-256k`)]*

---

<img src="charts/tunes-hero-progression.png" alt="Strata-Port Continuous Speed Tuning Progression — Stock Baselines to Dec 6 Waves 1–4 Across 6 CUDA Engines" width="940" />

Cross-engine performance tuning playbooks, extracted CUDA/AVX-512/Win32 source code, zero-rebuild flag recipes, and coding-agent porting briefs for running dense, looped, and massive MoE LLMs (`26B` to `321B` / `242 GiB`) fast on consumer and workstation hardware — **applicable across NVIDIA Ampere/Ada/Hopper/Blackwell, AMD ROCm/HIP, x86 AVX2/AVX-512 & ARM CPUs, and both Windows & Linux** (with primary benchmark receipts measured on a single **RTX 5090 32 GiB + Ryzen 9 9950X3D + 64 GiB DDR5 + NVMe** workstation).

> **Why This Repo Exists:** Covers all **6 tuned CUDA 13.5 `sm_120a` engines (`25` consolidated Vision-ready live-measured profiles `#1–#25`, `18,391` kernels audited, `0` register spills `LOCAL:0`, `0` live PDL races)** plus cross-engine harvests from **`Niko1221/Strata`**, **`zellige-ai/basinkv`**, **`jasontitus/loopedqwen`**, **`jesdga95/basalt`**, **`MiaAI-Lab/Qwen4-35B-RTX-PRO-6000`**, **`chenwainuo/qwen4_fast`**, **`eelbaz/sylph`**, **`Maxrio9/project-maya`**, **`ashhart/TensorFold`**, **`RustingStrata`**, **`kindlingai/tessera`**, **`iamwavecut/ninfer-all`**, **`ik_llama.cpp`**, **`Noir-Lime/Strata`**, **`Strata-DS`**, **`atlas-ingine`**, **`hy4-flash-exlr8-gr8`**, **`FreeToken`**, **`tandem.cpp`**, and **`ggml-org/llama.cpp`**. Because custom multi-engine builds diverge too far for clean upstream PRs, every verified tune is organized across **three layers**:
> 1. **Zero-Rebuild How-Tos (`HOWTO.md` + `profiles/`)** — exact CLI flags, env vars, OS ACL/privilege setup, and VRAM/RAM sizing rules.
> 2. **Extracted Source & Kernels (`src/`, 26 verbatim/annotated files)** — self-contained, annotated CUDA / C++ / AVX-512 / Win32 code ready to inspect or adapt.
> 3. **Coding-Agent Porting Briefs (`AGENT-BRIEF.md`)** — copy-paste specifications you can hand to an AI coding agent to apply any optimization cleanly onto a diverged fork.

---

## Reference Hardware & Toolchain

| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5090 — `32,607 MiB` GDDR7 @ `1,792 GB/s`, Blackwell `sm_120a`, 170 SMs, `96 MiB` L2, Gen 5 Tensor Cores |
| **Interconnect** | PCIe Gen5 x16 (`~63 GB/s` theoretical, `32.7–57.8 GB/s` sustained zero-copy H2D streaming) |
| **CPU** | AMD Ryzen 9 9950X3D — 16C / 32T Zen 5 (**CCD0: 8C + `96 MiB` 3D V-Cache**, **CCD1: 8C + `32 MiB` L3**, native 512-bit AVX-512F/BW/VL/VBMI/BITALG/VNNI) |
| **RAM / Storage** | `64 GiB` DDR5 (`63.68 GiB` usable; up to `35.8–42.2 GiB` pinned expert slabs) + Gen5 NVMe SSD |
| **Toolchain** | Windows 11 + **CUDA 13.5 (`V13.5.37`)** (`-arch=sm_120a`) + MSVC 2022 (`14.44`, `/arch:AVX2` host + isolated `/arch:AVX512` expert TUs) |
| **Spill & PDL Gate** | **`0` spilling kernels (`LOCAL:0`)** across `18,391` kernels (`cuobjdump --dump-resource-usage`) + **`0` live pre-`ACQBULK` PDL loads** across all **6 compiled CUDA engines** (`strata-basalt.exe`, `strata-q4-lite.exe`, `strata.exe`, `strata-inkling.exe`, `strata-maya.exe`, `maya-hy4f.exe`) |

---

## Dec 6–8 Phase 6–9 Verified Old → New Speedups (Zero Regressions)

### Decode Throughput (tok/s)

| Profile & Workload | Engine | Old (tok/s) | New (tok/s) | % Increase | Key Optimization & Verification |
| :--- | :---: | --: | --: | --: | :--- |
| **`#22` Qwen4-35B NVFP4 256K** (`tg struct` / `conv` / `prose`) | `strata-basalt` | `1,080.5` / `444.8` / `410.6` | **`1,228.2`** / **`510.3`** / **`469.7`** | **`+13.7%`** / **`+14.7%`** / **`+14.4%`** | Phase 7–9 `DFlash2` graphs + `LD256` PDL + **P9 certified `hi6` screened W8A8 head (`-11.8%` head ms, `+3.18%` isolated struct) + `SuffixStreak` (`+2.95%` ABBA `1,194.0`, `94.7%` acc)** |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`462,244`-tok live decode) | `strata-basalt` | `403.4` | **`529.1`** *(`586.0` @ 98.6K)* | **`+31.2%`** | Phase 8–9 8-CTA 1M QSA top-k (`4.0×` `q+q-idx`) + **P9 `hi6` screened W8A8 head (`+7.3%` over P8 `493.0`, `+12.7%` @ 98.6K, `100%` 462K dual-needle+sum recall, `9,074 MiB` free!)** |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`tg struct` / `conv` / `prose`) | `strata-basalt` | `1,079.3` / `501.3` / `386.9` | **`1,209.9`** / **`559.5`** / **`439.9`** | **`+12.1%`** / **`+11.6%`** / **`+13.7%`** | Phase 7–9 `DFlash2` graphs + `row_base(r)` + **P9 matched `+2.28%` struct / `+1.50%` conv / `+0.86%` prose** (`100%` bit-exact across 5 HTTP modes!) |
| **`#25` Qwen4-35B Looped `T=3` 1M `nvfp4_rk`** (`72L` / `462K` live) | `strata-basalt` | `212.2` *(`#21` spill)* | **`667.3`** *(`310–324` @ 462K)* | **`+214.5%`** | NEW `#25` Zero-LoRA Looped `T=3` + 1M all-VRAM `nvfp4_rk` + P9 `hi6` vhead (`17.2K` pp128K, `14.2K` pp512K, `100%` 462K recall, `8,823 MiB` free!) |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`JsonCopy` JSON file write) | `strata-basalt` | `656.1` *(wall `607.6`)* | **`1,066.6`** *(wall `940.4`)* | **`+62.6%`** *(wall **`+54.8%`**)* | Phase 7 lazy `JsonCopy` shadow suffix proposer (`BASALT_SUFFIX_SHADOW=1` vs `0`, `1,238` tok, `100%` exact SHA match) |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`DiffMirror` unified diff edit) | `strata-basalt` | `873.7` *(wall `530.2`)* | **`1,126.7`** *(wall `953.8`)* | **`+29.0%`** *(wall **`+79.9%`**)* | Phase 7–8 lazy `DiffMirror` shadow + P8 DF2/LD256 (`1,314` tok, `1.38s`, `100%` exact SHA `7060f62fa4785b2c`) |
| **`#23` Qwen4-35B Looped T=3 72L** (`tg struct` / `conv` / `prose`) | `strata-basalt` | `656.4` / `307.3` / `236.4` | **`691.4`** / **`325.2`** / **`265.4`** | **`+5.3%`** / **`+5.8%`** / **`+12.3%`** | Phase 7 `DFlash2` CUDA graphs on Zero-LoRA Looped `T=3` (`+58.5%` weighted / `+38.4%` math & `-4.7 GiB` VRAM vs `#19`) |
| **`#24` Qwen4-35B `nvfp4_rk`** (post-50K vs INT8) | `strata-basalt` | `854.2` | **`951.5`** *(`927.1` @ 1M)* | **`+11.4%`** | Rot-K/Q + unrot-V NVFP4 KV (`100.0%` FP16 `562/562`, `1,048,576` cells ALL-VRAM, `8,990 MiB` free) |
| **`#21` Qwen4-35B Strata Loop T=3 1M** (3-prompt) | `strata-q4-lite` | `212.2` | **`299.1`** *(`419.2` math)* | **`+41.0%`** | Reserve `3072 → 2048` restores `10,240/10,240` GPU experts + zero-doorbell graph |
| **`#9` Qwen3.8-27B QUASAR Basalt** (live conv / greedy / struct) | `strata-basalt` | `247.2` / `232.9` / `788.4` | **`286.6`** / **`256.1`** / **`801.6`** | **`+15.9%`** / **`+10.0%`** / **`+1.7%`** | `RecTreeMode` GDN template fix (`STACK: 192 → 0 B`, `LDL: 297 → 153`) |
| **`#16` Qwen4-35B Strata 256K** (3-prompt ABBA) | `strata-q4-lite` | `514.2` | **`533.9`** *(`782.3` math)* | **`+3.8%`** | Full 10-kernel DF2 PDL chain + pre-verdict DF2 KV overlap (`100%` bit-exact) |
| **`#14` GLM-5.3-Flash 321B Maya-M** (live math) | `strata-maya` | `35.0` | **`36.2`** | **`+3.4%`** | `B2` Win11 `SubmitRetry` (`94.6%` DF2 acc, `LOCAL:0`) |

### Long-Context Prompt Prefill Throughput (tok/s — NOT Decode)

| Profile & Prompt Depth | Engine | Old Prefill (tok/s) | New Prefill (tok/s) | % Increase | Key Optimization & Verification |
| :--- | :---: | --: | --: | --: | :--- |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`pp16K` / `pp64K` / `pp128K`) | `strata-basalt` | `22,444` / `23,179` / `22,836` | **`32,444`** / **`33,867`** / **`33,210`** | **`+44.6%`** / **`+46.1%`** / **`+45.4%`** | Phase 7 `KvFmt::Fp4` `qsa_prompt_union` + `mxf8f6f4` `2×` FP8 HC MMA + `RopeDekker32` (`REG:21`) + rescale skip |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`pp256K` / `pp512K` / `pp768K`) | `strata-basalt` | `21,910` / `19,084` / *N/A* | **`31,746`** / **`28,070`** / **`24,971`** | **`+44.9%`** / **`+47.1%`** / **`799K` in `32s`** | Phase 7 2-level 2M `qsa_topk_part` + `<=48 MiB` L2 compact `sel_stride` + `block_scores_fp8_kernel` (`+6.7%` vs BF16 @ 512K); **`100%` `462,244`-tok dual-needle recall (`28.7K` pp, `16.6s`)!** |
| **`#15` DeepSeek-V4.1-Flash** (`pp65536` / `pp32768` prefill) | `strata-basalt` | `1,270` / `1,006` | **`1,900`** *(pk `2,019`)* / **`1,419`** *(pk `1,463`)* | **`+49.6%`** *(pk **`+59.0%`**)* / **`+41.1%`** *(pk **`+45.4%`**)* | Wave 3A `BASALT_LAYER_MAJOR=1`: streams 20L Compressor SSD weights once across 3 chunks (`0` extra VRAM, `100%` 23.8K dual-needle recall) |
| **`#16` Qwen4-35B Strata 110K Prefill** (`SELECT_F16`) | `strata-q4-lite` | `15,187` | **`16,017`** *(`-378 ms`)* | **`+5.5%`** | `STRATA_SELECT_F16=1` 3-term FP16 TC QSA scorer (`4/4` monotonic ABBA, `100%` needle) |
| **`#22` Qwen4-35B Basalt 256K** (`pp16K` / `pp128K`) | `strata-basalt` | `33,219` / `31,196` | **`33,553`** / **`31,913`** | **`+1.0%`** / **`+2.3%`** | Phase 7 `mxf8f6f4` `2×` FP8 HC MMA + `RopeDekker32` + unchanged-max rescale skip |

---

## Continuous Stock → Dec 8 Phase 9 Progression Across All 6 CUDA Engines (`25` Profiles)

<img src="charts/continuous-speed-timeline.png" alt="Continuous Stock-to-Latest Speed Progression Across All 6 Tuned CUDA Engines" width="900" />

| Engine Folder | Binary (`#` Profiles) | Target Models & Quantization | Context / KV | Speculative Path | Stock / Init → Tuned Results (`2026-12-08`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **[`engines/basalt/`](engines/basalt/)** | `strata-basalt.exe` (`#4–#6`, `#9`, `#15`, `#22–#25`) | **`Qwen4-35B-A3B NVFP4`** (`#22` 256K, **`#23` Looped `T=3`**, **`#24` 1M `nvfp4_rk`**, **`#25` Looped `T=3` 1M**), **`Qwen3.8-27B QUASAR`** (`#9`), **`Inkling Unbound v3.1`** (`#4`), **`Cyber v2`** (`#5–#6`), **`DeepSeek-V4.1`** (`#15`) | **256K `INT8`** (`#22/#23/#9`), **1M ALL-VRAM `nvfp4_rk`** (`#24–#25`), **256K/1M** `FP8`/`NVFP4` VMM (`#4–#6`), **128K** MLA (`#15`) | Zero-patch CUDA-graphed **`DFlash 2`** + **`DiffMirror`/`JsonCopy`** + **`SuffixStreak`** + **DS41 Top-256 DSpark Shortlist** | **Qwen4 `#22`:** **`1,228.2` struct / `510.3` conv / `469.7` prose / P9 `hi6` vhead `+3.18%` struct & `SuffixStreak` `94.7%` acc** · **1M `#24 nvfp4_rk`:** **`1,209.9` struct / `586.0` @ 98.6K / `529.1` @ 462K (`+31.2%`!, `100%` recall!) / `33.9K` pp64K / `28.1K` pp512K / `25.0K` pp768K** · **Loop `T=3` `#23/#25`:** **`691.4` 256K / `667.3` 1M (`310–324` @ 462K)** · **QUASAR 27B `#9`:** **`801.6` struct (`15.4×`!)** · **DS41 `#15`:** **`2,019` pp64K (`+59%`) + P9-01 Top-256 shortlist** |
| **[`engines/q4-lite/`](engines/q4-lite/)** | `strata-q4-lite.exe` (`#16–#21`) | **Qwen4-35B-A3B NVFP4** (`40L`, `10,240` all-GPU experts + FP8 PLE) & **Looped `T=3`** (`72` eff. L, `delta_rms_match`), all elastic GPU Vision | **256K / 512K / 1M** **BasinKV Rotated `INT8`** (`64K–256K` VRAM + DDR5) | Causal block-input `DFlash 2` (full PDL + pre-verdict KV overlap, `106K` subset head, `DF_PLE=1`) | **256K+V (`#16`):** `402.5 →` **`782.3` math / `533.9` ABBA (`+3.8%` bit-exact)** · **`16,017` 110K pf (`+5.5%` `SELECT_F16`)** · **1M (`#18`) / 512K (`#17`):** `751.1–755.2` (`2.15×`) · **Loop `T=3` (`#19/#21`):** `305.8` (`435.6` math) / **`#21` 1M `212.2 → 299.1` (`+41.0%`, 0 spill)** |
| **[`engines/inkling/`](engines/inkling/)** | `strata-inkling.exe` (`#1–#3`) | **Inkling-2-Mini** 26.4B-A5.4B (`SQ-20` SF4/MX8, `3×` looped core = `48` visits) + BF16 ViT *(see Basalt `#4` for Unbound v3.1)* | **256K** (`FP8`), **512K** (`--kv-last-loop`), **1M** (`Hybrid K8V4`) | 5L `SWA-2048` `DFlash 2` (`40.3 MiB` flat KV, `72.4%` acc) | **Short / Math (`#1`):** `215.0 → 644.9` (**`3.00×`**) / **`714.6 tok/s`** med math (**`3.32×`**, `717.1` pk) · **256K:** `51.0 →` **`420.3 tok/s`** (**`8.25×`**) · **`14.06K / 24.3K`** pf · **`99.98%`** 220K KV reuse |
| **[`engines/qfn/`](engines/qfn/)** | `strata.exe` (`#7–#8`, `#12`) | **Qwen3.8 Gyro-S v3 Vision** (`#7`, `TQ1_0`), **Looped Gyro-S `T=2`** (`#8`, `64L`, `v3-uncal` + `GDN_TC`/`DMA_BATCH`), **Swift Heretic Vision** (`#12`, `IQ3_S-85G`) | **256K** streamed `INT8` (32K GPU win) + **`STRATA_SELECT_F16=1`** | Full-PDL TC `DFlash 2` / **`xupremix` `DFlash2-looped-v3-uncal`** / `MTP-4` | **Gyro-S v3+V (`#7`):** `270.4 →` **`299.4–322.1 tok/s`** (rebuilt w/ DF2 PDL + pre-KV + `B2` + `SELECT_F16`, 0 file reads) · **Looped `T=2` (`#8`):** `66.2 →` **`161.9 tok/s`** (**`2.45×`**, `81.2%` acc, `100%` hit!) · Swift+V (`#12`) `107–138 tok/s` |
| **[`engines/q35-dense/`](engines/q35-dense/)** | `strata.exe` (`#10–#11`) & Basalt (`#9`) | **Qwen3.8-27B Dense** GGUF (`#10` Turbo-Brilliance `Q6_K`, `#11` Whitehat `UD-Q6_K_XL`, `64L`) + **`#9` QUASAR NVFP4 Basalt** (`256K INT8 KV`) | **256K** all-VRAM `FP4` (GGUF) / **`INT8`** (`#9` Basalt) | Sampled `MTP-4` (`98K` shortlist) / **`DFlash 2 (16)+Sfx5`** (`#9`) | **QUASAR NVFP4 (`#9`):** **`801.6` struct (`15.4×`!) / `708.6` code / `286.6` live conv (`+15.9%` RecTree) / `959–999` copy** · **GGUF All-VRAM (`#10`):** `51.9 → 146.5` code / **`169.6`** short (**`3.27×`**) · **59/64 DMA:** `26.3 →` **`99.4 tok/s`** (**`3.78×`**) |
| **[`engines/hy4-flash/`](engines/hy4-flash/)** | `maya-hy4f.exe` (`#13`) / `strata-hy4.exe` | **Hy4-Flash** Uncensored `220B IQ2_XXS` Vision (`#13`) & `119B SQ-64` (4-tier, `0` SSD) | **256K / 128K** elastic `Q8` MLA (`-753 MiB` `ivg` ring) | Embedded `Q3_K` MTP / `DFly2` Tree-8 + `Splash` Suffix | **Uncens. 220B+V (`#13`):** **`88.4 tok/s`** peak think · **`60.8–64.8`** text/code (Dec 6 `B2` Win11 `SubmitRetry`, bit-exact `LOCAL:0`) · **`52.4`** Vision · **SQ-64 119B:** `54.0 →` **`75.3 tok/s`** pk (**`1.39×`**) |
| **[`engines/maya/`](engines/maya/)** | `strata-maya.exe` (`#14`) | **GLM-5.3-Flash** Abliterated `Maya-M` DFlash2 Vision (`#14`, 45L ablate, `VLEND/VRECLAIM` ViT) & `Maya-S24` (`321B-A18B`, 3-tier) | **128K** all-GPU `INT8` NoPE-MLA (`1.05 GiB`) + 34L KDA | `DFlash 2` (`v3` 3-seg graphs + 16C `WIN_CPU_MERGE` + **`#1545`** coop fix) | **`Maya-S24` DF2:** `7.5 →` **`44.7–48.9` med / `49.5 pk`** (**`6.60×`**) · **`Maya-M` DF2+V (`#14`):** `35.0 →` **`36.2` math (`+3.4%`, `94.6%` DF2 acc, `B2` Win11 I/O)** / **`26.9`** `VLEND` Vision (`0` idle VRAM) |

---

## Qwen4 1,000+ tok/s, 1M All-VRAM `nvfp4_rk`, Looped `T=3` & All-Engine Visual Receipts

<img src="charts/qwen4-basinkv-looped-progression.png" alt="Qwen4-35B-A3B NVFP4 1,000+ tok/s Basalt, 1M All-VRAM nvfp4_rk and Looped T=3 Progression" width="880" />

<img src="charts/all-engines-overview.png" alt="All 6 Tuned CUDA Engines Throughput and Memory Tier Placement on RTX 5090 + 9950X3D" width="880" />

<img src="charts/before-after-speedups.png" alt="Stock vs Tuned Speedup Receipts Across All 6 CUDA Engines" width="880" />

<img src="charts/phase4-gains.png" alt="Dec 6 Wave 1–4 Cross-Engine Speedup Jumps and Long-Context Prefill" width="880" />

```text
Engine / Model                               Stock / Init -> Tuned (tok/s)      Gain
Qwen4-35B Basalt 256K+V (#22, P7–9)          402.5 / 31.2K -> 1,228.2 / 33.6K   3.05x dec (P9 hi6 vhead +3.18%, 94.7% acc) / 31.9K @ 128K
Qwen4-35B Basalt 1M nvfp4_rk (#24, P7–9)     397.1 / 19.1K -> 1,209.9 / 28.1K   3.05x dec / +31.2% 462K dec (529 t/s!) / +47.1% pp512K
Qwen4-35B Basalt 1M Shadows (Diff / JSON)    873.7 / 656.1 -> 1,133.1 / 1,066.6 +29.7% DiffMirror / +62.6% JsonCopy (100% exact)
Qwen4-35B Basalt Loop T=3 72L (#23/#25)      212.2 / 435.6 ->   691.4 / 667.3   3.26x 256K / 3.14x 1M nvfp4_rk (310–324 @ 462K!)
Qwen4-35B Strata 256K+V (#16, 110K F16 pf)   402.5 / 15.2K -> 782.3 / 16.02K    1.94x dec (+3.8% ABBA) / +5.5% 110K pf
Qwen4-35B Strata Loop T=3 1M (#21)           212.2 (spill) -> 299.1 (419 math)  +41.0% (reserve 3072->2048, 0 spill)
Qwen3.8-27B QUASAR NVFP4 (#9 RecTreeMode)     51.9 / 247.2 -> 801.6 / 286.6     15.4x struct / +15.9% live conv
Inkling-2-Mini 26B (#1 Short / 256K Deep)    215.0 /  51.0 -> 717.1 / 420.3     3.34x math / 8.25x @ 256K
Inkling Unbound v3.1 DF2 (#4 + B1 PDL fix)   438.0         -> 456.1 / 640 ans   95.1% ans acc (-30.7pp loops, 0 PDL race)
Qwen3.8 Gyro-S v3 (#7) / Looped T=2 (#8)     270.4 /  66.2 -> 322.1 / 161.9     3.81x pf + SELECT_F16 / 2.45x Loop T=2
Hy4-Flash (SQ64 119B / #13 Uncens 220B)       54.0 /  61.1 ->  75.3 / 88.4 pk   1.39x SQ64 / B2 Win11 I/O bit-exact
GLM-5.3 Maya 321B (S24 DF2 / #14 Maya-M)       7.5 /  35.0 ->  49.5 / 36.2      6.60x peak / +3.4% #14 (94.6% DF2 acc)
DeepSeek-V4.1-Flash (#15 Dec / pp64K pf)      20.3 / 1,270 ->  35.7–50.6 / 2,019 pf  2.30x dec / +59.0% pp64K prefill (0 VRAM!)
```

---

## Cross-Engine Technique Playbooks (`techniques/`, 10 Guides)

Roughly **80% of the wins in this repository are hardware-agnostic** (applicable to any 8–96 GB GPU, CPU, and OS), while the rest document targeted Blackwell (`sm_120a`), Zen 5 (`AVX-512`), and Windows 10/11 internals:

| Playbook | Scope | Highlights |
| :--- | :---: | :--- |
| **[`gpu-portability-beyond-blackwell.md`](techniques/gpu-portability-beyond-blackwell.md)** | **All GPUs & OSes** | Transfer map across Ampere/Ada/Hopper/Blackwell/RDNA3/ARM64/AVX2/AVX-512 + sizing rules for 16–96 GB GPUs & PCIe Gen4/Gen5 |
| **[`rustingstrata-clean-room-ports.md`](techniques/rustingstrata-clean-room-ports.md)** | **All GPUs & OSes** | Clean-room MIT ports (`P1–P8`) + 8 anti-steals |
| **[`windows-os-acls-privileges-and-loader.md`](techniques/windows-os-acls-privileges-and-loader.md)** | **All Windows Hosts** | NTFS model/cache **ACLs (`icacls`)**, Defender exclusions, **`SeLockMemoryPrivilege` + 2 MiB Large Pages**, `MmSystemCacheWs` (`B1`), post-load Working-Set trim (`12–33 MiB`), `FILE_FLAG_NO_BUFFERING` `SubmitRetry` (`B2`), Win11 WDDM `ar_handoff` deadlock fix & hardware capability probe (`K10`) |
| **[`speculative-decoding-and-kv-quantization.md`](techniques/speculative-decoding-and-kv-quantization.md)** | **All GPUs** | **`nvfp4_rk` Rot-K / Unrot-V 1M all-VRAM KV (`100.0%` FP16 match, `+11.4%` @ 50K vs INT8!)**, **BasinKV Rotated `INT8`**, **QUASAR NVFP4 + DFlash2 (`#9` `801.6` struct)**, **Full 10-kernel DF2 PDL + pre-verdict KV overlap**, `STRATA_SELECT_F16=1` (`+5.5%` 110K pf), Basalt `#1432` lossless `drawn_drafts`, Pure-SWA `DFlash 2` |
| **[`hybrid-vram-ddr5-nvme-and-windows-wddm.md`](techniques/hybrid-vram-ddr5-nvme-and-windows-wddm.md)** | **16–48 GB + RAM/NVMe** | **Wave 3A DeepSeek-V4.1 Layer-Major Multi-Chunk Prefill (`+45.4%` pp32K / `+59.0%` pp64K, `0` extra VRAM!)**, 3-tier & 4-tier MoE tiering, Basalt `#1469` unconditional WDDM `nvml_free`, `cuMemSetAccess` 20× retry, `-1.25 GiB` DS41 scratch aliasing, `STRATA_KV_PREFETCH=1`, lock-free/spin PLE IOCP |
| **[`looped-transformers-loopcd-and-cvec.md`](techniques/looped-transformers-loopcd-and-cvec.md)** | **All GPUs** | **NEW Basalt `#23` Zero-LoRA Looped Qwen4 `T=3` (`657.7` struct / `602.9` math, `+38.4%` & `-4.7 GiB` VRAM vs `#19`)**, Strata `#19/#21` (`435.6` / `299.1` 1M), **Looped QFN `T=2` (`#8`, `161.9 tok/s`, `81.2%` acc)**, `delta_rms_match`, `LoopCD`, runtime `cvec` steering |
| **[`multimodal-vision-and-zero-idle-vram.md`](techniques/multimodal-vision-and-zero-idle-vram.md)** | **All GPUs** | Zero-idle-VRAM GPU Vision across all 6 engines: lazy BF16 ViT + `ImageEmbedCache`, `VLEND`/`VRECLAIM`, Tensor-Core SigLIP2 + `vcache` regrowth + M-RoPE `pos.delta`, Qwen4 on-demand `SafeVision` & Basalt dynamic ViT |
| **[`serving-grammar-tool-safety-and-telemetry.md`](techniques/serving-grammar-tool-safety-and-telemetry.md)** | **All GPUs & OSes** | Live `POST /settings {"reasoning_effort": "off"}` → `none`, stray `<tool_call>` inner-opener rescan, Qwen4 `StormDetector`, UTF-8 Windows streams & UTF-16 surrogate safety, `<tool_call>` penalty exemption, DoS-safe GBNF, `TCP_NODELAY` SSE, 25-profile Go TUI + 7-view Monitor |
| **[`blackwell-sm120a-pdl-and-zero-spill.md`](techniques/blackwell-sm120a-pdl-and-zero-spill.md)** | **Hopper / Blackwell** | `120a-real` block-scaled MMA, `LOCAL:0` zero-spill (`18,391` kernels), **SASS `check_pdl_order.py` audit & live `head_step_kernel` PDL race fix (`B1`)**, `RecTreeMode` GDN spill fix (`STACK: 192→0 B`), `STRATA_SELECT_F16=1`, native `STRATA_LFUSE=1`, `RPW=1/2`, `PER=8` `redux.sync` router, 12-bit shared-histogram DSA/QSA top-k |
| **[`zen5-9950x3d-vcache-and-avx512.md`](techniques/zen5-9950x3d-vcache-and-avx512.md)** | **x86 & ARM CPUs** | Asymmetric CCD0 (`96 MiB` V-Cache) Windows pinning, **Basalt `27dc0beb` Win `SetThreadGroupAffinity` fix**, Strata `#7930` AVX PLE dequant fix, isolated `/arch:AVX512` VBMI/BITALG/VNNI (`0.115 ms/exp`), wait-free pools (`seq_cst`), 1-socket vs dual-Xeon traps |

---

## Methodology, Guardrails & Sanitized Templates

- **[`METHODOLOGY.md`](METHODOLOGY.md)** — Verification gates (`LOCAL:0`, SASS PDL order check, FP16/KL parity, mirrored ABBA discipline) and the complete **"Do Not Re-Try" / Bisected Regression Ledger** (including Phase 6–9 rejections `G6-09..G9-03`: L2 persisting window `-0.6..-2.7%`, `STRATA_NVFP4_LDS_NT8=1` `-4.2%`, rotated-V Qwen4 `13.0%` FP16 collapse vs `nvfp4_rk` `100.0%`, `STRATA_VHEAD_BITPLANE=1` `-15.0%`, `int4_g32`/`hi5` survivor collapse on `top_k=20` vs `hi6` `G9-01`, `ld_evf_u4` vs `__ldcs` `G9-02`, and full-window `SuffixStreak` `G9-03`).
- **[`profiles/profiles.template.json`](profiles/profiles.template.json)** — All **25 consolidated Vision-ready live-measured tuned profiles (`#1–#25`, incl. `#22` 256K Basalt, `#23` Looped T=3 256K, `#24` 1M All-VRAM `nvfp4_rk`, `#25` Looped T=3 1M `nvfp4_rk`)** with machine-local paths replaced by `<MODELS_DIR>`, `<STRATA_DATA_DIR>`, `<CACHE_DIR>`, and `<WORK_DIR>`.
- **[`profiles/amd-vulkan-suffix/`](profiles/amd-vulkan-suffix/README.md)** — Community Radeon 8060S (Ryzen AI Max+ 395 / Mesa RADV Vulkan) confirmed-suffix drafting benchmark (`Laguna-S 2.1 Q5 + DFlash`, `56.2 → 100.2 tok/s` copy, `53.2 → 76.2 tok/s` one-line edit) by `@Mainkill1` ([PR #1](https://github.com/IronWolve/strata-llm-speed-tunes/pull/1)), with stdlib `replay.py` fixtures and side-by-side RTX 5090 CUDA `sm_120a` replication (`959–999 tok/s` copy/repeat, `805.5 tok/s` 7.1K long-edit).
- **[`charts/`](charts/)** — **15 dark-theme charts**: 3 updated Dec 8 continuous progression showcases (`tunes-hero-progression.png`, `continuous-speed-timeline.png`, `qwen4-basinkv-looped-progression.png`), 6 updated multi-engine charts (`all-engines-overview.png`, `before-after-speedups.png`, `phase4-gains.png`, `hybrid-tier-breakdown.png`, `q35-qfn-scaling.png`, `maya-1socket-ab.png`), plus 6 legacy deep-dive charts.

---

## Attribution & License Note

All source excerpts in `engines/*/src/` cite their original upstream project, file path, and base commit SHA. This repository publishes **focused optimization snippets, configuration templates, and engineering playbooks**—not full redistributions of upstream inference engines. Please respect the respective licenses of each upstream project when integrating snippets.
