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

<img src="charts/tunes-hero-progression.png" alt="Strata-Port Continuous Speed Tuning Progression — Stock Baselines to Dec 24 Phase 22 Waves 8–10 & Engram L1 V3 Across 8 CUDA Engines" width="940" />

Cross-engine performance tuning playbooks, extracted CUDA/AVX-512/Win32 source code, zero-rebuild flag recipes, and coding-agent porting briefs for running dense, looped, and massive MoE LLMs (`26B` to `321B` / `241 GiB`) fast on consumer and workstation hardware — **applicable across NVIDIA Ampere/Ada/Hopper/Blackwell, AMD ROCm/HIP, x86 AVX2/AVX-512 & ARM CPUs, and both Windows & Linux** (with primary benchmark receipts measured on a single **RTX 5090 32 GiB + Ryzen 9 9950X3D + 64 GiB DDR5 + NVMe** workstation).

> **Why This Repo Exists:** Covers all **8 tuned CUDA 13.5 `sm_120a` engines (`11,142` active-engine / `27,756` total main kernels audited, `0` register spills `LOCAL:0`, `0` live PDL races, full CUDA 13.5 cuBLAS `6854729` + `ptxas 13.x` safety audit, expanded to `12` unified Uncensored+Vision profiles `#1–#12`, build `3424f11`)** — highlighted by **Phase 22 (Waves 8–10 + Clean-Room DeepSeek Engram L1 V3 Grafts `#9–#12` + `0-ULP` Engram Runtime Overhaul + `#6` Q8_0 PLE RAM Mode)**: (1) **unified Basalt `v0.11.0+` (`run\strata-basalt.exe`, `a246729e9925`, `basalt-v10-repo@c16a873f9`, `4,975` kernels `LOCAL:0`)** serving `#4`–`#12` with Waves 8A–10A (`pr-4329` +8 VRAM experts/layer on `#8`, `pr-4193` + 5× `pr-4203`, `pr-4323` bitonic sampler, `e7e642bb1` 0..512K single graph, `pr-4370` BF16 router +140 MiB VRAM on `#4`, `DiffMirror` v2, Win11 WDDM `sm_copy` bypass), **clean-room RTX 5090 Qwen4-35B Engram L1 V3 (`#11/#12`, `48 MiB` adapter, `0` extra donor GB, `-0.1900 NLL`, `876×` selectivity)**, **`0-ULP` Engram runtime overhaul** (`sm_copy` 512 KiB, 8-thread BPE/L1-RMSNorm, `QD=1024`, 4-tile async prefill ring, `32M`/`64M` lazy row cache -> **`+84%` to `+166%` prefill**, `#9` **`1,857` struct record**, `#11` **`973` conv / `610` prose** beating base `#5`!), and **`#6` Q8_0 PLE `--ple-io ram`** (`+79.1%` pp16K to `40,973`, `1,607` struct); (2) **`#1` Inkling-2-Mini (`strata-inkling.exe`, `868f293147f8`, `643` kernels `LOCAL:0`)** with Waves 8B–10B (`#11087` Win11 WDDM VMM+graph freeze fix, `#11211`, `128/128` `serve_patches` incl. `#11052` `_TagsPlan`, `#11177`, `#11220`, `#11216`); (3) **`#3` GLM-5.3-Flash Maya (`strata-maya.exe`, `43e66b97e60a`, `3,452` kernels `LOCAL:0`)** with Waves 8C–10C (`pr-2072` zero-VRAM `pdsa` +350 MiB VRAM experts, `pr-2154`, `_CallCloser` `#11505`, `sm_copy` bypass, full `0..128K` graphed DSA `DsaStepPos` -> **`+59.5%` live code `8.4→13.4 t/s`**); and (4) **`#2` Hy4-Flash (`maya-hy4f.exe`, `d05ca54996db`, `2,072` kernels `LOCAL:0`)** with Waves 8C–10C (`#1252` AVX-512 4→16-tok `dot_rows_nt`, `#2024` affine `DraftPolicy`, 4 MiB `SuffixDrafter`, `3657d454` locus guard, safe `MEM_LARGE_PAGES` guard -> boot `64.7s→49.6s`, live code `52.1 t/s`) — plus cross-engine harvests from **`Niko1221/Strata`**, **`alesha-pro/Strata`**, **`zellige-ai/basinkv`**, **`jasontitus/loopedqwen`**, **`jesdga95/basalt`**, **`MiaAI-Lab/Qwen4-35B-RTX-PRO-6000`**, **`chenwainuo/qwen4_fast`**, **`eelbaz/sylph`**, **`Maxrio9/project-maya`**, **`ashhart/TensorFold`**, **`RustingStrata`**, **`kindlingai/tessera`**, **`iamwavecut/ninfer-all`**, **`ik_llama.cpp`**, **`exllamav3`**, **`vLLM-Moet`**, **`Noir-Lime/Strata`**, **`Strata-DS`**, **`atlas-ingine`**, **`hy4-flash-exlr8-gr8`**, **`FreeToken`**, **`tandem.cpp`**, and **`ggml-org/llama.cpp`**. Because custom multi-engine builds diverge too far for clean upstream PRs, every verified tune is organized across **three layers**:
> 1. **Zero-Rebuild How-Tos (`HOWTO.md` + `profiles/`)** — exact CLI flags, env vars, load-time PEFT `--lora` & `--engram-graft` recipes, OS ACL/privilege setup, and VRAM/RAM sizing rules.
> 2. **Extracted Source & Kernels (`src/`, 30+ verbatim/annotated files)** — self-contained, annotated CUDA / C++ / AVX-512 / Win32 code ready to inspect or adapt.
> 3. **Coding-Agent Porting Briefs (`AGENT-BRIEF.md`)** — copy-paste specifications you can hand to an AI coding agent to apply any optimization cleanly onto a diverged fork.

---

## Reference Hardware & Toolchain

| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5090 — `32,607 MiB` GDDR7 @ `1,792 GB/s`, Blackwell `sm_120a`, 170 SMs, `96 MiB` L2, Gen 5 Tensor Cores |
| **Interconnect** | PCIe Gen5 x16 (`~63 GB/s` theoretical, `32.7–57.8 GB/s` sustained zero-copy H2D streaming) |
| **CPU** | AMD Ryzen 9 9950X3D — 16C / 32T Zen 5 (**CCD0: 8C + `96 MiB` 3D V-Cache**, **CCD1: 8C + `32 MiB` L3**, native 512-bit AVX-512F/BW/VL/VBMI/BITALG/VNNI, `OMP_NUM_THREADS=12`) |
| **RAM / Storage** | `64 GiB` DDR5 (`63.68 GiB` usable; up to `35.8–42.2 GiB` pinned expert slabs, `20.3 GiB` Q8_0 PLE in RAM, `32M`/`64M` lazy Engram row cache) + Gen5 NVMe SSD |
| **Toolchain** | Windows 11 + **CUDA 13.5 (`V13.5.79`)** (`-arch=sm_120a`) + MSVC 2022 (`14.44`, `/arch:AVX2` host + isolated `/arch:AVX512` expert TUs) |
| **Spill & Safety Gate** | **`0` spilling kernels (`LOCAL:0`)** across **`11,142` active / `27,756` total main CUDA kernels** (`cuobjdump --dump-resource-usage`, build `3424f11`, `12` unified profiles `#1–#12`) + **`0` live pre-`ACQBULK` PDL loads** + **strict `KL = 0.0` / `0-ULP` lossless gate** + Win11 EcoQoS `0x1|0x4` + CUDA 13.5 cuBLAS `6854729` & `ptxas 13.x` safety fixes across all 4 live engines (**`strata-basalt.exe` v0.11.0+ [`4,975`]**, **`strata-maya.exe` [`3,452`]**, **`maya-hy4f.exe` [`2,072`]**, **`strata-inkling.exe` v0.2.40+ [`643`]**) + 4 archived engines (`16,614`) |

---

## Phase 22 Unified 12-Profile Progression Snapshot (Waves 8–10 + Engram L1 V3 `#9–#12` & `0-ULP` Overhaul, `3424f11`)

| # | Unified Profile *(Uncensored + Vision)* | Workload | Prior Baseline *(Pre-W8 / Pre-Overhaul)* | **Phase 22 Now (`3424f11`)** | Verified Gain / Highlight |
|---:|---|---|---:|---:|---|
| **1** | **Inkling-2-Mini** *(SQ-20, 256K)* | 4K / 64K dec · live 256-tok code | `303.2` / `136.5` · `278.6` live | **`599.4`** / **`392.5`** (`pp64K 16.8K`) · **`284–301`** live | **`+97.7%`** 4K / **`+187.5%`** 64K · WDDM `#11087` fix · `128/128` patches |
| **2** | **Hy4-Flash 220B** *(IQ2_XXS, 256K)* | Warm math · live 256-tok code · boot | `63.6` · `48.1` live · `64.7s` | **`80–101`** math · **`51.3–52.1`** live · **`49.6s`** boot | **`+8.3%`** live code · **`-23.3%`** boot · `#1252` AVX-512 16-tok + `3657d454` |
| **3** | **GLM-5.3-Flash 321B** *(Maya-M, 128K)* | Warm math · live 256-tok code | `56.0` · `8.4` live | **`70.8`** math · **`12.5–13.4`** live | **`+59.5%`** live code · `pr-2072` `+350 MiB` VRAM · `0..128K` graphed DSA (`0` invalidations) |
| **4** | **DeepSeek-V4.1-1214** *(IQ2_XXS, 128K)* | Conv · live 256-tok code · drafter | `25.6` · `14.0` live · `1.32 ms` | **`36.6`** conv · **`15.4`** live · **`1.18 ms`** df | **`+10.0%`** live code · **`-10.6%`** drafter (`sm_copy`) · `pr-4370` `+140 MiB` (`56/384` VRAM) |
| **5** | **Swift-Qwen4 35B** *(Heretic, 1M + LoRA)* | `pp16K` · struct · conv · prose | `39.1K` · `1,528` · `838` · `537` | **`40,973`** · **`1,595–1,603`** · **`862–915`** · **`575–590`** | **`+4.9%`** `pp16K` · **`+7.1%`** prose · `DiffMirror` v2 · `#4379` `41.9×` doc TTFT |
| **6** | **Qwen4 Unbound Q8** *(1M Q8 PLE RAM)* | `pp16K` · struct · conv · prose | `22,875` · `1,509` · `581` · `491` *(direct)* | **`40,973`** · **`1,607`** · **`658`** · **`590`** *(`--ple-io ram`)* | **`+79.1%`** `pp16K` · **`+6.5%`** struct (NEW HIGH) · **`+13.3%`** conv · **`+20.2%`** prose (`17s` boot) |
| **7** | **Muse-Glimmer 30B Base** *(NVFP4, 512K)* | `pp16K` · struct · conv · prose | `14,178` · `1,627` · `316` · `223` | **`14,630`** pk · **`1,727`** · **`328`** · **`237`** | **NEW BASE HIGH** (`#4323` bitonic `top_k<=64`, `#4324`, `e7e642bb1` `0..512K` graph, `DiffMirror` v2) |
| **8** | **Mistral-5-Nano 95B Base** *(MXFP4, 256K)* | `pp8K`/`pp32K` · struct · conv · prose | `10,073` · `1,122` · `219` · `254` | **`12,879`** / **`18,551`** · **`1,309`** · **`248`** · **`291`** | **`+27.9%`** `pp8K` · **`+16.7%`** struct · **`+14.6%`** prose · `pr-4329` **`211/512`** VRAM (`+8`/layer) |
| **9** | **Muse-Glimmer + Engram L1 V3** *(512K, `64M`)* | `pp16K` · struct · conv · prose | `6,701` · `1,638` · `262` · `176` | **`11.3K / 14.2K`** · **`1,706 / 1,857`** · **`280 / 323`** · **`183 / 214`** | **`+112.3%`** `pp16K` · **`+13.4%`** struct (**NEW OVERALL RECORD** > base `#7`!) · **`+23.1%`** conv (`3s` boot) |
| **10** | **Mistral-5 + Engram L1 V3** *(256K, `1M`)* | `pp8K` · struct · conv · prose | `6,652` · `1,066` · `222` · `249` | **`8.2K / 12.2K`** · **`1,135 / 1,209`** · **`246 / 233`** · **`249`** | **`+83.7%`** `pp8K` · **`+13.4%`** struct · **`+10.6%`** cold conv · `0` RAM experts displaced |
| **11** | **Swift-Qwen4 + Clean-Room Engram V3** *(1M, `32M`)* | `pp16K` · struct · conv · prose | `19,436` · `1,326` · `785` · `475` | **`18.7K / 38.2K`** · **`1,338 / 1,575`** · **`827 / 973`** · **`455 / 610`** | **`+96.3%`** `pp16K` · **`+23.9%`** conv (`74.4%` acc) & **`+28.5%`** prose (**BOTH BEAT BASE `#5`!**) |
| **12** | **Qwen4 Unbound Q8 + Clean-Room Engram V3** *(1M, `ram`+`32M`)* | `pp16K` · struct · conv · prose | `14,073` · `1,384` · `543` · `422` | **`23.1K / 37.5K`** · **`1,429 / 1,559`** · **`566 / 739`** · **`432 / 574`** | **`+166.3%`** `pp16K` · **`+36.1%`** conv (`56.3%` acc, **BEATS BASE `#6`!**) & **`+36.1%`** prose |

*All Phase 22 upgrades pass strict lossless verification (`KL = 0.0` / `0-ULP` target math, `11,142` active / `27,756` total kernels `LOCAL:0`, `--seed 42` parity, live `17*23 → 391` smoke tests, and 3-way causal Engram controls: `alpha=0.0` `0.0 max Δlogit`, `ShuffledHash` `0/16` diffs, `TrueHash` `16/16` hits).*

---

## Clean-Room DeepSeek Engram L1 V3 Grafts (`#9–#12`) & `0-ULP` Runtime Overhaul

<img src="charts/engram-l1-v3-overhaul.png" alt="Phase 22 Clean-Room Engram L1 V3 (#9–#12), Q8_0 PLE RAM (#6) & 0-ULP Runtime Overhaul" width="940" />

- **Zero Extra Donor GB:** Profiles `#9–#12` read DeepSeek-V4.1's `IQ4_NL` Layer-1 Engram table (`384,006,168` rows × `144 B/row`) directly out of our existing local DeepSeek-V4.1 `.basalt` section `[10]` via `O_DIRECT` — **`0` extra donor GB on disk**.
- **Clean-Room RTX 5090 Qwen4-35B Adapter (`#11/#12`):** No public Qwen4-35B Engram adapter existed; we discovered `layers[1]` post-PLE stream `s3` carries ~10× higher RMS (`0.1089` vs `0.0095–0.0193`), trained a `48.04 MiB` V3 adapter on a single RTX 5090 (`614,400` tokens, 2-phase `tau=0` anti-collapse curriculum, `62.7 MiB` VRAM), and verified **`-0.1900 NLL` at `876×` selectivity** (`tau=0.95, alpha=10.0`, `act_s = 0.0081%`, `0/16` shuffled diffs) transferring across BOTH `Swift-Qwen4 Dual-Cyber v4` (`#11`, `IQ4_NL` PLE) and `Qwen4 Unbound v1.4 Q8` (`#12`, `Q8_0` PLE).
- **`0-ULP` Engram Runtime Overhaul (`strata-basalt.exe a246729e9925`):** Raising `core::sm_upload_mapped` cutoff `256 → 512 KiB` (keeping `T=11..16` DFlash2 verify windows off the Win11 WDDM copy engine), lock-free 8-thread `Tokenizer::encode_with_scratch(..., parse_special=false)` + L1D stack-buffered `IQ4_NL` dequant + FP64 `norm_e` RMSNorm, `PleReader` NVMe `QD=1024` + `kEngramPromptTile=512` 4-slot async prefill ring (zero `cudaStreamSynchronize` drains), and `32M`/`64M` lazy row caches eliminated ~95% of host/I/O overhead — pushing **`#9` to an all-time `1,857 tok/s` struct record** and lifting **`#11` (`973` conv / `610` prose) and `#12` (`739` conv)** past their non-Engram base profiles via **`+5.7` to `+5.9 pp` higher DFlash2 acceptance**!

---

## Dec 6–24 Phases 6–22 Verified Old → New Speedups

### Decode Throughput (tok/s)

| Profile & Workload | Engine | Old (tok/s) | New (tok/s) | % Increase | Key Optimization & Verification |
| :--- | :---: | --: | --: | --: | :--- |
| **`#9` Muse-Glimmer + Engram L1 V3** (`512K`, `64M` cache, **NEW P22 Overhaul**) | `strata-basalt` | `1,638` struct / `262` conv / `176` prose *(pre-overhaul)* | **`1,857` struct** (`1,706` cold) · **`323` conv** · **`214` prose** (`3s` boot) | **`+13.4%` struct** / **`+23.1%` conv** / **`+21.6%` prose** | **Phase 22 (`a246729e9925`, `4,975` kernels `LOCAL:0`):** **NEW OVERALL RECORD** (beats base `#7` `1,727`!) via `sm_copy` 512 KiB + 8T BPE/RMSNorm + `QD=1024` + 4-tile async ring + `64M` lazy row cache |
| **`#7` Muse-Glimmer-1.5-30B Base** (`512K` INT8 KV, **P22 W8A–10A**) | `strata-basalt` | `1,010.7` struct / `288.7` conv / `137.5` prose (`18s` ld) | **`1,727.2` struct** · **`328` conv** · **`237` prose** (`3s` ready!) | **`+70.9%` struct** / **`+72.4%` prose** / **`6×` load** | **Waves 8A–10A (`a246729e9925`):** `pr-4323` `top_k<=64` 1-launch bitonic sampler + `pr-4324` fused FP4 quant + `pr-4292` + `e7e642bb1` `0..512K` single graph + `DiffMirror` v2 |
| **`#6` Qwen4-35B Unbound v1.4 Q8 1M** (`--ple-io ram --draft-vocab 24k --lora hermes`, **NEW P22**) | `strata-basalt` | `1,509` struct / `581` conv / `491` prose *(direct)* | **`1,607` struct** · **`658` conv** · **`590` prose** (`17s` boot) | **`+6.5%` struct** / **`+13.3%` conv** / **`+20.2%` prose** | **Phase 22 (`a246729e9925`):** Switched `20.3 GiB` `Q8_0` PLE to `--ple-io ram` + Waves 8A–10A (`#3054`/`#3794`/`#3724`/`#3093`, `DiffMirror` v2, `#4379` `41.9×` doc TTFT) |
| **`#5` / `#11` Swift-Qwen4 1M + Clean-Room Engram V3** (`--ple-io ram --lora hermes`, **NEW P22**) | `strata-basalt` | `#5`: `866` init · `#11`: `1,326` st / `785` cv / `475` pr | **`#5`: `1,603` st / `915` cv / `590` pr** · **`#11`: `1,575` st / `973` cv / `610` pr** | **`#11`: `+18.8%` st / `+23.9%` cv / `+28.5%` pr** | **Phase 22 (`a246729e9925`):** Clean-room `48 MiB` stream-`s3` V3 adapter (`876×` sel) + `32M` cache overhaul; `#11` `74.4%` DFlash2 acc (`+5.7 pp`) **beats base `#5` on both conv (`973`) and prose (`610`)!** |
| **`#12` Qwen4 Unbound Q8 + Clean-Room Engram V3** (`1M`, `ram` + `32M`, **NEW P22**) | `strata-basalt` | `1,384` struct / `543` conv / `422` prose *(pre-overhaul)* | **`1,559` struct** · **`739` conv** · **`574` prose** (`18s` boot) | **`+12.6%` st** / **`+36.1%` cv** / **`+36.1%` pr** | **Phase 22 (`a246729e9925`):** Proves cross-quant (`Q8_0` PLE) & cross-finetune transfer; `56.3%` DFlash2 acc (`+5.9 pp`) **beats base `#6` on conv (`739` vs `658`)!** |
| **`#8` / `#10` Mistral-5-Nano-95B Base & Engram V3** (`256K` FP8 KV, **P22 W8A–10A**) | `strata-basalt` | `#8`: `137.1` (`nemochonk`) / `1,122` st (`pre-W8`) · `#10`: `1,066` st | **`#8`: `1,309–1,411` st / `248` cv / `291` pr** · **`#10`: `1,209` st / `246` cv** | **`#8`: `+16.7%` st / `+14.6%` pr** · **`#10`: `+13.4%` st** | **Waves 8A–10A (`a246729e9925`):** `pr-4329` dense arena -> **`211/512`** VRAM experts (`+8`/layer) + `#4193` signed `>=32K` cut + 5× lossless `#4203` + `sm_copy` WDDM bypass |
| **`#1` Inkling-2-Mini SQ-20 256K** (`v0.2.40+`, **P22 W8B–10B**) | `strata-inkling` | `303.2` 4K / `136.5` 64K / `278.6` live code | **`599.4` 4K / `392.5` 64K** · **`284.1–301.2` live code** (`3.4s` ld) | **`+97.7%` 4K / `+187.5%` 64K / `+8.1%` live** | **Waves 8B–10B (`868f293147f8`, `643` kernels `LOCAL:0`):** Exact untouched MX8 + `#11087` WDDM VMM+graph freeze fix + `#11211` early retry + `128/128` `serve_patches` (`#11052`, `#11177`, `#11220`, `#11216`) |
| **`#2` Hy4-Flash 220B Uncensored** (`256K` Vision, **P22 W8C–10C**) | `maya-hy4f` | `45.3` code *(P16)* / `48.1` live / `64.7s` boot | **`80–101` warm math** · **`51.3–52.1` live code** · **`49.6s` boot** | **`+8.3%` live / `-23.3%` boot** | **Waves 8C–10C (`d05ca54996db`, `2,072` kernels `LOCAL:0`):** `#1252` AVX-512 4→16-tok `dot_rows_nt` + `1d704192` + `#2024` affine `DraftPolicy` + 4 MiB `SuffixDrafter` + `3657d454` locus guard + safe `MEM_LARGE_PAGES` |
| **`#3` GLM-5.3-Flash 321B Maya-M** (`128K` DFlash2+V, **P22 W8C–10C**) | `strata-maya` | `7.5` init / `8.4` live code *(pre-W8)* | **`70.8` warm math** (`9.44×`) · **`12.5–13.4` live code** | **`+59.5%` live code** (`+48.8%` W10) | **Waves 8C–10C (`43e66b97e60a`, `3,452` kernels `LOCAL:0`):** `pr-2072` zero-VRAM `pdsa` (`+350 MiB` -> `19.00 GiB` VRAM experts) + `pr-2154` + `_CallCloser` `#11505` + `sm_copy` + full `0..128K` graphed DSA (`0` invalidations) |
| **`#4` DeepSeek-V4.1-Flash-1214 Uncensored** (`128K` IQ2_XXS, **P22 W8A–10A**) | `strata-basalt` | `25.6` conv / `14.0` live / `1.32 ms` df | **`36.6` conv** (`60.5` math) · **`15.4` live code** · **`1.18 ms` df** | **`+43.0%` conv / `+10.0%` live / `-10.6%` df** | **Waves 8A–10A (`a246729e9925`):** `pr-4370` BF16 router freed `+140 MiB` (`56/384` VRAM, `1,200` slots) + `pr-3793`/`pr-3784` + `sm_copy` bypass + `#4161` IOCP fix; donates `IQ4_NL` Engram to `#9–#12` |
| *Archive: `Qwen4-35B` Strata (`q4-lite`), `QUASAR 27B`, `Gyro-S QFN`, `Loop T=3`* | `q4-lite`/`strata`/`basalt` | `402.5` / `51.9` / `270.4` / `212.2` | **`825.4`** / **`801.6` (`15.4×`)** / **`439.5`** / **`691.4` (`72L`)** | **`2.05×`–`15.4×`** | Preserved archived 4-engine reference builds (`16,614` kernels `LOCAL:0`, zero spills) |

### Long-Context & Engram Prompt Prefill Throughput (tok/s — NOT Decode)

| Profile & Prompt Depth | Engine | Old Prefill (tok/s) | New Prefill (tok/s) | % Increase | Key Optimization & Verification |
| :--- | :---: | --: | --: | --: | :--- |
| **`#12` Qwen4 Unbound Q8 + Engram V3** (`pp16384`, **NEW P22 Overhaul**) | `strata-basalt` | `14,073` *(pre-overhaul)* | **`23,065` cold / `37,474` warm** | **`+166.3%` warm** (`+63.9%` cold) | `--ple-io ram` (`20.3 GiB` Q8_0 PLE) + `32M` cache + 8T BPE/RMSNorm + `QD=1024` + 4-tile async ring |
| **`#9` Muse-Glimmer + Engram L1 V3** (`pp16384`, **NEW P22 Overhaul**) | `strata-basalt` | `6,701` *(pre-overhaul)* | **`11,317` cold / `14,227` warm** | **`+112.3%` warm** (`+68.9%` cold) | `64M` lazy row cache + `sm_copy` 512 KiB + 8T BPE/RMSNorm + `QD=1024` + 4-tile async ring (within 3% of base `#7`!) |
| **`#11` Swift-Qwen4 + Engram L1 V3** (`pp16384`, **NEW P22 Overhaul**) | `strata-basalt` | `19,436` *(pre-overhaul)* | **`18,674` cold / `38,160` warm** | **`+96.3%` warm** | `32M` lazy row cache + 8T BPE/RMSNorm + `QD=1024` + 4-tile async prefill ring (zero `cudaStreamSynchronize`) |
| **`#10` Mistral-5 + Engram L1 V3** (`pp8192`, **NEW P22 Overhaul**) | `strata-basalt` | `6,652` *(pre-overhaul)* | **`8,162` cold / `12,223` warm** | **`+83.7%` warm** (`+22.7%` cold) | `1M` cache (zero RAM expert displacement) + 8T BPE/dequant + `QD=1024` + 4-tile async ring |
| **`#6` Qwen4 Unbound Q8 Base** (`pp16384`, **NEW P22 `--ple-io ram`**) | `strata-basalt` | `22,875` *(`--ple-io direct`)* | **`40,973` pp16K** | **`+79.1%`** | Resident `20.3 GiB` `Q8_0` PLE in DDR5 eliminates NVMe PLE bottleneck, matching `#5` Swift `40,973`! |
| **`#1` Inkling-2-Mini 256K** (`pp64K` / `pp128K`, **P21–22 v0.2.40+**) | `strata-inkling` | `10,327` / `8,378` | **`16,793` pp64K / `13,827` pp128K** | **`+62.6%` / `+65.1%`** | Strata `v0.2.40+` `Bk128`/`Tr128` MoE + VMM zero-copy KV grow + `#11087` WDDM sync fix |
| **`#8` Mistral-5-Nano-95B Base** (`pp8K` / `pp32K` / `pp64K`, **P22 W8A–10A**) | `strata-basalt` | `10,073` *(pre-W8 pp8K)* / `1,420` (`nemochonk`) | **`12,879` pp8K / `18,551` pp32K / `19,100` pp64K** | **`+27.9%` pp8K** (**`13.5×` vs nemochonk**) | `pr-4329` (`211/512` VRAM experts) + `#4193` exact signed `>=32K` + 5× `#4203` + `sm_copy` |
| **`#7` Muse-Glimmer Base 512K** (`pp16384` / `pp64K`, **P22 W8A–10A**) | `strata-basalt` | `11,878` (`v0.10`) / `14,178` *(pre-W8)* | **`14,630` pk pp16K / `10,606` pp64K** | **`+23.2%` vs v0.10** | `#4324` single-pass FP4 quant + `#3687` unreachable drafter skip + `#4007` prompt attn |
| **`#5` Swift-Qwen4 1M Base** (`pp16K` / `pp256K` / `pp512K`, **P22 W8A–10A**) | `strata-basalt` | `39,054` *(pre-W8)* / `21.9K` *(256K)* | **`40,973` pp16K / `33,511` pp256K / `28,070` pp512K** | **`+4.9%` pp16K / `+52.9%` pp256K** | `#3724` 2-CTA/SM 3-stage `gdn_prompt` + `#3093` tiled 1M QSA scratch + `#4379` `41.9×` long-doc TTFT |
| **`#4` DeepSeek-V4.1-Flash** (`pp32768` / `pp65536`, **Layer-Major**) | `strata-basalt` | `1,006` / `1,270` | **`1,463` pp32K / `2,019` pp64K** | **`+45.4%` / `+59.0%`** | `BASALT_LAYER_MAJOR=1` (`0` extra VRAM) + SM120 MXFP4 TC Indexer + Split-K FP16 TC MQA |

---

## Continuous Stock → Dec 24 Phase 22 Progression Across All 8 CUDA Engines (`12` Unified Profiles `#1–#12`)

<img src="charts/continuous-speed-timeline.png" alt="Continuous Stock-to-Latest Speed Progression Across Core 6 CUDA Engines" width="900" />

<img src="charts/glimmer-mistral5-timeline.png" alt="Unified Basalt v0.11.0+ Waves 8–10 + Engram L1 V3 — Muse-Glimmer (#7/#9) & Mistral-5 (#8/#10)" width="900" />

| Engine Folder | Binary (`#` Profiles / Status) | Target Models & Quantization | Context / KV | Speculative Path | Stock / Init → Phase 22 Results (`2026-12-24`, `3424f11`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **[`engines/basalt/`](engines/basalt/)** | **`strata-basalt.exe`** (`#4–#12`, **ACTIVE**) | **`Swift-Qwen4` `#5`/`#11`**, **`Qwen4 Unbound Q8` `#6`/`#12`**, **`Muse-Glimmer` `#7`/`#9`**, **`Mistral-5-Nano` `#8`/`#10`**, **`DeepSeek-V4.1-1214` `#4`** (+ clean-room Engram L1 V3 `#9–#12`, `0` extra donor GB) | **1M** `nvfp4_rk` (`#5/#6/#11/#12`), **512K** `INT8` (`#7/#9`), **256K** `FP8` (`#8/#10`), **128K** `FP8` MLA (`#4`) | CUDA-graphed **`DFlash 2`** / **`MTP`** / **`DSpark`** + **`DiffMirror` v2** + **`#4323` bitonic** + **`sm_copy` 512 KiB** | **`#9` Glimmer+E:** **`1,857` st record / `14.2K` pp (`+112%`)** · **`#6` Q8 RAM:** **`1,607` st / `41.0K` pp (`+79%`)** · **`#11` Swift+E:** **`973` cv / `610` pr (beats `#5`!) / `38.2K` pp (`+96%`)** · **`#12` Q8+E:** **`739` cv (beats `#6`!) / `37.5K` pp (`+166%`)** · **`#8` M5:** **`1,309–1,411` st / `12.9K` pp8K (`+28%`) / `211/512` VRAM** · **`#4` DS4.1:** **`36.6` cv / `15.4` live (`+10%`) / `1.18 ms` df** (**`4,975` kernels `LOCAL:0`**) |
| **[`engines/maya/`](engines/maya/)** | **`strata-maya.exe`** (`#3`, **ACTIVE**) | **GLM-5.3-Flash** Abliterated `Maya-M` `321B-A18B` (`IQ2_S` + 45L refusal vector + `F16` ViT, 3-tier VRAM/DDR5/NVMe) | **128K** all-GPU `INT8` NoPE-MLA + 34L KDA (`0..128K` graphed DSA) | `DFlash 2` (`Q4_K_M`, 3-seg graphs + `16C` `WIN_CPU_MERGE` + `sm_copy`) | **`#3` Maya-M (W8C–10C):** **`70.8` warm math (`9.44×`) / live 256-tok code `8.4 → 13.4` (`+59.5%`) / `12.5` W10 (`+48.8%`)** · `pr-2072` `+350 MiB` VRAM (`19.00 GiB` experts) · `DsaStepPos` `0..128K` graphed DSA (`0` invalidations) · `_CallCloser` `#11505` (**`3,452` kernels `LOCAL:0`**) |
| **[`engines/hy4-flash/`](engines/hy4-flash/)** | **`maya-hy4f.exe`** (`#2`, **ACTIVE**) | **Hy4-Flash** Uncensored `220B IQ2_XXS` Vision (`Q3_K` trunk + `IQ2_XXS` experts + `O_DIRECT` Engram + `BF16` ViT) | **256K** elastic `Q8` MLA (`-753 MiB` `ivg` ring) | Embedded `Q3_K` MTP + `4 MiB` `SuffixDrafter` + affine `DraftPolicy` | **`#2` Hy4 220B (W8C–10C):** **`80–101` warm math · live 256-tok code `48.1 → 52.1` (`+8.3%`) · boot `64.7s → 49.6s` (`-23.3%`)** · `#1252` AVX-512 4→16-tok `dot_rows_nt` + `3657d454` locus guard + safe `MEM_LARGE_PAGES` guard (**`2,072` kernels `LOCAL:0`**) |
| **[`engines/inkling/`](engines/inkling/)** | **`strata-inkling.exe`** (`#1`, **ACTIVE**) | **Inkling-2-Mini** 26.4B-A5.4B (`SQ-20` exact untouched SF4+MX8 via `MX8_TO_SF4=0`, `3×` looped = `48` visits) + `BF16` ViT | **256K** `FP8` VMM zero-copy grow (`512K`/`1M` capable) | 5L `SWA-2048` `DFlash 2` (`40.3 MiB` flat KV, CUDA-graphed, PDL) | **`#1` Inkling (v0.2.40+ W8B–10B):** **`599.4` 4K (`+98%`) / `392.5` 64K (`+188%`) / `pp64K 16.8K` (`+63%`) · live 256-tok code `278.6 → 301.2` (`+8.1%`) / `284.1` W10** · `#11087` WDDM VMM+graph freeze fix · `128/128` `serve_patches` (**`643` kernels `LOCAL:0`**) |
| **[`engines/glimmer/`](engines/glimmer/)** | `strata-glimmer.exe` *(Archive / superseded by `#7`/`#9`)* | `Muse-Glimmer-1.5-30B NVFP4` (`52L` SWA+NoPE + optional `cvec`) | **512K** `Q8` KV / `4×128K` batch | `DFlash 2-15` + `--ngram 63` + ATEM | Superseded by Basalt `#7` (`1,727` st, `3s` boot) & `#9` Engram V3 (**`1,857` st record**); historical archive (`1,653` copy, `8,994` kernels `LOCAL:0`) |
| **[`engines/q4-lite/`](engines/q4-lite/)** | `strata-q4-lite.exe` *(Archive / superseded by `#5`/`#6`)* | `Qwen4-35B-A3B NVFP4` & Looped `T=3` (`72L`) | **256K–1M** BasinKV Rotated `INT8` / `--kv e8` | Causal block-input `DFlash 2` (`106K` head) | Archive reference: `402.5 → 825.4` math / `658.4` code / `300.5` Looped wall (`3,716` kernels `LOCAL:0`) |
| **[`engines/qfn/`](engines/qfn/)** & **[`engines/q35-dense/`](engines/q35-dense/)** | `strata.exe` *(Archive)* | `Qwen3.8 Gyro-S v3` (`#7`/`#8` hist.) & `Qwen3.8-27B Dense` (`Q6_K` / `QUASAR`) | **256K** streamed `INT8` / `FP4` | `DFlash 2` / `looped-v3-uncal` / `MTP-4` | Archive reference: Gyro-S `439.5` warm math, Looped `T=2` `161.9`, Q35 `173.1` code / QUASAR `801.6` (`15.4×`, `3,627` kernels `LOCAL:0`) |
| **[`engines/nemochonk/`](engines/nemochonk/)** | `strata-nemochonk.exe` *(Archive / superseded by `#8`/`#10`)* | `Mistral-5-Nano-95B` Uncensored Strata (`72→40` fused blocks + `cvec`) | **64K / 128K** `FP8` + `--prompt-cache` | Built-in `MTP-3` (`T>0` sampled) | Superseded by Basalt `#8` (`1,309–1,411` st, `18.6K` pp32K) & `#10` Engram V3 (`1,209` st, `12.2K` pp8K); archive (`135.3` T=0.7, `277` kernels `LOCAL:0`) |

---

## 1,857 Glimmer+Engram, 1,607 Q8 RAM, 1,603 Swift (#11 973 Conv!), 1,309–1,411 Mistral-5 & Visual Receipts

<img src="charts/qwen4-basinkv-looped-progression.png" alt="Qwen4-35B-A3B NVFP4 #6 Q8 RAM 1,607, #5 Swift 1,603, #11–#12 Clean-Room Engram L1 V3 and Looped T=3 Progression" width="880" />

<img src="charts/all-engines-overview.png" alt="All 8 Tuned CUDA Engines Throughput and Memory Tier Placement on RTX 5090 + 9950X3D (Phase 22)" width="880" />

<img src="charts/before-after-speedups.png" alt="Stock vs Tuned Speedup Receipts Across All 8 CUDA Engines (Phase 22)" width="880" />

<img src="charts/phase4-gains.png" alt="Dec 23–24 Phase 22 Waves 8–10, Engram L1 V3 Overhaul & Q8 PLE RAM Speedups and Prefill" width="880" />

```text
Profile / Model                              Before -> Phase 22 Tuned (tok/s)          Gain (Phase 22 · 3424f11, 11,142 active / 27,756 LOCAL:0)
#9  Muse-Glimmer + Engram L1 V3 (512K, 64M)  1,638 st / 6.7K pp -> 1,857 st / 14.2K pp +13.4% st (NEW RECORD > #7!) / +112.3% pp / +23.1% cv (323)
#7  Muse-Glimmer Base 512K (W8A-10A)         1,011 st / 11.9K   -> 1,727 st / 14.6K pp +70.9% st / 328 cv / 237 pr (#4323/#4324/0..512K graph)
#6  Qwen4 Unbound Q8 1M (--ple-io ram)       1,509 st / 22.9K   -> 1,607 st / 41.0K pp +79.1% pp16K / +6.5% st / +13.3% cv (658) / +20.2% pr (590)
#5  Swift-Qwen4 1M + Hermes LoRA (W8A-10A)   866 st / 39.1K pp  -> 1,603 st / 41.0K pp +4.9% pp16K / +7.1% prose (590) / 862-915 conv
#11 Swift-Qwen4 + Clean-Room Engram V3 (32M) 785 cv / 19.4K pp  ->   973 cv / 38.2K pp +96.3% pp / +23.9% cv & +28.5% pr (610) — BOTH BEAT BASE #5!
#12 Qwen4 Unbound Q8 + Engram V3 (ram+32M)   543 cv / 14.1K pp  ->   739 cv / 37.5K pp +166.3% pp / +36.1% cv (BEATS #6!) & pr (574) / 1,559 st
#8  Mistral-5 Base 256K (W8A-10A)            1,122 st / 10.1K   -> 1,309 st / 12.9K pp +27.9% pp8K / +16.7% st / +14.6% pr (291) / 211/512 VRAM
#10 Mistral-5 + Engram L1 V3 (256K, 1M)      1,066 st / 6.7K pp -> 1,209 st / 12.2K pp +83.7% pp8K / +13.4% st / +10.6% cold cv (246) / 0 RAM loss
#1  Inkling-2-Mini 256K (v0.2.40+ W8B-10B)   303 4K / 137 64K   ->   599 4K /  393 64K +97.7% 4K / +187.5% 64K / live 301 / WDDM #11087 / 128/128
#2  Hy4-Flash 220B Uncensored (W8C-10C)      48.1 lv / 64.7s bt ->  52.1 lv / 49.6s bt +8.3% live / -23.3% boot / 80-101 warm math / #1252 AVX-512
#3  GLM-5.3 Maya 321B (W8C-10C)              7.5 init / 8.4 lv  ->  70.8 m  / 13.4 lv  9.44x math / +59.5% live code / pr-2072 +350M / 0..128K DSA
#4  DeepSeek-V4.1-1214 (W8A-10A + Donor)     25.6 cv / 14.0 lv  ->  36.6 cv / 15.4 lv  +43.0% cv / +10.0% lv / df 1.18ms (-10.6%) / 0 extra donor GB
```

---

## Cross-Engine Technique Playbooks (`techniques/`, 10 Guides)

Roughly **80% of the wins in this repository are hardware-agnostic** (applicable to any 8–96 GB GPU, CPU, and OS), while the rest document targeted Blackwell (`sm_120a`), Zen 5 (`AVX-512`), and Windows 10/11 internals:

| Playbook | Scope | Highlights |
| :--- | :---: | :--- |
| **[`gpu-portability-beyond-blackwell.md`](techniques/gpu-portability-beyond-blackwell.md)** | **All GPUs & OSes** | Transfer map across Ampere/Ada/Hopper/Blackwell/RDNA3/ARM64/AVX2/AVX-512 + sizing rules for 16–96 GB GPUs & PCIe Gen4/Gen5 |
| **[`rustingstrata-clean-room-ports.md`](techniques/rustingstrata-clean-room-ports.md)** | **All GPUs & OSes** | Clean-room MIT ports (`P1–P8`) + 8 anti-steals |
| **[`windows-os-acls-privileges-and-loader.md`](techniques/windows-os-acls-privileges-and-loader.md)** | **All Windows Hosts** | NTFS model/cache **ACLs (`icacls`)**, Defender exclusions, **`SeLockMemoryPrivilege` + 2 MiB Large Pages** (`HY4F_HUGE_HEADROOM_GB=10` budget guard), `MmSystemCacheWs` (`B1`), post-load Working-Set trim (`12–33 MiB`), `FILE_FLAG_NO_BUFFERING` `SubmitRetry` (`B2`), Win11 WDDM `ar_handoff` deadlock fix & hardware capability probe (`K10`) |
| **[`speculative-decoding-and-kv-quantization.md`](techniques/speculative-decoding-and-kv-quantization.md)** | **All GPUs** | **`DiffMirror` v2 (`ShadowIndex` line/JSON/diff views)**, **Engram L1 V3 `+5.7–5.9 pp` DFlash2 acceptance boost** (`#11` `973` conv, `#12` `739` conv beating base!), **`#4323` 1-launch bitonic `top_k<=64` sampler**, **`nvfp4_rk` 1M all-VRAM KV + 4-CTA/SM `verify_attn_nvfp4`**, **`tessera #3325` `walk_ff` guided JSON (`839 t/s`)**, **`#2024` affine `DraftPolicy`**, **4 MiB `SuffixDrafter` + `3657d454` locus guard**, **load-time PEFT `--lora` (`0 MiB` VRAM)**, `G16-01` Gumbel coupling OFF |
| **[`hybrid-vram-ddr5-nvme-and-windows-wddm.md`](techniques/hybrid-vram-ddr5-nvme-and-windows-wddm.md)** | **16–48 GB + RAM/NVMe** | **Phase 22 Win11 WDDM `sm_copy` 512 KiB bypass (`sm_upload_inline`/`sm_upload_mapped` across Basalt & Maya)**, **`#6`/`#12` `20.3 GiB` `Q8_0` PLE `--ple-io ram` (`+79.1%` pp16K)**, **`0-ULP` Engram I/O overhaul (`PleReader` `QD=1024`, `kEngramPromptTile=512` 4-tile async ring, 8T lock-free BPE/L1-RMSNorm, `32M/64M` lazy row cache -> `+84%..+166%` prefill)**, **`#4161` Win11 IOCP concurrency `1→MAXDWORD`**, **`#11087` WDDM VMM+graph freeze fix**, `pr-2072` zero-VRAM `pdsa` (`+350 MiB`), `#2004` `cs_prio=0`, `#2395` 50% pin cap, 64-slot `3,988` pk |
| **[`looped-transformers-loopcd-and-cvec.md`](techniques/looped-transformers-loopcd-and-cvec.md)** | **All GPUs** | **Basalt Zero-LoRA Looped Qwen4 `T=3` (`691.4` 256K / `667.3` 1M `nvfp4_rk`, `-4.7 GiB` VRAM, cuBLAS `6854729` fix)**, Strata `q4-lite` (`435.6` / `299.1` 1M), **Looped QFN `T=2` (`161.9 tok/s`, `81.2%` acc)**, `<think>`-gated `LoopCD` + `loop_passes=1` bypass, `delta_rms_match`, runtime `cvec` steering |
| **[`multimodal-vision-and-zero-idle-vram.md`](techniques/multimodal-vision-and-zero-idle-vram.md)** | **All GPUs** | Zero-idle-VRAM GPU Vision across all active engines: lazy BF16 ViT + `#4361` image-sized ViT scratch + `#4220` byte-identical text KV prefix on first image + `#2270` AVX2 vision worker pool + `ImageEmbedCache`, PNG `eXIf` orientation (`0.3`) & direct `encode_rgb`, `VLEND`/`VRECLAIM`, `hy4f_vision` cuBLAS `6854729` fix, PDF/video frame timing (`#4385–#4387`) |
| **[`serving-grammar-tool-safety-and-telemetry.md`](techniques/serving-grammar-tool-safety-and-telemetry.md)** | **All GPUs & OSes** | **Waves 8–10 serving hardening:** Maya `_CallCloser` (`#11505`) + `pr-2154` sticky-CUDA auto-reload + `#2155` loop-guard fix, Inkling `128/128` `serve_patches` (`#11052` compiled `_TagsPlan`, `#11177` NaN/Inf guard, `#11220` XML `<parameter>`, `#11216` pre-closed `</think>`), Basalt `mistral5.py` null-tool & post-assistant `system` hardening, `#4334` control-header retry, `aktor-lab db8d96244` grammar error isolation, `POST /v1/cache/clear`, Anthropic `count_tokens` + Responses `agent_message` |
| **[`blackwell-sm120a-pdl-and-zero-spill.md`](techniques/blackwell-sm120a-pdl-and-zero-spill.md)** | **Hopper / Blackwell** | **`LOCAL:0, STACK:0` across `11,142` active / `27,756` total main kernels (`3424f11`)**, **Waves 8–10 Blackwell kernels:** Basalt `qwen4_engram_graft_kernel` (`REG:48, LOCAL:0`), `#4193` signed `>=32K` SDSA cut + 5× lossless `#4203` (`step_rows_v4`, `gdp_conv_prep_rows4`, `uint2` `mx_codes`), `pr-4323` bitonic `top_k<=64`, `pr-4324` fused FP4 quant, `pr-4370` exact-BF16 router, `pr-3793`/`pr-3784`, `e7e642bb1` `0..512K` graph reuse, Maya `DsaStepPos` `0..128K` graphed DSA, CUDA 13.5 cuBLAS `6854729` & `ptxas 13.x` fixes, SASS PDL audit |
| **[`zen5-9950x3d-vcache-and-avx512.md`](techniques/zen5-9950x3d-vcache-and-avx512.md)** | **x86 & ARM CPUs** | Asymmetric CCD0 (`96 MiB` V-Cache) Windows pinning (`OMP_NUM_THREADS=12`), **Wave 8C `#1252` AVX-512 `dot_rows_nt` 4→16-tok reuse + `1d704192` `iq1v_rows`**, **Phase 22 8-thread lock-free BPE + L1D stack-buffered `IQ4_NL` dequant + FP64 `norm_e` RMSNorm**, Zen5 2-level CCD barrier + LPT MoE, opt-in `HY4F_LANE_CCD` (`G22-03` tail-imbalance guardrail), `W6-01` MSVC x64 AVX2 8-wide SIMD sparse sampling, `#1719` `_mm512_dpbusd_epi32`, EcoQoS `0x1|0x4` |

---

## Methodology, Guardrails & Sanitized Templates

- **[`METHODOLOGY.md`](METHODOLOGY.md)** — Verification gates (`LOCAL:0` across **`11,142` active / `27,756` total main kernels** across all 8 CUDA engines, SASS PDL order check, FP16/KL parity, 3-way causal Engram controls, mirrored ABBA discipline) and the complete **"Do Not Re-Try" / Bisected Regression Ledger** (Phases 6–22 `G6-09..G22-06`: incl. `G22-01` reverted Engram whole-chunk host sort, `G22-02` rejected lossy `#4203` BF16 `gdp_scan_tc`/`fast_tanh` & `#4290` `beside_homes`, `G22-03` `HY4F_LANE_CCD` tail imbalance, `G22-04` skipped lossy `Strata#11236`/`aktor-lab 8c0fb6213`, `G22-05` Engram 2-phase anti-collapse & C++ shadowing fix, `G22-06` `0-ULP` Engram runtime overhaul guardrails).
- **[`profiles/profiles.template.json`](profiles/profiles.template.json)** — Active **`12` unified Uncensored+Vision profiles (`#1–#12`: Inkling-2-Mini 256K, Hy4-Flash 220B, GLM-5.3 Maya-M 321B, DeepSeek-V4.1-1214, Swift-Qwen4 1M, Qwen4 Unbound Q8 1M `--ple-io ram`, Muse-Glimmer Base 512K, Mistral-5 Base 256K, plus Engram L1 V3 profiles `#9` Muse-Glimmer, `#10` Mistral-5, `#11` Swift-Qwen4, `#12` Qwen4 Unbound Q8)** with machine-local paths replaced by `<MODELS_DIR>`, `<STRATA_DATA_DIR>`, `<CACHE_DIR>`, and `<WORK_DIR>`.
- **[`profiles/amd-vulkan-suffix/`](profiles/amd-vulkan-suffix/README.md)** — Community Radeon 8060S (Ryzen AI Max+ 395 / Mesa RADV Vulkan) confirmed-suffix drafting benchmark (`Laguna-S 2.1 Q5 + DFlash`, `56.2 → 100.2 tok/s` copy, `53.2 → 76.2 tok/s` one-line edit) by `@Mainkill1` ([PR #1](https://github.com/IronWolve/strata-llm-speed-tunes/pull/1)), with stdlib `replay.py` fixtures and side-by-side RTX 5090 CUDA `sm_120a` replication (`959–999 tok/s` copy/repeat, `805.5 tok/s` 7.1K long-edit).
- **[`charts/`](charts/)** — **`17` dark-theme charts**: **`5`** updated Dec 24 Phase 22 showcases (`tunes-hero-progression.png`, **NEW `engram-l1-v3-overhaul.png`**, `continuous-speed-timeline.png`, `glimmer-mistral5-timeline.png`, `qwen4-basinkv-looped-progression.png`), **`6`** updated multi-engine charts (`all-engines-overview.png`, `before-after-speedups.png`, `phase4-gains.png`, `hybrid-tier-breakdown.png`, `q35-qfn-scaling.png`, `maya-1socket-ab.png`), plus **`6`** legacy deep-dive charts.

---

## Attribution & License Note

All source excerpts in `engines/*/src/` cite their original upstream project, file path, and base commit SHA. This repository publishes **focused optimization snippets, configuration templates, and engineering playbooks**—not full redistributions of upstream inference engines. Please respect the respective licenses of each upstream project when integrating snippets.
