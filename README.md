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

<img src="charts/tunes-hero-progression.png" alt="Strata-Port Continuous Speed Tuning Progression — Stock Baselines to Dec 24 Phase 23 Waves 11–12 Across 8 CUDA Engines" width="940" />

Cross-engine performance tuning playbooks, extracted CUDA/AVX-512/Win32 source code, zero-rebuild flag recipes, and coding-agent porting briefs for running dense, looped, and massive MoE LLMs (`26B` to `321B` / `241 GiB`) fast on consumer and workstation hardware — **applicable across NVIDIA Ampere/Ada/Hopper/Blackwell, AMD ROCm/HIP, x86 AVX2/AVX-512 & ARM CPUs, and both Windows & Linux** (with primary benchmark receipts measured on a single **RTX 5090 32 GiB + Ryzen 9 9950X3D + 64 GiB DDR5 + NVMe** workstation).

> **Why This Repo Exists:** Covers all **8 tuned CUDA 13.5 `sm_120a` engines (`11,211` active main / `16,464` active w/ vision / `27,825` total main kernels audited, `0` register spills `LOCAL:0`, `0` live PDL races, full CUDA 13.5 cuBLAS `6854729` + `ptxas 13.x` safety audit, `12` unified Uncensored+Vision profiles `#1–#12`, build `2bc4e12`)** — highlighted by **Phase 23 (Waves 11–12: 48-Repo / 2,533-PR Audit, Spellbreak Zero-SFT Mistral-5-Nano, `0-ULP` BF12+CSR + Fused `kd_ar_tail_ablate_hc` Hy4-Flash, `#2014 vec4_ok` Maya GLM-5.3, Basalt `v0.11.0+` PleAsync/PDL2/Host-VMM, & Strata `v0.2.42+` `178/178` Serve Patches)**: (1) **unified Basalt `v0.11.0+` (`run\strata-basalt.exe`, `cfde1acfb294`, `basalt-v10-repo@a625a64ae`, `5,012` kernels `LOCAL:0`)** serving `#4`–`#12` with **`#4484` single host-VMM** (cutting `#4` & `#8/#10` boot **`1.7–2.2×`** to `10–11.9s`), **`#4422` Q8_0 `markov_w2`/mapped `w1`** (`-92.7 MiB` -> `#4` `57/384` VRAM experts, live **`25.0` cold / `33.8` warm / `48.9` peak t/s!**), **Spellbreak Zero-SFT Bounded-IPO Mistral-5-Nano (`KL=0.00001`) + `#4330` demand-staged prompt + 4-panel SDSA** (`#8` **`1,401.4` struct / `12,946` pp8K / `288.3` prose** all-time records, `#10` **`10s` boot / `1,321` struct / `238` conv**), **`Verifier::PleAsync` `ar_on` overlap + `after_combine4` PDL2 + `gdn_commit` `STREAM_L2` + pipelined `px::score_tile` + `#3723` Big16 + 170-SM `dense_sk` + lock-free single-GPU `cuda_launch`** (`#5` **`1,629` struct / `644` prose** records, `#6` **`1,611` struct / `734` conv** records, **`#11` Swift+Engram `1,147` conv / `1,597` struct / `640` prose / `38.3K` pp** all-time records, `#12` **`1,605` struct / `588` prose**), and **`84d2c9d37` bounded single-card prompt KV slices** on `#7/#9` (`#7` `14,630` pk pp16K, `#9` **`14,301` pp16K / `215.4` prose** records); (2) **`#2` Hy4-Flash (`maya-hy4f.exe`, `6d8061796a6c`, `2,087` kernels `LOCAL:0`)** with **clean-room `0-ULP` `BF12+CSR` `output.weight`** (`-176.29 MiB` VRAM, `99.983%` dense, lifting VRAM hit **`0.753→0.839`**!), **inter-layer fused `kd_ar_tail_ablate_hc` (`42/43` points, `-81` launches/step, `1.33–1.45×` microbench, `max_q8_diff=0`)**, **`PolyStrata#1101` `0-ULP` fast `top_p`** (`518/518` bit-exact, `1.86–6.51×`), `#1880` AVX-512 `Q8_K`, and `#1956/#2200` -> **`45.8s` boot / `59.9` cold / `88.0` warm greedy / `65.4` sampled t/s**; (3) **`#3` GLM-5.3-Flash Maya (`strata-maya.exe`, `82ab505489ba`, `3,453` kernels `LOCAL:0`)** with **`#2014 vec4_ok` GPU sampler pre-filter** (`~151×` fewer SMEM atomics on `154.8K` vocab, `456/456` bit-exact), `#1880` AVX-512 `Q8_K`, `#630` `ROUTE_ONE`, `#1748` `CPU_DISK_OVERLAP`, `#960` `DEMOTE/ADMIT`, and **purged Win11 `WIN_PRIO` anti-pattern** -> **live 256-tok code `17.5` cold / `21.0` warm greedy / `18.6` sampled t/s** (`+57%` vs W10, `+150%` vs pre-W8!); and (4) **`#1` Inkling-2-Mini (`strata-inkling.exe`, `868f293147f8`, `659` kernels `LOCAL:0`)** with **Wave 11C Strata `v0.2.42+` `178/178` `serve_patches`** (`#11391` `watch_lock`, `#11314/#11459`, `#11177+8f301fa62`, `#11049` `STRATA_ORJSON=1` -> live code **`301.6–311.7 t/s`**) — plus cross-engine harvests from **`Niko1221/Strata`**, **`alesha-pro/Strata`**, **`zellige-ai/basinkv`**, **`jasontitus/loopedqwen`**, **`jesdga95/basalt`**, **`aktor-lab/basalt`**, **`PolyStrata`**, **`MiaAI-Lab/Qwen4-35B-RTX-PRO-6000`**, **`chenwainuo/qwen4_fast`**, **`eelbaz/sylph`**, **`Maxrio9/project-maya`**, **`mw00/project-maya`**, **`ashhart/TensorFold`**, **`RustingStrata`**, **`kindlingai/tessera`**, **`iamwavecut/ninfer-all`**, **`ik_llama.cpp`**, **`exllamav3`**, **`vLLM-Moet`**, **`Noir-Lime/Strata`**, **`Strata-DS`**, **`atlas-ingine`**, **`hy4-flash-exlr8-gr8`**, **`FreeToken`**, **`tandem.cpp`**, and **`ggml-org/llama.cpp`**. Because custom multi-engine builds diverge too far for clean upstream PRs, every verified tune is organized across **three layers**:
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
| **Spill & Safety Gate** | **`0` spilling kernels (`LOCAL:0`)** across **`11,211` active main / `16,464` active w/ vision / `27,825` total main CUDA kernels** (`cuobjdump --dump-resource-usage`, build `2bc4e12`, `12` unified profiles `#1–#12`) + **`0` live pre-`ACQBULK` PDL loads** + **strict `KL = 0.0` / `0-ULP` lossless gate** + Win11 EcoQoS `0x1|0x4` + CUDA 13.5 cuBLAS `6854729` & `ptxas 13.x` safety fixes across all 4 live engines (**`strata-basalt.exe` v0.11.0+ [`5,012` + `30` vis]**, **`strata-maya.exe` [`3,453` + `5,223` vis]**, **`maya-hy4f.exe` [`2,087`]**, **`strata-inkling.exe` v0.2.42+ [`659`]**) + 4 archived engines (`16,614`) |

---

## Phase 23 Unified 12-Profile Progression Snapshot (Waves 11–12 · 48-Repo / 2,533-PR Audit, `2bc4e12`)

<img src="charts/waves11-12-breakthroughs.png" alt="Phase 23 Waves 11–12 Breakthroughs — Live Hybrid MoE Surge, Basalt v0.11.0+ Records & Boot/VRAM Efficiency" width="940" />

| # | Unified Profile *(Uncensored + Vision)* | Workload | Prior Baseline *(Pre-Wave 11 / W10)* | **Phase 23 Now (`2bc4e12`, Idle GPU)** | Verified Gain / Highlight |
|---:|---|---|---:|---:|---|
| **1** | **Inkling-2-Mini** *(SQ-20, 256K)* | Live 256-tok code · 4K / 64K dec | `284–301` live · `599.4` / `392.5` | **`301.6–311.7`** live · **`599.4`** / **`392.5`** | **`+3.5–9.7%`** live · Strata `v0.2.42+` **`178/178`** `serve_patches` (`STRATA_ORJSON=1`, `#11391`) |
| **2** | **Hy4-Flash 220B** *(IQ2_XXS, 256K)* | Live 256-tok code · boot · VRAM hit | `51.3–52.1` · `49.6s` · `0.753` hit | **`59.9` cold / `88.0` warm / `65.4` samp** · **`45.8s`** · **`0.839`** hit | **`+16.8%` cold / `+72%` warm** · **`-176.3 MiB` `0-ULP` BF12+CSR** · fused `ablate_hc` (`-81` lnch) · fast `top_p` |
| **3** | **GLM-5.3-Flash 321B** *(Maya-M, 128K)* | Live 256-tok code · boot · DFlash2 | `12.5–13.4` live · `70.8` math | **`17.5` cold / `21.0` warm / `18.6` samp** · `33.0s` · `92.5%` acc | **`+31–57%` vs W10 (`+150%` vs pre-W8)** · `#2014 vec4_ok` GPU sampler (`~151×` less atomics) · purged `WIN_PRIO` |
| **4** | **DeepSeek-V4.1-1214** *(IQ2_XXS, 128K)* | Boot · live 256-tok · peak · drafter | `20.0s` · `15.4` live · `1.48 ms` | **`11.9s`** · **`25.0` cold / `33.8` warm** · **`48.9` peak** · **`1.21 ms`** | **`1.7×` boot** · **`+62–119%` live (`3.18×` peak!)** · `#4484` single host-VMM · `#4422` (`-92.7 MiB`, `57/384` VRAM) |
| **5** | **Swift-Qwen4 35B** *(Heretic, 1M + LoRA)* | `pp16K` · struct · conv · prose | `40.5K` · `1,595` · `862–915` · `575` | **`40,476`** · **`1,629.1`** · **`879–956`** · **`644.3`** | **NEW RECORDS** (**`+12.1%` prose**, **`1,629` struct**) · `PleAsync` + PDL2 + `STREAM_L2` + `#3723` Big16 |
| **6** | **Qwen4 Unbound Q8** *(1M Q8 PLE RAM)* | `pp16K` · struct · conv · prose | `40.5K` · `1,607` · `658` · `590` | **`39.8–40.5K`** · **`1,611.1`** · **`712–734`** · **`593.9`** | **NEW `conv` (`+11.6%`) & `struct` (`1,611`) RECORDS** · `PleAsync` + PDL2 + 170-SM `dense_sk` |
| **7** | **Muse-Glimmer 30B Base** *(NVFP4, 512K)* | `pp16K` · struct · conv · prose | `14.6K` · `1,727` · `328` · `237` | **`14,630` pk** · **`1,652`** · **`320.6`** · **`230.4`** (`3s`) | `84d2c9d37` bounded single-card prompt KV slices (`stage_cells=0`) + `#4301` + grammar/tool guard suite |
| **8** | **Mistral-5-Nano 95B Spellbreak** *(256K)* | Boot · `pp8K` · struct · conv · prose | `21s` · `11,949` · `1,177` · `242` · `262` | **`11s`** · **`12,946`** · **`1,401.4`** · **`257.8`** · **`288.3`** | **ALL-TIME RECORDS** (**`2.0×` boot**, **`+19.1%` struct**, **`+10%` prose**, **`+8.3%` pp8K**) · Spellbreak `KL=0.00001` |
| **9** | **Muse-Glimmer + Engram L1 V3** *(512K, `64M`)* | `pp16K` · struct · conv · prose | `14,227` · `1,857` · `323` · `214` | **`14,301` pk** · **`1,829–1,850`** · **`328–331`** · **`215.4`** (`3s`) | **NEW `pp16K` (`14,301`) & `prose` (`215.4`) RECORDS** · `84d2c9d37` bounded KV + single-GPU `cuda_launch` |
| **10** | **Mistral-5 Spellbreak + Engram V3** *(256K, `1M`)* | Boot · `pp8K` · struct · conv · prose | `22s` · `11,523` · `1,143` · `222` · `231` | **`10s`** · **`11.5–12.3K`** · **`1,277–1,321`** · **`238.0`** · **`258.8`** | **NEW `10s` BOOT (`2.2×`) & `conv` (`+7.2%`) RECORDS** · **`+15.6%` struct** · **`+12.0%` prose** |
| **11** | **Swift-Qwen4 + Clean-Room Engram V3** *(1M, `32M`)* | `pp16K` · struct · conv · prose | `18.7/38.2K` · `1,575` · `973` · `610` | **`21.9/38.3K`** · **`1,597.4`** · **`1,146.5`** · **`639.6`** | **ALL-TIME RECORDS ON ALL 4 METRICS** (**`+17.8%` conv `79.2%` acc — crushes base `#5`!**) |
| **12** | **Qwen4 Unbound Q8 + Clean-Room Engram V3** *(1M, `ram`+`32M`)* | `pp16K` · struct · conv · prose | `23.1/37.5K` · `1,559` · `739` · `574` | **`22.4/37.4K`** · **`1,604.7`** · **`694.1`** · **`587.5`** | **NEW `struct` (`1,605`, `+2.9%`) & `prose` (`588`, `+2.4%`) RECORDS** · `96.3%` DFlash2 acc |

*All Phase 23 upgrades pass strict lossless verification (`KL = 0.0` / `0-ULP` target math, **`11,211` active main / `16,464` active w/ vision / `27,825` total main kernels `LOCAL:0`**, `--seed 42` idle-GPU parity, `518/518` Hy4 fast-`top_p` + `456/456` Maya `vec4_ok` + `371M` BF12+CSR bit-exact tests, live `17*23 → 391` smoke tests, and 3-way causal Engram controls).*

---

## Clean-Room DeepSeek Engram L1 V3 Grafts (`#9–#12`) & `0-ULP` Runtime Overhaul

<img src="charts/engram-l1-v3-overhaul.png" alt="Phase 22 Clean-Room Engram L1 V3 (#9–#12), Q8_0 PLE RAM (#6) & 0-ULP Runtime Overhaul" width="940" />

- **Zero Extra Donor GB:** Profiles `#9–#12` read DeepSeek-V4.1's `IQ4_NL` Layer-1 Engram table (`384,006,168` rows × `144 B/row`) directly out of our existing local DeepSeek-V4.1 `.basalt` section `[10]` via `O_DIRECT` — **`0` extra donor GB on disk**.
- **Clean-Room RTX 5090 Qwen4-35B Adapter (`#11/#12`):** No public Qwen4-35B Engram adapter existed; we discovered `layers[1]` post-PLE stream `s3` carries ~10× higher RMS (`0.1089` vs `0.0095–0.0193`), trained a `48.04 MiB` V3 adapter on a single RTX 5090 (`614,400` tokens, 2-phase `tau=0` anti-collapse curriculum, `62.7 MiB` VRAM), and verified **`-0.1900 NLL` at `876×` selectivity** (`tau=0.95, alpha=10.0`, `act_s = 0.0081%`, `0/16` shuffled diffs) transferring across BOTH `Swift-Qwen4 Dual-Cyber v4` (`#11`, `IQ4_NL` PLE) and `Qwen4 Unbound v1.4 Q8` (`#12`, `Q8_0` PLE).
- **`0-ULP` Engram Runtime Overhaul (`strata-basalt.exe a246729e9925`):** Raising `core::sm_upload_mapped` cutoff `256 → 512 KiB` (keeping `T=11..16` DFlash2 verify windows off the Win11 WDDM copy engine), lock-free 8-thread `Tokenizer::encode_with_scratch(..., parse_special=false)` + L1D stack-buffered `IQ4_NL` dequant + FP64 `norm_e` RMSNorm, `PleReader` NVMe `QD=1024` + `kEngramPromptTile=512` 4-slot async prefill ring (zero `cudaStreamSynchronize` drains), and `32M`/`64M` lazy row caches eliminated ~95% of host/I/O overhead — pushing **`#9` to an all-time `1,857 tok/s` struct record** and lifting **`#11` (`973` conv / `610` prose) and `#12` (`739` conv)** past their non-Engram base profiles via **`+5.7` to `+5.9 pp` higher DFlash2 acceptance**!

---

## Dec 6–24 Phases 6–23 Verified Old → New Speedups

### Decode Throughput (tok/s)

| Profile & Workload | Engine | Old (tok/s) | New (tok/s) | % Increase | Key Optimization & Verification |
| :--- | :---: | --: | --: | --: | :--- |
| **`#9` Muse-Glimmer + Engram L1 V3** (`512K`, `64M` cache, **P22–23**) | `strata-basalt` | `1,638` struct / `262` conv / `176` prose *(pre-overhaul)* | **`1,857` pk / `1,850` W12 struct** · **`331` conv** · **`215.4` prose** (`3s` boot) | **`+13.4%` struct** / **`+26.3%` conv** / **`+22.4%` prose** | **Phase 22–23 (`cfde1acfb294`, `5,012` kernels `LOCAL:0`):** **NEW OVERALL RECORD** (`14,301` pp16K & `215.4` prose records!) via `84d2c9d37` bounded prompt KV + `sm_copy` 512 KiB + 8T BPE/RMSNorm + `QD=1024` + 4-tile async ring + `64M` cache |
| **`#7` Muse-Glimmer-1.5-30B Base** (`512K` INT8 KV, **P22–23**) | `strata-basalt` | `1,010.7` struct / `288.7` conv / `137.5` prose (`18s` ld) | **`1,727.2` pk / `1,652` W12 struct** · **`321–328` conv** · **`230–237` prose** (`3s` ready!) | **`+70.9%` struct** / **`+72.4%` prose** / **`6×` load** | **Waves 8A–12A (`cfde1acfb294`):** `84d2c9d37` bounded prompt KV + `#4323` bitonic `top_k<=64` + `#4324` + `e7e642bb1` `0..512K` single graph + `DiffMirror` v2 + full grammar/tool guard suite |
| **`#5` / `#11` Swift-Qwen4 1M + Clean-Room Engram V3** (`--ple-io ram --lora hermes`, **P23 W12A**) | `strata-basalt` | `#5`: `866` init · `#11`: `1,326` st / `785` cv / `475` pr | **`#5`: `1,629` st / `956` cv / `644` pr** · **`#11`: `1,597` st / `1,147` cv / `640` pr** | **`#11`: `+20.5%` st / `+46.1%` cv / `+34.7%` pr** | **Phase 23 (`cfde1acfb294`):** `PleAsync` `ar_on` overlap + `after_combine4` PDL2 + `gdn_commit` `STREAM_L2` + `#3723` Big16 + 170-SM `dense_sk` + single-GPU `cuda_launch`; **`#11` `1,146.5` conv (`79.2%` acc) CRUSHES base `#5`!** |
| **`#6` / `#12` Qwen4-35B Unbound v1.4 Q8 1M + Engram V3** (`--ple-io ram --draft-vocab 24k`, **P23 W12A**) | `strata-basalt` | `#6`: `1,509` st / `581` cv / `491` pr · `#12`: `1,384` st / `543` cv | **`#6`: `1,611` st / `734` cv / `594` pr** · **`#12`: `1,605` st / `694–739` cv / `588` pr** | **`#6`: `+26.3%` cv / `+21.0%` pr** · **`#12`: `+16.0%` st / `+39.2%` pr** | **Phase 23 (`cfde1acfb294`):** `20.3 GiB` `Q8_0` PLE in RAM + `PleAsync` + PDL2 + `STREAM_L2` + `#3723` Big16 (`96.3%` DFlash2 acc on both `#6` & `#12`) |
| **`#8` / `#10` Mistral-5-Nano-95B Spellbreak Base & Engram V3** (`256K` FP8 KV, **P23 W12A**) | `strata-basalt` | `#8`: `137.1` (`nemochonk`) / `1,177` st (`W10`) · `#10`: `1,066` st | **`#8`: `1,401.4` st / `258` cv / `288` pr (`11s` bt)** · **`#10`: `1,321` st / `238` cv / `259` pr (`10s` bt)** | **`#8`: `+19.1%` st / `2.0×` bt** · **`#10`: `+23.9%` st / `2.2×` bt** | **Phase 23 (`cfde1acfb294`):** Spellbreak Zero-SFT Bounded-IPO (`KL=0.00001`) + `#4484` single host-VMM + `#4330` demand-staged prompt + 4-panel SDSA + `#4376` + `397483e56` + single-GPU `cuda_launch` |
| **`#1` Inkling-2-Mini SQ-20 256K** (`v0.2.42+`, **P23 W11C**) | `strata-inkling` | `303.2` 4K / `136.5` 64K / `278.6` live code | **`599.4` 4K / `392.5` 64K** · **`301.6–311.7` live code** (`15s` bt) | **`+97.7%` 4K / `+187.5%` 64K / `+11.9%` live** | **Wave 11C (`868f293147f8`, `659` kernels `LOCAL:0`):** Exact untouched MX8 + `#11087` WDDM fix + **`178/178` `serve_patches`** (`#11391` `watch_lock`, `#11314/#11459`, `#11177+8f301fa62`, `#11049` `STRATA_ORJSON=1`) |
| **`#2` Hy4-Flash 220B Uncensored** (`256K` Vision, **P23 W11D-1/12B**) | `maya-hy4f` | `48.1` live / `64.7s` boot / `0.753` hit | **`80–101` math** · **`59.9` cold / `88.0` warm / `65.4` samp** · **`45.8s` boot** | **`+83%` warm / `-29.2%` boot / `+8.6 pp` hit** | **Wave 11D-1 + 12B (`6d8061796a6c`, `2,087` kernels `LOCAL:0`):** **`0-ULP` BF12+CSR `output.weight` (`-176.3 MiB` -> `0.839` hit)** + **fused `kd_ar_tail_ablate_hc` (`-81` lnch, `1.33–1.45×`)** + **`PolyStrata#1101` fast `top_p` (`1.86–6.51×`)** + `#1880` AVX-512 `Q8_K` |
| **`#3` GLM-5.3-Flash 321B Maya-M** (`128K` DFlash2+V, **P23 W11B/12B**) | `strata-maya` | `7.5` init / `8.4` pre-W8 / `13.4` W10 live | **`70.8` math** (`9.44×`) · **`17.5` cold / `21.0` warm / `18.6` samp** | **`+56.7%` vs W10 (`+150%` vs pre-W8!)** | **Wave 11B + 12B (`82ab505489ba`, `3,453` kernels `LOCAL:0`):** **`#2014 vec4_ok` GPU sampler (`~151×` less atomics, `456/456` bit-exact)** + `#1880` AVX-512 `Q8_K` + `#630` + `#1748` + `#960` + **purged `WIN_PRIO`** |
| **`#4` DeepSeek-V4.1-Flash-1214 Uncensored** (`128K` IQ2_XXS, **P23 W12A**) | `strata-basalt` | `20.0s` bt / `15.4` live / `1.48 ms` df | **`11.9s` bt** · **`25.0` cold / `33.8` warm / `48.9` peak** · **`1.21 ms` df** | **`1.7×` boot / `+119%` warm / `3.18×` peak!** | **Wave 11A + 12A (`cfde1acfb294`):** `#4484` single host-VMM + **`#4422` `Q8_0` `markov_w2`/mapped `w1` (`-92.7 MiB` -> `2.80 GiB` DSpark, `57/384` VRAM, `0.46 ms` head)** + single-GPU `cuda_launch` + `#4301` |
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

## Continuous Stock → Dec 24 Phase 23 Progression Across All 8 CUDA Engines (`12` Unified Profiles `#1–#12`)

<img src="charts/continuous-speed-timeline.png" alt="Continuous Stock-to-Latest Speed Progression Across Core 6 CUDA Engines" width="900" />

<img src="charts/glimmer-mistral5-timeline.png" alt="Unified Basalt v0.11.0+ Waves 11–12 + Spellbreak + Engram L1 V3 — Muse-Glimmer (#7/#9) & Mistral-5 (#8/#10)" width="900" />

| Engine Folder | Binary (`#` Profiles / Status) | Target Models & Quantization | Context / KV | Speculative Path | Stock / Init → Phase 23 Results (`2026-12-24`, `2bc4e12`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **[`engines/basalt/`](engines/basalt/)** | **`strata-basalt.exe`** (`#4–#12`, **ACTIVE**) | **`Swift-Qwen4` `#5`/`#11`**, **`Qwen4 Unbound Q8` `#6`/`#12`**, **`Muse-Glimmer` `#7`/`#9`**, **`Mistral-5 Spellbreak` `#8`/`#10`**, **`DeepSeek-V4.1-1214` `#4`** (+ clean-room Engram L1 V3 `#9–#12`, `0` extra donor GB) | **1M** `nvfp4_rk` (`#5/#6/#11/#12`), **512K** `INT8` (`#7/#9`), **256K** `FP8` (`#8/#10`), **128K** `FP8` MLA (`#4`) | CUDA-graphed **`DFlash 2`** / **`MTP`** / **`DSpark`** + **`PleAsync`** + **`PDL2`** + **`DiffMirror` v2** + **`sm_copy` 512 KiB** | **`#9` Glimmer+E:** **`1,857` pk / `1,850` W12 st · `14.3K` pp · `215.4` pr** · **`#5` Swift:** **`1,629` st / `644` pr records** · **`#6` Q8 RAM:** **`1,611` st / `734` cv records** · **`#11` Swift+E:** **`1,147` cv (crushes `#5`!) / `1,597` st / `640` pr / `38.3K` pp** · **`#12` Q8+E:** **`1,605` st / `588` pr** · **`#8` M5 Spellbreak:** **`1,401` st / `12.9K` pp8K / `288` pr / `11s` bt** · **`#4` DS4.1:** **`11.9s` bt / `33.8` warm (`48.9` pk) / `57/384` VRAM** (**`5,012` + `30` vis kernels `LOCAL:0`**) |
| **[`engines/maya/`](engines/maya/)** | **`strata-maya.exe`** (`#3`, **ACTIVE**) | **GLM-5.3-Flash** Abliterated `Maya-M` `321B-A18B` (`IQ2_S` + 45L refusal vector + `F16` ViT, 3-tier VRAM/DDR5/NVMe) | **128K** all-GPU `INT8` NoPE-MLA + 34L KDA (`0..128K` graphed DSA) | `DFlash 2` (`Q4_K_M`, 3-seg graphs + `16C` `WIN_CPU_MERGE` + **`#2014 vec4_ok` GPU sampler**) | **`#3` Maya-M (W11B–12B):** **`70.8` warm math (`9.44×`) · live 256-tok code `17.5` cold / `21.0` warm / `18.6` sampled (`+57%` vs W10, `+150%` vs pre-W8!)** · `#2014 vec4_ok` (`~151×` less atomics, `456/456` bit-exact) · AVX-512 `Q8_K` · purged `WIN_PRIO` (**`3,453` + `5,223` vis kernels `LOCAL:0`**) |
| **[`engines/hy4-flash/`](engines/hy4-flash/)** | **`maya-hy4f.exe`** (`#2`, **ACTIVE**) | **Hy4-Flash** Uncensored `220B IQ2_XXS` Vision (`Q3_K` trunk + `IQ2_XXS` experts + `0-ULP` `BF12+CSR` head + `O_DIRECT` Engram + `BF16` ViT) | **256K** elastic `Q8` MLA (`-753 MiB` `ivg` ring) | Embedded `Q3_K` MTP + `4 MiB` `SuffixDrafter` + **`PolyStrata#1101` fast `top_p`** | **`#2` Hy4 220B (W11D-1/12B):** **`45.8s` boot (`-29%`) · live 256-tok code `59.9` cold / `88.0` warm / `65.4` sampled (`0.839` VRAM hit!)** · **`0-ULP` BF12+CSR `-176.3 MiB`** + **fused `kd_ar_tail_ablate_hc` (`-81` lnch, `1.33–1.45×`)** + fast `top_p` (`1.86–6.51×`) (**`2,087` kernels `LOCAL:0`**) |
| **[`engines/inkling/`](engines/inkling/)** | **`strata-inkling.exe`** (`#1`, **ACTIVE**) | **Inkling-2-Mini** 26.4B-A5.4B (`SQ-20` exact untouched SF4+MX8 via `MX8_TO_SF4=0`, `3×` looped = `48` visits) + `BF16` ViT | **256K** `FP8` VMM zero-copy grow (`512K`/`1M` capable) | 5L `SWA-2048` `DFlash 2` (`40.3 MiB` flat KV, CUDA-graphed, PDL) | **`#1` Inkling (v0.2.42+ W11C):** **`599.4` 4K (`+98%`) / `392.5` 64K (`+188%`) / `pp64K 16.8K` · live 256-tok code `301.6–311.7 t/s`** · **`178/178` `serve_patches`** (`#11391`, `#11314/#11459`, `#11049` `STRATA_ORJSON=1`) (**`659` kernels `LOCAL:0`**) |
| **[`engines/glimmer/`](engines/glimmer/)** | `strata-glimmer.exe` *(Archive / superseded by `#7`/`#9`)* | `Muse-Glimmer-1.5-30B NVFP4` (`52L` SWA+NoPE + optional `cvec`) | **512K** `Q8` KV / `4×128K` batch | `DFlash 2-15` + `--ngram 63` + ATEM | Superseded by Basalt `#7` (`1,727` st, `3s` boot) & `#9` Engram V3 (**`1,857` st record**); historical archive (`1,653` copy, `8,994` kernels `LOCAL:0`) |
| **[`engines/q4-lite/`](engines/q4-lite/)** | `strata-q4-lite.exe` *(Archive / superseded by `#5`/`#6`)* | `Qwen4-35B-A3B NVFP4` & Looped `T=3` (`72L`) | **256K–1M** BasinKV Rotated `INT8` / `--kv e8` | Causal block-input `DFlash 2` (`106K` head) | Archive reference: `402.5 → 825.4` math / `658.4` code / `300.5` Looped wall (`3,716` kernels `LOCAL:0`) |
| **[`engines/qfn/`](engines/qfn/)** & **[`engines/q35-dense/`](engines/q35-dense/)** | `strata.exe` *(Archive)* | `Qwen3.8 Gyro-S v3` (`#7`/`#8` hist.) & `Qwen3.8-27B Dense` (`Q6_K` / `QUASAR`) | **256K** streamed `INT8` / `FP4` | `DFlash 2` / `looped-v3-uncal` / `MTP-4` | Archive reference: Gyro-S `439.5` warm math, Looped `T=2` `161.9`, Q35 `173.1` code / QUASAR `801.6` (`15.4×`, `3,627` kernels `LOCAL:0`) |
| **[`engines/nemochonk/`](engines/nemochonk/)** | `strata-nemochonk.exe` *(Archive / superseded by `#8`/`#10`)* | `Mistral-5-Nano-95B` Uncensored Strata (`72→40` fused blocks + `cvec`) | **64K / 128K** `FP8` + `--prompt-cache` | Built-in `MTP-3` (`T>0` sampled) | Superseded by Basalt `#8` (`1,309–1,411` st, `18.6K` pp32K) & `#10` Engram V3 (`1,209` st, `12.2K` pp8K); archive (`135.3` T=0.7, `277` kernels `LOCAL:0`) |

---

## 1,857 Glimmer+Engram, 1,629 Swift (#11 1,147 Conv!), 1,611 Q8 RAM, 1,401 Spellbreak & Visual Receipts

<img src="charts/qwen4-basinkv-looped-progression.png" alt="Qwen4-35B-A3B NVFP4 #5 Swift 1,629, #6 Q8 RAM 1,611, #11–#12 Clean-Room Engram L1 V3 (1,147 Conv!) and Looped T=3 Progression" width="880" />

<img src="charts/all-engines-overview.png" alt="All 8 Tuned CUDA Engines Throughput and Memory Tier Placement on RTX 5090 + 9950X3D (Phase 23)" width="880" />

<img src="charts/before-after-speedups.png" alt="Stock vs Tuned Speedup Receipts Across All 8 CUDA Engines (Phase 23)" width="880" />

<img src="charts/phase4-gains.png" alt="Dec 24 Phase 23 Waves 11–12 Breakthrough Speedups and Long-Context Prefill" width="880" />

```text
Profile / Model                                 Before -> Phase 23 Tuned (tok/s)           Gain (Phase 23 · 2bc4e12, 16,464 active / 27,825 main LOCAL:0)
#9  Muse-Glimmer + Engram L1 V3 (512K, 64M)     1,638 st / 6.7K pp -> 1,857 pk / 14.3K pp  +13.4% st (RECORD) / +113.4% pp / 331 cv / 215.4 pr (RECORD)
#7  Muse-Glimmer Base 512K (W12A)               1,011 st / 11.9K   -> 1,727 pk / 14.6K pp  +70.9% st / 321-328 cv / 230-237 pr (84d2c9d37 bounded KV)
#5  Swift-Qwen4 1M + Hermes LoRA (W12A)         866 st / 575 pr    -> 1,629 st / 644 pr    NEW RECORDS (+12.1% prose, 1,629 struct) / 956 cv / 40.5K pp
#6  Qwen4 Unbound Q8 1M (--ple-io ram, W12A)    1,509 st / 581 cv  -> 1,611 st / 734 cv    NEW RECORDS (+26.3% conv, 1,611 struct) / 594 pr / 40.5K pp
#11 Swift-Qwen4 + Clean-Room Engram V3 (W12A)   785 cv / 19.4K pp  -> 1,147 cv / 38.3K pp  ALL-TIME RECORDS (+46% cv 79.2% acc, 1,597 st, 640 pr — beats #5!)
#12 Qwen4 Unbound Q8 + Engram V3 (W12A)         1,384 st / 422 pr  -> 1,605 st / 588 pr    NEW RECORDS (+16% st 96.3% acc, +39% pr) / 694-739 cv / 37.4K pp
#8  Mistral-5 Spellbreak 256K (W12A)            1,177 st / 21s bt  -> 1,401 st / 11s bt    ALL-TIME RECORDS (+19.1% st, 2.0x boot, 12.9K pp8K, 288 pr)
#10 Mistral-5 Spellbreak + Engram V3 (W12A)     1,143 st / 22s bt  -> 1,321 st / 10s bt    NEW RECORDS (2.2x boot, +15.6% st, 238 cv, 259 pr, 12.3K pp8K)
#1  Inkling-2-Mini 256K (v0.2.42+ W11C)         279 lv / 137 64K   ->   312 lv / 393 64K   +11.9% live / +187.5% 64K / 599@4K / 178/178 serve_patches
#2  Hy4-Flash 220B Uncensored (W11D-1/12B)      52 lv / 64.7s bt   ->  88 warm / 45.8s bt  +72% warm (60 cold, 65 samp) / -29% bt / -176M BF12+CSR (0.839 hit)
#3  GLM-5.3 Maya 321B (W11B/12B)                8.4 pre / 13.4 W10 ->  21.0 wm / 17.5 cld  +57% vs W10 (+150% vs pre-W8!) / 18.6 samp / #2014 vec4_ok / 70.8 math
#4  DeepSeek-V4.1-1214 (W11A/12A + Donor)       15.4 lv / 20s bt   ->  33.8 wm / 11.9s bt  +119% warm (25 cold, 48.9 peak!) / 1.7x boot / -93M DSpark (57/384)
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

- **[`METHODOLOGY.md`](METHODOLOGY.md)** — Verification gates (`LOCAL:0` across **`11,211` active main / `16,464` active w/ vision / `27,825` total main kernels** across all 8 CUDA engines, SASS PDL order check, FP16/KL parity, 3-way causal Engram controls, mirrored ABBA discipline) and the complete **"Do Not Re-Try" / Bisected Regression Ledger** (Phases 6–23 `G6-09..G23-04`: incl. `G23-01` reverted multi-threaded RAM PLE decode `BASALT_PLE_MT_MIN=96/64`, `G23-02` purged hidden `MAYA_GLM_WIN_PRIO`, `G23-03` discrete high-SM `dense_sk` + single-GPU `cuda_launch`, `G23-04` clean idle-GPU verification discipline).
- **[`profiles/profiles.template.json`](profiles/profiles.template.json)** — Active **`12` unified Uncensored+Vision profiles (`#1–#12`: Inkling-2-Mini 256K, Hy4-Flash 220B, GLM-5.3 Maya-M 321B, DeepSeek-V4.1-1214, Swift-Qwen4 1M, Qwen4 Unbound Q8 1M `--ple-io ram`, Muse-Glimmer Base 512K, Mistral-5 Spellbreak 256K, plus Engram L1 V3 profiles `#9` Muse-Glimmer, `#10` Mistral-5 Spellbreak, `#11` Swift-Qwen4, `#12` Qwen4 Unbound Q8)** with machine-local paths replaced by `<MODELS_DIR>`, `<STRATA_DATA_DIR>`, `<CACHE_DIR>`, and `<WORK_DIR>`.
- **[`profiles/amd-vulkan-suffix/`](profiles/amd-vulkan-suffix/README.md)** — Community Radeon 8060S (Ryzen AI Max+ 395 / Mesa RADV Vulkan) confirmed-suffix drafting benchmark (`Laguna-S 2.1 Q5 + DFlash`, `56.2 → 100.2 tok/s` copy, `53.2 → 76.2 tok/s` one-line edit) by `@Mainkill1` ([PR #1](https://github.com/IronWolve/strata-llm-speed-tunes/pull/1)), with stdlib `replay.py` fixtures and side-by-side RTX 5090 CUDA `sm_120a` replication (`959–999 tok/s` copy/repeat, `805.5 tok/s` 7.1K long-edit).
- **[`charts/`](charts/)** — **`18` dark-theme charts**: **`6`** updated Dec 24 Phase 23 showcases (`tunes-hero-progression.png`, **NEW `waves11-12-breakthroughs.png`**, `engram-l1-v3-overhaul.png`, `continuous-speed-timeline.png`, `glimmer-mistral5-timeline.png`, `qwen4-basinkv-looped-progression.png`), **`6`** updated multi-engine charts (`all-engines-overview.png`, `before-after-speedups.png`, `phase4-gains.png`, `hybrid-tier-breakdown.png`, `q35-qfn-scaling.png`, `maya-1socket-ab.png`), plus **`6`** legacy deep-dive charts.

---

## Attribution & License Note

All source excerpts in `engines/*/src/` cite their original upstream project, file path, and base commit SHA. This repository publishes **focused optimization snippets, configuration templates, and engineering playbooks**—not full redistributions of upstream inference engines. Please respect the respective licenses of each upstream project when integrating snippets.
