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

<img src="charts/tunes-hero-progression.png" alt="Strata-Port Continuous Speed Tuning Progression — Stock Baselines to Dec 22 Phase 19 Across 9 CUDA Engines" width="940" />

Cross-engine performance tuning playbooks, extracted CUDA/AVX-512/Win32 source code, zero-rebuild flag recipes, and coding-agent porting briefs for running dense, looped, and massive MoE LLMs (`26B` to `321B` / `241 GiB`) fast on consumer and workstation hardware — **applicable across NVIDIA Ampere/Ada/Hopper/Blackwell, AMD ROCm/HIP, x86 AVX2/AVX-512 & ARM CPUs, and both Windows & Linux** (with primary benchmark receipts measured on a single **RTX 5090 32 GiB + Ryzen 9 9950X3D + 64 GiB DDR5 + NVMe** workstation).

> **Why This Repo Exists:** Covers all **9 tuned CUDA 13.5 `sm_120a` engines (`31,673` main kernels audited, `0` register spills `LOCAL:0`, `0` live PDL races, full CUDA 13.5 cuBLAS `6854729` + `ptxas 13.x` safety audit, consolidated into `8` unified Uncensored+Vision flagship profiles `#1–#8`, build `c82723c`)** — including **`strata-basalt-v10.exe`** (Basalt `v0.10.0` `8d6c007` + 6 open PRs for **Muse-Glimmer-1.5-30B `#7`** & **Mistral-5-Nano-95B `#8`**), **`strata-glimmer.exe`**, and **`strata-nemochonk.exe`** — plus cross-engine harvests from **`Niko1221/Strata`**, **`alesha-pro/Strata`**, **`zellige-ai/basinkv`**, **`jasontitus/loopedqwen`**, **`jesdga95/basalt`**, **`MiaAI-Lab/Qwen4-35B-RTX-PRO-6000`**, **`chenwainuo/qwen4_fast`**, **`eelbaz/sylph`**, **`Maxrio9/project-maya`**, **`ashhart/TensorFold`**, **`RustingStrata`**, **`kindlingai/tessera`**, **`iamwavecut/ninfer-all`**, **`ik_llama.cpp`**, **`exllamav3`**, **`vLLM-Moet`**, **`Noir-Lime/Strata`**, **`Strata-DS`**, **`atlas-ingine`**, **`hy4-flash-exlr8-gr8`**, **`FreeToken`**, **`tandem.cpp`**, and **`ggml-org/llama.cpp`**. Because custom multi-engine builds diverge too far for clean upstream PRs, every verified tune is organized across **three layers**:
> 1. **Zero-Rebuild How-Tos (`HOWTO.md` + `profiles/`)** — exact CLI flags, env vars, load-time PEFT `--lora` recipes, OS ACL/privilege setup, and VRAM/RAM sizing rules.
> 2. **Extracted Source & Kernels (`src/`, 30+ verbatim/annotated files)** — self-contained, annotated CUDA / C++ / AVX-512 / Win32 code ready to inspect or adapt.
> 3. **Coding-Agent Porting Briefs (`AGENT-BRIEF.md`)** — copy-paste specifications you can hand to an AI coding agent to apply any optimization cleanly onto a diverged fork.

---

## Reference Hardware & Toolchain

| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 5090 — `32,607 MiB` GDDR7 @ `1,792 GB/s`, Blackwell `sm_120a`, 170 SMs, `96 MiB` L2, Gen 5 Tensor Cores |
| **Interconnect** | PCIe Gen5 x16 (`~63 GB/s` theoretical, `32.7–57.8 GB/s` sustained zero-copy H2D streaming) |
| **CPU** | AMD Ryzen 9 9950X3D — 16C / 32T Zen 5 (**CCD0: 8C + `96 MiB` 3D V-Cache**, **CCD1: 8C + `32 MiB` L3**, native 512-bit AVX-512F/BW/VL/VBMI/BITALG/VNNI) |
| **RAM / Storage** | `64 GiB` DDR5 (`63.68 GiB` usable; up to `35.8–42.2 GiB` pinned expert slabs) + Gen5 NVMe SSD |
| **Toolchain** | Windows 11 + **CUDA 13.5 (`V13.5.79`)** (`-arch=sm_120a`) + MSVC 2022 (`14.44`, `/arch:AVX2` host + isolated `/arch:AVX512` expert TUs) |
| **Spill & Safety Gate** | **`0` spilling kernels (`LOCAL:0`)** across **`31,673` main CUDA kernels** (`cuobjdump --dump-resource-usage`, build `c82723c`) + **`0` live pre-`ACQBULK` PDL loads** + **CUDA 13.5 cuBLAS `6854729` & `ptxas 13.x` `cvta.to.shared.u64` safety fixes** + Win11 system-managed pagefile `MemoryWatchdog`/`ram_guard` fix across all **9 compiled CUDA engines** (`strata-basalt-v10.exe` [`2,619`], `strata-basalt.exe` [`6,382`], `strata-q4-lite.exe`, `strata.exe`, `strata-inkling.exe`, `strata-maya.exe`, `maya-hy4f.exe`, `strata-glimmer.exe`, `strata-nemochonk.exe`) |

---

## Dec 6–22 Phases 6–19 (Basalt v0.10.0 + PLE/DS4.1/Inkling Wave) Verified Old → New Speedups

### Decode Throughput (tok/s)

| Profile & Workload | Engine | Old (tok/s) | New (tok/s) | % Increase | Key Optimization & Verification |
| :--- | :---: | --: | --: | --: | :--- |
| **`#7` Muse-Glimmer-1.5-30B NVFP4** (`512K` INT8 KV, **NEW P19 Basalt v0.10.0**) | `strata-basalt-v10` | `1,010.7` struct / `288.7` conv / `137.5` prose (`18s` ld) | **`1,651.6` struct** (`30.21` dl) · **`314.0` conv** · **`221.1` prose** (`3s` ready!) | **`+63.4%` struct** / **`+60.8%` prose** / **`6×` load** | **Phase 19 (`01fa892aee4a`, `2,619` kernels `LOCAL:0`):** Basalt v0.10.0 `8d6c007` + PRs `#4007` (+16% prompt attn), `#3996` (`--kv-host-vmm`), `#3842`, `#4001`, `#3570`, `#3759` · streamed tools & required `tool_choice` |
| **`#8` Mistral-5-Nano-95B Abliterated** (`256K` INT8 KV `--spec 8`, **NEW P19 Basalt v0.10.0**) | `strata-basalt-v10` | `137.1` greedy (`nemochonk`) / `895.5` struct (`c411390`) | **`951.7` struct** · **`196.1` prose** · **`190.3` conv** (`256K`, `20s` ready) | **`6.94×` vs nemochonk** / **`+6.3%` struct** | **Phase 19 (`01fa892aee4a`):** Single-GPU SM120 TC SDSA + TMA MXFP8 + AVX-512 sparse `W_down` + **PR `#3759` critical SSD expert `learn()` race fix** + `#3842` stale CUDA graph eviction |
| **`#6` Qwen4-35B Unbound v1.4 Q8 1M** (`--ple-io auto` & `--ple-io direct`, **NEW P19**) | `strata-basalt` | `568.5`/`1,310.6`/`413.4` (`auto`) · `438.7`/`983.9`/`386.9` (`direct`) | **`601.4`/`1,383.2`/`509.8`** (`auto`) · **`573.0`/`1,331.9`/`459.7`** (`direct`) | **`+23.3%` prose (`auto`)** / **`+30.6–35.4%` (`direct`!)** | **Phase 19 (`707e200e6a17`, `6,382` kernels `LOCAL:0`):** **`61a5d094a` 8-line solo DFlash2 PLE anchor prefetch** + `c9dfe786c` turn-end anchor across tool calls + `59b6c3a7e` 8 MiB VMM tail reclaim |
| **`#5` Swift-Qwen4-35B Heretic Dual-Cyber v4 1M** (`--ple-io ram --lora hermes`, **P19**) | `strata-basalt` | `1,418.0` struct / `21s` ready | **`1,420.4` struct** / **`17s` ready** (`40.6K` pp64K) | **`-19%` load** / `+0.2%` struct | **Phase 19 (`707e200e6a17`):** Turn-end anchor (`c9dfe786c`), 8 MiB VMM chunking (`59b6c3a7e`), grammar fixes (`2773fd4cb`/`02d37c45f`/`6ddef3bdb`), 10 Python parser/serve fixes |
| **`#4` DeepSeek-V4.1-Flash-1214 Uncensored** (`conv` ABBA + new kernels, **NEW P19**) | `strata-basalt` | `25.6` conv (`270` pp4K) | **`29.0` avg conv** (`28.7–29.3`, `277` pp4K; `60.5` warm math) | **`+13.3%` conv** (`+6.6%` kernels + `+6.6%` `NO_PREFETCH`) | **Phase 19 (`707e200e6a17`):** `61857997e` (`gu2.cuh` 4 blocks/SM) + `555adadbe`/`19a5ea4a8`/`5a940254b` (AVX2/VNNI `Q8_K`/`q2`/`IQ1`) + **ABBA-confirmed `BASALT_NO_PREFETCH=1`** + route-keyed convcache + `559bbe58b` atomic pool |
| **`#29–#31` Muse-Glimmer-1.5-30B NVFP4** (`512K` copy+refactor / prose / `4×128K` batch, **NEW P18**) | `strata-glimmer` | `628.6` *(ngram 8)* | **`1,653.2` copy+refactor** (`1,077.9` wall) · **`137.5` prose** · **`160.3` 4-slot / `238.4` 8-slot** | **`+163.0%`** (**`2.63×`**) | **Phase 18 (`938174b4bb22`, `8,994` kernels `LOCAL:0`):** `--ngram 63` + DFlash2-15 tail copy + ATEM token-ID framing + `json_schema`/`late_system`/literal-tag protection + `--dflash-min-joint-p` (`18s` load) |
| **`#32–#33` Mistral-5-Nano-95B Uncensored** (`64K`/`128K` sampled `T=0.7` MTP-3 / greedy / prompt cache, **NEW P18+T2**) | `strata-nemochonk` | `76.36` *(T=0.7 pre-MTP)* / `3.23s` cold turn | **`116.87–135.27` sampled `T=0.7`** (`83–87%` acc) · **`137.1` greedy** · **`0.58s` cached turn** (`cached_tokens=2560`) | **`+53.1–77.1%`** / **`-82%` turn time** | **Phase 18 + Tier-2 (`ff76b225660b`, `277` kernels `LOCAL:0`):** **MTP-3 speculative sampling for `temp > 0` (`905646045`)**, NaN/Inf-safe `nc_sampling.hpp`, GPU Gumbel `<1.0f` clamp, background `STOP` cancel (`0.21s`), `09d0ced2c` GDP, Win32 overlapped loader (`21s` load) |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`tg struct` / `tg conv` / `tg prose` / `DiffMirror`, **P11–18 + T2**) | `strata-basalt` | `1,079.3` / `583` / `490` / `873.7` | **`1,418.7` struct / `755.2` conv / `529.8` prose / `1,500` DiffMirror** *(guided JSON `839.1`)* | **`+31.4%`** / **`+29.5%`** / **`+8.1%`** / **`+71.7%`** | **Phases 7–18 + Tier-2 (`567d4e46d3ab`, `6,382` kernels `LOCAL:0`):** 13 fresh Qwen4/GQA/FP4 PRs (`#3786–#3820`) + **Win11 system-managed pagefile `MemoryWatchdog`/`ram_guard` fix** + `DFlash2` graphs + `GateUpSmall512`/`L2::evict_first` + `tessera #3325` `walk_ff` + load-time `--lora` |
| **`#28` / `#26–#27` Swift-Qwen4-35B + `--lora hermes`** (256K / 512K / **1M**, **P15–18**) | `strata-basalt` | `1,265` struct / `19.8s` load | **`1,390.9` struct / `625.6` conv / `506.7` prose** (`12s` load) | **`+10.0%` struct / `-39.4%` load** | GPTQ NVFP4 (`KLD 0.0656`) + **zero-VRAM load-time `--lora hermes`** + Phase 18 Qwen4/QSA upgrades (`39.8K` pp16K / `38.1K` pp64K) |
| **`#22` Qwen4-35B NVFP4 256K** (`tg struct` / `conv` / `prose`, **P13–18**) | `strata-basalt` | `1,080.5` / `565` / `410.6` | **`1,352.9` struct / `711.9` conv / `513.9` prose** (`10s` load) | **`+25.2%`** / **`+26.0%`** / **`+25.2%`** | In-place `i8p_head` + `head_topk` + `BASALT_DF2_BLOCK_KEEP=0.7` + `s8 m16n8k32` INT8 QSA + Phase 18 (`38.6K` pp16K) |
| **`#9` Qwen3.8-27B QUASAR NVFP4** (`conv` / `struct` / load, **P12–18 + T2**) | `strata-basalt` | `243.1–252.2` conv / `5.1s` load | **`276.9` conv / `794.5–801.6` struct / `4.0s` load** | **`+9.8–13.9%` conv / `-21.6%` load** | **Tier-2 (`567d4e46d3ab`):** `#3801` INT8 GQA + `#3803` FP4 GQA + `#3794` `fp4_dense` + `RecTreeMode` + graphed `T>0` DFlash2 (`pp16K 14,144 t/s`) |
| **`#16` / `#19` Qwen4-35B Strata** (`#16` math/code & `#19` Looped T=3 wall, **P17–18 + T1**) | `strata-q4-lite` | `514.2` / `274.7` wall (`#19`) / `11s` ld | **`825.4` math / `658.4` code (`#16`)** · **`300.5` wall (`436.9` eng, `10s` ld `#19`)** | **`+60.5%` / `+9.4%` wall / `-9.1%` load** | **Phase 18 + Tier-1 (`bd22e4a1ff9c`, `3,716` kernels `LOCAL:0`):** Gumbel `<1.0f` clamp + NaN quant fixes + `--vram-physical` + `--hybridspec` + **6 newly wired Tier-1 env vars** (`GDN_FUSE_QK`, `DRAFT_PROBE_FULL`, `FLAGB_MEMOP`, `VRAM_FREE=physical`, `AUX_CPUS=auto`, `SELECT_TWO_PASS`) + `loop_passes=1` direct T=1 hook |
| **`#13` Hy4-Flash 220B Uncensored** (C++20 coding / warm math, **P16–18 + T2**) | `maya-hy4f` | `45.3` coding *(P16)* / `71.2` math | **`59.4` engine coding** (`51.8` wall) · **`101.2` engine warm math** (`100.8` wall, pk `103.2`) | **`+31.1%` coding / `+42.1%` math** | **Tier-2 (`eee5f7dc5d7f`, `2,072` kernels `LOCAL:0`):** **`project-maya#2007` Zen5 AVX-512 `vpmovqd` sign-packing (`iq1v`/`iq2v`)**, `glm_event_wait.hpp` Windows spin fix, MCP `::` HTTP 400 fix, `#1794` multi-tool loop-guard + P17 fused iHC+RMSNorm & CCD/LPT |
| **`#14` GLM-5.3-Flash 321B Maya-M** (warm math / warm OS-cache load, **P13–18 + T2**) | `strata-maya` | `35.0` *(P13)* / `28.0s` load | **`63.1` warm math** (`96.6%` acc) · **`14.0s` warm load** · `42.2` warm code | **`+80.3%` math / `-50.0%` load** | **Tier-2 (`f47860ae7797`, `3,439` kernels `LOCAL:0`):** **`project-maya#2007` Zen5 AVX-512 `vpmovqd`**, `glm_event_wait.hpp`, MCP `::` + `#1794` + P17 dual-CCD barrier & LPT MoE |
| **`#15` DeepSeek-V4.1-1214 Uncensored** (cold / warm code / warm math, **W3 + P17–18 + T2**) | `strata-basalt` | `23.1` / `31.6` code · `37.2` math | **`24.1` cold / `38.6` warm code** (`91.4%` acc) · **`60.5` warm math** | **`+22.2%` warm code / `+62.6%` warm math** | **Tier-2 (`567d4e46d3ab`):** LUT Engram + L1 overlap + 1× embed GPU broadcast (`ed48b252d`/`a5cca2f97`) + compact CPU D2H (`2f3e47f9d`) + `#3772`/`#3784`/`#3793`/`#3817` + P17 `16-CTA copy_from_mapped` (`0.1%` SSD) |
| **`#7` Qwen3.8-Flash-Next Gyro-S v3** (warm math / coding, **W7 + P17**) | `strata` (`qfn`) | `270.4` *(base)* / `397.4` & `223.2` *(A/B)* | **`439.5` warm math / `239.9` coding** (`+280 MiB` free) | **`+10.6%` math / `+7.5%` code** | `DENSE_I8_TC_K512/FUSE`, `GDN_PIPE_T8`, `DF2_KV_FUSE/ATTN_SPLIT`, `STRATA_QSA_SPLIT_ATTN=1` + `FUSE_Q8=1`, `CUDA_STACK_BYTES=256`, `<think>`-gated LoopCD |
| **`#1` Inkling-2-Mini 256K** (warm budgeted math / Turn-2 KV, **W4 + P17**) | `strata-inkling` | `573.9` *(W7)* / `0` Turn-2 reuse | **`619.9` warm budgeted math** *(pk `717.1`)* / **`1,029/1,029` Turn-2 KV reuse** | **`+8.0%` warm math / `0→1,029` KV** | `W4-03` DFlash2 Turn-2 KV reuse fix, `W4-01` `hold_budget` disarm, exact FMA RoPE + `STRATA_INK_MIX_DECODE` |
| **`#10` Qwen3.8-27B Dense GGUF `Q6_K`** (cold math / coding / VRAM, **W5 + P17**) | `strata` (`q35`) | `140.3` / `146.5` / `1,574 MiB` free | **`150.3` math / `173.1` coding** · **`2,067 MiB` free** | **`+7.1%` math / `+18.2%` code / `+493 MiB`** | `W5-03` `+371 MiB` free VRAM + unified `min_p` + `STRATA_PLE_COMPACT=1` & `STRATA_CUDA_STACK_BYTES=256` |
| **`#25` / `#23` Qwen4-35B Looped `T=3` 72L** (1M `nvfp4_rk` / 256K) | `strata-basalt` | `212.2` *(`#21` spill)* / `656.4` | **`667.3`** *(`310–324` @ 462K)* / **`691.4`** | **`+214.5%`** / **`+5.3%`** | Zero-LoRA Looped `T=3` + 1M all-VRAM `nvfp4_rk` + cuBLAS `6854729` fix (`100%` 462K recall, `8.8 GiB` free) |
| **`#4` Inkling-2-Mini Unbound v3.1** (coding & budget fix, **P16–18**) | `strata-basalt` | `423.6` *(P14)* | **`500.2`** (`91.1%` acc; `640.3` ans) | **`+18.1%`** | PR `#2519` thinking-budget fix + `T>0` graphed DFlash2 + Tier-2 Inkling-2 fixes (`7bb654014`/`88b591143`/`f5d72d718`) |

### Long-Context Prompt Prefill Throughput (tok/s — NOT Decode)

| Profile & Prompt Depth | Engine | Old Prefill (tok/s) | New Prefill (tok/s) | % Increase | Key Optimization & Verification |
| :--- | :---: | --: | --: | --: | :--- |
| **`#6` Qwen4-35B Unbound Q8 1M** (`pp16K` `--ple-io auto`, **NEW P19**) | `strata-basalt` | `21,462` | **`41,074`** (`38,378` wall) | **`+91.4%`** | Phase 19 `strata-basalt.exe` (`707e200e6a17`) + `61a5d094a` PLE prefetch + `59b6c3a7e` 8 MiB VMM chunking |
| **`#8` Mistral-5-Nano-95B 256K** (`pp16K` / `pp64K`, **NEW P19 Basalt v0.10.0**) | `strata-basalt-v10` | `1,420` (`nemochonk` pp2K) / `16,254` & `16,957` (`c411390`) | **`17,194` pp16K / `18,711` pp64K** | **`+5.8%` / `+10.3%`** (**`13.2×` vs nemochonk!**) | Basalt v0.10.0 `8d6c007` SM120 TC SDSA + TMA MXFP8 + `#3842`/`#3570`/`#3759` |
| **`#7` Muse-Glimmer-1.5-30B 512K** (`pp16K`, **NEW P19 Basalt v0.10.0**) | `strata-basalt-v10` | `11,878` (`c411390`) | **`13,018`** (`pp64K 9,623`) | **`+9.6%`** | Basalt v0.10.0 `8d6c007` + **PR `#4007`** (+16% prompt attention kernel, bit-identical) |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`pp64K` / `pp16K` / `pp24.8K` live, **P16–18 + T2**) | `strata-basalt` | `33,689` *(P14 64K)* / `22,444` *(P6)* | **`41,326` pp64K** (`39,895` pp16K, `40,983` live 24.8K) | **`+22.7%` 64K** / **`+82.6%` vs P6** | Phase 18 Qwen4 prefill + `#2605+#2606` direct-decode NVFP4 prefill + fused BF16→FWHT→NVFP4 KV append + 2-pass QSA top-512 (`>24K`) |
| **`#28` / `#26` Swift-Qwen4 + `--lora hermes`** (`pp16K` / `pp64K` 1M / `pp24.8K` INT8, **P16–18**) | `strata-basalt` | `36,894` *(INT8 16K)* / `33,689` *(P14 64K)* | **`39,800` pp16K / `38,132` pp64K** (`#28` P18) · **`37,950` INT8 24.8K** (`#26`) | **`+7.9%` 16K / `+13.2%` 64K** | Phase 18 + `s8 m16n8k32` INT8 Tensor-Core QSA prompt attention (`12s` load, down from `19.8s`) |
| **`#22` Qwen4-35B Basalt 256K** (`pp16K` / `pp64K`, **P14–18**) | `strata-basalt` | `33,219` / `31,196` | **`38,602` pp16K / `36,866` pp64K** (`10s` load) | **`+16.2%` / `+18.2%`** | Phase 18 + `mxf8f6f4` + `RopeDekker32` + pipelined `union_attn` + `s8 m16n8k32` INT8 QSA |
| **`#33` / `#32` Mistral-5-Nano-95B** (`pp2048` / multi-turn prompt cache, **NEW P18+T2**) | `strata-nemochonk` | `845` *(init)* / `2.6s` cold TTFT | **`1,419.7` pp2048 (`#33`) / `1,400.2` (`#32`)** · **`0.3s` cached TTFT** (`2,560c`) | **`+68.0%` pp / `-88%` TTFT** | `09d0ced2c` GDP CUDA graphs + `--chunk 512 --prompt-cache` + `nemochonk_server.py` `DONE` cache telemetry fix |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`pp256K` / `pp512K` / `pp768K`, **P10–18**) | `strata-basalt` | `21,910` / `19,084` / *N/A* | **`33,511`** / **`28,070`** / **`24,971`** | **`+52.9%`** / **`+47.1%`** / **`799K` in `32s`** | 2-level 2M `qsa_topk_part` + 2-pass QSA top-512 + `<=48 MiB` L2 compact `sel_stride` + FP8 QSA scorer |
| **`#15` DeepSeek-V4.1-Flash** (`pp65536` / `pp32768` / `pp2.7K` live, **W7 + P17–T2**) | `strata-basalt` | `1,270` / `1,006` / `252` | **`1,900`** *(pk `2,019`)* / **`1,419`** *(pk `1,463`)* / **`286.4` live 2.7K** | **`+49.6%`** *(pk **`+59.0%`**)* / **`+13.7%` 2.7K** | `BASALT_LAYER_MAJOR=1` (`0` extra VRAM) + SM120 MXFP4 TC Indexer + Split-K FP16 TC MQA + coalesced `gather_q8` MMQ |
| **`#16` Qwen4-35B Strata Prefill** (`pp6.5K` / `pp110K`, **W7 + P17–T1**) | `strata-q4-lite` | `14,499` *(P16)* / `15,594` *(W7)* | **`16,512–16,660` (`pp6.5K`)** / **`16,017`** *(110K)* | **`+5.9–6.8%` vs W7** / **`+14.9%` vs P16** | Free-Half `STRATA_PROMPT_ATTN_P2=3` + `STRATA_SELECT_F16=1` + `STRATA_GDN_FUSE_QK=1` (now wired on `#16–#21`) |

---

## Continuous Stock → Dec 22 Phase 19 Progression Across All 9 CUDA Engines (`8` Flagship Uncensored+Vision Profiles)

<img src="charts/continuous-speed-timeline.png" alt="Continuous Stock-to-Latest Speed Progression Across Core 6 CUDA Engines" width="900" />

<img src="charts/glimmer-mistral5-timeline.png" alt="Basalt v0.10.0 Leap (Engine 9) — Muse-Glimmer-1.5-30B (#7) & Mistral-5-Nano-95B (#8)" width="900" />

| Engine Folder | Binary (`#` Profiles) | Target Models & Quantization | Context / KV | Speculative Path | Stock / Init → Tuned Results (`2026-12-20`, `a5448a6`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **[`engines/glimmer/`](engines/glimmer/)** *(NEW)* | `strata-glimmer.exe` (`#29–#31`) | **`Muse-Glimmer-1.5-30B NVFP4 Vision`** (`52L` = `39` SWA-2048 RoPE + `13` NoPE Global + GPU ViT + optional Uncensored cvec `#30`) | **512K** `Q8` KV (`#29–#30`), **`4×128K`** batched (`#31`) | CUDA-graphed **`DFlash 2-15`** + **`--ngram 63`** tail copy + `--dflash-min-joint-p` + ATEM token-ID framing | **512K (`#29`, P18):** **`1,653.2` copy+refactor engine (`1,077.9` wall, `2.63×` vs ngram 8) / `137.5` prose engine (`117.1` wall) / `18s` load** · **Batched (`#31`):** `160.3` 4-slot / `238.4` 8-slot · `json_schema` / `late_system` / literal-tag protection (`8,994` kernels `LOCAL:0`) |
| **[`engines/nemochonk/`](engines/nemochonk/)** *(NEW)* | `strata-nemochonk.exe` (`#32–#33`) | **`Mistral-5-Nano-95B-A7B Uncensored Strata`** (`72` sublayers → `40` fused blocks = `32` GDP + `8` DSA, `28×512` MXFP4 MoE + `q6all` dense + NCV1 cvec) | **64K** (`#32`, `257/512` VRAM slots) & **128K** (`#33`, `247/512` slots) FP8 DSA+GDP KV + `--prompt-cache` | Built-in **MTP-3** (greedy **and sampled `T>0`**, `905646045`) + `09d0ced2c` GDP CUDA graphs | **128K (`#33`, P18+T2):** **sampled `T=0.7` `76.4 → 116.9–135.3` (`+53–77%`, `83–87%` acc!) · greedy `119.0–137.1` · `pp2048 1,419.7` (`+68%`) · multi-turn cache `3.23s → 0.58s` (`cached_tokens=2560`) · background `STOP` cancel (`0.21s`) · `21s` load** (`277` kernels `LOCAL:0`) |
| **[`engines/basalt/`](engines/basalt/)** | `strata-basalt.exe` (`#4–#6`, `#9`, `#15`, `#22–#28`) | **`Qwen4-35B-A3B NVFP4`** (`#22–#25`), **`Swift-Qwen4-35B + --lora hermes`** (`#26–#28`), **`Qwen3.8-27B QUASAR`** (`#9`), **`Inkling Unbound v3.1`** (`#4`), **`Cyber v2`** (`#5–#6`), **`DeepSeek-V4.1-1214 Uncensored`** (`#15`) | **1M ALL-VRAM `nvfp4_rk`** (`#24–#25/#28`), **256K/512K `INT8`** (`#22/#23/#26/#27/#9`), **256K/1M** `FP8`/`NVFP4` (`#4–#6`), **128K** MLA (`#15`) | CUDA-graphed **`DFlash 2`** (1–64 slots, `walk_ff` guided JSON) + **in-place `i8p_head`** + **`DiffMirror`/`JsonCopy`** + **DS41 DSpark** | **1M `#24` (P18+T2):** **`1,418.7` struct / `755.2` conv (`+29.5%` vs P16) / `529.8` prose / `41.3K` pp64K / `1,500` DiffMirror / `3,988` 64-slot pk** · **Swift `#28`:** **`1,390.9` struct / `39.8K` pp16K / `12s` load** · **`#22` 256K:** **`1,352.9` struct / `711.9` conv / `10s` load** · **QUASAR `#9` (T2):** **`4.0s` load (`-21.6%`) / `276.9` conv (`+14%`) / `801.6` struct** · **DS41 `#15` (T2):** LUT Engram + compact D2H + `60.5` warm math / `38.6` code · **Win11 pagefile `MemoryWatchdog`/`ram_guard` fix** (`6,382` kernels `LOCAL:0`) |
| **[`engines/q4-lite/`](engines/q4-lite/)** | `strata-q4-lite.exe` (`#16–#21`) | **Qwen4-35B-A3B NVFP4** (`10,240` all-GPU experts + FP8 PLE) & **Looped `T=3`** (`72` eff. L, `delta_rms_match`), elastic GPU Vision | **256K / 512K / 1M** **BasinKV Rotated `INT8`** + opt-in **`--kv e8` / `e8_asym`** | Causal block-input `DFlash 2` (`DF2_KV_FUSE` + `ATTN_SPLIT`, `106K` subset head, `--hybridspec`) | **256K (`#16`, P17–18+T1):** `402.5 →` **`825.4` math / `658.4` code / `16.66K` pp6k** · **Looped T=3 (`#19`, P18+T1):** **6 unwired env vars wired → `10s` load (`-9.1%`), greedy wall `274.7 → 300.5` (`+9.4%`, `436.9` engine)** + Gumbel `<1.0f` clamp + `loop_passes=1` direct T=1 hook (`3,716` kernels `LOCAL:0`) |
| **[`engines/inkling/`](engines/inkling/)** | `strata-inkling.exe` (`#1–#3`) | **Inkling-2-Mini** 26.4B-A5.4B (`SQ-20` SF4/MX8, `3×` looped core = `48` visits) + BF16 ViT | **256K** (`FP8`), **512K** (`--kv-last-loop`), **1M** (`Hybrid K8V4`) | 5L `SWA-2048` `DFlash 2` (`40.3 MiB` flat KV, `W4-03` Turn-2 KV reuse fix) | **Short / Math (`#1`):** `215.0 → 644.9` (**`3.00×`**) / **`619.9` warm budgeted math (`717.1` pk)** · **256K:** `51.0 →` **`420.3`** (**`8.25×`**) · `1,029/1,029` Turn-2 KV reuse (`547` kernels `LOCAL:0`) |
| **[`engines/qfn/`](engines/qfn/)** | `strata.exe` (`#7–#8`, `#12`) | **Qwen3.8 Gyro-S v3 Vision** (`#7`), **Looped Gyro-S `T=2`** (`#8`, `64L`), **Swift Heretic Vision** (`#12`) | **256K** streamed `INT8` (32K GPU win) + `SELECT_F16` + opt-in `--kv e8` | Full-PDL TC `DFlash 2` / `looped-v3-uncal` / `MTP-4` | **Gyro-S v3 (`#7`):** `270.4 →` **`439.5` warm math (`+10.6%`) / `239.9` coding (`+7.5%`)** · **Looped `T=2` (`#8`):** `161.9` (`2.45×`) (`3,627` kernels `LOCAL:0`) |
| **[`engines/q35-dense/`](engines/q35-dense/)** | `strata.exe` (`#10–#11`) & Basalt (`#9`) | **Qwen3.8-27B Dense** GGUF (`#10` `Q6_K`, `#11` `UD-Q6_K_XL`) + **`#9` QUASAR NVFP4 Basalt** | **256K** all-VRAM `FP4` (GGUF) / **`INT8`** (`#9` Basalt) | Sampled `MTP-4` / **`DFlash 2 (16)+Sfx5`** (`#9`) | **QUASAR NVFP4 (`#9`, T2):** **`801.6` struct (`15.4×`) / `276.9` conv (`+14%`) / `4.0s` load (`-21.6%`)** · **GGUF (`#10`):** `51.9 →` **`173.1` coding (`3.34×`) / `2,067 MiB` free** |
| **[`engines/hy4-flash/`](engines/hy4-flash/)** | `maya-hy4f.exe` (`#13`) | **Hy4-Flash** Uncensored `220B IQ2_XXS` Vision (`#13`) | **256K** elastic `Q8` MLA (`-753 MiB` `ivg` ring) | Embedded `Q3_K` MTP + in-engine `BF16` Vision | **Uncens. 220B+V (`#13`, P17–T2):** **C++20 coding `45.3 → 59.4` engine (`+31.1%` vs P16; `98.7` warm T=0.7) · warm math `101.2` engine (`100.8` wall, pk `103.2`)** · **`#2007` Zen5 AVX-512 `vpmovqd` + `glm_event_wait.hpp` + MCP `::` + `#1794`** (`2,072` kernels `LOCAL:0`) |
| **[`engines/maya/`](engines/maya/)** | `strata-maya.exe` (`#14`) | **GLM-5.3-Flash** Abliterated `Maya-M` DFlash2 Vision (`#14`, `321B-A18B`, 3-tier) | **128K** all-GPU `INT8` NoPE-MLA (`1.05 GiB`) + 34L KDA | `DFlash 2` (`v3` 3-seg graphs + 16C `WIN_CPU_MERGE`) | **`Maya-M` DF2+V (`#14`, P17–T2):** **`63.1` warm math (`+80.3%` vs P13, `96.6%` acc) / `42.2` warm coding / `14.0s` warm OS-cache load (`-50%`)** · **`#2007` Zen5 AVX-512 `vpmovqd` + `glm_event_wait.hpp` + MCP `::` + `#1794`** (`3,439` kernels `LOCAL:0`) |

---

## 1,652 Glimmer (3s), 952 Mistral-5 (18.7K pp), 1,420 Swift-Q4, +35% Unbound Direct & Visual Receipts

<img src="charts/qwen4-basinkv-looped-progression.png" alt="Qwen4-35B-A3B NVFP4 1,419 tok/s Basalt, Swift-Qwen4 1,391, 1M All-VRAM nvfp4_rk and Looped T=3 Progression" width="880" />

<img src="charts/all-engines-overview.png" alt="All 8 Tuned CUDA Engines Throughput and Memory Tier Placement on RTX 5090 + 9950X3D" width="880" />

<img src="charts/before-after-speedups.png" alt="Stock vs Tuned Speedup Receipts Across All 8 CUDA Engines" width="880" />

<img src="charts/phase4-gains.png" alt="Dec 18–20 Phase 18 + Tier-1 & Tier-2 Cross-Engine Speedup Jumps and Long-Context Prefill" width="880" />

```text
Engine / Model                               Stock / Init -> Tuned (tok/s)          Gain (Phase 18 + Tier-1/Tier-2, a5448a6)
Muse-Glimmer-1.5 30B (#29 512K ng63 P18)     628.6 copy    -> 1,653.2 / 137.5 prose 2.63x copy (ngram 63 + DF2-15 + ATEM, 18s ld)
Qwen4-35B Basalt 1M nvfp4_rk (#24 P18+T2)    397.1 / 22.4K -> 1,418.7 / 41.3K pp64K 3.57x dec / 755.2 conv (+30% vs P16) / 1.5K Diff
Swift-Qwen4 1M + Hermes LoRA (#28 P18)       866 / 33.7K   -> 1,390.9 / 39.8K pp16K +60.6% struct / +18% pp / 12s load (-39%)
Qwen4-35B Basalt 256K+V (#22 P18)            402.5 / 33.2K -> 1,352.9 / 38.6K pp16K 3.36x dec / 711.9 conv (+26%) / 10s load
Qwen4-35B Strata (#16/#19 q4-lite T1)        402.5 / 274.7 -> 825.4 / 300.5 wall    2.05x #16 math / +9.4% #19 wall (6 env flags, 10s)
Qwen3.8-27B QUASAR NVFP4 (#9 Basalt T2)       51.9 / 243.1 -> 801.6 / 276.9 conv    15.4x struct / +14% conv (#3801/#3803) / 4.0s ld!
Inkling-2-Mini 26B (#1 Math / 256K / Turn2)  215.0 /  51.0 -> 620-717 / 420.3       +8.0% budg. math / 8.25x @ 256K / 1,029 Turn-2 KV!
Qwen4-35B Basalt Loop T=3 72L (#23/#25)      212.2 / 435.6 -> 691.4 / 667.3         3.26x 256K / 3.14x 1M nvfp4_rk (310-324 @ 462K)
Qwen3.8 Gyro-S v3 (#7 P17) / Loop T=2 (#8)   270.4 /  66.2 -> 439.5 warm / 161.9    +10.6% warm math / +7.5% code (+280M VRAM) / 2.45x
Qwen3.8-27B Q35 GGUF (#10 W5+P17)             51.9 / 146.5 -> 173.1 code / 150.3 m  3.34x code / +493 MiB free VRAM (2,067 MiB)
Mistral-5-Nano 95B (#33 128K MTP-3 T2)        76.4 / 845pp -> 135.3 T>0 / 1,420 pp  +77.1% sampled MTP-3 / +68% pp / 0.3s cache (-82%)
Hy4-Flash 220B Uncensored (#13 T2 #2007)      45.3 /  71.2 -> 59.4 code / 101-103 m +31.1% C++20 coding / Zen5 vpmovqd + glm_event_wait
GLM-5.3 Maya 321B (#14 Maya-M T2 #2007)        7.5 /  28s  -> 63.1 warm / 14s load  8.41x vs pre-V01 / -50% warm OS-cache load
DeepSeek-V4.1-1214 Uncensored (#15 W7+T2)     23.1 /  31.6 -> 38.6 code / 60.5 math +22.2% warm code / LUT Engram + compact D2H (0.1% SSD)
```

---

## Cross-Engine Technique Playbooks (`techniques/`, 10 Guides)

Roughly **80% of the wins in this repository are hardware-agnostic** (applicable to any 8–96 GB GPU, CPU, and OS), while the rest document targeted Blackwell (`sm_120a`), Zen 5 (`AVX-512`), and Windows 10/11 internals:

| Playbook | Scope | Highlights |
| :--- | :---: | :--- |
| **[`gpu-portability-beyond-blackwell.md`](techniques/gpu-portability-beyond-blackwell.md)** | **All GPUs & OSes** | Transfer map across Ampere/Ada/Hopper/Blackwell/RDNA3/ARM64/AVX2/AVX-512 + sizing rules for 16–96 GB GPUs & PCIe Gen4/Gen5 |
| **[`rustingstrata-clean-room-ports.md`](techniques/rustingstrata-clean-room-ports.md)** | **All GPUs & OSes** | Clean-room MIT ports (`P1–P8`) + 8 anti-steals |
| **[`windows-os-acls-privileges-and-loader.md`](techniques/windows-os-acls-privileges-and-loader.md)** | **All Windows Hosts** | NTFS model/cache **ACLs (`icacls`)**, Defender exclusions, **`SeLockMemoryPrivilege` + 2 MiB Large Pages**, `MmSystemCacheWs` (`B1`), post-load Working-Set trim (`12–33 MiB`), `FILE_FLAG_NO_BUFFERING` `SubmitRetry` (`B2`), Win11 WDDM `ar_handoff` deadlock fix & hardware capability probe (`K10`) |
| **[`speculative-decoding-and-kv-quantization.md`](techniques/speculative-decoding-and-kv-quantization.md)** | **All GPUs** | **`nvfp4_rk` 1M all-VRAM KV + 4-CTA/SM `verify_attn_nvfp4` + opt-in `--kv k8v5` / `--indexer-fp8` / Strata `--kv e8` ($E_8$ lattice `4.92×` < FP16)**, **`tessera #3325` `walk_ff` guided JSON (`839 t/s`)**, **`W4-03` Inkling Turn-2 DF2 KV reuse (`0→1,029`)**, **load-time PEFT `--lora` (`0 MiB` VRAM)**, **DiffMirror `1,485` (`89%` skipped)**, `BASALT_SOLO_DF2_RULE=1` / `BLOCK_KEEP=0.7`, in-place `i8p_head` (`-365 MiB`), `G16-01` Gumbel coupling OFF |
| **[`hybrid-vram-ddr5-nvme-and-windows-wddm.md`](techniques/hybrid-vram-ddr5-nvme-and-windows-wddm.md)** | **16–48 GB + RAM/NVMe** | **Win11 WDDM hardening (`#2004` `cs_prio=0`, `#2395` 50% pin cap, `#1547` `set_device` skip, `#1717` `__grid_constant__` H2D, `W6-05` IOCP UAF + `LayerGraphs` LRU, `>4 GiB` disk convcache, 64-slot `3,988` pk)**, **DS41 `#2685`/`#2704` + P17 `16-CTA copy_from_mapped` (`154/170` SMs free, `38.6` warm code, `60.5` warm math, `0.1%` SSD)**, **opt-in Maya unpinned overflow RAM (`MAYA_GLM_UNPIN_RAM_GB`)**, **Hy4 `cbccaf3` batched `PrefetchVirtualMemory`** |
| **[`looped-transformers-loopcd-and-cvec.md`](techniques/looped-transformers-loopcd-and-cvec.md)** | **All GPUs** | **Basalt `#23/#25` Zero-LoRA Looped Qwen4 `T=3` (`691.4` 256K / `667.3` 1M `nvfp4_rk`, `-4.7 GiB` VRAM vs `#19`, P16 cuBLAS `6854729` fix)**, Strata `#19/#21` (`435.6` / `299.1` 1M), **Looped QFN `T=2` (`#8`, `161.9 tok/s`, `81.2%` acc)**, `<think>`-gated `LoopCD` + `loop_passes=1` bypass, `delta_rms_match`, runtime `cvec` steering |
| **[`multimodal-vision-and-zero-idle-vram.md`](techniques/multimodal-vision-and-zero-idle-vram.md)** | **All GPUs** | Zero-idle-VRAM GPU Vision across all 6 engines: lazy BF16 ViT + `#2270` AVX2 vision worker pool + `ImageEmbedCache`, **P17 PNG `eXIf` orientation fix (`0.3`) & `W6-03` direct `encode_rgb` (`0` PPM copies)**, `VLEND`/`VRECLAIM`, Tensor-Core SigLIP2 + `vcache` regrowth, `hy4f_vision` cuBLAS `6854729` fix, Qwen4 `SafeVision` & Basalt dynamic ViT |
| **[`serving-grammar-tool-safety-and-telemetry.md`](techniques/serving-grammar-tool-safety-and-telemetry.md)** | **All GPUs & OSes** | **P17 Track 0:** DS4.1 unclosed `</｜DSML｜invoke>` flush (`0.1`), Hy4 bare `</think>` close (`0.2`), SSE error/`[DONE]` flush (`0.4`), atomic `_SPAWN_LOCK`/`_ENDING` latch (`0.5`), `O(N)` streaming (`0.6`), Anthropic `count_tokens` media + `thinking.display` + Responses `agent_message` (`0.7`), **`POST /v1/cache/clear`**, stripped-`<think>` cache hits, malformed tool-call recovery, PR `#2519` Inkling budget fix, 28-profile Go TUI |
| **[`blackwell-sm120a-pdl-and-zero-spill.md`](techniques/blackwell-sm120a-pdl-and-zero-spill.md)** | **Hopper / Blackwell** | **`LOCAL:0, STACK:0` across `19,656` main kernels (`e6023ac`)**, **P17 Strata 0-ULP stack (`HC_SOA128`, `GDN_PIPE_T8`, `DENSE_I8_TC_K512/FUSE`, `DF2_KV_FUSE/ATTN_SPLIT`, `PROMPT_ATTN_P2=3`, `QSA_SPLIT_ATTN=1`, `CUDA_STACK_BYTES=256`)**, **Basalt `s8 m16n8k32` INT8 QSA (`#871`) + 2-pass QSA top-512 (`#886`) + `RX-120` 256T PLE + weight-cached `grouped_up_wide_kernel`**, **Hy4 fused iHC+RMSNorm (`tessera 9020d7ef`)**, CUDA 13.5 cuBLAS `6854729` & `ptxas 13.x` fixes, SASS PDL audit |
| **[`zen5-9950x3d-vcache-and-avx512.md`](techniques/zen5-9950x3d-vcache-and-avx512.md)** | **x86 & ARM CPUs** | Asymmetric CCD0 (`96 MiB` V-Cache) Windows pinning, **P17 Zen5 2-level CCD barrier + LPT CPU MoE (`ik_llama #2988/#3000`, lifting `#13` to `92.6` math / `98.7` code & `#14` to `63.1` warm math!)**, **`W6-01` MSVC x64 AVX2 8-wide SIMD sparse sampling (`__SSE2__` bugfix)**, `HY4F_LANE_FLOW=1`, `#1719` AVX-512 `_mm512_dpbusd_epi32` + `ik_llama #3155`, `#2618` `leave_background_priority()` |

---

## Methodology, Guardrails & Sanitized Templates

- **[`METHODOLOGY.md`](METHODOLOGY.md)** — Verification gates (`LOCAL:0` across **`31,673` main kernels / 9 CUDA engines**, SASS PDL order check, FP16/KL parity, mirrored ABBA discipline) and the complete **"Do Not Re-Try" / Bisected Regression Ledger** (Phases 6–19 `G6-09..G19-04`: incl. `G19-01` DS4.1 `BASALT_NO_PREFETCH=1` ABBA win, `G19-02` DS4.1 route-keyed convcache, `G19-03` Mistral-5 PR `#3759` SSD `learn()` race, `G19-04` Maya v1.1.84 vs v1.2.35+ PR rebase boundary, and `G18-01` Win11 pagefile guard fix).
- **[`profiles/profiles.template.json`](profiles/profiles.template.json)** — Active **8 unified Uncensored+Vision flagship profiles (`#1–#8`: Inkling-2-Mini SQ-20 256K, Hy4-Flash 220B, GLM-5.3 Maya-M 321B, DeepSeek-V4.1-1214 w/ `BASALT_NO_PREFETCH=1`, Swift-Qwen4 Dual-Cyber v4 1M, Qwen4 Unbound Q8 1M, Muse-Glimmer-1.5-30B 512K Basalt v0.10.0, Mistral-5-Nano-95B 256K Basalt v0.10.0)** with machine-local paths replaced by `<MODELS_DIR>`, `<STRATA_DATA_DIR>`, `<CACHE_DIR>`, and `<WORK_DIR>`.
- **[`profiles/amd-vulkan-suffix/`](profiles/amd-vulkan-suffix/README.md)** — Community Radeon 8060S (Ryzen AI Max+ 395 / Mesa RADV Vulkan) confirmed-suffix drafting benchmark (`Laguna-S 2.1 Q5 + DFlash`, `56.2 → 100.2 tok/s` copy, `53.2 → 76.2 tok/s` one-line edit) by `@Mainkill1` ([PR #1](https://github.com/IronWolve/strata-llm-speed-tunes/pull/1)), with stdlib `replay.py` fixtures and side-by-side RTX 5090 CUDA `sm_120a` replication (`959–999 tok/s` copy/repeat, `805.5 tok/s` 7.1K long-edit).
- **[`charts/`](charts/)** — **16 dark-theme charts**: 4 updated Dec 20 Phase 18 + Tier-1/Tier-2 continuous progression showcases (`tunes-hero-progression.png`, `continuous-speed-timeline.png`, `glimmer-mistral5-timeline.png`, `qwen4-basinkv-looped-progression.png`), 6 updated multi-engine charts (`all-engines-overview.png`, `before-after-speedups.png`, `phase4-gains.png`, `hybrid-tier-breakdown.png`, `q35-qfn-scaling.png`, `maya-1socket-ab.png`), plus 6 legacy deep-dive charts.

---

## Attribution & License Note

All source excerpts in `engines/*/src/` cite their original upstream project, file path, and base commit SHA. This repository publishes **focused optimization snippets, configuration templates, and engineering playbooks**—not full redistributions of upstream inference engines. Please respect the respective licenses of each upstream project when integrating snippets.
