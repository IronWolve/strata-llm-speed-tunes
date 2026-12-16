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

<img src="charts/tunes-hero-progression.png" alt="Strata-Port Continuous Speed Tuning Progression — Stock Baselines to Dec 16 Audit Waves 1–7 & Phase 17 Across 6 CUDA Engines" width="940" />

Cross-engine performance tuning playbooks, extracted CUDA/AVX-512/Win32 source code, zero-rebuild flag recipes, and coding-agent porting briefs for running dense, looped, and massive MoE LLMs (`26B` to `321B` / `241 GiB`) fast on consumer and workstation hardware — **applicable across NVIDIA Ampere/Ada/Hopper/Blackwell, AMD ROCm/HIP, x86 AVX2/AVX-512 & ARM CPUs, and both Windows & Linux** (with primary benchmark receipts measured on a single **RTX 5090 32 GiB + Ryzen 9 9950X3D + 64 GiB DDR5 + NVMe** workstation).

> **Why This Repo Exists:** Covers all **6 tuned CUDA 13.5 `sm_120a` engines (`28` consolidated Vision-ready live-measured profiles `#1–#28`, `19,656` main kernels audited, `0` register spills `LOCAL:0, STACK:0`, `0` live PDL races, full CUDA 13.5 cuBLAS `6854729` + `ptxas 13.x` safety audit, build `e6023ac`)** plus cross-engine harvests from **`Niko1221/Strata`**, **`zellige-ai/basinkv`**, **`jasontitus/loopedqwen`**, **`jesdga95/basalt`**, **`MiaAI-Lab/Qwen4-35B-RTX-PRO-6000`**, **`chenwainuo/qwen4_fast`**, **`eelbaz/sylph`**, **`Maxrio9/project-maya`**, **`ashhart/TensorFold`**, **`RustingStrata`**, **`kindlingai/tessera`**, **`iamwavecut/ninfer-all`**, **`ik_llama.cpp`**, **`exllamav3`**, **`vLLM-Moet`**, **`Noir-Lime/Strata`**, **`Strata-DS`**, **`atlas-ingine`**, **`hy4-flash-exlr8-gr8`**, **`FreeToken`**, **`tandem.cpp`**, and **`ggml-org/llama.cpp`**. Because custom multi-engine builds diverge too far for clean upstream PRs, every verified tune is organized across **three layers**:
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
| **Toolchain** | Windows 11 + **CUDA 13.5 (`V13.5.37`)** (`-arch=sm_120a`) + MSVC 2022 (`14.44`, `/arch:AVX2` host + isolated `/arch:AVX512` expert TUs) |
| **Spill & Safety Gate** | **`0` spilling kernels (`LOCAL:0, STACK:0`)** across **`19,656` main CUDA kernels** (`cuobjdump --dump-resource-usage`, build `e6023ac`) + **`0` live pre-`ACQBULK` PDL loads** + **CUDA 13.5 cuBLAS `6854729` & `ptxas 13.x` `cvta.to.shared.u64` safety fixes** + `100/100` serve patch hunks & `41/41` Wave 2 + Phase 17 Python tests PASS across all **6 compiled CUDA engines** (`strata-basalt.exe`, `strata-q4-lite.exe`, `strata.exe`, `strata-inkling.exe`, `strata-maya.exe`, `maya-hy4f.exe`) |

---

## Dec 6–16 Phases 6–17 & Audit Waves 1–7 Verified Old → New Speedups (Zero Regressions)

### Decode Throughput (tok/s)

| Profile & Workload | Engine | Old (tok/s) | New (tok/s) | % Increase | Key Optimization & Verification |
| :--- | :---: | --: | --: | --: | :--- |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`tg struct` / `live code` / `copy-edit` / `guided JSON`, **P11–17**) | `strata-basalt` | `1,079.3` / `922` / `1,249` / — | **`1,347` struct / `1,012–1,038` code / `1,386.5` edit / `839.1` guided JSON** *(conv `634.5`, prose `490`)* | **`+24.8%`** / **`+12.6%`** / **`+11.0%`** | **Phases 7–17 (`e6023ac`):** `DFlash2` graphs + `GateUpSmall512`/`L2::evict_first` + in-place `i8p_head` (`-365 MiB`) + `#2605+#2606` 4-CTA/SM `verify_attn_nvfp4` + **`hc_fp8_mix` weight-cached `grouped_up_wide_kernel`** + **`tessera #3325` `walk_ff` guided JSON (`8/8` valid `839 t/s`)** + `RX-120` 256T PLE gate + `RX-188`/`RX-190`/`RX-124` + `>4 GiB` disk convcache + load-time `--lora` (`0 MiB` VRAM) |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`DiffMirror` unified diff, **P14–17**) | `strata-basalt` | `873.7` *(wall `530.2`)* | **`1,460–1,485`** *(pk **`1,500`**, `89%` DF2 skipped!)* | **`+70.0%`** *(pk **`+71.7%`**)* | Phase 7 lazy `DiffMirror` shadow + **Phase 14 Doc #1 `min(LONG_ORDER, window-1)=7` suffix bypass (`122/137` DF2 launches skipped, `100%` exact SHA)** |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`462,244`-tok live decode, **P11–17**) | `strata-basalt` | `403.4` | **`598.4` FP32 / `643.7` `--indexer-fp8`** *(`671.7` @ 98.6K)* | **`+48.3%`** / **`+59.6%`** | 8-CTA 1M QSA top-k + **P17 `wavecut #886` 2-pass QSA top-512 (`>24K`)** + FP16 TC `verify_attn<6>` + opt-in `--indexer-fp8` (`-0.93 GiB` 1M KV, `100%` dual-needle+sum recall) |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`JsonCopy` JSON write / copy-edit, **P11–17**) | `strata-basalt` | `656.1` *(wall `607.6`)* | **`1,248.5–1,386.5`** *(W7 idle `1,386.5`, P17 busy `1,303`)* | **`+90.3–111.3%`** | Lazy `JsonCopy` shadow + `GateUpSmall512`/`hi6` `Exact-Seed-1` + `#2682` compact suffix cursor (`100%` exact SHA) |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (**8-Slot / 64-Slot Batch**, **P10–17**) | `strata-basalt` | `150` *(8-slot serial)* / `1,849` *(64-slot pre-fix)* | **`1,955.1` wall / `2,278` pk** *(8-slot)* · **`2,919.3` wall / `3,988` pk** *(64-slot)* | **`13–15×`** *(8-slot)* / **`+58%`** *(64-slot)* | Segmented 4-bit verify + 1-pass graphed DF2 + single-launch `commit_window` + `#1514` `36` bucketed graphs (`-44%` VRAM) + `#1397` 8192-row interleaved prefill + Win11 WDDM headroom/reclaim |
| **`#26–#28` Swift-Qwen4-35B + `--lora hermes`** (256K / 512K / **1M**, **P15–17**) | `strata-basalt` | `866` code / `19.8s` load | **`1,265` struct / `887.4` live code** (`12s` load) | **`+2.5%` code / `-39.4%` load** | GPTQ NVFP4 (`KLD 0.0656`) + **zero-VRAM load-time `--lora hermes`** (`0%` penalty, `-28..54%` think tok) + **P17 `s8 m16n8k32` INT8 QSA prompt** (`37.95K` 24.8K pp) |
| **`#22` Qwen4-35B NVFP4 256K** (`tg struct` / `conv` / `prose`, **P13–17**) | `strata-basalt` | `1,080.5` / `444.8` / `410.6` | **`1,329–1,341`** *(med `1,351`, p10 `1,411`)* / **`600.8`** / **`492.1`** | **`+24.1%`** / **`+35.1%`** / **`+19.8%`** | In-place `i8p_head` + `head_topk` + `BASALT_DF2_BLOCK_KEEP=0.7` + `s8 m16n8k32` INT8 QSA prompt + `RX-120` 256T PLE gate (`11s` load) |
| **`#16` Qwen4-35B Strata 256K** (math / coding, **W7 + P17**) | `strata-q4-lite` | `514.2` *(P6)* / `581.2` code *(W7)* | **`788–825.4` math** *(W7 idle)* / **`628.7–658.4` code** *(P17, `767–774` busy math)* | **`+60.5%` math** / **`+8.2–13.3%` code** *(vs W7)* | **P17 strictly 0-ULP decode stack:** `STRATA_HC_SOA128=1`, `GDN_PIPE_T8=1`, `DENSE_I8_TC_K512/FUSE=1`, `DF2_KV_FUSE/ATTN_SPLIT=1`, `CUDA_STACK_BYTES=256`, `cap_auto_cache_slots` (saves up to `6.80 GiB`), `AUTO_NOBORROW=1`, opt-in **`--kv e8`** ($E_8$ lattice KV `4.92×` smaller than FP16) |
| **`#7` Qwen3.8-Flash-Next Gyro-S v3** (warm math / coding, **W7 + P17**) | `strata` (`qfn`) | `270.4` *(base)* / `397.4` & `223.2` *(A/B)* | **`439.5` warm math / `239.9` coding** *(cold `269.2–276.0`, `+280 MiB` free)* | **`+10.6%` math / `+7.5%` code** *(beats W7 idle!)* | **P17:** `DENSE_I8_TC_K512/FUSE`, `GDN_PIPE_T8`, `DF2_KV_FUSE/ATTN_SPLIT`, **`STRATA_QSA_SPLIT_ATTN=1` + `FUSE_Q8=1`**, `CUDA_STACK_BYTES=256`, `<think>`-gated LoopCD, CUDA Green Contexts (`4,526 MiB` free) |
| **`#1` Inkling-2-Mini 256K** (warm budgeted math / Turn-2 KV, **W4 + P17**) | `strata-inkling` | `573.9` *(W7)* / `0` Turn-2 reuse | **`619.9` warm budgeted math** *(pk `717.1`)* / **`1,029/1,029` Turn-2 KV reuse** | **`+8.0%` warm math** / **`0→1,029` KV reuse** | **`W4-03` DFlash2 Turn-2 KV reuse fix (`0→1,029` tok)**, `W4-01` `hold_budget` disarm (`fin=stop`), **P17 exact FMA RoPE (`wavecut b665e8700`)** + `STRATA_INK_MIX_DECODE` |
| **`#13` Hy4-Flash 220B Uncensored** (warm math / sampled coding `T=0.7`, **W6 + P17**) | `maya-hy4f` | `71.2` math / `45.3→85.7` code | **`92.6` warm math** *(pk `103.2`)* / **`98.7` warm code** (`52.4` cold, `91.4%` acc) | **`+30.1%` math / `+15.2%` code** *(vs W7)* | **P17:** Fused iHC+RMSNorm decode/verify (`tessera 9020d7ef`), **Zen5 2-level CCD barrier + LPT CPU MoE (`ik_llama #2988/#3000`)**, **`W6-01` AVX2 8-wide SIMD sparse sampling** (MSVC x64 `__SSE2__` fix!), atomic `routing-stats.txt`, bare `</think>` close fix (`0.2`) |
| **`#14` GLM-5.3-Flash 321B Maya-M** (cold / warm math / warm code, **W6 + P17**) | `strata-maya` | `23.8` / `35.0` *(P13)* · `31.6` / `59.0` *(W7)* | **`32.9` cold / `63.1` warm math** (`96.6%` acc) / **`42.2` warm coding** | **`+80.3%` vs P13** / **`+6.9%` vs W7** | **P17:** Zen5 2-level CCD barrier + LPT MoE, exact FMA RoPE, `W6-05/06` Win32 IOCP UAF + `LayerGraphs` LRU + quadratic stdin fix, atomic `_SPAWN_LOCK`/`_ENDING` shutdown latch (`0.5`), opt-in Windows unpinned overflow RAM tier (`MAYA_GLM_UNPIN_RAM_GB`) |
| **`#15` DeepSeek-V4.1-1214 Uncensored** (cold / warm code / warm math, **W3 + P17**) | `strata-basalt` | `23.1` / `31.6` code *(W7)* · `37.2` math *(P16)* | **`24.1` cold / `38.6` warm code** (`91.4%` acc) · **`60.5` warm math** *(W7 idle)* | **`+22.2%` warm code** / **`+62.6%` warm math** | **P17:** `copy_from_mapped` 16-CTA cap (**154/170 SMs free!**), coalesced `gather_q8` MMQ, DS4.1 unclosed `</｜DSML｜invoke>` flush (`0.1`), `W3-04` `-160 MiB` scratch (`3,635 MiB` free), `O(1)` LUT pre-tokenizer, `0.1%` SSD |
| **`#10` Qwen3.8-27B Dense GGUF `Q6_K`** (cold math / coding / VRAM, **W5 + P17**) | `strata` (`q35`) | `140.3` / `146.5` / `1,574 MiB` free | **`150.3` math / `173.1` coding** *(P17 A/B `+1.4%` / `+0.9%`)* · **`2,067 MiB` free** | **`+7.1%` math / `+18.2%` code / `+493 MiB` VRAM** | `W5-03` **`+371 MiB` free VRAM** (skip unused EAGLE3) + unified `min_p` (`S06`) + **P17 `STRATA_PLE_COMPACT=1` & `STRATA_CUDA_STACK_BYTES=256`** |
| **`#25` / `#23` Qwen4-35B Looped `T=3` 72L** (1M `nvfp4_rk` / 256K) | `strata-basalt` | `212.2` *(`#21` spill)* / `656.4` | **`667.3`** *(`310–324` @ 462K)* / **`691.4`** | **`+214.5%`** / **`+5.3%`** | Zero-LoRA Looped `T=3` + 1M all-VRAM `nvfp4_rk` + P16 `loop_adapter.cu` cuBLAS `6854729` fix (`100%` 462K recall, `8.8 GiB` free) |
| **`#4` Inkling-2-Mini Unbound v3.1** (coding & budget fix, **P16–17**) | `strata-basalt` | `423.6` *(P14)* | **`500.2`** (`91.1%` acc; `640.3` ans) | **`+18.1%`** | PR `#2519` thinking-budget fix + `T>0` graphed DFlash2 + P17 exact FMA RoPE & `O(1)` LUT pre-tokenizer (`9s` load) |
| **`#9` Qwen3.8-27B QUASAR Basalt** (live conv / struct, **P12–17**) | `strata-basalt` | `247.2` / `788.4` | **`286.6`** / **`801.6`** (`5.1s` load) | **`+15.9%`** / **`+1.7%`** | `RecTreeMode` zero-stack GDN + graphed `T>0` DFlash2 + P17 `RX-190` GQA tail skip (`12.3 GiB` free VRAM, `316.8K` KV) |

### Long-Context Prompt Prefill Throughput (tok/s — NOT Decode)

| Profile & Prompt Depth | Engine | Old Prefill (tok/s) | New Prefill (tok/s) | % Increase | Key Optimization & Verification |
| :--- | :---: | --: | --: | --: | :--- |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`pp24.8K` live / `pp16K`, **W7 + P16–17**) | `strata-basalt` | `22,444` *(P6)* / `37,423` *(P16)* | **`40,983` live 24.8K** *(W7 idle; `38,907` P17 busy)* · **`38,235` (pk `39,238`) pp16K** | **`+82.6%`** *(vs P6)* / **`+9.5%`** *(vs P16)* | `#2605+#2606` direct-decode NVFP4 prefill + fused BF16→FWHT→NVFP4 KV append + `#2646/#2649/#2650` + **P17 `wavecut #886` 2-pass QSA top-512 (`>24K`) + `RX-188` short QSA skip** |
| **`#26` / `#28` Swift-Qwen4 + `--lora hermes`** (`pp24.8K` INT8 / `pp64K` 1M, **P16–17**) | `strata-basalt` | `36,894` *(INT8 16K)* / `33,689` *(P14 64K)* | **`37,950` live 24.8K INT8** (`#26`, P17) · **`37,163` (pk `38,529`) pp64K** (`#28`) | **`+2.9%` INT8** / **`+10.3–14.4%` 64K** | **P17 `wavecut #871` `s8 m16n8k32` INT8 Tensor-Core QSA prompt attention** + P16 `#2605–#2646` (`12s` load, down from `19.8s`!) |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`pp256K` / `pp512K` / `pp768K`, **P10–17**) | `strata-basalt` | `21,910` / `19,084` / *N/A* | **`33,511`** / **`28,070`** / **`24,971`** | **`+52.9%`** / **`+47.1%`** / **`799K` in `32s`** | 2-level 2M `qsa_topk_part` + **P17 `wavecut #886` 2-pass QSA top-512** + `<=48 MiB` L2 compact `sel_stride` + FP8 QSA scorer + pipelined `union_attn` |
| **`#22` Qwen4-35B Basalt 256K** (`pp16K` / `pp64K`, **P14–17**) | `strata-basalt` | `33,219` / `31,196` | **`37,900`** / **`34,669`** *(+ `s8 m16n8k32` INT8 QSA in P17)* | **`+14.1%`** / **`+11.1%`** | `mxf8f6f4` + `RopeDekker32` + pipelined `union_attn` + `#2646/#2649/#2650` + P17 `s8 m16n8k32` INT8 QSA |
| **`#15` DeepSeek-V4.1-Flash** (`pp65536` / `pp32768` / `pp2.7K` live, **W7 + P17**) | `strata-basalt` | `1,270` / `1,006` / `252` | **`1,900`** *(pk `2,019`)* / **`1,419`** *(pk `1,463`)* / **`286.4` live 2.7K** | **`+49.6%`** *(pk **`+59.0%`**)* / **`+13.7%` 2.7K** | `BASALT_LAYER_MAJOR=1` (`0` extra VRAM) + SM120 MXFP4 TC Indexer (`78.3 µs`) + Split-K FP16 TC MQA (`14.8 µs`) + **P17 coalesced `gather_q8` MMQ** |
| **`#16` Qwen4-35B Strata Prefill** (`pp6.5K` / `pp110K`, **W7 + P17**) | `strata-q4-lite` | `14,499` *(P16)* / `15,594` *(W7)* | **`16,512–16,660` (`pp6.5K` P17!)** / **`16,017`** *(110K)* | **`+5.9–6.8%` vs W7** / **`+14.9%` vs P16** | **P17 Free-Half `STRATA_PROMPT_ATTN_P2=3`** (109×–152× lower FP64 error!) + `STRATA_SELECT_F16=1` + `STRATA_GDN_FUSE_QK=1` |

---

## Continuous Stock → Dec 16 Audit Waves 1–7 & Phase 17 Progression Across All 6 CUDA Engines (`28` Profiles)

<img src="charts/continuous-speed-timeline.png" alt="Continuous Stock-to-Latest Speed Progression Across All 6 Tuned CUDA Engines" width="900" />

| Engine Folder | Binary (`#` Profiles) | Target Models & Quantization | Context / KV | Speculative Path | Stock / Init → Tuned Results (`2026-12-16`, `e6023ac`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **[`engines/basalt/`](engines/basalt/)** | `strata-basalt.exe` (`#4–#6`, `#9`, `#15`, `#22–#28`) | **`Qwen4-35B-A3B NVFP4`** (`#22–#25`), **`Swift-Qwen4-35B + --lora hermes`** (`#26–#28` 256K/512K/1M), **`Qwen3.8-27B QUASAR`** (`#9`), **`Inkling Unbound v3.1`** (`#4`), **`Cyber v2`** (`#5–#6`), **`DeepSeek-V4.1-1214 Uncensored`** (`#15`) | **1M ALL-VRAM `nvfp4_rk` TC** (`#24–#25/#28`, opt-in `--kv k8v5` / `--indexer-fp8`), **256K/512K `INT8`** (`#22/#23/#26/#27/#9`), **256K/1M** `FP8`/`NVFP4` (`#4–#6`), **128K** MLA (`#15`), **`>4 GiB` disk convcache** | Zero-patch CUDA-graphed **`DFlash 2`** (1–64 slots, `SOLO_DF2_RULE=1` / `BLOCK_KEEP=0.7`, **`tessera #3325` `walk_ff` guided JSON**) + **Leviathan DF2** + **in-place `i8p_head`** + **`DiffMirror`/`JsonCopy`** + **DS41 DSpark** | **1M `#24` (P14–17):** **`1,347` struct / `1,038` code / `1,386.5` edit / `839.1` guided JSON / `1,500` DiffMirror / `40.98K` live 24.8K pp / `643.7` @ 462K / `3,988` 64-slot pk** · **Swift `#26–#28` (`--lora hermes`):** **`1,265` struct / `887.4` code / `37.95K` INT8 pp (`s8 m16n8k32`) / `38.5K` pk pp64K / `12s` load** · **DS41-1214 `#15` (W7+P17):** **`60.5` warm math / `38.6` warm code (`+22.2%`, `91.4%` acc, `0.1%` SSD) / `286.4` 2.7K pp / `17s` load / `16-CTA copy_from_mapped` (154/170 SMs free)** · **QUASAR `#9`:** `801.6` (`15.4×`) · **Unbound `#4`:** `500.2` code / `640` ans (`6,285` kernels `LOCAL:0`) |
| **[`engines/q4-lite/`](engines/q4-lite/)** | `strata-q4-lite.exe` (`#16–#21`) | **Qwen4-35B-A3B NVFP4** (`40L`, `10,240` all-GPU experts + FP8 PLE) & **Looped `T=3`** (`72` eff. L, `delta_rms_match`), all elastic GPU Vision | **256K / 512K / 1M** **BasinKV Rotated `INT8`** + opt-in **`--kv e8` / `e8_asym`** ($E_8$ lattice KV `4.92×` < FP16) | Causal block-input `DFlash 2` (auto `--draft-tap block-input`, full PDL, **`DF2_KV_FUSE` + `DF2_ATTN_SPLIT`**, contiguous arena, `106K` subset head) | **256K+V (`#16`, W7+P17):** `402.5 →` **`788–825.4` math** (W7 idle) · **`628.7–658.4` coding (`+8.2–13.3%` vs W7, 0-ULP!)** · **`16,512–16,660` 6.5K pp (`+5.9–6.8%`, `P2=3` 109–152× lower FP64 error!)** · `HC_SOA128` + `GDN_PIPE_T8` + `DENSE_I8_TC_K512/FUSE` + `cap_auto_cache_slots` (`-6.80 GiB` peak) + `CUDA_STACK_BYTES=256` (`3,701` kernels `LOCAL:0`) |
| **[`engines/inkling/`](engines/inkling/)** | `strata-inkling.exe` (`#1–#3`) | **Inkling-2-Mini** 26.4B-A5.4B (`SQ-20` SF4/MX8, `3×` looped core = `48` visits) + BF16 ViT *(see Basalt `#4` for Unbound v3.1)* | **256K** (`FP8`), **512K** (`--kv-last-loop`), **1M** (`Hybrid K8V4`) | 5L `SWA-2048` `DFlash 2` (`40.3 MiB` flat KV, **`W4-03` Turn-2 KV reuse fix**) | **Short / Math (`#1`, W4+P17):** `215.0 → 644.9` (**`3.00×`**) / **`619.9` warm budgeted math (`+8.0%` vs W7; `717.1` unbudgeted pk)** · **256K:** `51.0 →` **`420.3`** (**`8.25×`**) · **`W4-03` Turn-2 DFlash2 KV reuse `0 → 1,029/1,029` tok** + `W4-01` `hold_budget` disarm + **P17 exact FMA RoPE** + `STRATA_INK_MIX_DECODE` (`547` kernels `LOCAL:0`) |
| **[`engines/qfn/`](engines/qfn/)** | `strata.exe` (`#7–#8`, `#12`) | **Qwen3.8 Gyro-S v3 Vision** (`#7`, `TQ1_0`), **Looped Gyro-S `T=2`** (`#8`, `64L`, `v3-uncal`), **Swift Heretic Vision** (`#12`, `IQ3_S-85G`) | **256K** streamed `INT8` (32K GPU win) + `SELECT_F16` + opt-in `--kv e8` | Full-PDL TC `DFlash 2` (`DF2_KV_FUSE` + `ATTN_SPLIT`) / `xupremix` `looped-v3-uncal` / `MTP-4` | **Gyro-S v3+V (`#7`, W7+P17):** `270.4 →` **`439.5` warm math (`+10.6%` A/B!) / `239.9` coding (`+7.5%` A/B!)** · **`+280 MiB` free VRAM (`4,526 MiB`)** · `QSA_SPLIT_ATTN=1` + `FUSE_Q8=1` + `GDN_PIPE_T8` + `DENSE_I8_TC_K512/FUSE` + `<think>`-gated LoopCD + CUDA Green Contexts · **Looped `T=2` (`#8`):** `161.9` (`2.45×`) · (`3,612` kernels `LOCAL:0`) |
| **[`engines/q35-dense/`](engines/q35-dense/)** | `strata.exe` (`#10–#11`) & Basalt (`#9`) | **Qwen3.8-27B Dense** GGUF (`#10` Turbo-Brilliance `Q6_K`, `#11` Whitehat `UD-Q6_K_XL`, `64L`) + **`#9` QUASAR NVFP4 Basalt** (`256K INT8 KV`) | **256K** all-VRAM `FP4` (GGUF) / **`INT8`** (`#9` Basalt) | Sampled `MTP-4` (`98K` shortlist) / **`DFlash 2 (16)+Sfx5`** (`#9`) | **QUASAR NVFP4 (`#9`):** **`801.6` struct (`15.4×`!) / `708.6` code / `286.6` conv / `5.1s` load / `12.3 GiB` free** · **GGUF All-VRAM (`#10`, W5+P17):** `51.9 →` **`173.1` coding (`3.34×`) / `150.3` math** · **`W5-03` `+371 MiB` free VRAM (`2,067 MiB` total w/ P17 `PLE_COMPACT` + `STACK_BYTES=256`)** · **59/64 DMA:** `99.4` (`3.78×`) |
| **[`engines/hy4-flash/`](engines/hy4-flash/)** | `maya-hy4f.exe` (`#13`) / `strata-hy4.exe` | **Hy4-Flash** Uncensored `220B IQ2_XXS` Vision (`#13`) & `119B SQ-64` (4-tier, `0` SSD) | **256K / 128K** elastic `Q8` MLA (`-753 MiB` `ivg` ring) | Embedded `Q3_K` MTP / `DFly2` Tree-8 + `Splash` Suffix | **Uncens. 220B+V (`#13`, W6+P17):** **`92.6` warm greedy math (`+30.1%` vs W7, pk `103.2`) / `98.7` warm sampled coding `T=0.7` (`+15.2%`, `91.4%` acc)** · `45s` load (`-15.1%`) · **P17 fused iHC+RMSNorm (`tessera 9020d7ef`) + Zen5 2-level CCD barrier & LPT MoE (`ik_llama #2988/#3000`) + `W6-01` AVX2 8-wide SIMD sparse sampling (MSVC `__SSE2__` fix!) + atomic `routing-stats.txt` + bare `</think>` fix (`2,072` kernels `LOCAL:0`)** |
| **[`engines/maya/`](engines/maya/)** | `strata-maya.exe` (`#14`) | **GLM-5.3-Flash** Abliterated `Maya-M` DFlash2 Vision (`#14`, 45L ablate, `VLEND/VRECLAIM` ViT) & `Maya-S24` (`321B-A18B`, 3-tier) | **128K** all-GPU `INT8` NoPE-MLA (`1.05 GiB`) + 34L KDA | `DFlash 2` (`v3` 3-seg graphs + 16C `WIN_CPU_MERGE` + `#1545` coop fix + opt-in `#1166` `MAYA_GLM_LOOKUP`) | **`Maya-M` DF2+V (`#14`, W6+P17):** **cold math `23.8 → 32.9` (`+38.2%` vs P13, `+4.1%` vs W7) / warm math `35.0 → 63.1` (`+80.3%` vs P13, `+6.9%` vs W7, `96.6%` acc!) / warm coding `42.2`** · **P17 Zen5 2-level CCD barrier & LPT MoE + exact FMA RoPE + `W6-05/06` Win32 IOCP UAF/`LayerGraphs` LRU + atomic `_SPAWN_LOCK`/`_ENDING` + opt-in unpinned overflow RAM (`MAYA_GLM_UNPIN_RAM_GB`) (`3,439` kernels `LOCAL:0`)** · **`Maya-S24` hist.:** `7.5 → 49.5` (`6.60×`) |

---

## Qwen4 1,347+ tok/s Solo, 1,500 DiffMirror, 40.98K 24.8K PP, 3,988 64-Slot & All-Engine Visual Receipts

<img src="charts/qwen4-basinkv-looped-progression.png" alt="Qwen4-35B-A3B NVFP4 1,347+ tok/s Basalt, Swift-Qwen4 Hermes LoRA, 1M All-VRAM nvfp4_rk and Looped T=3 Progression" width="880" />

<img src="charts/all-engines-overview.png" alt="All 6 Tuned CUDA Engines Throughput and Memory Tier Placement on RTX 5090 + 9950X3D" width="880" />

<img src="charts/before-after-speedups.png" alt="Stock vs Tuned Speedup Receipts Across All 6 CUDA Engines" width="880" />

<img src="charts/phase4-gains.png" alt="Dec 6–16 Phases 6–17 & Audit Waves 1–7 Cross-Engine Speedup Jumps and Long-Context Prefill" width="880" />

```text
Engine / Model                               Stock / Init -> Tuned (tok/s)          Gain (Waves 1-7 + Phase 17, e6023ac)
Qwen4-35B Basalt 1M nvfp4_rk (#24, P17)      397.1 / 22.4K -> 1,347 / 40.98K 24.8K  3.39x dec / +82.6% pp / 839 guided JSON (walk_ff)
Qwen4-35B Basalt 1M Shadows (Diff / Edit)    873.7 / 656.1 -> 1,485 (1.5K) / 1,387  +71.7% DiffMirror (89% skip!) / +111.3% Edit/Copy
Qwen4-35B Basalt 1M Multi-Slot (8 / 64)      150 / 1,849   -> 2,278 pk / 3,988 pk   13-15x 8-slot (-44% graph VRAM) / +58% 64-slot
Qwen4-35B Basalt 256K+V (#22, P14-17)        402.5 / 33.2K -> 1,341 (1.41K) / 37.9K 3.33x dec / +14.1% pp16K (s8 m16n8k32 INT8 QSA)
Swift-Qwen4 256K/1M + Hermes (#26/#28 P17)   866 / 36.9K   -> 887.4 / 37.95K INT8   +2.5% code / +2.9% 24.8K INT8 pp / 12s load (-39%)
Qwen4-35B Strata 256K+V (#16, W7+P17)        402.5 / 581.2 -> 825.4 math / 658 code 2.05x math / +13.3% code / +6.8% pp6k (16.66K P2=3)
Qwen3.8-27B QUASAR NVFP4 (#9 P14-17)          51.9 / 247.2 -> 801.6 / 286.6         15.4x struct / 5.1s load / 12.3G free (317K KV)
Inkling-2-Mini 26B (#1 Math / 256K / Turn2)  215.0 /  51.0 -> 620-717 / 420.3       +8.0% budg. math / 8.25x @ 256K / 1,029 Turn-2 KV!
Qwen4-35B Basalt Loop T=3 72L (#23/#25)      212.2 / 435.6 -> 691.4 / 667.3         3.26x 256K / 3.14x 1M nvfp4_rk (310-324 @ 462K)
Inkling Unbound v3.1 DF2 (#4 P16-17)         423.6 code    -> 500.2 code / 640 ans  +18.1% coding + PR #2519 budget fix (9s load)
Qwen3.8 Gyro-S v3 (#7 P17) / Loop T=2 (#8)   270.4 /  66.2 -> 439.5 warm / 161.9    +10.6% warm math / +7.5% code (+280M VRAM) / 2.45x
Qwen3.8-27B Q35 GGUF (#10 W5+P17)             51.9 / 146.5 -> 173.1 code / 150.3 m  3.34x code / +493 MiB free VRAM (2,067 MiB)
Hy4-Flash 220B Uncensored (#13 W6+P17)        71.2 /  85.7 -> 92.6 math / 98.7 code +30.1% warm math / +15.2% sampled code (iHC + CCD)
GLM-5.3 Maya 321B (#14 Maya-M W6+P17)         23.8 /  35.0 -> 32.9 cold / 63.1 warm +80.3% vs P13 / +6.9% vs W7 (96.6% acc, 42.2 code)
DeepSeek-V4.1-1214 Uncensored (#15 W7+P17)    23.1 /  31.6 -> 38.6 code / 60.5 math +22.2% warm code / 286.4 2.7K pp / 0.1% SSD (17s)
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

- **[`METHODOLOGY.md`](METHODOLOGY.md)** — Verification gates (`LOCAL:0, STACK:0` across **`19,656` kernels**, SASS PDL order check, FP16/KL parity, mirrored ABBA discipline) and the complete **"Do Not Re-Try" / Bisected Regression Ledger** (Phases 6–17 `G6-09..G17-03`: L2 persisting window, `STRATA_NVFP4_LDS_NT8=1`, rotated-V Qwen4 collapse vs `nvfp4_rk`, `int4_g32`/`hi5`, `DownBulk4`/`Down512`, `window_gemm` DSMEM, `#2004` Win11 `cs_prio`, `BASALT_SOLO_DF2_RULE=1`, `G16-01` Gumbel coupling OFF, `G16-02` CUDA 13.5 cuBLAS `6854729`, **`G17-01` keep FP8 `hc_fp8_mix` + weight-cached `grouped_up_wide_kernel`**, **`G17-02` keep Maya `#14` `disk_skip_layer=0` & overflow-RAM opt-in on 64 GiB DDR5**, and **`G17-03` avoid `STRATA_QSA_SPLIT_ATTN=2` on Q4-Lite `#16–#21` — use `PROMPT_ATTN_P2=3` + 0-ULP stack**).
- **[`profiles/profiles.template.json`](profiles/profiles.template.json)** — All **28 consolidated Vision-ready live-measured tuned profiles (`#1–#28`, incl. Phase 17 Q4-Lite/QFN/Q35 flag stacks, `#15` DS4.1-1214 Uncensored, `#22–#25` Qwen4 Basalt 256K/1M/Looped, and `#26–#28` Swift-Qwen4 + `--lora hermes` 256K/512K/1M)** with machine-local paths replaced by `<MODELS_DIR>`, `<STRATA_DATA_DIR>`, `<CACHE_DIR>`, and `<WORK_DIR>`.
- **[`profiles/amd-vulkan-suffix/`](profiles/amd-vulkan-suffix/README.md)** — Community Radeon 8060S (Ryzen AI Max+ 395 / Mesa RADV Vulkan) confirmed-suffix drafting benchmark (`Laguna-S 2.1 Q5 + DFlash`, `56.2 → 100.2 tok/s` copy, `53.2 → 76.2 tok/s` one-line edit) by `@Mainkill1` ([PR #1](https://github.com/IronWolve/strata-llm-speed-tunes/pull/1)), with stdlib `replay.py` fixtures and side-by-side RTX 5090 CUDA `sm_120a` replication (`959–999 tok/s` copy/repeat, `805.5 tok/s` 7.1K long-edit).
- **[`charts/`](charts/)** — **15 dark-theme charts**: 3 updated Dec 16 Audit Waves 1–7 & Phase 17 continuous progression showcases (`tunes-hero-progression.png`, `continuous-speed-timeline.png`, `qwen4-basinkv-looped-progression.png`), 6 updated multi-engine charts (`all-engines-overview.png`, `before-after-speedups.png`, `phase4-gains.png`, `hybrid-tier-breakdown.png`, `q35-qfn-scaling.png`, `maya-1socket-ab.png`), plus 6 legacy deep-dive charts.

---

## Attribution & License Note

All source excerpts in `engines/*/src/` cite their original upstream project, file path, and base commit SHA. This repository publishes **focused optimization snippets, configuration templates, and engineering playbooks**—not full redistributions of upstream inference engines. Please respect the respective licenses of each upstream project when integrating snippets.
