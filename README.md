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

<img src="charts/tunes-hero-progression.png" alt="Strata-Port Continuous Speed Tuning Progression — Stock Baselines to Dec 14 Phase 16 Across 6 CUDA Engines" width="940" />

Cross-engine performance tuning playbooks, extracted CUDA/AVX-512/Win32 source code, zero-rebuild flag recipes, and coding-agent porting briefs for running dense, looped, and massive MoE LLMs (`26B` to `321B` / `241 GiB`) fast on consumer and workstation hardware — **applicable across NVIDIA Ampere/Ada/Hopper/Blackwell, AMD ROCm/HIP, x86 AVX2/AVX-512 & ARM CPUs, and both Windows & Linux** (with primary benchmark receipts measured on a single **RTX 5090 32 GiB + Ryzen 9 9950X3D + 64 GiB DDR5 + NVMe** workstation).

> **Why This Repo Exists:** Covers all **6 tuned CUDA 13.5 `sm_120a` engines (`28` consolidated Vision-ready live-measured profiles `#1–#28`, `19,314` main kernels audited, `0` register spills `LOCAL:0, STACK:0`, `0` live PDL races, full CUDA 13.5 cuBLAS `6854729` + `ptxas 13.x` safety audit)** plus cross-engine harvests from **`Niko1221/Strata`**, **`zellige-ai/basinkv`**, **`jasontitus/loopedqwen`**, **`jesdga95/basalt`**, **`MiaAI-Lab/Qwen4-35B-RTX-PRO-6000`**, **`chenwainuo/qwen4_fast`**, **`eelbaz/sylph`**, **`Maxrio9/project-maya`**, **`ashhart/TensorFold`**, **`RustingStrata`**, **`kindlingai/tessera`**, **`iamwavecut/ninfer-all`**, **`ik_llama.cpp`**, **`exllamav3`**, **`vLLM-Moet`**, **`Noir-Lime/Strata`**, **`Strata-DS`**, **`atlas-ingine`**, **`hy4-flash-exlr8-gr8`**, **`FreeToken`**, **`tandem.cpp`**, and **`ggml-org/llama.cpp`**. Because custom multi-engine builds diverge too far for clean upstream PRs, every verified tune is organized across **three layers**:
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
| **Spill & Safety Gate** | **`0` spilling kernels (`LOCAL:0, STACK:0`)** across **`19,314` main CUDA kernels** (`cuobjdump --dump-resource-usage`) + **`0` live pre-`ACQBULK` PDL loads** + **CUDA 13.5 cuBLAS `6854729` & `ptxas 13.x` `cvta.to.shared.u64` safety fixes** across all **6 compiled CUDA engines** (`strata-basalt.exe`, `strata-q4-lite.exe`, `strata.exe`, `strata-inkling.exe`, `strata-maya.exe`, `maya-hy4f.exe`) |

---

## Dec 6–14 Phases 6–16 Verified Old → New Speedups (Zero Regressions)

### Decode Throughput (tok/s)

| Profile & Workload | Engine | Old (tok/s) | New (tok/s) | % Increase | Key Optimization & Verification |
| :--- | :---: | --: | --: | --: | :--- |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`tg struct` / `conv` / `prose`, **P11–16**) | `strata-basalt` | `1,079.3` / `501.3` / `386.9` | **`1,329–1,347`** *(idle P14 `1,342` pk / `634.5` conv / `490` prose; P16 busy `576` conv / `922–944` live code)* | **`+24.8%`** / **`+26.6%`** / **`+26.6%`** | **Phases 7–16:** `DFlash2` graphs + `GateUpSmall512`/`L2::evict_first` + in-place bit-plane `i8p_head` (`-365 MiB`) + 80-reg `head_topk` + `min_p` vhead + `BASALT_SOLO_DF2_RULE=1` + **`#2605+#2606` 4-CTA/SM `verify_attn_nvfp4`** + `#2646/#2649/#2650/#2682` + `12.8–13s` load (`-36.7%`) + **load-time `--lora` (`0 MiB` VRAM, 0% penalty)** + cuBLAS `6854729` & `ptxas 13.x` fixes |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`DiffMirror` unified diff, **P14**) | `strata-basalt` | `873.7` *(wall `530.2`)* | **`1,460–1,485`** *(pk **`1,500`**, `89%` DF2 skipped!)* | **`+70.0%`** *(pk **`+71.7%`**)* | Phase 7 lazy `DiffMirror` shadow + **Phase 14 Doc #1 `min(LONG_ORDER, window-1)=7` suffix bypass (`122/137` DF2 launches skipped, `100%` exact SHA)** |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`462,244`-tok live decode, **P11–12**) | `strata-basalt` | `403.4` | **`598.4` FP32 / `643.7` `--indexer-fp8`** *(`671.7` @ 98.6K)* | **`+48.3%`** / **`+59.6%`** | 8-CTA 1M QSA top-k + FP16 TC `verify_attn<6>` + opt-in `--indexer-fp8` (`-0.93 GiB` 1M KV `7.09 → 6.16 GiB`, `100%` dual-needle+sum recall) |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`JsonCopy` JSON write, **P11–16**) | `strata-basalt` | `656.1` *(wall `607.6`)* | **`1,196.1`–`1,248.5`** *(wall `1,086.4`)* | **`+82.3–90.3%`** | Lazy `JsonCopy` shadow + `GateUpSmall512`/`hi6` `Exact-Seed-1` + `#2682` compact suffix cursor (`100%` exact SHA) |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (**8-Slot / 64-Slot Batch**, **P10–16**) | `strata-basalt` | `150` *(8-slot serial)* / `1,849` *(64-slot pre-fix)* | **`1,955.1` wall / `2,278` pk** *(8-slot)* · **`2,919.3` wall / `3,988` pk** *(64-slot)* | **`13–15×`** *(8-slot)* / **`+58%`** *(64-slot)* | Segmented 4-bit verify + 1-pass graphed DF2 + single-launch `commit_window` (P15) + `#1514` `36` bucketed graphs (`-44%` VRAM) + `#1397` 8192-row interleaved prefill + Win11 WDDM headroom/reclaim |
| **`#22` Qwen4-35B NVFP4 256K** (`tg struct` / `conv` / `prose`, **P13–16**) | `strata-basalt` | `1,080.5` / `444.8` / `410.6` | **`1,329–1,341`** *(med `1,351`, p10 `1,411`)* / **`600.8`** / **`492.1`** | **`+24.1%`** / **`+35.1%`** / **`+19.8%`** | Phases 13–16: in-place `i8p_head` + `head_topk` + `BASALT_DF2_BLOCK_KEEP=0.7` (`+4.5%` conv) + `gr_up_mix_q` + `#2605/#2646/#2682` (`11s` load) |
| **`#26–#28` NEW Swift-Qwen4-35B + `--lora hermes`** (256K / 512K / **1M**, **P15–16**) | `strata-basalt` | *(New Dec 13)* | **`1,245–1,265` struct / `575` conv / `867` live code** | **`-39.4%` load (`19.8→12s`)** | GPTQ NVFP4 (`KLD 0.0656`) + **zero-VRAM load-time `--lora hermes`** (`0%` speed penalty, `-28..54%` thinking tokens, `+7.0 pp` Terminal-Bench 2.1, `8.3 GiB` free @ 1M) |
| **`#25` / `#23` Qwen4-35B Looped `T=3` 72L** (1M `nvfp4_rk` / 256K) | `strata-basalt` | `212.2` *(`#21` spill)* / `656.4` | **`667.3`** *(`310–324` @ 462K)* / **`691.4`** | **`+214.5%`** / **`+5.3%`** | Zero-LoRA Looped `T=3` + 1M all-VRAM `nvfp4_rk` + P16 `loop_adapter.cu` cuBLAS `6854729` fix (`100%` 462K recall, `8.8 GiB` free) |
| **`#15` DeepSeek-V4.1-1214 Uncensored** (warm code / warm math / load, **P16**) | `strata-basalt` | `27.3` / `19.2–24.3` / `25s` load | **`32.1` code / `37.2` math / `17s` load** | **`+17.6%`** / **`+53%`** / **`-32%` load** | AtomicChat 1214 Uncensored GSQ-RCO + **P14 `#2468` Q8_0 planes** + **P16 PR `#2685` whole-blob aligned NVMe reads, per-expert CPU overlap & lookahead prefetch + `#2704` 8-way LRU `PleReader`** (`0.0–0.1%` SSD!) |
| **`#4` Inkling-2-Mini Unbound v3.1** (coding & budget fix, **P16**) | `strata-basalt` | `423.6` *(P14)* | **`500.2`** (`91.1%` acc; `640.3` ans) | **`+18.1%`** | **P16 PR `#2519` fixes thinking-budget empty answers under `--max-running 2`** + `T>0` graphed DFlash2 + `9s` load |
| **`#16` Qwen4-35B Strata 256K** (math, **P14–16**) | `strata-q4-lite` | `514.2` *(P6)* / `596.9` *(P14)* | **`734.8–775.1`** *(P16 live, `88.6%` acc)* | **`+23–43%`** | Opt-in `STRATA_PA_I8_TR` + `PROBE_FULL` + **P16 PR `#9798` Win32 overlapped load + `#9395` contiguous DF2 arena + `#9729` `<8K` checkpoint + cuBLAS `6854729` guard** |
| **`#14` GLM-5.3-Flash 321B Maya-M** (cold → warm math, **P14–16**) | `strata-maya` | `23.8` cold / `35.0` warm | **`30.3` cold / `47.1` warm** (`94.7%` acc) | **`+27.3%`** / **`+34.6%`** | **P14 `#1547` Win11 `glm_set_device` skip** + **P15 `#1719` AVX-512 VNNI** + **P16 `#1717` WDDM `__grid_constant__` H2D + `exllamav3 #764` decode-only expert hotness** |
| **`#13` Hy4-Flash 220B Uncensored** (load / cold → warm math, **P13–16**) | `maya-hy4f` | `53.0s` load / `21.4–52.5` | **`45s` load / `61.8` cold / `103.2` warm** | **`-15.1%` load** / **`+96%` warm** | **P13 `HY4F_LANE_FLOW=1`** + **P14 `#1547` `set_device` skip** + **P15 `#1719` AVX-512 VNNI** + **P16 `cbccaf3` batched `PrefetchVirtualMemory` + `hy4f_vision` cuBLAS `6854729` fix** |
| **`#9` Qwen3.8-27B QUASAR Basalt** (live conv / struct, **P12–14**) | `strata-basalt` | `247.2` / `788.4` | **`286.6`** / **`801.6`** (`5.1s` load) | **`+15.9%`** / **`+1.7%`** | `RecTreeMode` zero-stack GDN + P14 graphed `T>0` DFlash2 + `12.3 GiB` free VRAM (`316.8K` KV) |

### Long-Context Prompt Prefill Throughput (tok/s — NOT Decode)

| Profile & Prompt Depth | Engine | Old Prefill (tok/s) | New Prefill (tok/s) | % Increase | Key Optimization & Verification |
| :--- | :---: | --: | --: | --: | :--- |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`pp16K` / `pp24.8K` live, **P16**) | `strata-basalt` | `22,444` *(P6)* / `34,770` *(P15 busy)* | **`38,235` (pk `39,238`)** / **`37,423` live** | **`+70.4%`** *(vs P6)* / **`+10.0%`** *(vs P15)* | **P16 `#2605+#2606` direct-decode NVFP4 prefill + BF16 QSA layout + fused BF16→FWHT→NVFP4 KV append + `#2646` `setmaxnreg` `i8_gemm` + `#2649` `gdn_prompt` + `#2650` `uint4` `moe_fp4`** |
| **`#28` Swift-Qwen4 1M + `--lora hermes`** (`pp64K` / `pp16K`, **P16**) | `strata-basalt` | `33,689` *(P14 idle)* / `34,598` *(P15)* | **`37,163` (pk `38,529`)** / **`36,000` (pk `38,781`)** | **`+10.3–14.4%`** / **`+4.1–12.1%`** | Same Phase 16 `#2605+#2606+#2646` NVFP4/QSA/i8 prefill stack measured under ~24% desktop GPU load (`12s` load, down from `19.8s`!) |
| **`#24` Qwen4-35B 1M `nvfp4_rk`** (`pp256K` / `pp512K` / `pp768K`, **P10–14**) | `strata-basalt` | `21,910` / `19,084` / *N/A* | **`33,511`** / **`28,070`** / **`24,971`** | **`+52.9%`** / **`+47.1%`** / **`799K` in `32s`** | 2-level 2M `qsa_topk_part` + `<=48 MiB` L2 compact `sel_stride` + FP8 QSA scorer + pipelined `union_attn` + opt-in `BASALT_QSA_UDEPTH32K=1` (`+2.6–5.1%` cold `64–142K`) |
| **`#22` Qwen4-35B Basalt 256K** (`pp16K` / `pp64K`, **P14–16**) | `strata-basalt` | `33,219` / `31,196` | **`37,900`** *(idle P14; `37,184` [pk `37,474`] busy P16)* / **`34,669`** | **`+14.1%`** / **`+11.1%`** | `mxf8f6f4` + `RopeDekker32` + pipelined `union_attn` + P16 `#2646/#2649/#2650` |
| **`#15` DeepSeek-V4.1-Flash** (`pp65536` / `pp32768` prefill) | `strata-basalt` | `1,270` / `1,006` | **`1,900`** *(pk `2,019`)* / **`1,419`** *(pk `1,463`)* | **`+49.6%`** *(pk **`+59.0%`**)* / **`+41.1%`** *(pk **`+45.4%`**)* | `BASALT_LAYER_MAJOR=1` (`0` extra VRAM, `100%` 23.8K recall) + SM120 MXFP4 TC Indexer (`78.3 µs`) + Split-K FP16 TC MQA (`14.8 µs`) |
| **`#16` Qwen4-35B Strata Prefill** (`SELECT_F16` / `GDN_FUSE_QK`, **P15–16**) | `strata-q4-lite` | `15,187` *(110K)* / `9,535` *(4.2K)* | **`16,017`** *(110K)* / **`9,998`** *(4.2K, `14,499` @ 6.5K P16)* | **`+5.5%`** / **`+4.9%`** | `STRATA_SELECT_F16=1` + **P15 PR `#9681` opt-in `STRATA_GDN_FUSE_QK=1`** (`64` regs `LOCAL:0`, 100% bit-exact SHA) |

---

## Continuous Stock → Dec 14 Phase 16 Progression Across All 6 CUDA Engines (`28` Profiles)

<img src="charts/continuous-speed-timeline.png" alt="Continuous Stock-to-Latest Speed Progression Across All 6 Tuned CUDA Engines" width="900" />

| Engine Folder | Binary (`#` Profiles) | Target Models & Quantization | Context / KV | Speculative Path | Stock / Init → Tuned Results (`2026-12-14`, `fde35bb`) |
| :--- | :---: | :--- | :--- | :--- | :--- |
| **[`engines/basalt/`](engines/basalt/)** | `strata-basalt.exe` (`#4–#6`, `#9`, `#15`, `#22–#28`) | **`Qwen4-35B-A3B NVFP4`** (`#22` 256K, `#23` Loop `T=3`, `#24` 1M `nvfp4_rk`, `#25` Loop `T=3` 1M), **NEW `Swift-Qwen4-35B + --lora hermes`** (`#26–#28` 256K/512K/1M), **`Qwen3.8-27B QUASAR`** (`#9`), **`Inkling Unbound v3.1`** (`#4`), **`Cyber v2`** (`#5–#6`), **`DeepSeek-V4.1-1214 Uncensored`** (`#15`) | **1M ALL-VRAM `nvfp4_rk` TC** (`#24–#25/#28`, opt-in `--kv k8v5` `10.52 GiB` / `--indexer-fp8` `6.16 GiB`), **256K/512K `INT8`** (`#22/#23/#26/#27/#9`), **256K/1M** `FP8`/`NVFP4` (`#4–#6`), **128K** MLA (`#15`) | Zero-patch CUDA-graphed **`DFlash 2`** (bucketed 1–64 slots, single-launch `commit_window`, `SOLO_DF2_RULE=1` / `BLOCK_KEEP=0.7`) + **Leviathan DF2** + **in-place `i8p_head` (`-365 MiB`)** + **`DiffMirror`/`JsonCopy` (`min(8, W-1)=7`)** + **`#2682` suffix cursor** + **DS41 DSpark** | **1M `#24 nvfp4_rk` (P14–16):** **`1,329–1,347` struct / `634.5` conv / `490` prose / `1,460–1,485` (pk `1,500`) DiffMirror (`89%` DF2 skipped!) / `38.2K` (pk `39.2K`) pp16K (`+70%`) / `643.7` @ 462K (`+59.6%`) / `12.8–13s` load / `3,988` 64-slot pk** · **NEW Swift `#26–#28` (`--lora hermes`):** **`1,265` struct / `37.2K` (pk `38.5K`) pp64K / `867` live code / `12s` load (`-39%`) / `0 MiB` LoRA VRAM** · **`#22`:** `1,341` struct (`1,411` p10) / `37.9K` pp16K · **Loop `#23/#25`:** `691` / `667` · **QUASAR `#9`:** `801.6` (`15.4×`) · **Unbound `#4`:** **`500.2` coding (`+18.1%`) + PR `#2519` fix** · **DS41-1214 Uncensored `#15` (P16):** **`17s` load (`-32%`), `32.1` warm coding (`+17.6%`), `37.2` warm math, `0.0–0.1%` SSD** |
| **[`engines/q4-lite/`](engines/q4-lite/)** | `strata-q4-lite.exe` (`#16–#21`) | **Qwen4-35B-A3B NVFP4** (`40L`, `10,240` all-GPU experts + FP8 PLE) & **Looped `T=3`** (`72` eff. L, `delta_rms_match`), all elastic GPU Vision | **256K / 512K / 1M** **BasinKV Rotated `INT8`** (`64K–256K` VRAM + DDR5) | Causal block-input `DFlash 2` (full PDL + contiguous VRAM arena `#9395` + opt-in `#9748` batched DF2 + `106K` subset head) | **256K+V (`#16`, P14–16):** `402.5 →` **`734.8–782.3` math** (`88.6%` acc) · **P15 `STRATA_GDN_FUSE_QK=1` `+4.9%` pp (bit-exact)** · **`16,017` 110K pf** · **P16 cuBLAS `6854729` guard + `#9798` Win32 overlapped load + `#9729` `<8K` checkpoint** · **1M (`#18`) / 512K (`#17`):** `751–755` (`2.15×`) · **Loop `T=3` (`#19/#21`):** `435.6` / `299.1` |
| **[`engines/inkling/`](engines/inkling/)** | `strata-inkling.exe` (`#1–#3`) | **Inkling-2-Mini** 26.4B-A5.4B (`SQ-20` SF4/MX8, `3×` looped core = `48` visits) + BF16 ViT *(see Basalt `#4` for Unbound v3.1)* | **256K** (`FP8`), **512K** (`--kv-last-loop`), **1M** (`Hybrid K8V4`) | 5L `SWA-2048` `DFlash 2` (`40.3 MiB` flat KV, `72.4%` acc) | **Short / Math (`#1`):** `215.0 → 644.9` (**`3.00×`**) / **`714.6–717.1`** math (**`3.34×`**) · **256K:** `51.0 →` **`420.3`** (**`8.25×`**) · **P13 warp-parallel `k_ink_attn_res_mix` + P16 `ptxas 13.x` `cvta.to.shared.u64` + 0-ULP `ink_runner` write gating (`547` kernels `LOCAL:0`)** |
| **[`engines/qfn/`](engines/qfn/)** | `strata.exe` (`#7–#8`, `#12`) | **Qwen3.8 Gyro-S v3 Vision** (`#7`, `TQ1_0`), **Looped Gyro-S `T=2`** (`#8`, `64L`, `v3-uncal`), **Swift Heretic Vision** (`#12`, `IQ3_S-85G`) | **256K** streamed `INT8` (32K GPU win) + `STRATA_SELECT_F16=1` | Full-PDL TC `DFlash 2` / `xupremix` `DFlash2-looped-v3-uncal` / `MTP-4` | **Gyro-S v3+V (`#7`):** `270.4 →` **`299.4–322.1 tok/s`** · **Looped `T=2` (`#8`):** `66.2 →` **`161.9 tok/s`** (**`2.45×`**, `81.2%` acc) · **Swift `IQ3_S` (`#12`):** `107–138 tok/s` + **P16 PR `#8738` INT8 TC prompt kernels for 6 i-quant `down` projections + cuBLAS `6854729` guard + `#9798` overlapped load (`3,505` kernels `LOCAL:0`)** |
| **[`engines/q35-dense/`](engines/q35-dense/)** | `strata.exe` (`#10–#11`) & Basalt (`#9`) | **Qwen3.8-27B Dense** GGUF (`#10` Turbo-Brilliance `Q6_K`, `#11` Whitehat `UD-Q6_K_XL`, `64L`) + **`#9` QUASAR NVFP4 Basalt** (`256K INT8 KV`) | **256K** all-VRAM `FP4` (GGUF) / **`INT8`** (`#9` Basalt) | Sampled `MTP-4` (`98K` shortlist) / **`DFlash 2 (16)+Sfx5`** (`#9`) | **QUASAR NVFP4 (`#9`, P14):** **`801.6` struct (`15.4×`!) / `708.6` code / `286.6` live conv / `5.1s` load / graphed `T>0` DF2 / `12.3 GiB` free** · **GGUF All-VRAM (`#10`):** `51.9 → 146.5` code / **`169.6`** short (**`3.27×`**) · **59/64 DMA:** `26.3 →` **`99.4`** (**`3.78×`**) |
| **[`engines/hy4-flash/`](engines/hy4-flash/)** | `maya-hy4f.exe` (`#13`) / `strata-hy4.exe` | **Hy4-Flash** Uncensored `220B IQ2_XXS` Vision (`#13`) & `119B SQ-64` (4-tier, `0` SSD) | **256K / 128K** elastic `Q8` MLA (`-753 MiB` `ivg` ring) | Embedded `Q3_K` MTP / `DFly2` Tree-8 + `Splash` Suffix | **Uncens. 220B+V (`#13`, P13–16):** **load `53.0s → 45s` (`-15.1%`)** · **`61.8` cold / `103.2` warm math** · **`64.6` coding** (`HY4F_LANE_FLOW=1` + `#1547` `set_device` skip + `#1719` AVX-512 VNNI + `cbccaf3` batched `PrefetchVirtualMemory` + `hy4f_vision` cuBLAS `6854729` fix + opt-in `HY4F_HOST_HUGE=1`, `2,068` kernels `LOCAL:0`) |
| **[`engines/maya/`](engines/maya/)** | `strata-maya.exe` (`#14`) | **GLM-5.3-Flash** Abliterated `Maya-M` DFlash2 Vision (`#14`, 45L ablate, `VLEND/VRECLAIM` ViT) & `Maya-S24` (`321B-A18B`, 3-tier) | **128K** all-GPU `INT8` NoPE-MLA (`1.05 GiB`) + 34L KDA | `DFlash 2` (`v3` 3-seg graphs + 16C `WIN_CPU_MERGE` + `#1545` coop fix + opt-in `#1166` `MAYA_GLM_LOOKUP`) | **`Maya-S24` DF2:** `7.5 →` **`44.7–49.5`** (**`6.60×`**) · **`Maya-M` DF2+V (`#14`, P14–16):** **cold math `23.8 → 30.3` (`+27.3%`) / warm math `35.0 → 47.1` (`94.7%` acc)** (`#1547` `set_device` skip + `#1719` AVX-512 VNNI + `#1717` `__grid_constant__` WDDM H2D + `exllamav3 #764` decode-only hotness + `#1720`/`#1715`/`#1716`, `3,437` kernels `LOCAL:0`) |

---

## Qwen4 1,347+ tok/s Solo, 1,500 DiffMirror, 39.2K pp16K, 3,988 64-Slot & All-Engine Visual Receipts

<img src="charts/qwen4-basinkv-looped-progression.png" alt="Qwen4-35B-A3B NVFP4 1,347+ tok/s Basalt, Swift-Qwen4 Hermes LoRA, 1M All-VRAM nvfp4_rk and Looped T=3 Progression" width="880" />

<img src="charts/all-engines-overview.png" alt="All 6 Tuned CUDA Engines Throughput and Memory Tier Placement on RTX 5090 + 9950X3D" width="880" />

<img src="charts/before-after-speedups.png" alt="Stock vs Tuned Speedup Receipts Across All 6 CUDA Engines" width="880" />

<img src="charts/phase4-gains.png" alt="Dec 6–14 Phases 6–16 Cross-Engine Speedup Jumps and Long-Context Prefill" width="880" />

```text
Engine / Model                               Stock / Init -> Tuned (tok/s)          Gain (Phases 6-16, fde35bb)
Qwen4-35B Basalt 1M nvfp4_rk (#24, P16)      397.1 / 22.4K -> 1,347 / 38.2K (39.2K) 3.39x dec / +70.4% pp16K / +59.6% 462K (644 FP8 idx)
Qwen4-35B Basalt 1M Shadows (Diff / JSON)    873.7 / 656.1 -> 1,485 (1.5K) / 1,249  +70.0% DiffMirror (89% DF2 skip!) / +90.3% JsonCopy
Qwen4-35B Basalt 1M Multi-Slot (8 / 64)      150 / 1,849   -> 2,278 pk / 3,988 pk   13-15x 8-slot (-44% graph VRAM) / +58% 64-slot
Qwen4-35B Basalt 256K+V (#22, P14-16)        402.5 / 33.2K -> 1,341 (1.41K) / 37.9K 3.33x dec / +14.1% pp16K (11s load)
Swift-Qwen4 1M + --lora hermes (#28, P16)    33.7K / 19.8s -> 37.2K (38.5K) / 12s   +14.4% pp64K / -39.4% load / 0 MiB LoRA / -28..54% think
Qwen4-35B Basalt Loop T=3 72L (#23/#25)      212.2 / 435.6 ->   691.4 / 667.3       3.26x 256K / 3.14x 1M nvfp4_rk (310-324 @ 462K)
Qwen4-35B Strata 256K+V (#16, P15-16)        402.5 / 15.2K ->   775-782 / 16.02K    1.94x dec (+4.9% GDN_FUSE_QK pp, cuBLAS 6854729 fix)
Qwen3.8-27B QUASAR NVFP4 (#9 P14)             51.9 / 247.2 ->   801.6 / 286.6       15.4x struct / 5.1s load / 12.3G free (317K KV)
Inkling-2-Mini 26B (#1 Short / 256K Deep)    215.0 /  51.0 ->   717.1 / 420.3       3.34x math / 8.25x @ 256K (ptxas 13.x + 0-ULP gate)
Inkling Unbound v3.1 DF2 (#4 P16)            423.6 code    ->   500.2 code / 640    +18.1% coding + PR #2519 budget fix (9s load)
Qwen3.8 Gyro-S v3 (#7) / Looped T=2 (#8)     270.4 /  66.2 ->   322.1 / 161.9       3.81x pf / 2.45x Loop T=2 (+#8738 INT8 TC i-quant)
Hy4-Flash 220B Uncensored (#13 P16)          52.5 / 53.0s  ->   61.8-103.2 / 45s    -15.1% load / +96% warm math (LANE_FLOW + #1547 + VNNI)
GLM-5.3 Maya 321B (#14 Maya-M P16)            23.8 /  35.0 ->    30.3 / 47.1        +27.3% cold / +34.6% warm math (#1547 + #1717 + #764)
DeepSeek-V4.1-1214 Uncensored (#15 P16)      27.3 / 25.0s  ->    32.1-37.2 / 17s    -32% load / +17.6% coding / 0.0-0.1% SSD (#2685/#2704)
```

---

## Cross-Engine Technique Playbooks (`techniques/`, 10 Guides)

Roughly **80% of the wins in this repository are hardware-agnostic** (applicable to any 8–96 GB GPU, CPU, and OS), while the rest document targeted Blackwell (`sm_120a`), Zen 5 (`AVX-512`), and Windows 10/11 internals:

| Playbook | Scope | Highlights |
| :--- | :---: | :--- |
| **[`gpu-portability-beyond-blackwell.md`](techniques/gpu-portability-beyond-blackwell.md)** | **All GPUs & OSes** | Transfer map across Ampere/Ada/Hopper/Blackwell/RDNA3/ARM64/AVX2/AVX-512 + sizing rules for 16–96 GB GPUs & PCIe Gen4/Gen5 |
| **[`rustingstrata-clean-room-ports.md`](techniques/rustingstrata-clean-room-ports.md)** | **All GPUs & OSes** | Clean-room MIT ports (`P1–P8`) + 8 anti-steals |
| **[`windows-os-acls-privileges-and-loader.md`](techniques/windows-os-acls-privileges-and-loader.md)** | **All Windows Hosts** | NTFS model/cache **ACLs (`icacls`)**, Defender exclusions, **`SeLockMemoryPrivilege` + 2 MiB Large Pages**, `MmSystemCacheWs` (`B1`), post-load Working-Set trim (`12–33 MiB`), `FILE_FLAG_NO_BUFFERING` `SubmitRetry` (`B2`), Win11 WDDM `ar_handoff` deadlock fix & hardware capability probe (`K10`) |
| **[`speculative-decoding-and-kv-quantization.md`](techniques/speculative-decoding-and-kv-quantization.md)** | **All GPUs** | **`nvfp4_rk` 1M all-VRAM KV + 4-CTA/SM `verify_attn_nvfp4` (`#2606`) + opt-in `--kv k8v5` (`10.52 GiB`) & `--indexer-fp8` (`6.16 GiB`, `643.7` @ 462K)**, **load-time PEFT `--lora` (`0 MiB` VRAM, 0% penalty)**, **DiffMirror `1,485` (`89%` DF2 skipped)**, **`BASALT_SOLO_DF2_RULE=1` / `BLOCK_KEEP=0.7`**, single-launch `commit_window`, **in-place `i8p_head` (`-365 MiB`)**, `G16-01` Gumbel coupling OFF |
| **[`hybrid-vram-ddr5-nvme-and-windows-wddm.md`](techniques/hybrid-vram-ddr5-nvme-and-windows-wddm.md)** | **16–48 GB + RAM/NVMe** | **Win11 WDDM hardening (`#2004` `cs_prio=0`, `#2395` 50% pin cap, DXGI `shared_system`, `#1547` `set_device` skip, `#1717` `__grid_constant__` H2D, 64-slot `3,988` pk)**, **DS41 `#2685`/`#2704` whole-blob aligned NVMe reads + CPU overlap + 8-way LRU `PleReader` (`25s→17s` load, `+17.6%` coding)**, **Strata `#9798` overlapped startup**, **Hy4 `cbccaf3` batched `PrefetchVirtualMemory` (`53s→45s` load)**, **`exllamav3 #764` decode-only hotness** |
| **[`looped-transformers-loopcd-and-cvec.md`](techniques/looped-transformers-loopcd-and-cvec.md)** | **All GPUs** | **Basalt `#23/#25` Zero-LoRA Looped Qwen4 `T=3` (`691.4` 256K / `667.3` 1M `nvfp4_rk`, `-4.7 GiB` VRAM vs `#19`, P16 cuBLAS `6854729` fix)**, Strata `#19/#21` (`435.6` / `299.1` 1M), **Looped QFN `T=2` (`#8`, `161.9 tok/s`, `81.2%` acc)**, `delta_rms_match`, `LoopCD`, runtime `cvec` steering |
| **[`multimodal-vision-and-zero-idle-vram.md`](techniques/multimodal-vision-and-zero-idle-vram.md)** | **All GPUs** | Zero-idle-VRAM GPU Vision across all 6 engines: lazy BF16 ViT + `#2270` AVX2 vision worker pool + `ImageEmbedCache`, `VLEND`/`VRECLAIM`, Tensor-Core SigLIP2 + `vcache` regrowth + M-RoPE `pos.delta`, `hy4f_vision` cuBLAS `6854729` fix, Qwen4 `SafeVision` & Basalt dynamic ViT |
| **[`serving-grammar-tool-safety-and-telemetry.md`](techniques/serving-grammar-tool-safety-and-telemetry.md)** | **All GPUs & OSes** | **`POST /v1/cache/clear` (`#2576`)**, **PR `#2470/#2471` stripped-`<think>` multi-turn cache hits**, **Tessera `#3102` malformed tool-call JSON recovery**, **PR `#2519` Inkling-2 thinking-budget fix**, **PR `#2491` cancel hang fix**, 5 `RESUME` cap fixes, O(N) streaming (`#2540–#2542`), Win32 TCP RST drain & `_watch_client` fix, Responses API reasoning summaries, live `POST /settings`, 28-profile Go TUI |
| **[`blackwell-sm120a-pdl-and-zero-spill.md`](techniques/blackwell-sm120a-pdl-and-zero-spill.md)** | **Hopper / Blackwell** | **`LOCAL:0, STACK:0` across `19,314` main kernels**, **CUDA 13.5 cuBLAS Bug `6854729` (`beta != 0`) & `ptxas 13.x` `cvta.to.shared.u64` safety fixes**, **P16 `#2605+#2606` direct-decode NVFP4 prefill + 4-CTA/SM `verify_attn_nvfp4` + `#2646` `setmaxnreg` `i8_gemm` + `#8738` INT8 TC i-quant `down` + `#9681` `GDN_FUSE_QK`**, `GateUpSmall512` + `L2::evict_first`, SM120 MXFP4 TC indexer, `#2004` `cs_prio=0`, SASS PDL audit |
| **[`zen5-9950x3d-vcache-and-avx512.md`](techniques/zen5-9950x3d-vcache-and-avx512.md)** | **x86 & ARM CPUs** | Asymmetric CCD0 (`96 MiB` V-Cache) Windows pinning, **P13 `HY4F_LANE_FLOW=1` barrier-free CPU lane (`+106%` cold math)**, **P15 PR `#1719` AVX-512 `_mm512_dpbusd_epi32` + `ik_llama #3155` shift-mask IQ**, Basalt `#2249/#2268` 8-tok AVX-VNNI IQ/MXFP4/EXL3, `#2618` `leave_background_priority()`, wait-free pools (`seq_cst`), 1-socket vs dual-Xeon traps |

---

## Methodology, Guardrails & Sanitized Templates

- **[`METHODOLOGY.md`](METHODOLOGY.md)** — Verification gates (`LOCAL:0, STACK:0`, SASS PDL order check, FP16/KL parity, mirrored ABBA discipline) and the complete **"Do Not Re-Try" / Bisected Regression Ledger** (Phases 6–16 `G6-09..G16-02`: L2 persisting window, `STRATA_NVFP4_LDS_NT8=1`, rotated-V Qwen4 collapse vs `nvfp4_rk`, `int4_g32`/`hi5`, `meb-e8-kv`, `DownBulk4`/`Down512`, `window_gemm` DSMEM, `#2004` Win11 `cs_prio`, `strata-q4-lite` opt-ins `G13-01`, `BASALT_SOLO_DF2_RULE=1` `G13-02`/`G14-02`/`G15-01`, `BASALT_QSA_UDEPTH32K` `G14-01`, spilling PR `#8516` `G15-02`, hybrid mid-load force-kill `G15-03`, Gumbel coupling `-101.7` RealMark `G16-01`, and CUDA 13.5 cuBLAS `6854729` `G16-02`).
- **[`profiles/profiles.template.json`](profiles/profiles.template.json)** — All **28 consolidated Vision-ready live-measured tuned profiles (`#1–#28`, incl. `#15` DS4.1-1214 Uncensored, `#22–#25` Qwen4 Basalt 256K/1M/Looped, and `#26–#28` Swift-Qwen4 + `--lora hermes` 256K/512K/1M)** with machine-local paths replaced by `<MODELS_DIR>`, `<STRATA_DATA_DIR>`, `<CACHE_DIR>`, and `<WORK_DIR>`.
- **[`profiles/amd-vulkan-suffix/`](profiles/amd-vulkan-suffix/README.md)** — Community Radeon 8060S (Ryzen AI Max+ 395 / Mesa RADV Vulkan) confirmed-suffix drafting benchmark (`Laguna-S 2.1 Q5 + DFlash`, `56.2 → 100.2 tok/s` copy, `53.2 → 76.2 tok/s` one-line edit) by `@Mainkill1` ([PR #1](https://github.com/IronWolve/strata-llm-speed-tunes/pull/1)), with stdlib `replay.py` fixtures and side-by-side RTX 5090 CUDA `sm_120a` replication (`959–999 tok/s` copy/repeat, `805.5 tok/s` 7.1K long-edit).
- **[`charts/`](charts/)** — **15 dark-theme charts**: 3 updated Dec 14 Phase 16 continuous progression showcases (`tunes-hero-progression.png`, `continuous-speed-timeline.png`, `qwen4-basinkv-looped-progression.png`), 6 updated multi-engine charts (`all-engines-overview.png`, `before-after-speedups.png`, `phase4-gains.png`, `hybrid-tier-breakdown.png`, `q35-qfn-scaling.png`, `maya-1socket-ab.png`), plus 6 legacy deep-dive charts.

---

## Attribution & License Note

All source excerpts in `engines/*/src/` cite their original upstream project, file path, and base commit SHA. This repository publishes **focused optimization snippets, configuration templates, and engineering playbooks**—not full redistributions of upstream inference engines. Please respect the respective licenses of each upstream project when integrating snippets.
