# Mistral-5-Nano-95B-A7B Uncensored Strata (`strata-nemochonk.exe`, `sm_120a`)

**Target Models (`#32–#33`):**
- **`#32` Mistral-5-Nano-95B-A7B Uncensored Strata 64K MTP-3:** `72` sublayers → `40` fused blocks (`32` GDP + `8` DSA, `28×512` MXFP4 MoE top-10 + shared, `4` Dense), `4.56 GiB` `q6all` dense/KV + `23.20 GiB` VRAM experts (`257/512` auto slots/MoE) + `23.02 GiB` static host arena (`--freeze-cache --promote 0`) + NCV1 rank-3 `cvec` (`L8–35`, scale `0.7`).
- **`#33` Mistral-5-Nano-95B-A7B Uncensored Strata 128K MTP-3:** `5.26 GiB` `q6all` dense/128K KV + `22.30 GiB` VRAM experts (`247/512` auto slots/MoE) + `23.92 GiB` static host arena + `--prompt-cache` + Hermes-ready `128K` context (`>= 64K` minimum).

**Binary:** `strata-nemochonk.exe` (`ff76b225660b`, Phase 18 + Tier-2 `a5448a6`)  
**Spill Status:** **`LOCAL:0, STACK:0`** (`277` CUDA kernels, `0` register spills, CUDA 13.5 `sm_120a`, `nc_unit_test.exe: ALL UNIT TESTS PASS`)

---

## Headline Results (Single RTX 5090, 32 GiB GDDR7 + Ryzen 9 9950X3D 64 GiB DDR5)

| Profile | Workload / Mode | Before | **After (Phase 18 + Tier-2)** | Gain |
| :--- | :--- | ---: | ---: | ---: |
| **`#33` 128K MTP-3** | Sampled Decode (`T=0.7, top_p=0.95`) | `76.36 tok/s` (`--mtp-sample 0`) | **`116.87–135.27 tok/s`** (`83.0–87.3%` MTP-3 acc) | **`+53.1%` to `+77.1%`** |
| **`#33` 128K MTP-3** | Greedy Decode (`tg128`) | — | **`119.0–137.1 tok/s`** (`79.1–79.5%` VRAM hit) | `20.95s` load |
| **`#33` 128K MTP-3** | `pp2048` Prefill (`09d0ced2c` GDP + `--chunk 512`) | `845 tok/s` *(init)* | **`1,419.7 tok/s`** (`1,400.2` on `#32` 64K) | **`+68.0%`** (`+58%` `#32`) |
| **`#33` 128K MTP-3** | Multi-Turn Prompt Cache (`3,072`-tok prompt) | `3.23 s` (`ttft 2.6 s`, `cached_tokens=0`) | **`0.58 s`** (`ttft 0.3 s`, **`cached_tokens=2560`**) | **`-82.0%` wall (`5.6×`)** |
| **`#33` 128K MTP-3** | Streaming Client Disconnect (`STOP` cancel) | Hung until `max_tokens` | **`0.21 s`** cancel (`end=cancelled`), next req `0.31 s` | Instant cancel |

---

## Key Phase 18 & Tier-2 Optimizations

1. **MTP-3 Speculative Sampling for `temp > 0` (`905646045`, `+53–77%`):**
   - Ported NaN/Inf-safe speculative rejection sampling (`nc_sampling.hpp`), GPU Gumbel-Max `< 1.0f` clamp (`aa4ca3ba0`/`03fc0da11`), and `--mtp-sample 1` (default ON), unlocking full 3-token MTP speculation on sampled requests (`T=0.7` jumped `76.36 → 116.87–135.27 tok/s`).
2. **Background-Thread `STOP` Cancellation (`READY <ctx> 2 stop`):**
   - Decoupled stdin reader onto a dedicated background thread so client disconnects and thinking-budget wraps immediately abort GPU decode via `STOP` (`0.21s` verified live).
3. **Win32 Overlapped Loader + `09d0ced2c` GDP + `--chunk 512 --prompt-cache --cpu-idle-sleep 500`:**
   - Loads `58.9 GiB` safetensors + `q6all` dense + static host arena in `20.95s`, preserves `247–257/512` VRAM slots/MoE with zero host duplication (`--freeze-cache --promote 0`), and reports exact `prompt_tokens_details.cached_tokens` on multi-turn prompt-cache hits (`_parse_done` in `finally:` drain).

---

## Do Not Re-Try

- **Keep `--chunk 512` default over `--chunk 1024` on 32 GiB VRAM (`G18-02`):** `--chunk 1024` lifted `pp4096` to `1,994.9 t/s` at 64K, but cost `5` VRAM expert slots/MoE (`257 → 252`) and doubled `--prompt-cache` checkpoint stride (`512 → 1024` tok).


---

## Phase 19 Update (`2026-12-22`, `c82723c`): Basalt `v0.10.0` Native Engine (`#8`, `strata-basalt-v10.exe`)

Repacking Mistral-5-Nano-95B-A7B Abliterated Short-Thinking into `.basalt` and running on **`strata-basalt-v10.exe`** (`01fa892aee4a`, `8d6c007` + PRs `#3759`, `#3842`, `#4001`, `#3570`, `#4007`, `#3996`, `2,619` kernels `LOCAL:0`) doubled context to **`256K` INT8 KV (`--spec 8`)** and unlocked SM120 TC SDSA + TMA MXFP8 + AVX-512 sparse `W_down`:

| Metric | `strata-nemochonk.exe` (128K P18) | `v0.10.0` (`c411390` 256K) | **`v0.10.0` P19 (`8d6c007` + PRs)** | Gain |
| :--- | ---: | ---: | ---: | ---: |
| **Context / Ready** | `128K` / `21 s` | `256K` / `20 s` | **`256K` / `20 s`** (`9 s` weights) | **2× context** |
| **Prose / Conv Decode** | `135.3` sampled (`T=0.7`) | `190.4` prose / `189.7` conv | **`196.1` prose / `190.3` conv** | **`+44.9%` vs nemochonk** |
| **Structured (`struct`)** | `137.1` greedy | `895.5 tok/s` (`17.96` dl) | **`951.7 tok/s`** | **`6.94×` vs nemochonk / `+6.3%`** |
| **Prefill (`pp16K` / `pp64K`)** | `1,419.7` (`pp2048`) | `16,254` / `16,957` | **`17,194` / `18,711 tok/s`** | **`13.2×` vs nemochonk / `+10.3%`** |
| **SSD Spill Stability** | `0` SSD (128K) | Latent `learn()` race | **Fixed via PR `#3759`** + `#3842` graph eviction | Zero NaN/`<unk>` loops |

---

## Phase 22 Update (`2026-12-24`, `3424f11`): Basalt `v0.11.0+` Waves 8A–10A (`#8` Base) & Engram L1 V3 Overhaul (`#10`)

Unified **`strata-basalt.exe`** (`a246729e9925`, `4,975` kernels `LOCAL:0`) landed major lossless Mistral-5 gains across `#8` (Base) and `#10` (DeepSeek Engram L1 V3, `1M` lazy cache preserving 100% of DDR5 RAM experts):

| Metric (`256K` FP8 KV, `--seed 42`) | `#8` Pre-W8 | **`#8` Base (W8A–10A)** | `#10` Engram (Pre-Overhaul) | **`#10` Engram (Cold / Warm Overhaul)** |
| :--- | ---: | ---: | ---: | ---: |
| **Prefill (`pp8192` / `pp32768`)** | `10,073` / — | **`12,879` (`+27.9%`) / `18,551` warm** | `6,652` | **`8,162` / `12,223` (`+83.7%`)** |
| **Structured (`struct`)** | `1,122` | **`1,309` (`+16.7%`)** (`1,411` W6 pk) | `1,066` | **`1,135` / `1,209` (`+13.4%`)** |
| **Conversational (`conv`)** | `219` | **`248` (`+13.2%`)** | `222` | **`246` cold (`+10.6%`) / `233` warm** |
| **Prose (`prose`)** | `254` | **`291` (`+14.6%`)** | `249` | **`237` / `249`** |

Key Waves 8A–12A additions on `#8`/`#10`: swapped to **Spellbreak Zero-SFT Bounded-IPO (`KL=0.00001`, 160 attn tensors, CyberSecEval4 `88%` / `0%` refusal, `temp=1, top_p=1, top_k=0, min_p=0.005`)**, `#4484` single host-VMM (cutting boot **`2.0–2.2×`** to **`10–11s`**!), `#4330` demand-staged prompt (`129..1024`), 4-panel SDSA, `#4376` `--late-edit-checkpoint`, `397483e56` `draft_rows` fallback, `pr-4329` dense arena (`211/512` VRAM experts), `#4193`, 5× lossless `#4203`, and single-GPU `cuda_launch` → **`#8` all-time records `1,401.4` struct (`97.9%` acc, `+19.1%` vs W10) / `12,946` pp8K / `257.8` conv / `288.3` prose** and **`#10` Engram V3 `10s` boot / `1,321` struct / `238.0` conv / `258.8` prose**. *(Legacy `strata-nemochonk.exe` `ff76b225660b` remains archived at `277` kernels `LOCAL:0`.)*
