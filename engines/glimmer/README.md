# Muse-Glimmer-1.5-30B NVFP4 Vision (`strata-glimmer.exe`, `sm_120a`)

**Target Models (`#29–#31`):**
- **`#29` Muse-Glimmer-1.5-30B NVFP4 512K DFlash2 Vision:** `52` layers (`39` SWA-2048 RoPE + `13` NoPE Global), `13.9 GiB` NVFP4 weights + `1.8 GiB` DFlash2-15 + `3.5 GiB` 512K `Q8` KV in VRAM, `1.33 GiB` `Q8_0` `tok_embd` in host RAM, on-demand GPU ViT.
- **`#30` Muse-Glimmer-1.5-30B NVFP4 512K Uncensored (`cvec`):** Same VRAM/RAM layout + `1.3 MiB` `L1:51` projected control direction tensor.
- **`#31` Muse-Glimmer-1.5-30B NVFP4 `4 × 128K` Batched Vision:** Cross-slot batched DFlash2 + verify (`--ngram 63`).

**Binary:** `strata-glimmer.exe` (`938174b4bb22`, Phase 18 `a5448a6`)  
**Spill Status:** **`LOCAL:0, STACK:0`** (`8,994` CUDA kernels, `0` register spills, CUDA 13.5 `sm_120a`)

---

## Headline Results (Single RTX 5090, 32 GiB GDDR7 + 64 GiB DDR5)

| Profile | Workload / Mode | Measured Speed | Key Telemetry |
| :--- | :--- | :--- | :--- |
| **`#29` 512K `Q8` KV (Phase 18)** | Copy + Refactor (`--ngram 63` + DFlash2-15 tail copy) | **`1,653.2 tok/s` engine** (`1,077.9` wall) | **`2.63×` vs `--ngram 8`** (`628.6` → `1,653.2`), `18s` load |
| **`#29` 512K `Q8` KV (Phase 18)** | Prose / Freeform Decode | **`137.5 tok/s` engine** (`117.1` wall) | CUDA Graphs + fused DFlash2-15 + ATEM token-ID framing |
| **`#30` 512K Uncensored (`cvec`)** | Prose / Fixed-4 / Copy / 88.8K Live | **`96.6` prose (`2.54×`) / `115.5` fixed-4 / `395.3` copy / `117.5` @ 88.8K** | `1.3 MiB` L1:51 projected control vector |
| **`#31` `4 × 128K` Batched** | 4-Slot / 8-Slot Cross-Slot Batched DFlash2 | **`160.3 tok/s` agg (4-slot, `1.87×`) / `238.4` agg (8-slot, `1.97×`)** | `44.3–100.2 t/s/slot` (4-slot), `--ngram 63` synced |

---

## Key Phase 18 & Tier-1 Optimizations

1. **`--ngram 63` + DFlash2-15 Tail Copy:** Expanding n-gram lookahead from `8 → 63` with DFlash2 tail-copy drafting jumped copy/refactor throughput **`628.6 → 1,653.2 tok/s` (`2.63×`)** with zero prose regression (`137.5 t/s` engine).
2. **ATEM Token-ID Framing & Template Hardening:** Wired ATEM token-ID framing, `json_schema` template forwarding (`de39ebad9`), `late_system` handling (`eaee34f79`), literal tag protection (`dc7238e1d`), and `--dflash-min-joint-p` forwarding in the server wrapper.
3. **Zero-Spill Blackwell `sm_120a` Build:** All `8,994` compiled kernels verified `LOCAL:0` via `cuobjdump --dump-resource-usage`.


---

## Phase 19 Update (`2026-12-22`, `c82723c`): Basalt `v0.10.0` Native Engine (`#7`, `strata-basalt-v10.exe`)

Moving Muse-Glimmer-1.5-30B NVFP4 Uncensored (`512K` INT8 KV, embedded DFlash2 + dynamic BF16 Vision) to **`strata-basalt-v10.exe`** (`01fa892aee4a`, `8d6c007` + PRs `#4007`, `#3996`, `#3842`, `#4001`, `#3570`, `#3759`, `2,619` kernels `LOCAL:0`) delivered a generational jump over both `strata-glimmer.exe` and initial `v0.10.0` (`c411390`):

| Metric (`512K` KV) | `strata-glimmer.exe` (P18) | `v0.10.0` (`c411390`) | **`v0.10.0` P19 (`8d6c007` + PRs)** | Gain |
| :--- | ---: | ---: | ---: | ---: |
| **Ready / Load Time** | `18 s` | `3 s` | **`3 s`** (`2 s` weights) | **`6.0×` faster** |
| **Prose Decode** | `137.5 tok/s` | `205.9 tok/s` | **`221.1 tok/s`** | **`+60.8%` vs glimmer / `+7.4%` vs c411390** |
| **Conversational (`conv`)** | — | `288.7 tok/s` | **`314.0 tok/s`** | **`+8.8%`** |
| **Structured (`struct`)** | `628.6` (`ng8`) / `1,653.2` (`ng63` copy) | `1,010.7 tok/s` (`14.94` dl) | **`1,651.6 tok/s`** (`30.21` dl!) | **`+63.4%` vs c411390** |
| **Prefill (`pp16384`)** | — | `11,878 tok/s` | **`13,018 tok/s`** (`pp64K 9,623`) | **`+9.6%` (PR `#4007`)** |

---

## Phase 22 Update (`2026-12-24`, `3424f11`): Basalt `v0.11.0+` Waves 8A–10A (`#7` Base) & Engram L1 V3 Overhaul (`#9` Record!)

Unified **`strata-basalt.exe`** (`a246729e9925`, `4,975` kernels `LOCAL:0`) pushed Muse-Glimmer-1.5-30B to new highs on both base (`#7`) and Engram L1 V3 (`#9`, `0` extra donor GB, `64M` lazy row cache + `sm_copy` 512 KiB + 8-thread BPE/L1-RMSNorm + `QD=1024` + 4-tile async prefill ring):

| Metric (`512K` INT8 KV, `--seed 42`) | `#7` Base (W8A–10A) | `#9` Engram V3 (Pre-Overhaul) | **`#9` Engram V3 (Cold / Warm Overhaul)** | Gain (`#9` Overhaul) |
| :--- | ---: | ---: | ---: | ---: |
| **Prefill (`pp16384`)** | **`14,630` pk** (`14,302` mean) | `6,701` | **`11,317` / `14,227`** | **`+112.3%`** |
| **Structured (`struct`)** | **`1,727` (NEW BASE HIGH)** | `1,638` | **`1,706` / `1,857` (NEW RECORD!)** | **`+13.4%`** (beats base `#7`!) |
| **Conversational (`conv`)** | **`328`** | `262` | **`280` / `323`** | **`+23.1%`** |
| **Prose (`prose`)** | **`237`** | `176` | **`183` / `214`** | **`+21.6%`** |

Key Waves 8A–12A additions on `#7`/`#9`: `84d2c9d37` bounded single-card quantized prompt KV slices (`stage_cells=0`), full grammar/tool guard suite (`d715dd319..af5d4754a`), `#4301` `row_seed`, lock-free single-GPU `cuda_launch`, `#4323` 1-launch bitonic sampler (`top_k<=64`), `#4324`, `#4292`, `e7e642bb1` `0..512K` single graph, `DiffMirror` v2, and the `0-ULP` Engram runtime overhaul (`3s` boot; `#7` `14,630` pk pp16K / `1,652–1,727` struct; `#9` **`14,301` pp16K & `215.4` prose records**, `331.3` conv, `1,850–1,857` struct). *(Legacy `strata-glimmer.exe` `938174b4bb22` remains archived at `8,994` kernels `LOCAL:0`.)*
