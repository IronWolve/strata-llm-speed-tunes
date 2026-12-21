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
