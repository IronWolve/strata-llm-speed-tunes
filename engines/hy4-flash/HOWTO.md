# Hy4-Flash — Build & Runtime How-To

## 1. Build Flags (Windows 11 + MSVC 2022 + CUDA 13.5)

```powershell
cmake -S <STRATA_DIR>/engine/src/hy4flash/run -B build-hy4 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DCMAKE_CUDA_ARCHITECTURES=120a-real `
  -DSTRATA_HY4_NATIVE_AVX512=ON
cmake --build build-hy4 --target strata-hy4 --parallel 12
```

Verify `0` register spills:
```powershell
cuobjdump --dump-resource-usage build-hy4/strata-hy4.exe | Select-String "LOCAL:[1-9]"
```

---

## 2. Optimal Runtime Configuration (32 GiB RTX 5090 + 64 GiB DDR5)

| Variable / Flag | Value | Purpose |
| :--- | :---: | :--- |
| `--max-ctx 131072 --spec-k 6 --spec-early 0.07` | `128K` / `DFly2` Tree-8 | Elastic `Q8` MLA + `DFly2` Tree-8 + `Splash` 128K Suffix Automaton |
| `HY4_RAM_BUDGET_GB` | `35.5` | Guarantees `68/68` pinned `512 MiB` DDR5 slabs (`36.0 GB`, `0` SSD cold experts on 64 GB host) |
| `STRATA_HY4_WDDM_FLOOR_GB` | **`1.074` (default)** | **Do NOT lower to `0.4` on Windows 11 RTX 5090** — `0.4` triggers WDDM thrash (`-17.8%` coding, `-11.3%` math). *(Legacy `HY4_PIN_FLOOR_GIB` is dead/ignored.)* |
| `STRATA_HY4_REPLY_REUSE` | `1` | Reuses previous turn's verified KV suffix (`99.7%` Turn-2 cache hit, `181 ms` TTFT) |
| `HY4_PDL` | `1` | Enables Blackwell CUDA Graph PDL rewriter (`hy4_pdl.hip.h`) |
| `HY4_CPU_VCACHE_PIN` | `1` | Pins worker pool to 9950X3D CCD0 (`96 MiB` V-Cache) physical cores first |
| `HY4_INT8_MMA` | `2` | Native `m16n8k32` INT8 Tensor Core `DFly2` shortlist `lm_head` |
| `ConvCache` dir | `<CACHE_DIR>/hy4-flash/conv_cache` | Persistent `2 GiB` NVMe conversation cache (`184 ms` Turn-2 TTFT) |

---

## 3. Hy4.1-Flash Maya-S (`maya-hy4.exe` `v1.2.47+`, Phase 24 Wave 14A/14D — `3.0×` Speedup)

| Variable / Flag | Value | Purpose |
| :--- | :---: | :--- |
| `--chunk 2048 --reserve-gb 2.5 --gpu-fetch off` | default on `#2` | Clean 2K prefill chunks + `2.5 GiB` Win11 WDDM headroom (`17s` warm boot, `1,022 pp/s` 3.6K warm) |
| `HY4_LEND` | `1` | Lends `+900` extra VRAM experts (`2.44 GiB` -> `8,157 / 20,992` experts in VRAM, `73–78%` hit) |
| `HY4_LANE_WAVE` | `1` | Wave-pipelined CPU/GPU expert dispatch (`+201%` combined warm code `26.2 → 76.1–78.9`, `99.0` burst) |
| `HY4_ENGRAM_LRU_MB` | `256` | 256 MiB host LRU over direct-NVMe FP8 Engram w/ BF16 row scales |
| `HY4_ABLATE_FUSE` | `1` *(default)* | Wave 12B fused `--ablate` HC kernels (`0.000000` layer parity) |
| `MAYA_Q8K_FAST` | `1` *(default)* | Wave 14D `#1880` Zen-5 AVX-512 bit-exact `Q8_K` activation quantizer (`400× memcmp` `0-ULP`, `+7.6–9.8%` warm code / `+14.4%` think; `=0` killswitch) |
