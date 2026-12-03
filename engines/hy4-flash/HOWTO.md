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
