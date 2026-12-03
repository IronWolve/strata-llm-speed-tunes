# QFN Engine — Build & Runtime How-To

## 1. Build Flags (Windows 11 + MSVC 2022 + CUDA 13.5)

```powershell
cmake -S <STRATA_DIR>/engine -B build-qfn -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_CUDA=ON `
  -DSTRATA_NATIVE_HOST_AVX2=ON `
  -DCMAKE_CUDA_ARCHITECTURES=120a-real `
  -DSTRATA_GGML_DIR=<STRATA_DIR>/engine/third_party/strata-ggml
cmake --build build-qfn --target strata --parallel 12
```

---

## 2. Optimal Launch Flags & Env Vars

### Signal-2 Gyro-S (`TQ1_0`, 256K, `270–300+ tok/s`)
- **CLI:** `--pcie-frac 1.0 --pcie-mode direct --spec 8 --draft-cap 8 --draft-conf 0.35 --vram-budget-gib 24` (leave `4096 MiB` reserve for desktop/vision; `q4_0` 64K GPU window hits `292+ tok/s`, `int8` 32K GPU window is best all-around at `270.4 tok/s` short / `218.8 tok/s` 11K).
- **Env vars:**
  ```text
  STRATA_SM120_PERF=1
  STRATA_GDN_CLUSTER=1
  STRATA_GDN_TC=1
  STRATA_GDN_CONVL2=2
  STRATA_GDN_CHUNKED=1
  STRATA_PF_FUSED_TQ=1
  STRATA_DF2_GEMM_TC=1
  STRATA_SH_STREAM=1
  STRATA_DMA_BATCH=1
  STRATA_QFUSE=1
  STRATA_NATIVE_DENSE_ARENA=1
  STRATA_EXCHANGE_ROTATE=1
  STRATA_RAM_ADAPT=1
  STRATA_RESIDENT_HEADROOM_GIB=4
  STRATA_PREFILL_RAM_RESERVE_MIB=2048
  STRATA_ROUTE_TAIL_SKIP=0
  ```
  *(Note: `STRATA_FUSE_CONVAB` is inert on CUDA, and `STRATA_QFUSE_HC=1` applies only to MTP profiles, not DFlash2.)*

### ISTA / Swift / Looped Flash-Next (`IQ3_S`, 78–85 GiB, 256K)
- Use **`--spec 6`** (not `8`, which regressed `-7.2%` on `IQ3_S`).
- Set **`STRATA_DF2_GEMM_TC=1`** and **`STRATA_NATIVE_DENSE_ARENA=1`** (`#7142`: `+96–127` VRAM expert slots, `99.1%` VRAM hit, `+18.8%` 5.2K prefill on Looped `T=4`).
- **Do NOT add `STRATA_GDN_TC=1` / `STRATA_GDN_CONVL2=2` / `STRATA_DMA_BATCH=1` to Looped `IQ3_S` (`#40–#44`)** — live A/B regressed decode/prefill on `#40`.
- Pass **`--prefill auto:4096`** (requires `V07` floor fix in `generate.cpp`) and **`--conversation-spill-dir <CACHE_DIR>/qfn-spill`** (`8 GiB` budget) so large packs don't disable SSD conversation spill.
- For multimodal turns, invoke `strata-vision.exe` as an on-demand subprocess so text-only turns keep full MoE VRAM residency.
