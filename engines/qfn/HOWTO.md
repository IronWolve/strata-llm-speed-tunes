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

### Qwen3.8 Gyro-S v3 (`#8–#9`, `TQ1_0`, 256K, `322.1 tok/s` math / `3.15K` 1.7K prefill)
- **CLI:** `--pcie-frac 1.0 --pcie-mode direct --spec 8 --draft-cap 8 --draft-conf 0.35 --vram-budget-gib 24` (pruned in `5cd8f99` to the best 2 profiles: `#8` tuned `int8` text + `#9` tuned `int8` Vision; `4096 MiB` reserve).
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
  STRATA_PREFILL_STREAM_MIN=64        # 3.81x faster <3072-tok prefill on TQ1_0 ONLY (never set on IQ3_S!)
  STRATA_DF_PLE=1                     # Batched DFlash2 PLE (8 launches -> 1)
  STRATA_ROUTER_FAST=1                # Wave 3 1-warp redux.sync router
  STRATA_EXCHANGE_ROTATE=1
  STRATA_RAM_ADAPT=1
  STRATA_RESIDENT_HEADROOM_GIB=4
  STRATA_PREFILL_RAM_RESERVE_MIB=2048
  STRATA_ROUTE_TAIL_SKIP=0
  ```
  *(Note: `STRATA_FUSE_CONVAB` is inert on CUDA, and `STRATA_QFUSE_HC=1` applies only to MTP profiles, not DFlash2.)*

### Looped Qwen3.8 Gyro-S v3 `T=2` (`#36` — `161.9 tok/s`, `81.2%` acc, `64` eff. L, `100%` hit)
- Combines `Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf` + `sliderforthewin/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors` (`--loop-passes 2 --loop-cd-omega 0.0`, `210` LoRA hooks with `PR #4` tiled value-head fix) + **`xupremix/Qwen3.8-Flash-Next-Looped-T2-DFlash2-v3-Universal/qwen3.8-flash-next-dflash2.looped-v3-uncal.q4_0-selq4.pack`** (`--spec 8 --draft-cap 8 --draft-conf 0.35`).
- On Hadamard-folded **`TQ1_0` Gyro-S v3 Looped `T=2` (`#36`)**, enable **`STRATA_GDN_TC=1`, `STRATA_GDN_CONVL2=2`, `STRATA_GDN_CHUNKED=1`, and `STRATA_DMA_BATCH=1`** alongside `STRATA_DF_PLE=1`, `STRATA_ROUTER_FAST=1`, `STRATA_PREFILL_STREAM_MIN=64`, `STRATA_NATIVE_DENSE_ARENA=1`, and `STRATA_DF2_GEMM_TC=1` → verified **`161.9 tok/s`** (`81.2%` acc `181/223`, `4,607 MiB` free — **`+10.3%` & `+6.3 pp`** over `v3-universal` `146.8 tok/s` and **`2.45×`** over `IQ3_S` `T=2` `66.2 tok/s`!).
- *(By contrast, on historical `IQ3_S` Looped QFN checkpoints, keep `STRATA_GDN_TC`/`CONVL2`/`DMA_BATCH` OFF and use `--spec 6`.)*

### Swift Heretic (`#15–#16`, `IQ3_S-85G`, 256K) & Historical `IQ3_S` Looped
- Use **`--spec 6`** on `IQ3_S` DFlash2 (`--spec 4` on Swift MTP-4), and keep `STRATA_NATIVE_DENSE_ARENA=1` (`#7142`).
