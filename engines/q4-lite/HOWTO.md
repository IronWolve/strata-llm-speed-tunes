# Qwen4-35B-A3B NVFP4 (`strata-q4-lite.exe`) — Build & Runtime How-To

## 1. Build Flags (Windows 11 + MSVC 2022 + CUDA 13.5 `sm_120a`)

Compile Strata with **`-DSTRATA_GEOMETRY=q4_lite`** into a dedicated `strata-q4-lite.exe` binary:

```powershell
cmake -S <STRATA_DIR>/engine -B build-q4-lite -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_GEOMETRY=q4_lite `
  -DSTRATA_ENABLE_CUDA=ON `
  -DSTRATA_NATIVE_HOST_AVX2=ON `
  -DCMAKE_CUDA_ARCHITECTURES=120a-real `
  -DSTRATA_GGML_DIR=<STRATA_DIR>/engine/third_party/strata-ggml
cmake --build build-q4-lite --target strata --parallel 12
copy build-q4-lite\strata.exe run\strata-q4-lite.exe
```

Verify zero register spills (`0` matches expected):
```powershell
cuobjdump --dump-resource-usage run\strata-q4-lite.exe | Select-String "LOCAL:[1-9]"
```

---

## 2. Optimal Launch Flags & Env Vars (Single RTX 5090 32 GiB + 64 GiB DDR5)

### A. Daily Driver 256K All-VRAM (`#28` — `730.7 tok/s` decode, `17,017 tok/s` W4A4 prefill)
- **CLI:**
  - `--max-ctx 262144 --kv int8 --kv-resident 262144 --prefill 8192 --no-prefill-borrow`
  - `--vram-reserve-mib 2048 --resident-budget-gib 28 --conversation-cache-mib 8192`
  - `--draft-mode dflash2 --spec 8 --draft-cap 8 --draft-conf 0.45 --mtp-draft-vocab <STRATA_DATA_DIR>/draft_vocab.bin`
  - *(Note: NEVER pass `--no-prefill-borrow` with `--prefill auto`, or `generate.cpp` silently drops prefill chunking to `2048`!)*
- **Env Vars (Wave 1–3 Stack):**
  ```text
  STRATA_DF2_GEMM_TC=1
  STRATA_PREFILL_NVFP4=w4a4
  STRATA_NATIVE_DENSE_ARENA=1
  STRATA_SM120_PERF=1
  STRATA_SH_STREAM=1
  STRATA_GDN_TC=1
  STRATA_GDN_CHUNKED=1
  STRATA_GDN_CONVL2=2
  STRATA_QFUSE=1
  STRATA_LFUSE=1
  STRATA_DEQUANT_SIDE=1
  STRATA_SIDE_MIXER=2
  STRATA_HC_UPMIX=1
  STRATA_PLE_COMPACT=1
  STRATA_PLE_COPY_STREAM=1
  STRATA_SMALL_UNR=3
  STRATA_KV_ROT=1
  STRATA_DF_PLE=1
  STRATA_KV_PREFETCH=1
  STRATA_BATCH_QSA_STREAM_OPT=1
  STRATA_RESIDENT_HEADROOM_GIB=4
  STRATA_PREFILL_RAM_RESERVE_MIB=2048
  ```
  *(Omit `STRATA_DF2_HEAD=native` so the 106K subset draft head activates automatically — cuts draft-head GEMV rows by 57.2% with bitwise-identical greedy output!)*

### B. Extended `512K` & `1M` Context (`#30–#33` — `720.2–754.5 tok/s` @ 512K, **`755.2 tok/s`** @ 1M, BasinKV Rotated `INT8`)
- Keep **`--kv int8`** and **`STRATA_KV_ROT=1`** (NEVER switch to `k8v4`/`q4_0` on Qwen4 — BasinKV proved 4-bit V collapses 18-turn coding `83.3% → 33.3%` and cuts DFlash2 speed by ~2×!).
- Set **`--kv-resident 131072`** (`128K` hot KV in VRAM + `384K`/`896K` streamed in 64 GiB DDR5 -> `99.32%` VRAM hit rate, `3,662 MiB` free on `#30`, `2,536 MiB` free on `#32` 1M at **`755.2 tok/s`** / `82.4%` acc!).
- On Vision profiles (`#29`, `#31`, `#33`), use `--prefill 4096 --no-prefill-borrow --vram-reserve-mib 3072` to preserve clean headroom for the on-demand `951 MiB` GPU `BF16` ViT (`mmproj-BF16.gguf`) — verified live at **`754.5 tok/s`** (`#31` 512K+V) and **`751.1 tok/s`** (`#33` 1M+V).
- Do **NOT** pass `--rope-scaling yarn` — Qwen4 is natively trained to `1,048,576` tokens.

### C. Looped Qwen4 `T=3` (`#34–#35` — `419.4` / `435.6+V tok/s`, `72` Effective Layers, `+18.3 pp` LCB v6)
- Uses the exact same NVFP4 base weights + FP8 PLE + Q8_0 DFlash2 drafter (`0` extra weight duplication!) plus:
  - `--loop-adapter <MODELS_DIR>/sliderforthewin/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors`
  - `--loop-passes 3 --loop-cd-omega 0.0`
  - `--kv int8 --kv-resident 131072 --prefill 4096 --no-prefill-borrow`
- Requires native `v4` `delta_rms_match` / sparse-mixer (`mixers=4/16`, `hooks=0`) support in `loop_adapter.cu` (`de5ea33`).
