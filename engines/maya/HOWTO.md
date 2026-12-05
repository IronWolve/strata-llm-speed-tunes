# Project Maya (`GLM-5.3-Flash`) — Build & Runtime How-To

## 1. Build Flags (Windows 11 + MSVC 2022 + CUDA 13.5 + Pinned `llama.cpp` ggml)

Requires `llama.cpp` checked out at pinned commit `3cf03257f219afbe7334045ff7c6a06ac68c627d` (`<LLAMA_DIR>`):

```powershell
cmake -S <MAYA_REPO> -B build-maya -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DMAYA_ENABLE_CUDA=ON `
  -DMAYA_NATIVE_EXPERTS=ON `
  -DMAYA_PORTABLE=OFF `
  -DCMAKE_CUDA_ARCHITECTURES=120a-real `
  -DMAYA_GGML_DIR=<LLAMA_DIR> `
  -DMAYA_WIN_CPU_FEATURES=avx,avx2,fma,f16c,avx512
cmake --build build-maya --target maya --parallel 12
```

---

## 2. Optimal Env Vars for Single RTX 5090 (32 GiB) + 1-Socket 9950X3D (64 GiB DDR5)

### Shared Across `#18–#21` (`--kv-streaming off`, Dec 5 `a25df6c`)
```text
MAYA_GLM_RAM_HEADROOM_GB=2
MAYA_GLM_PREFILL_CPU_GATE=0
MAYA_GLM_STREAM_FETCH=1
MAYA_GLM_READ_CHUNKS=8
MAYA_GLM_CPU_PIN=1
MAYA_GLM_OVERLAP_MISS_CPU=1
MAYA_GLM_KDA_GRAPH=1
MAYA_GLM_DSA_FFN_GRAPH=1
MAYA_GLM_SPLIT_SHARED=1
MAYA_GLM_MV_BF16_W1=1
MAYA_GLM_MV_EXACT_COLS=1
MAYA_GLM_CKPT_EVERY=32768
MAYA_GLM_PREFILL_ATTN=mma64
MAYA_GLM_PRESTAGE_PROP=1
MAYA_GLM_HC_FUSE=1
MAYA_GLM_SLOT_KEEP=1                # Keeps all 4 conversation slots alive across restarts
MAYA_GLM_REPLY_REUSE=1              # PR #1526: preserves multi-turn prefix reuse across whitespace changes
MAYA_GLM_FETCH_EARLY=1              # Bitwise-exact early fetch on 1-tok profiles (#18-#20)
```
*(Requires `#1545` cooperative-launch fix in `glm_fast.cu` before enabling `MAYA_GLM_WIN_KDA_FUSED=1` / DFlash2 on `#21`! Note: `MAYA_GLM_PROMPT_CACHE_DIR` / `SECOND_SIGHT` only apply to `GlmDsa` 744B and are inert on `Glm5Next`.)*

### `#21` `DFlash 2` `v3` Fused Graphs (`44.7–48.9` med / `49.5` pk `S24` · `35.0` math `Maya-M`)
```text
MAYA_GLM_DFLASH_FUSED=1
MAYA_GLM_DFLASH_GRAPH=1
MAYA_GLM_DFLASH_GPU_STAGE=0         # Keep 0 on 32 GB VRAM (+34 VRAM expert slots)
MAYA_GLM_WIN_KDA_FUSED=1
MAYA_GLM_KDA_WIN_SPLIT=1
MAYA_GLM_WIN_DSA_PREP_BATCH=1
MAYA_GLM_WIN_ROUTE_FUSED=1
MAYA_GLM_WIN_ROUTE_GLOBAL=1
MAYA_GLM_WIN_EARLY_ROUTE=1
MAYA_GLM_WIN_ROUTE_PARX=1
MAYA_GLM_WIN_ROUTE_PARW=1
MAYA_GLM_WIN_FUSE_COMBINE=1
MAYA_GLM_WIN_CPU_MERGE=1
MAYA_GLM_WIN_LANES=0                # Keep 0 on 1-socket 16C 9950X3D (+19% vs WIN_LANES=1)
MAYA_GLM_WIN_ALLCPU_MAX_T=16
MAYA_GLM_WIN_FETCH_OVERLAP=1
MAYA_GLM_WIN_FETCH_SMS=16
MAYA_GLM_PROMOTE_MIN=1              # Keep 1 on SSD-spilling 64 GB DDR5
MAYA_GLM_WIN_PCIE_CAP=2
MAYA_GLM_WIN_PCIE_PROMO_ONLY=1
MAYA_GLM_PREFILL_MIN=96
MAYA_GLM_DISK_SKIP_W=0.12           # Omit / 0 for Exact (#34)
MAYA_GLM_MISS_SKIP_FROM=23          # Omit / 0 for Exact (#34)
MAYA_GLM_MISS_SKIP_W=0.14           # Omit / 0 for Exact (#34)
```

### `#33 / #34 / #35` 1-Token Graph Profiles
- Set `MAYA_GLM_NO_MTP=1` to skip `blk.45` (`+1.5 GiB` VRAM / `+147` expert slots).
- On `#34` (Exact lossless), omit `DISK_SKIP_W`/`MISS_SKIP_*` and use `MAYA_GLM_PREFILL_MIN=48`.
- On `#35` (Vision), pass `--prefill 16384` so `VLEND`/`VRECLAIM` borrows a smaller expert tail during image encoding.
