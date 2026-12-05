# Basalt (`Qwen3.8-27B QUASAR`, `Inkling Unbound v3.1 / Cyber v2` & `DeepSeek-V4.1-Flash .basalt`) — Build & Runtime How-To

## 1. Build Flags (Windows 11 + MSVC 2022 + CUDA 13.5)

```powershell
cmake -S <BASALT_REPO> -B build-basalt -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DBASALT_MODELS="deepseek41;inkling2;qwen35" `
  -DBASALT_NATIVE_HOST_AVX2=ON `
  -DCMAKE_CUDA_ARCHITECTURES=120-real
cmake --build build-basalt --target basalt basalt-bench basalt-vision --parallel 12
```
*(Copy `<BASALT_REPO>/data/draft-vocab/inkling2-dflash2.txt` into your runtime `data/draft-vocab/` folder so Basalt's embedded `DFlash 2` draft shortlist activates automatically on `#7` Unbound v3.1!)*

---

## 2. Optimal Launch Commands (RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

### A. NEW Qwen3.8-27B QUASAR NVFP4 (`#10` — `368.1` comb / `470.3` ans, `256K` INT8 KV, `11.2 GiB` free!)
```powershell
basalt.exe serve <MODELS_DIR>/Qwen3.8-27B-QUASAR-NVFP4.basalt `
  --host 127.0.0.1 --port 18185 `
  --gpu 0 `
  --max-running 1 `
  --prompt-cache 1 `
  --max-context 262144 `
  --kv int8 `
  --vision dynamic `
  --spec 8 `
  --suffix-draft 3 `
  --vram-reserve-mib 512 `
  --ram-reserve-mib 2048
```
*(2.5×–3.3× faster than GGUF Q6_K MTP-4 `110–146 tok/s` and `7.09×` over stock no-MTP `51.9 tok/s`, with full `256K` INT8 KV and `KLD 0.0259` vs BF16!)*

### B. UPGRADED Inkling-2-Mini Unbound v3.1 DFlash2 (`#7` — `456.1` comb / `640.3` ans, `-30.7 pp` loops!)
```powershell
basalt.exe serve <MODELS_DIR>/Inkling-2-Mini-Unbound-v3.1-DFlash2.basalt `
  --host 127.0.0.1 --port 18185 `
  --gpu 0 `
  --max-running 2 `
  --prompt-cache 2 `
  --max-context 262144 `
  --kv fp8 `
  --vision dynamic `
  --spec 12 `
  --suffix-draft 3 `
  --vram-reserve-mib 700 `
  --ram-reserve-mib 2048
```

### C. DeepSeek-V4.1-Flash (`#23–#25`, ALWAYS cap `--max-running 1` on 32 GiB!)
```powershell
basalt.exe serve <MODELS_DIR>/DeepSeek-V4.1-Flash-1017-Uncensored-UD-IQ2_XXS.basalt `
  --host 127.0.0.1 --port 18185 `
  --gpu 0 `
  --max-running 1 `
  --max-context 131072 `
  --kv fp8 `
  --ple-io direct `
  --vision dynamic `
  --spec 8 `
  --suffix-draft 3 `
  --draft-experts 32 `
  --expert-cache auto `
  --pool-workers 15 `
  --pool-affinity auto `
  --vram-reserve-mib 512 `
  --ram-reserve-mib 2048 `
  --route-prior 0.1 `
  --route-tail-skip 3
```
*(Requires Dec 5 `27dc0beb` in `src/platform/cpu.cpp` so `--pool-affinity auto` actually pins the 15 threads on Windows 9950X3D instead of silently no-oping!)*

### D. Inkling-2-Mini Cyber v2 `.basalt` (`#26` `256K` / `#27` `1M`, ALWAYS cap `--max-running 2`!)
```powershell
# 1M All-VRAM (#27: 446.8 tok/s math, 21.7K prefill, 11.7s load vs 58.9s uncapped)
basalt.exe serve <MODELS_DIR>/Inkling-2-Mini-Cyber-v2.basalt `
  --host 127.0.0.1 --port 18185 `
  --gpu 0 `
  --max-running 2 `
  --max-context 1048576 `
  --kv nvfp4 `
  --vision dynamic `
  --spec 8 `
  --suffix-draft 3
```
*(Use `--max-context 262144 --kv fp8` for `#26` 256K `FP8`. Live `POST /settings {"reasoning_effort": "off"}` now cleanly maps to `none` without HTTP 400!)*

- **Fast sweet spot (`#24` IQ2 `35.7` math · `IQ1_M` `50.6 tok/s` thinking):** `--route-prior 0.1 --route-tail-skip 3`
- **Lighter skip (`#23` Turbo):** `--route-prior 0.1 --route-tail-skip 5`
- **100% Exact Lossless (`#25` Exact):** omit `--route-prior` and `--route-tail-skip`
- **Mandatory on Windows:** Add Defender exclusions for `<MODELS_DIR>`, `<CACHE_DIR>`, and `basalt.exe` so `MsMpEng.exe` never intercepts `--ple-io direct` IOCP Engram reads.
