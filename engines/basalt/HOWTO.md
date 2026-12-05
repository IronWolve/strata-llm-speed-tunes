# Basalt (`DeepSeek-V4.1-Flash .basalt`) — Build & Runtime How-To

## 1. Build Flags (Windows 11 + MSVC 2022 + CUDA 13.5)

```powershell
cmake -S <BASALT_REPO> -B build-basalt -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DBASALT_MODELS="deepseek41;inkling2" `
  -DBASALT_NATIVE_HOST_AVX2=ON `
  -DCMAKE_CUDA_ARCHITECTURES=120-real
cmake --build build-basalt --target basalt basalt-bench basalt-vision --parallel 12
```

---

## 2. Optimal Launch Commands (RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

### A. DeepSeek-V4.1-Flash (`#22–#24`, ALWAYS cap `--max-running 1` on 32 GiB!)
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

### B. Inkling-2-Mini Cyber v2 `.basalt` (`#25` `256K` / `#26` `1M`, ALWAYS cap `--max-running 2`!)
```powershell
# 1M All-VRAM (#26: 446.8 tok/s math, 21.7K prefill, 11.7s load vs 58.9s uncapped)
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
*(Use `--max-context 262144 --kv fp8` for `#25` 256K `FP8`. Live `POST /settings {"reasoning_effort": "off"}` now cleanly maps to `none` without HTTP 400!)*

- **Fast sweet spot (`#23` IQ2 `35.7` math · `IQ1_M` `50.6 tok/s` thinking):** `--route-prior 0.1 --route-tail-skip 3`
- **Lighter skip (`#22` Turbo):** `--route-prior 0.1 --route-tail-skip 5`
- **100% Exact Lossless (`#24` Exact):** omit `--route-prior` and `--route-tail-skip`
- **Mandatory on Windows:** Add Defender exclusions for `<MODELS_DIR>`, `<CACHE_DIR>`, and `basalt.exe` so `MsMpEng.exe` never intercepts `--ple-io direct` IOCP Engram reads.
