# Basalt (`DeepSeek-V4.1-Flash .basalt`) — Build & Runtime How-To

## 1. Build Flags (Windows 11 + MSVC 2022 + CUDA 13.5)

```powershell
cmake -S <BASALT_REPO> -B build-basalt -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DBASALT_MODELS=deepseek41 `
  -DBASALT_NATIVE_HOST_AVX2=ON `
  -DCMAKE_CUDA_ARCHITECTURES=120-real
cmake --build build-basalt --target basalt basalt-bench basalt-vision --parallel 12
```

---

## 2. Optimal Launch Command (RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

```powershell
basalt.exe serve <MODELS_DIR>/DeepSeek-V4.1-Flash-1017-UD-IQ1_M.basalt `
  --host 127.0.0.1 --port 18185 `
  --gpu 0 `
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

- **Fast sweet spot (`#38`, `30–40 tok/s`):** `--route-prior 0.1 --route-tail-skip 3`
- **Lighter skip (`#37`, `24–31 tok/s`):** `--route-prior 0.1 --route-tail-skip 5`
- **100% Exact Lossless (`#39`, `13–20 tok/s`):** omit `--route-prior` and `--route-tail-skip`
- **Mandatory on Windows:** Add Defender exclusions for `<MODELS_DIR>`, `<CACHE_DIR>`, and `basalt.exe` so `MsMpEng.exe` never intercepts `--ple-io direct` IOCP Engram reads.
