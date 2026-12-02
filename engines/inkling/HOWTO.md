# Inkling-2-Mini — Build & Runtime How-To

## 1. Build Flags (Windows 11 + MSVC 2022 + CUDA 13.5)

```powershell
cmake -S <STRATA_DIR>/engine/src/inkling2 -B build-inkling -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_CUDA=ON `
  -DSTRATA_NATIVE_HOST_AVX2=ON `
  -DCMAKE_CUDA_ARCHITECTURES=120a-real `
  -DSTRATA_INK_CUDA_ARCHS=120a-real `
  -DSTRATA_BUILD_TESTS=ON
cmake --build build-inkling --target strata-inkling --parallel 12
```

Verify zero register spills:
```powershell
cuobjdump --dump-resource-usage build-inkling/strata-inkling.exe | Select-String "LOCAL:[1-9]"
```

---

## 2. Recommended Profiles (Single RTX 5090, 32 GiB)

| Use Case | Context | KV / Dense Mode | Drafter | Key Flags |
| :--- | :---: | :--- | :--- | :--- |
| **Daily Driver (Recommended)** | `256K` | `fp8` + FP8 dense | External 5L `SWA-2048` `DFlash 2` | `--max-ctx 262144 --kv fp8 --dflash2 <DFLASH2_PATH>` |
| **Lowest-RMS 256K** | `256K` | `k8v8` (L2-MSE) + FP8 dense | External `DFlash 2` | `--max-ctx 262144 --kv k8v8 --dflash2 <DFLASH2_PATH>` |
| **512K All-VRAM** | `512K` | `fp8` + `--kv-last-loop` + FP8 dense | External `DFlash 2` | `--max-ctx 524288 --kv fp8 --kv-last-loop --dflash2 <DFLASH2_PATH>` |
| **1M All-VRAM** | `1,048K` | Hybrid `k8v4` + `--kv-last-loop` + BF16 dense | External `DFlash 2` | `--max-ctx 1048576 --kv k8v4 --kv-last-loop --no-dense-fp8 --dflash2 <DFLASH2_PATH>` |
| **Zero External Drafter** | `256K` | `fp8` + FP8 dense | Bundled `DSpark` | `--max-ctx 262144 --kv fp8` |

---

## 3. Environment Knobs & Killswitches

| Variable | Default | Purpose |
| :--- | :---: | :--- |
| `STRATA_INK_STREAM_PRIO` | `1` | Create primary compute stream at CUDA `greatest` priority (`0` to disable). |
| `STRATA_INK_SM120_PFQ` | `1` | Enable persistent K256 `TR=128` SF4 prefill GEMM for `M >= 1024` (`+26%` cold 11.5K prefill; auto-bypassed in exact mode; `0` falls back to `TR=64`). |
| `STRATA_SPEC_COUPLED` | `0` | **Keep `0`** (`1` regresses `-15%` to `-22%`). |
| `STRATA_ADAPT_MID` | `1` | **Keep `1`** (`0` regresses `-3.6%`). |
