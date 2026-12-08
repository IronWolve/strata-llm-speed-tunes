# Basalt `v0.7.0+` (`Qwen4-35B` `#22–#25`, `Qwen3.8-27B QUASAR` `#9`, `Inkling Unbound v3.1 / Cyber v2` `#4–#6` & `DeepSeek-V4.1-Flash` `#15`) — Build & Runtime How-To

## 1. Build Flags (Windows 11 + MSVC 2022 + CUDA 13.5)

```powershell
cmake -S <BASALT_REPO> -B build-basalt -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DBASALT_MODELS="deepseek41;inkling2;qwen35;qwen4exp" `
  -DBASALT_NATIVE_HOST_AVX2=ON `
  -DCMAKE_CUDA_ARCHITECTURES=120a-real
cmake --build build-basalt --target basalt basalt-bench basalt-vision --parallel 12
```
*(Copy `<BASALT_REPO>/data/draft-vocab/inkling2-dflash2.txt` into your runtime `data/draft-vocab/` folder so Basalt's embedded `DFlash 2` draft shortlist activates automatically on `#4` Unbound v3.1!)*

### Phase 7–9 Runtime Killswitches (All Enabled by Default Unless Noted, `LOCAL:0`)
| Env Var | Default | Role |
| :--- | :---: | :--- |
| `BASALT_I8_VHEAD` | `1` | Phase 9 certified `hi6` two-stage screened W8A8 LM head (`365.6 MiB` proxy, `-11.8%` GPU head ms, `+3.18%` isolated `#22` struct, `+1.50%` `#24` conv, `100%` bit-exact; `0` disables) |
| `BASALT_SUFFIX_STREAK` | `1` | Phase 9 self-output `min_match+2` gate + full-window hot copy-streak DFlash2 bypass (`#22` struct acc `94.0→94.7%`, `+2.95%` stacked ABBA; `0` disables) |
| `BASALT_DSPARK_SHORTLIST` | `1` | Phase 9 DS41 DSpark Top-256 shortlist fused Markov walk (`25→2` stochastic launches, `0` extra VRAM, `48/48` bit-exact; `0` disables) |
| `BASALT_LD256_HEAD` | `1` | Phase 8 SM120a 256-bit `ld_evf_u8` + XOR-swizzled SMEM W8A8 `lm_head` + PDL overlap (`+3.1%` `#22` mean; `0` disables) |
| `BASALT_QSA_TOPK_FAST` | `1` | Phase 8 1M-context 8-CTA cluster QSA top-k SMEM cap (`64 KB`) + bit-exact zero-bin-skip (`4.0×` `q+q-idx`, `+19.7%` 262K / `+22.2%` 462K decode; `0` disables) |
| `BASALT_DF2_MLP_NVFP4` | `1` | Phase 8 in-place `Q8_0 → NVFP4_PLANES` conversion of 15 DFlash2 MLP weights + fused `Epilogue::SwiGLU` (`-87.7 MB/draft`, `-15%` draft ms, `+3.4%` prose; `0` keeps Q8 MLP) |
| `BASALT_DF2_FUSE` | `1` | Phase 8 bit-exact fused `dyn_conv2_add_norm_pack` in DFlash2 (`-10` launches/draft, `+1.6%` `#22`; `0` disables) |
| `BASALT_DF2_GRAPH` | `1` | Phase 7 per-session zero-patch `DFlash2` `draft()` + `commit()` CUDA graphs (`+10.8%..+14.7%` `#22/#24`, `+5.3%..+12.3%` `#23`; `0` disables) |
| `BASALT_QSA_SCORE_FP8` | `1` | Phase 7 Blackwell `sm_120a` FP8 QSA scorer (`0`=BF16, `1`=auto `reach > 40960` blocks / `>164K` ctx (`+6.7%` @ 512K), `2`=force all lengths) |
| `BASALT_SUFFIX_SHADOW` | `1` | Phase 7 lazy `DiffMirror` (`+29.0%` unified diffs) + `JsonCopy` (`+62.6%` JSON file writes) shadow suffix indices (`0` disables) |
| `BASALT_LAYER_MAJOR` | `1` | Wave 3A auto Layer-Major multi-chunk prefill on offloaded `#15` DeepSeek-V4.1 (`+45..59%` pp32K–64K, `0` extra VRAM) |
| `BASALT_LD256_SK` | `0` | Opt-in 256-bit `evict_first` on `dense_sk_kernel` (keep `0` default per `G8-01`; `-2.4%` when paired with `BASALT_LD256_HEAD=1`) |
| `BASALT_L2_PERSIST_MB` | `0` | Opt-in L2 persisting window (keep `0` default on RTX 5090; measured `-0.6%..-2.7%` ON) |

---

## 2. Optimal Launch Commands (RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

### 0. Qwen4-35B-A3B NVFP4 (`#22` 256K INT8 / `#23` Looped `T=3` 256K / `#24` 1M ALL-VRAM `nvfp4_rk` / `#25` Looped `T=3` 1M `nvfp4_rk`)
```powershell
# #24 1M ALL-VRAM nvfp4_rk (1,210 struct / 586 @ 98.6K / 529 @ 462K (+31.2%!) / 33.9K pp64K / 28.1K pp512K / 25.0K pp768K, 9.07 GiB free)
basalt.exe serve <MODELS_DIR>/jesdga/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt `
  --host 127.0.0.1 --port 18185 --gpu 0 --max-running 1 --prompt-cache 2 `
  --max-context 1048576 --kv nvfp4_rk --ple-io ram --vision dynamic `
  --spec 8 --suffix-draft 3 --vram-reserve-mib 700 --ram-reserve-mib 2048 --conversation-cache-mib 4096

# #25 Looped T=3 1M ALL-VRAM nvfp4_rk (72 eff. L, 667 struct / 310-324 @ 462K / 17.2K pp128K / 14.2K pp512K, 8.82 GiB free):
#   add --loop-adapter <MODELS_DIR>/sliderforthewin/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors --loop-passes 3
# #22 256K INT8 (1,228 struct / 470 prose / 33.6K pp16K): swap --max-context 262144 --kv int8 --max-running 2
# #23 Looped T=3 256K (691 struct / 603 math): #22 + --loop-adapter ... --loop-passes 3
```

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
