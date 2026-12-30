# Basalt `v0.7.3+` (`Qwen4-35B` `#22–#25`, `Swift-Qwen4 + --lora hermes` `#26–#28`, `Qwen3.8-27B QUASAR` `#9`, `Inkling Unbound v3.1 / Cyber v2` `#4–#6` & `DeepSeek-V4.1-1214 Uncensored` `#15`) — Build & Runtime How-To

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

### Phases 7–24 Runtime Killswitches & Opt-In Flags (All Enabled by Default Unless Noted, `LOCAL:0, STACK:0`)
| Env Var / Flag | Default | Role |
| :--- | :---: | :--- |
| `BASALT_GLIMMER_SVD_HEAD` | `1` | **Phase 24 (`qjet 68596fb`, `89b3a4fbc`):** 512-dir SVD draft LM head screening (`data/draft-vocab/glimmer-basis-512.bin`, `3.4 MiB` disk / `62 MiB` VRAM, `kBins=256 / kKeep=24`) + exact NVFP4 rescore (`KL=0.0`, lifting `#7` to `1,777` st / `359` cv / `254` pr and `#9` to `1,868` st; `0` disables) |
| `--max-context 524288 --kv int8` | `#5/#6/#11/#12` | **Phase 24 Qwen4 512K INT8 + 2-Branch DFlash2 Fork (`bdd143409`, `d54b10809`):** Higher accuracy & speed than `1M nvfp4_rk` with 2-branch DFlash2 fork + `Tessera #4956` 4-CTA `gdn_prompt` + `Wavecut #1613` QSA pad (`#5` `1,707` st / `668` pr, `#6` `1,701` st / `783` cv) |
| `--lora <path\|alias>` | *opt-in* | Phase 13–24 load-time PEFT LoRA merge into `dense_i8` in-place (`521 ms`, **`0 MiB` VRAM delta, `0%` speed penalty**; e.g. `--lora <MODELS_DIR>/loras/hermes` on `#5/#6/#11/#12`) |
| `--kv k8v5` | *opt-in* | Phase 13 lossless/near-lossless 1M all-VRAM KV option (`10.52 GiB` vs `7.09 GiB` `nvfp4_rk`, `1,103` med struct, `24.7K` pp16K) |
| `BASALT_SOLO_DF2_RULE` | `1` | Phase 13–15 (`#2323`, `G13-02`/`G14-02`/`G15-01`) solo DFlash2 drafting rule (`+8.0%` conv on solo `#24`; `0` disables) |
| `BASALT_DF2_BLOCK_KEEP` | `0.7` | Phase 15 (`1692f0b80`) `DraftCumAdapt` block keep factor (`#22` `+4.5%` conv on multi-slot and `RULE=0` fallback) |
| `BASALT_NO_PREFETCH` | `0` | Phase 16 (`#2685`) killswitch (`=1`) to disable DeepSeek-V4.1 1-layer lookahead SSD prefetch if debugging NVMe bandwidth |
| `BASALT_QSA_UDEPTH32K` | `0` | Phase 14 (`G14-01`) opt-in (`=1`) for one-shot cold `64K–141K+` `nvfp4_rk` prefills (`+2.6–5.1%` cold TTFT; keep `0` default to avoid `+17.5%` cached follow-up TTFT) |
| `POST /v1/cache/clear` | *endpoint* | Phase 15 (`#2576`) live KV/prompt-cache reset without restarting the server |
| `BASALT_MAIN_DEFAULT_PRIO` | `1` | Phase 12 `#2004` Win11 WDDM stream-priority fix: keeps `cs_`/`cm_`/`lz_s_` at default `prio=0` so `-5` side streams (`sh_hi_`/`qs_`/`ring_hi_`) preserve separation and `dflash2::early_` avoids beat stalls (`+3.7–10.1%` solo, `+2.7%` 8-slot; `0` restores legacy promoted `cs_`) |
| `--indexer-fp8` | *opt-in* | Phase 12 `#1739`/`#1753` FP8 QSA sparse indexer for heavy `>256K` sessions: shrinks 1M `nvfp4_rk` KV **`7.09 → 6.16 GiB` (`-0.93 GiB`)** and boosts **462.2K decode to `643.7 tok/s` (`+7.6%` vs P11, `+59.6%` vs pre-P8, `100%` recall)**; keep off by default for peak short-context acceptance (`G12-02`) |
| `BASALT_MOE_KS512` | `1` | Phase 11 `T01` NVFP4 MoE `GateUpSmall512` (`KS=512, NS=2`) + `L2::evict_first` on streaming expert weights ONLY + 3-CTA/SM `DownEvf` (`+1.87%` ABBA struct, 100% bit-exact; `0` disables) |
| `BASALT_QSA_FP4_TC` | `1` | Phase 11 `T02` Blackwell FP16 TC `verify_attn<KV_MODE=6>` for `nvfp4_rk` QSA decode (`2` CTAs/SM in `35.8 KB` SMEM; **`+14.6%` @ 98.6K `671.7`**, **`+13.1%` @ 462.2K `598.4`** [`+48.3%` vs pre-P8]; `0` disables) |
| `BASALT_I8_VHEAD` | `1` | Phase 9 + Phase 11 `T07` certified `hi6` two-stage screened W8A8 LM head with **`Exact-Seed-1` + certified `min_p`** (`365.6 MiB` proxy, `+1.28–2.11%` live HTTP, 5/5 100% bit-exact SHA parity; `0` disables) |
| `--exp df2_draw_temp=<f>` | `0.4` *(opt-in)* | Phase 11 `T07` Part B CUDA-graphed lossless Leviathan speculative rejection sampling for DFlash2 (`+4.5%` sampled `T=1.0, k=20` conv `591.0→617.6`, TV `0.0008–0.0027`; `0` uses greedy draft) |
| `BASALT_PDL_CG_LOAD` | `1` | Phase 10 `P10-02a` `ld.global.cg` L2-cached PDL weight preload in `dense_sk.cu` (`+1.40%` conv / `+0.73%` struct; `0` disables) |
| `BASALT_UNION_PIPE` | `1` | Phase 10 `P10-03` double-buffered `kf[2]/vf[2]` software-pipelined `union_attn_kernel` (`+2.42%` `pp64K`, `36.3K` `pp16K` record; `0` disables) |
| `BASALT_BATCH_GAP_OPT` | `1` | Phase 10/10.1 multi-slot batch gap elimination (`cm_` commit graphs + `early_` DF2 commit + 1-pass zero-patch `draft_batch_graphs_[1..64]` + draft-before-emit; `-32.7%` gap, `~10×` draft launch; `0` disables) |
| `BASALT_BATCH_WDDM_HEADROOM_MIB` | `512` | Phase 10.2 Win11 WDDM batch-only (`--max-running > 1`) hard VRAM headroom (`1,324 MiB` floor, `+0 MiB` `shr` spill, `2,919` wall / `3,988` live pk at 64 slots; zero effect on `--max-running 1`) |
| `BASALT_BATCH_WDDM_CUSHION_MIB` | `512` | Phase 10.2 Win11 WDDM batch-only soft idle-eviction cushion (`1,836 MiB` soft floor + 1 s post-wave VRAM reclaim; zero effect on `--max-running 1`) |
| `BASALT_SUFFIX_STREAK` | `1` | Phase 9 self-output `min_match+2` gate + full-window hot copy-streak DFlash2 bypass (`#22` struct acc `94.0→94.7%`, `+2.95%` stacked ABBA; `0` disables) |
| `BASALT_DSPARK_SHORTLIST` | `1` | Phase 9 DS41 DSpark Top-256 shortlist fused Markov walk (`25→2` stochastic launches, `0` extra VRAM, `48/48` bit-exact; `0` disables) |
| `BASALT_LD256_HEAD` | `1` | Phase 8 SM120a 256-bit `ld_evf_u8` + XOR-swizzled SMEM W8A8 `lm_head` + PDL overlap (`+3.1%` `#22` mean; `0` disables) |
| `BASALT_QSA_TOPK_FAST` | `1` | Phase 8 1M-context 8-CTA cluster QSA top-k SMEM cap (`64 KB`) + bit-exact zero-bin-skip (`4.0×` `q+q-idx`, `+19.7%` 262K / `+22.2%` 462K decode; `0` disables) |
| `BASALT_DF2_MLP_NVFP4` | `1` | Phase 8 in-place `Q8_0 → NVFP4_PLANES` conversion of 15 DFlash2 MLP weights + fused `Epilogue::SwiGLU` (`-87.7 MB/draft`, `-15%` draft ms, `+3.4%` prose; `0` keeps Q8 MLP) |
| `BASALT_DF2_FUSE` | `1` | Phase 8 bit-exact fused `dyn_conv2_add_norm_pack` in DFlash2 (`-10` launches/draft, `+1.6%` `#22`; `0` disables) |
| `BASALT_DF2_GRAPH` | `1` | Phase 7 per-session zero-patch `DFlash2` `draft()` + `commit()` CUDA graphs (`+10.8%..+14.7%` `#22/#24`, `+5.3%..+12.3%` `#23`; `0` disables) |
| `BASALT_QSA_SCORE_FP8` | `1` | Phase 7 Blackwell `sm_120a` FP8 QSA scorer (`0`=BF16, `1`=auto `reach > 40960` blocks / `>164K` ctx (`+6.7%` @ 512K), `2`=force all lengths) |
| `BASALT_SUFFIX_SHADOW` | `1` | Phase 7 lazy `DiffMirror` (`1,273.4` gen in P11) + `JsonCopy` (`1,196.1` gen in P11) shadow suffix indices (`0` disables) |
| `BASALT_LAYER_MAJOR` | `1` | Wave 3A auto Layer-Major multi-chunk prefill on offloaded `#15` DeepSeek-V4.1 (`+45..59%` pp32K–64K, `0` extra VRAM) |
| `BASALT_LD256_SK` | `0` | Opt-in 256-bit `evict_first` on `dense_sk_kernel` (keep `0` default per `G8-01`; `-2.4%` when paired with `BASALT_LD256_HEAD=1`) |
| `BASALT_L2_PERSIST_MB` | `0` | Opt-in L2 persisting window (keep `0` default on RTX 5090; measured `-0.6%..-2.7%` ON) |

---

## 2. Optimal Launch Commands (RTX 5090 32 GiB + 9950X3D 64 GiB DDR5 + NVMe)

### 0. Qwen4-35B-A3B NVFP4 (`#22` 256K INT8 / `#23` Looped `T=3` 256K / `#24` 1M ALL-VRAM `nvfp4_rk` / `#25` Looped `T=3` 1M `nvfp4_rk`)
```powershell
# #24 1M ALL-VRAM nvfp4_rk (Phase 12 solo --max-running 1: 9.76–10.05 GiB free [+690..+971 MiB!], 1,336.1 E2E / 1,346.8 clean med struct / 628.1 conv / 490.0 prose / 671.7 @ 98.6K / 598.4 @ 462K / 36.3K pp16K; add --indexer-fp8 for heavy >256K -> 6.16 GiB 1M KV [-0.93 GiB] & 643.7 tok/s @ 462K [+59.6% vs pre-P8!]; --max-running 8 -> 178 MiB bucketed graphs [-44%], #1397 8192-row chunked prefill, 1,955 wall / 2,278 pk; --max-running 64 -> 2,919 wall / 3,988 pk!)
basalt.exe serve <MODELS_DIR>/jesdga/Qwen4-35B-A3B-Basalt/Qwen4-35B-A3B-NVFP4.basalt `
  --host 127.0.0.1 --port 18185 --gpu 0 --max-running 1 --prompt-cache 2 `
  --max-context 1048576 --kv nvfp4_rk --ple-io ram --vision dynamic `
  --spec 8 --suffix-draft 3 --vram-reserve-mib 700 --ram-reserve-mib 2048 --conversation-cache-mib 4096

# #25 Looped T=3 1M ALL-VRAM nvfp4_rk (72 eff. L, 667 struct / 310-324 @ 462K / 17.2K pp128K / 14.2K pp512K, 8.82 GiB free):
#   add --loop-adapter <MODELS_DIR>/sliderforthewin/Looped-Qwen4-35B-A3B/ckpt_best_alesha_v3.safetensors --loop-passes 3
# #22 256K INT8 (1,228 struct / 470 prose / 33.6K pp16K): swap --max-context 262144 --kv int8 --max-running 2
# #23 Looped T=3 256K (691 struct / 603 math): #22 + --loop-adapter ... --loop-passes 3
# #28 Swift-Qwen4 1M ALL-VRAM nvfp4_rk + --lora hermes (12s load, 37.2K [pk 38.5K] pp64K, 867 live code, 0 MiB LoRA VRAM):
basalt.exe serve <MODELS_DIR>/ukisai/Swift-Qwen4-35B-A3B-Basalt/Swift-Qwen4-35B-A3B-NVFP4.basalt `
  --host 127.0.0.1 --port 18185 --gpu 0 --max-running 1 --prompt-cache 2 `
  --max-context 1048576 --kv nvfp4_rk --ple-io ram --vision dynamic `
  --lora <MODELS_DIR>/loras/hermes --spec 8 --suffix-draft 3 --vram-reserve-mib 700 --ram-reserve-mib 2048 --conversation-cache-mib 4096
```

### A. NEW Qwen3.8-27B QUASAR NVFP4 (`#9` — `801.6` struct / `708.6` code / `286.6` conv, `256K` INT8 KV, `12.3 GiB` free!)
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

### B. UPGRADED Inkling-2-Mini Unbound v3.1 DFlash2 (`#4` — `456.1` comb / `640.3` ans, `12.2 GiB` free, `-30.7 pp` loops!)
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
