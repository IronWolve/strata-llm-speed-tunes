# Looped-Core Transformers, `LoopCD` Contrastive Decoding & Control Vectors (`cvec`)

Looped transformers reuse a shared physical core of layers across $T$ recurrent passes to achieve the effective depth of a much larger model (`48`–`96` effective layers) without multiplying weight VRAM. However, **fixed-depth** looped checkpoints and **variable-depth** looped checkpoints behave completely differently under optimization.

---

## 1. Fixed-Depth vs. Variable-Depth Looped Models (Critical Distinction)

| Model | Physical / Effective Layers | Trained Depth | `LoopCD` (`omega`) Verdict | Shared Loop KV (`--kv-last-loop`) |
| :--- | :--- | :--- | :--- | :--- |
| **`Inkling-2-Mini`** (`#1–#7`) | `24` physical (`6` prelude + `3×12` core + `6` coda) = **`48` visits** | **Fixed 3 passes** (final-pass readout supervision only) | **DO NOT USE** — earlier passes lack readout supervision, skipping passes breaks `DFlash 2`/`DSpark` taps `[5, 23, 41, 48]`, `LoopCD-Logits` costs `18–22%` decode, and fixed-depth ablations lost `-1.67` pass@1. | **Opt-in for `512K–1M` only** (`-50%` KV memory; keeps all `48` `ShortConv4` states separate; `+0.177` nats KL tradeoff). |
| **`Looped Qwen4-35B-A3B NVFP4 T=3`** (`#34–#35`, **NEW Dec 5**) | `40` physical (`12L` prelude + `3×16L` core `L12..27` + `12L` coda) = **`72` eff. layers** (`0` LoRAs, `4/16` mixers, `delta_rms_match`) | **Open-Channel `v4` (`sliderforthewin`)** | **`omega=0.0` default** (`+18.3 pp` LiveCodeBench v6 via recurrent depth alone while keeping **`419.4` / `435.6+V tok/s`** and `79.2–81.2%` DFlash2 acc!) | Rotated `INT8` (`128K` VRAM + `128K` DDR5, `99.33%` VRAM hit, `3,428–3,566 MiB` free). |
| **`Looped QFN Gyro-S v3 T=2`** (`#36`, **UPGRADED Dec 5**) | Base `Gyro-S v3 TQ1_0` + `210` LoRA hooks (fixed tiled vheads) = **`64` eff. layers** + **`xupremix` `looped-v3-uncal`** + `GDN_TC`/`DMA_BATCH` | **Multi-pass (`sliderforthewin` `T=2`)** | **`omega=0.0`** (**`161.9 tok/s`** greedy math, **`81.2%` acc**, `100%` GPU hit — **`+10.3%` & `+6.3 pp`** over `v3-universal` `146.8` & **`2.45×`** over Dec 1 `IQ3_S` `T=2`!) | Streamed `INT8` 32K GPU window (256K ctx). |
| **`Looped Flash-Next IQ3_S`** (`T=2/3/4`, Hist.) | Base `IQ3_S` MoE + `210–490` per-pass LoRA overlay hooks = **`64 / 80 / 96` eff. layers** | **Multi-pass / Stage-1 trained** (`g_state_pass[0..2]`) | **SUPPORTED & EFFECTIVE (`LoopCD omega=0.15`)** on `T=3` and `T=4` (`48.6–52.7 tok/s`, `99.1%` VRAM hit). | Standard streamed `INT8` 32K GPU window (256K ctx). |

---

## 2. Dec 5 Native CUDA Looped Scaling (`#34–#36` & Historical `IQ3_S`)

Rather than running Python/vLLM/MLX prototypes (`jasontitus/loopedqwen`), `strata-q4-lite.exe` and `strata.exe` implement `v4` `delta_rms_match`, sparse cross-pass mixers, zero-LoRA pass transitions, and fixed tiled GDN value-head LoRAs (`alesha-pro/Strata PR #4`) **natively in CUDA `loop_adapter.cu`** (`LOCAL:0`, zero weight duplication):

| Profile | Effective Depth | Adapter / Drafter | `LoopCD` | Measured Speed (RTX 5090, 256K) |
| :--- | :---: | :--- | :---: | :--- |
| **`#34–#35` Looped Qwen4 `T=3`** | **`72` layers** (`40L` base) | `sliderforthewin` `delta_rms_match` (`mixers=4/16`, `0` LoRA) + `Q8_0` `DFlash 2` | `omega=0.0` | **`419.4`** (`#34`, `79.2%` acc) / **`435.6 tok/s`** (`#35`+V, `81.2%` acc `181/223`, `3,566 MiB` free, **`+18.3 pp` LCB v6**) |
| **`#36` Looped QFN Gyro-S v3 `T=2`** | **`64` layers** | `sliderforthewin` `T=2` (`210` hooks, tiled vheads) + **`xupremix` `looped-v3-uncal`** + `GDN_TC`/`DMA_BATCH` | `omega=0.0` | **`161.9 tok/s`** greedy math (**`81.2%` acc `181/223`**, `4,607 MiB` free, `100%` hit — **`+10.3%` & `+6.3 pp`** vs `v3-universal` `146.8`, **`2.45×`** vs `IQ3_S` `T=2`) |
| `IQ3_S` `T=2` / `T=3` / `T=4` (Hist.) | `64` / `80` / `96` layers | `210` / `350` / `490` LoRA hooks + base `DFlash 2` (`K=6`) | `0.0` / `0.15` / `0.15` | `66.2` (`T=2`) · `52.7` (`T=3`) · `48.6` code / `51.7` math (`T=4` 96L, `99.1%` hit) |

### Key Implementation Rules for Looped Overlays
1. **MANDATORY `delta_rms_match` on Looped Qwen4 `T=3` (`#34–#35`):** Preserve per-stream `delta_rms_match` / `rms_match` calibration across `HCWorkspaceEntry` and `HCCrossPassMixer` on passes `p=1..T-1`; omitting it breaks hidden-state norm matching and degrades accuracy.
2. **CRITICAL GDN Value-Head LoRA Permutation Fix (`alesha-pro/Strata PR #4`):** In tiled GDN layouts (`native_gdn.cu`), apply LoRA hooks using the tiled value-head permutation — without this fix, `46` of `48` GDN value heads receive wrong LoRA weights (`3.3e-2` error > entire `3.2e-2` adapter delta → drops to `3.1e-15` after fixing).
3. **Pair Looped Checkpoints With Loop-Aware Drafters (`xupremix` `looped-v3-uncal`):** Standard base drafters lose alignment after extra core passes; upgrading `#36` from `v3-universal` (`146.8 tok/s`, `74.9%` acc) to **`xupremix looped-v3-uncal`** + `GDN_TC`/`CONVL2`/`CHUNKED`/`DMA_BATCH` lifted throughput another **`+10.3%`** and acceptance **`+6.3 pp`** to **`161.9 tok/s` (`81.2%` acc)** — **`2.45×`** over Dec 1 `IQ3_S` `T=2` (`66.2 tok/s`)!
4. **Separate Per-Pass Recurrent & Conv States:** Never alias recurrent GDN / `ShortConv4` / QSA states across loop passes (`g_state_pass[0..2]`). Sharing weights across passes works; sharing recurrent state corrupts hidden representations.
5. **Zero-Copy Bank Pointer Swaps (`inkling`):** Across the `3×` core loop, rotate activation/message-bank device pointers with `std::swap` instead of issuing `24` per-step device-to-device `cudaMemcpyAsync` calls.
6. **Quant-Specific `GDN_TC` / `DMA_BATCH` Rule on Looped QFN:** Keep `STRATA_GDN_TC` / `CONVL2` / `DMA_BATCH` **OFF** on `IQ3_S` Looped checkpoints (where live A/B regressed decode/prefill and `--spec 6` wins), while enabling them on Hadamard-folded **`TQ1_0` Gyro-S v3 Looped `T=2` (`#36`)** with `--spec 8` (`161.9 tok/s`).

---

## 3. Control Vectors (`cvec`) / Runtime Steering & Abliteration Overlays

Instead of permanently baking refusal-abliteration or behavior-steering edits into separate `78 GB` GGUF copies, apply lightweight runtime control vectors (`--cvec-mode`, `--cvec-dir`, layer band `[L_lo, L_hi]`, e.g., Huihui refusal projection):
- **Zero extra model weight duplication:** One base `IQ3_S` checkpoint serves both stock and steered/abliterated profiles.
- **Negligible compute overhead:** Adds a rank-1 / vector projection on selected residual stream layers (`L_lo..L_hi`) fused into residual epilogues.
- **Runtime toggleable:** Supports per-profile layer bands and experimental projection toggles without re-quantizing or re-packing the model.
