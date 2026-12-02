# Looped-Core Transformers, `LoopCD` Contrastive Decoding & Control Vectors (`cvec`)

Looped transformers reuse a shared physical core of layers across $T$ recurrent passes to achieve the effective depth of a much larger model (`48`–`96` effective layers) without multiplying weight VRAM. However, **fixed-depth** looped checkpoints and **variable-depth** looped checkpoints behave completely differently under optimization.

---

## 1. Fixed-Depth vs. Variable-Depth Looped Models (Critical Distinction)

| Model | Physical / Effective Layers | Trained Depth | `LoopCD` (`omega`) Verdict | Shared Loop KV (`--kv-last-loop`) |
| :--- | :--- | :--- | :--- | :--- |
| **`Inkling-2-Mini`** (`#1–#7`) | `24` physical (`6` prelude + `3×12` core + `6` coda) = **`48` visits** | **Fixed 3 passes** (final-pass readout supervision only) | **DO NOT USE** — earlier passes lack readout supervision, skipping passes breaks `DFlash 2`/`DSpark` taps `[5, 23, 41, 48]`, `LoopCD-Logits` costs `18–22%` decode, and fixed-depth ablations lost `-1.67` pass@1. | **Opt-in for `512K–1M` only** (`-50%` KV memory; keeps all `48` `ShortConv4` states separate; `+0.177` nats KL tradeoff). |
| **`Looped Flash-Next` (`T=2 / T=3 / T=4`)** (`#40–#44`) | Base `IQ3_S` MoE + `210–490` per-pass LoRA overlay hooks = **`64 / 80 / 96` effective layers** | **Multi-pass / Stage-1 trained** (`g_state_pass[0..2]`) | **SUPPORTED & EFFECTIVE (`LoopCD omega=0.15`)** on `T=3` and `T=4`! Improves reasoning depth while keeping `98.5–98.9%` VRAM hit rate and `44.4–52.7 tok/s` decode via TC `DFlash 2`. | Standard streamed `INT8` 32K GPU window (256K context). |

---

## 2. `Looped Flash-Next` (`T=2 / T=3 / T=4`) Architecture & Measured Scaling (`qfn`)

By combining a single resident `IQ3_S` MoE weight trunk with lightweight per-pass LoRA overlay hooks (`ckpt_final.safetensors`), a single 32 GiB GPU scales from `64` to `96` effective layers with minimal extra VRAM:

| Profile | Effective Depth | LoRA Hooks | `LoopCD` | Measured Speed (RTX 5090, 256K, TC `DFlash 2 K=6`) |
| :--- | :---: | :---: | :---: | :--- |
| **`#40` `T=2` Text** | `64` layers | `210` | Off | **`58.5–64.0 tok/s`** sampled coding (`67.6–71.4%` acc, `97.9%` VRAM hit) · **`66.2 tok/s`** greedy math (`79.6%` acc) |
| **`#42` `T=3` LoopCD** | `80` layers | `350` | **`omega=0.15`** | **`52.7 tok/s`** sampled coding (`66.6%` acc) |
| **`#43` `T=4` LoopCD** | `96` layers | `490` | **`omega=0.15`** | **`44.4 tok/s`** sampled coding (`55.5%` acc, **`98.9%` VRAM hit**) · **`47.5 tok/s`** greedy math (`77.9%` acc) |
| **`#44` `T=4` LoopCD + Vision** | `96` layers + 27L ViT | `490` | **`omega=0.15`** | **`46.6 tok/s`** post-image sampled coding (`67.2%` acc, `98.5%` VRAM hit) · **`47.2 tok/s`** math · **`27.8 tok/s`** GPU Vision |

### Key Implementation Rules for Looped Overlays
1. **Separate Per-Pass Recurrent & Conv States:** Never alias recurrent GDN / `ShortConv4` states across loop passes (`g_state_pass[0..2]`). Sharing weights across passes works; sharing recurrent state across passes corrupts hidden representations.
2. **Zero-Copy Bank Pointer Swaps (`inkling`):** Across the `3×` core loop, rotate activation/message-bank device pointers with `std::swap` instead of issuing `24` per-step device-to-device `cudaMemcpyAsync` calls.
3. **Use `--spec 6` (not `8`) on `IQ3_S` Looped Models:** Wider `K=8` speculative verification regressed `-7.2%` on `IQ3_S` MoEs; `TC DFlash 2` at `K=6` hits the throughput sweet spot.

---

## 3. Control Vectors (`cvec`) / Runtime Steering & Abliteration Overlays

Instead of permanently baking refusal-abliteration or behavior-steering edits into separate `78 GB` GGUF copies, apply lightweight runtime control vectors (`--cvec-mode`, `--cvec-dir`, layer band `[L_lo, L_hi]`, e.g., Huihui refusal projection):
- **Zero extra model weight duplication:** One base `IQ3_S` checkpoint serves both stock and steered/abliterated profiles.
- **Negligible compute overhead:** Adds a rank-1 / vector projection on selected residual stream layers (`L_lo..L_hi`) fused into residual epilogues.
- **Runtime toggleable:** Supports per-profile layer bands and experimental projection toggles without re-quantizing or re-packing the model.
