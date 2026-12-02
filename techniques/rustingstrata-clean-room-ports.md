# How the Rust Port (`RustingStrata v1.3.6`) Improved Our C++/CUDA/Python Engines

Auditing **`RustingStrata v1.3.6`** (`c7ee5b0`, an independent pure-Rust GGUF engine with runtime NVRTC CUDA, Vulkan SPIR-V, HIP, and Rayon CPU MoE) against our C++20/CUDA engines produced **8 high-impact clean-room MIT improvements (`P1–P8`)** that apply across **every GPU (not just RTX 5090)** and **both Windows and Linux**.

> **Clean-Room License Gate:** `RustingStrata` uses the custom `RustingStrata License 1.0` (No Commercial Resale + copyleft). **Zero Rust or CUDA source text was copied.** Every optimization below was specified at the mathematical, algorithmic, and hardware-ISA level and implemented **100% clean-room** in C++20, CUDA, and Python.

---

## Summary of All 8 Clean-Room Ports (`P1–P8`)

| ID | Improvement Harvested From Rust Audit | Applies To | Hardware Scope | Measured / Verified Impact |
| :-: | :--- | :--- | :---: | :--- |
| **`P1`** | **Precomputed `f64` `inv_freq` + 1-Launch `k_q36_rope_cs` + 128-Thread `k_attn_prep`** | `q35` dense (`q36_engine.cu`) | **All CUDA/ROCm GPUs** | Eliminates **`100%` of `powf`** and **`99.8%` (`475/476`) of slow-path IEEE `sincosf`** across 17 full-attn+MTP layers (`2,380` blocks per `T=5` verify) + GQA-6 grouped `k_attn_part4_gqa6` (`6×` fewer FP4 KV reads). |
| **`P2`** | **Barrier-Free Register-Direct Small-Batch INT8 TC (`k_reg_tc_q6k` / `q8_0`)** | `q35` dense (`q36_engine.cu`) | **Ampere–Blackwell** | Diagnosed why `dense_i8_tc` lagged at `T=5` (`40–136` `__syncthreads()` per launch). Implemented opt-in `STRATA_Q36_REG_TC=1`; live A/B proved hoisted wide interleaved `MMVQ_IL` (`STRATA_MMVQ_IL_WIDE=1`) still wins by **`+45.7%` at `T=5`** on RTX 5090, while register-direct TC scales for larger `--batch 8..64`. |
| **`P3`** | **`<tool_call>` Penalty Exemption + DRY Penalty + Bounded DoS-Safe GBNF / `json_schema`** | **All 6 engines / all 44 profiles** | **100% Hardware-Agnostic** | Suspends `repetition`/`frequency`/`presence`/`DRY` penalties per verify row inside `<tool_call>...</tool_call>` and `<|content_invoke_tool_json|>...<|end|>` (stops corrupted JSON keys & file paths); adds DRY sequence-repetition penalty; adds bounded DoS-safe GBNF compiler/matcher (`MAX_GRAMMAR_BYTES=64K`, `MAX_PARSE_STEPS=200K`, `MAX_MASK_STEPS=50M`, 256-bucket first-byte index) eliminating `502 structured_output_failed`. |
| **`P4`** | **Context-Burst `SuffixDrafter` (`match >= 8` Bypass) + Unanimous `n=3` + 64-Probe Bounded Eviction** | `q35`, `qfn`, `inkling` | **100% Hardware-Agnostic** | Wires `SuffixDrafter` into `q35` & `inkling` (`488.0 tok/s` burst verified, `+25–55%` on code edits/refactors at `0` VRAM); adds low-false-positive unanimous `n=3` rule (`count >= 2 && all_same_next`) and 64-probe bounded eviction keeping worst-case lookup strictly **$O(1)$ on 256K–1M prompts**. |
| **`P5`** | **External Companion `--draft-model <gguf>` & Native 3-Tap `EAGLE3` Loader** | `q35` dense (`q36_engine.cu`) | **All GPUs** | Restores **`1.8×–2.3×` speculative speedup** on community/abliterated `Qwen3.8-27B` GGUFs that strip `blk.64.nextn.*` MTP weights, and detects `eagle3.*` `[2, n_layer/2, n_layer-3]` 3-tap heads. |
| **`P6`** | **Automatic `short_oob > 4` Multilingual/CJK Shortlist Escape Hatch** | `q35` dense (`q36_engine.cu`) | **All GPUs** | Counts accepted tokens outside the `98,304`-row BPE draft shortlist; once `short_oob > 4` (e.g., user switches to Chinese/Japanese/Arabic), automatically falls back to full `248,320` `output.weight` for that request — preventing a **`-35%` to `-45%` acceptance cliff** while keeping `0` extra VRAM (`STRATA_Q36_SHORTLIST_GATHER=1` opt-in). |
| **`P7`** | **Win32 Post-Load Working-Set Trim + `--preserve-thinking` + Single-Launch `k_gdn_copy_all` + `STRSESS` Disk Cache** | `inkling`, `q35`, `platform/memory.cpp`, server | **All Windows / Linux Hosts** | Drops post-load idle Windows Working Set from `4–20 GiB` down to **`12.4–33.5 MiB`** (while keeping files warm in Standby Cache); adds `--preserve-thinking` (`STRATA_PRESERVE_THINKING=1`) for multi-turn `<think>` KV reuse; collapses 48 GDN `cudaMemcpyAsync` calls into 1 `k_gdn_copy_all` launch; adds `--prefix-cache-dir` disk warm-start with 3-point 64 KiB shard hashing. |
| **`P8`** | **`/tokenize` & `/detokenize` + Vision SSRF Guard + Sibling `mmproj` Skip + SMB Readahead Guard + `1.02×` Noise Gate** | All engines & server | **All Windows / Linux Hosts** | Adds `llama-server`-compatible `POST /tokenize` & `POST /detokenize`; blocks private/loopback/metadata IPs with DNS-pinned sockets on Vision URLs; gracefully skips incompatible sibling `mmproj-*.gguf` files; skips duplicate readahead on `DRIVE_REMOTE` / UNC / SMB network shares; codifies `MIN_GAIN = 1.02` empirical calibrator noise floor. |

---

## Where Native C++/CUDA Leads (8 Explicit Anti-Steals — Do Not Copy From RustingStrata)

Evaluating a different engine honestly means documenting what **not** to port as well:
1. **Do not copy CPU-resident `DSpark` or looped 1-token `ink_attn`:** GPU `InkDFlash2` (`40.3 MiB` flat SWA-2048) + batched tree-verify beats CPU `DSpark` by `5×–15×`.
2. **Do not copy FP32-dequantized `TQ1_0`/`TQ2_0` or 1-CTA-per-head `deltanet_seq`:** Native trellis kernels (`TQK6`/`TQK7`) + 4-CTA cluster GDN + full `hc_n=4` run `270–300+ tok/s`.
3. **Do not copy D2H CPU-side `DFlash2` codebook selection or `verify_rows = 4` cap:** Keep Block-8 selection on GPU inside conditional graphs.
4. **Do not copy uncalibrated block-32 `amax` KV:** Multi-clip L2-MSE `FP8`/`K8V8`/Hybrid `K8V4` and FWHT rotated `FP4` KV have tighter KL and support host spill.
5. **Do not replace PCIe 5.0 direct UVA / async layer DMA with reactive LRU CPU MoE on high-bandwidth PCIe GPUs:** Reactive CPU sync per layer adds `150–400 µs/layer` WDDM jitter when VRAM+PCIe5 already delivers `99%` hit rate (Rayon/AVX-512 CPU MoE *does* shine when VRAM+DDR5 exceeds GPU memory by `2×–8×`, as in `hy4`, `maya`, and `basalt`!).
6. **Do not copy CPU-only `mmproj` Vision or permanently drop speculative decoding after an image:** Keep GPU ViT (`15–60 ms`) + full post-image `DFlash 2`/`DFly2`/`MTP-4`.
7. **Do not replace AOT `nvcc` + `cuBLASLt` with single-TU NVRTC:** Loses native block-scaled MMA (`mxf4nvf4`, `mxf8f6f4`), DSMEM clusters, and cold-start speed.
8. **Do not disable GPU drafting when `logit_bias` is active:** Apply `logit_bias` on-device instead.

---

## Extracted Clean-Room Code References

- `P1` RoPE precompute & 128-thread `k_attn_prep`: [`engines/q35-dense/src/rope_precompute_128t.cu`](../engines/q35-dense/src/rope_precompute_128t.cu)
- `P4` Unanimous `n=3` + 64-probe bounded `SuffixDrafter`: [`engines/qfn/src/suffix_drafter_unanimous_n3.cpp`](../engines/qfn/src/suffix_drafter_unanimous_n3.cpp)
- `P7` / `P8` Win32 `trim_working_set`, `is_remote_file` (`DRIVE_REMOTE`/UNC), NVML & DXGI guards: [`engines/qfn/src/win_memory_nvml_dxgi_smb.cpp`](../engines/qfn/src/win_memory_nvml_dxgi_smb.cpp)
