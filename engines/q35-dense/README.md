# Q35 / Q36 Dense Engine (`Qwen3.8-27B`: NEW `#10` QUASAR NVFP4 Basalt & `#11–#14` GGUF Q6_K, 256K All-VRAM)

**Target Models:**
- **NEW `Qwen3.8-27B QUASAR NVFP4` (`#10`, `strata-basalt.exe`, `basalt_arch=qwen35`):** `jesdga/Qwen3.8-27B-Basalt` — `16.00 GiB` `QUASAR-QAT` NVFP4 + FP8 head + **`8.92 GiB` full `256K` `INT8` KV** (`283K` slots, **`11,177 MiB` free VRAM!**) + embedded `z-lab/Qwen3.8-27B-DFlash2` + dynamic `BF16` ViT (`KLD = 0.0259` / `92.89%` top-1 vs BF16). *(See [`engines/basalt/`](../basalt/) for exact Basalt build & launch commands.)*
- **`Qwen3.8-27B` GGUF (`#11–#14`, `strata.exe --engine q35`):** 64-layer dense `Q6_K` (`21.47 GiB`) & `UD-Q6_K_XL` (`22.64 GiB`) — 48 GDN linear-attention + 16 full-attention (`24Q / 4KV`, `HD=256`) + embedded `blk.64` MTP-4 head.

**Upstream Base:** Strata `v0.2.21` (`d46f5f268f8ed797e83a5c63a69bffbd7a581cf6`) + Basalt `v0.6.2+` (`qwen35`) + Dec 4–5 Wave 1–3 (`de5ea33`, 36 profiles)  
**Binaries:** `strata-basalt.exe` (`#10`) & `strata.exe --engine q35` (`#11–#14`)  
**Spill Status:** `LOCAL:0, STACK:0` (`3,612` kernels in `strata.exe` `21d4c37dd870`, `6,285` kernels in `strata-basalt.exe` `bb8ca0f50526`, Phase 17 `e6023ac`, CUDA 13.5 `120a-real`)

---

## Headline Results (Single RTX 5090, 32 GiB, `262,144` Context All-VRAM)

| Profile | Placement & KV | Measured Speed | Key Telemetry |
| :--- | :--- | :--- | :--- |
| **NEW `#10` `Qwen3.8-27B` QUASAR NVFP4 (Basalt)** | `16.0 GiB` NVFP4 + **`256K` `INT8` KV** (`11,177 MiB` free!) + dynamic BF16 ViT | **`368.1 tok/s`** combined math (`299.6` think `56.5%` acc / **`470.3 tok/s` answer `91.1%` acc** `51/56`) — **`2.5×–3.3×`** vs GGUF Q6_K MTP-4 & **`7.09×`** (`9.06×` ans) vs stock `51.9`! | `10.2 s` load, `KLD = 0.0259` (`92.89%` top-1 vs BF16), `z-lab` DFlash2 (`spec=8`) + `Suffix-3`, `--max-running 1` |
| **`#11` `Qwen3.8-27B` `Q6_K` (Strata GGUF)** | `64/64` + `blk.64` all-VRAM, `FP4` KV, `token_embd` pinned RAM | **`169.6 tok/s`** short · **`146.5 tok/s`** sampled coding · **`140.3 tok/s`** canonical math (`132.7–142.0` warm, `112.5–122.1` greedy) · **`119.2 tok/s`** @ 256K | `HEAD_Q8` (`+9.4%`), GPU Top-64 (`2.56 KB` D2H), `Q18` (`+3.7%` samp+pen), `Q23` (`+7.0%` cold PP), **`STRATA_Q36_CHUNK=1024`** (`2×` prefill on `>512`-tok prompts!) |
| **`#12` `Qwen3.8-27B` `UD-Q6_K_XL`** | `64/64` all-GPU (`<1.3G` desktop) or NVML auto-DMA, `FP4` KV | **`110.9+ tok/s`** all-GPU | `HEAD_Q8` saves `~730 MiB` VRAM + NVML WDDM floor prevents `8 tok/s` paging cliff *(keep default chunk `512` on `#12` due to `839 MiB` free)* |
| **`#13` `UD-Q6_K_XL` + Vision** | Auto `1,450 MiB` free VRAM + elastic `mmproj-F16`, `FP4` KV | **`67.1+ tok/s`** text · **`56.2 tok/s`** GPU vision | Zero WDDM eviction during on-demand ViT (`980 MiB`) |
| **`#14` `UD-Q6_K_XL` 2G-Reserve DMA** | **`59/64` VRAM + 5L (`1.66 GiB`) `2x` async PCIe 5.0 DMA** | **`99.4 tok/s`** sampled coding (**`+49%`**, **`3.78×`** vs UVA) · **`88.3 tok/s`** greedy | `HEAD_Q8` unlocked `59/64` with full `2x` double-buffered DMA + `--mtp 4` |

<img src="../../charts/q35-qfn-scaling.png" alt="Q35 Dense Qwen3.8-27B Progression and Offload Modes" width="820" />

---

## Key Source Optimizations

1. **Fitting 27B `Q6_K` + `256K` KV 100% Inside 32 GiB GDDR7 (`q36_engine.cu`):**
   - Pinned host `token_embd.weight` (`1.04 GiB` in `cudaHostAllocMapped`; reads only `12–30 KiB`/window over PCIe 5.0).
   - Runtime `BF16 -> Q8_0` `lm_head` quantization (`STRATA_Q36_HEAD_Q8=1`): saves `~734 MiB`–`1.20 GiB` VRAM and cuts `output.weight` + MTP draft head traffic (`+9.4%` on `#20`, unlocks `59/64` `2x` DMA at `99.4 tok/s` on `#23`).
   - Sized split-K `pacc` strictly to `24 * (mtp_d + 1)` (`-1.38 GiB`), trimmed prefill scratch (`64M -> 16M`), and released host mmap (`m.file.reset()`) after upload (`26.9 -> 3.1 GiB` RAM).
2. **Multi-Row GQA-6 FP4 Verify Attention (`V13`, [`src/k_attn_part4_gqa6_rows.cu`](src/k_attn_part4_gqa6_rows.cu)):**
   - Pre-rotates queries once (`k_fwht_rows`), then scores up to `RT = 4` MTP verify rows (`24` query heads) per `(chunk, kvh)` CTA from a single reused `24 KiB` shared buffer (`REG:71, STACK:0, LOCAL:0`), cutting GDDR7 FP4 K/V reads **`3×–4×`** on long-context verify windows (`76.9 tok/s` @ `82.2K`).
3. **2-Stage GPU Top-64 Sampled MTP-4 (`V14`) + Position-Bucketed Graphs (`V15`):**
   - `k_topk64_stage1/2` shrinks sampled MTP-4 logit D2H from `4.97 MB` (`5 × 248,320 × 4 B`) to **`2.56 KB`** (`1,940×` smaller) while preserving exact CPU RNG + residual rejection.
   - `{4K, 32K, 256K}` `n_chunk` graph buckets prevent launching `20,480` empty CTAs/layer at short contexts.
   - BPE draft shortlist (`--draft-vocab 98304`) cuts MTP draft head reads by `60.4%` (`2.54 -> 1.00 GB`) with near-zero acceptance loss on English/code.
4. **Surgical Multi-Turn, Prefill & Phase 4 Sibling-Projection Fusions (`TF2`, `TF3`, `TensorFold PR #4664`):**
   - **`PR #4664` Fused Sibling Same-Input Projections ([`src/fused_sibling_projections.cuh`](src/fused_sibling_projections.cuh)):** `RegTcSegs` (`k_reg_tc_q6k_multi`, `k_reg_tc_q8_0_multi`, `T=2..8`) and `Q8RowSegs` (`k_q8_rows_multi`, `T=1..8`) fuse GDN `L.qkv + L.zg` (`2 → 1` launch) and Attention `L.wq + L.wk + L.wv` (`3 → 1` launch) sharing `xq` in L2 with `0` extra VRAM and bit-exact greedy parity (`STRATA_Q36_NO_FUSE_PROJ=1` killswitch).
   - **`TF2` (`5×–12×` faster follow-up attn):** Routes `9..64`-token `KV_Q4` follow-ups (`p0 >= 4096`) into split-K `k_attn_part4_gqa6_rows` across all 170 SMs instead of `12–64` CTAs.
   - **`TF3` (`3.9×` faster MTP prompt pass):** Sets `kv_only = true` when `draft == false`, returning immediately after `k_attn_prep*` to skip 100% of dead MTP attention/FFN/PCIe work during prompt absorption.
   - **Phase 5 & Audit (`Q18`, `Q23`, `Q15`/`Q16`, High-Prio Stream):** Reuses the already-copied `E.h_logits` buffer when `top_k_gather == 0` (`Q18`, **`+3.7%`** sampled+penalized coding, eliminating up to 4 WDDM syncs + 4 MiB D2H/step), removes redundant norm readback (`Q23`, **`+7.0%`** cold PP), adds high-priority CUDA stream + Win11 EcoQoS opt-out (`140.3 tok/s` canonical math, `132.7–142.0` warmup), and fixes async `hpin`/`h_gdn_copy` races with zero hot-path syncs (`Q15` disjoint `hpin[48..56]`, `Q16` sync only once per 4,096 tokens in `ckpt_save()`).
5. **Clean-Room `RustingStrata` Ports (`P1`, `P3–P7`, [`src/rope_precompute_128t.cu`](src/rope_precompute_128t.cu)):**
   - **`P1` Precomputed `f64` `inv_freq` + `k_q36_rope_cs` + 128-Thread `k_attn_prep`:** Eliminates `100%` of `powf` and `99.8%` (`475/476`) of slow-path IEEE `sincosf` across all 17 attention+MTP layers (works on all CUDA/HIP GPUs!).
   - **`P3`–`P7`:** `<tool_call>` penalty exemption + DRY + DoS-safe GBNF, `SuffixDrafter` `match >= 8` context-burst bypass (`+25–55%` on code edits), standalone `--draft-model <gguf>` + 3-tap `EAGLE3` head support, `short_oob > 4` CJK full-vocab fallback, single-launch `k_gdn_copy_all` (replaces 48 `cudaMemcpyAsync` calls), and `--prefix-cache-dir` `STRSESS` disk warm-start.
6. **NVML Physical Free VRAM Guard + Interleaved Double-Buffered PCIe 5.0 DMA:**
   - Queries `nvmlDeviceGetMemoryInfo` by PCI bus ID (`800–1,450 MiB` physical WDDM floor) and evenly interleaves overflow layers (`((l+1)*K)/64 > (l*K)/64`) via double-buffered `cudaMemcpyAsync` inside the CUDA Graph (`2.35×–2.68×` faster than UVA).

---

## Do Not Re-Try (Bisected Guardrails)

- **SMEM-tiled `k_gemv_bf16_multi` (`sx[NC][1024]`):** `-4.4%` (`169.6 -> 162.2 tok/s`).
- **1-buffer DMA staging (`STRATA_Q36_STAGE_BUFS=1`) + `--mtp 6`:** Regressed to `68.0 tok/s` vs `99.4 tok/s` (`59/64` `2x` DMA + `--mtp 4`).
- **Side-stream L2 weight prefetch:** `-3.5%` decode regression.
- **IEEE `e2m1x2` unpack on `KV_Q4`:** Wrong format (`q36` `KV_Q4` is Hadamard-rotated signed `INT4 [-8..+7]`).

---

## Dec 15–16 Audit Wave 5 & Phase 17 Upgrades (`e6023ac` / `21d4c37dd870`, `LOCAL:0, STACK:0`)

- **Wave 5 (`W5-03`) Q35 Safety & `+371 MiB` Free VRAM:** Fixed `STOP` TOCTOU race (`Q02`), bare `BGEN` OOB (`Q01`), tight-VRAM shortlist escape (`Q04`), `top_k <= 256` vs `> 256` `min_p` softmax discontinuity (`S06`, verified `141.7 tok/s` at `top_k=300`), and skipped unfinished EAGLE3 allocs (**`+371 MiB` free VRAM**, `1,574 → 1,945 MiB`), lifting `#10` idle receipts to **`150.3 tok/s` math** and **`173.1 tok/s` coding (`3.34×` vs stock `51.9`)**.
- **Phase 17 (`e6023ac`):** Added `STRATA_PLE_COMPACT=1` (compact BF16/Q8_0/IQ4_NL PLE packing) + `STRATA_CUDA_STACK_BYTES=256` (pushing `#10` free VRAM to **`2,067 MiB`**, `+493 MiB` total over P16, with same-session A/B `+1.4%` cold math `147.4 → 149.5` and `+0.9%` coding `169.2 → 170.7 t/s`), while `#9` QUASAR Basalt picked up `RX-190` GQA tail skip.
