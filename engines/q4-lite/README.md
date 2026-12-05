# Qwen4-35B-A3B NVFP4 & Looped `T=3` (`strata-q4-lite.exe`, `sm_120a`)

**Target Models:**
- **`Qwen4-35B-A3B-NVFP4`** (`#28–#33`, `40` physical layers = `10` hybrid `4`-layer macro-blocks `[3× GatedDeltaNet + 1× QSA]`, `256` routed experts × `top-8` = `10,240` experts `100%` all-GPU in `NVFP4`, `Q8_0` dense/attn, `19.1 GiB` exact `FP8` Per-Layer Embeddings streamed via direct NVMe IOCP, `Q8_0` `DFlash 2` block-8 drafter, native `1M` context, on-demand `951 MiB` GPU `BF16` ViT)
- **`Looped Qwen4-35B-A3B NVFP4 T=3`** (`#34–#35`, `sliderforthewin/Looped-Qwen4-35B-A3B` `ckpt_best_alesha_v3.safetensors` — recurrent core `L12..27` looped `T=3` = **`72` effective layers**, `mixers=4/16`, `0` LoRA hooks, per-stream `delta_rms_match`, **`+18.3 pp` LiveCodeBench v6**)

**Upstream Base:** Strata `v0.2.21` (`d46f5f268f8ed797e83a5c63a69bffbd7a581cf6`) + Dec 3–5 Wave 1–3 Blackwell & cross-engine ports (`de5ea33`, 36 profiles, `0` unmeasured)  
**Reference Cross-Pollinations:** `Niko1221.Strata` (`bd90b8c52`, `c1b6a2cb8`, `ba384c847`, `#7810/#7812/#7816/#7817/#7835/#7924/#7927/#7929/#7930/#7936/#7961/#8076/#8212/#8213`), `zellige-ai/basinkv` (`1c80405`), `wavecut-ninfer-all` (`b1501da`, `cf79f18`), `Noir-Lime.Strata` (`#7834/#7961`), `Strata-DS` (`b63b3720`), `kindlingai-tessera` (`0fa6f99`), `TensorFold` (`9c4a30abc`, `889b58843`, `abd66432d`), `basalt` (`891bfb62`, `cce2964d`), `alesha-pro/Strata` (`0d42d69f1`), `ggml-llama.cpp` (`3bf4119`)  
**Binary:** `strata-q4-lite.exe` (`-DSTRATA_GEOMETRY=q4_lite`)  
**Spill Status:** **`LOCAL:0`** (`0` register spills, CUDA 13.5 `120a-real`)

---

## Headline Results (Single RTX 5090, 32 GiB GDDR7 + 64 GiB DDR5)

| Profile | Mode / Context | Dec 3 Initial Port | Dec 4 Wave 2 | **Dec 5 Wave 3 (`de5ea33`)** | Total Gain |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`#32` 1M Rot-INT8 (PEAK!)** | Native `1,048,576` ctx (`128K` VRAM + `896K` DDR5) | `397.1 tok/s` (`Q4_0`) | — | **`755.2 tok/s`** (`82.4%` acc `182/221`, `2,536 MiB` free) | **`1.90×` (+90.2%, ALL-TIME PEAK!)** |
| **`#33` 1M + Vision** | `1M` Rot-INT8 + `951 MiB` on-demand `BF16` ViT | `397.1 tok/s` (`Q4_0`) | — | **`751.1 tok/s`** (`82.4%` acc `182/221`, `3,326 MiB` free) | **`1.89×`** |
| **`#31` 512K + Vision** | **BasinKV Rot-INT8** (`128K` VRAM + `384K` DDR5) + ViT | `350.6 tok/s` (`K8V4`) | — | **`754.5 tok/s`** (`82.4%` acc `182/221`, `4,768 MiB` free) | **`2.15×` (+115.2%, +13.4 pp acc!)** |
| **`#30` 512K Streamed KV** | `K8V4` (Dec 3) → **BasinKV Rot-INT8** (`kv_resident=131K`) | `350.6 tok/s` (`K8V4`) | — | **`720.2 tok/s`** (`81.5%` acc, `99.32%` VRAM hit, `3,662 MiB` free) | **`2.05×` (+105.4%, +12.5 pp acc)** |
| **`#28` 256K Rot-INT8** | All-GPU `10,240` experts · `256K` VRAM KV | `402.5 tok/s` (`72.4%` acc) | `649.1–695.0 tok/s` (`82.2%` acc; `503` code, `727` JSON) | **`730.7 tok/s`** (`80.1%` acc, `3,418 MiB` free) | **`1.82×` (+81.5%)** |
| **`#28` Cold W4A4 Prefill** | `10K–15.3K` prompt · `--no-prefill-borrow` | `6,542.7 tok/s` | **`17,017 tok/s`** (`0 MB` runtime SSD reads) | **`17,017 tok/s`** (`99.8%` Turn-2 hit) | **`2.60×` (+160.1%)** |
| **`#29` 256K GPU Vision** | `951 MiB` on-demand `BF16` ViT (`SafeVision`) | `354.3 tok/s` (`73.4%` acc) | **`526.6 tok/s`** vision / `580.2` math (`82.7%` acc) | **`526.6+ tok/s`** (`0.6 s` ViT load, `0` SSD borrow) | **`1.49×`** |
| **`#34–#35` Looped `T=3`** | **`72` eff. layers** (`delta_rms_match`, `0` LoRAs, `256K` text & Vision) | *(New Dec 5)* | *(New Dec 5)* | **`419.4`** (`#34`, `79.2%` acc) / **`435.6 tok/s`** (`#35`+V, `81.2%` acc `181/223`, `3,566 MiB` free) | >435 tok/s at 72L (`+18.3 pp` LCB v6) |

<img src="../../charts/qwen4-basinkv-looped-progression.png" alt="Qwen4-35B-A3B NVFP4 Wave Progression, BasinKV Rotated INT8 Discovery and Recurrent-Depth Looping" width="840" />

---

## Key Source & Architectural Optimizations

1. **Wave 1–2 DFlash2 Breakthrough (`402.5 → 695.0 tok/s`, `+72.7%` decode & `2.60×` prefill):**
   - **Block-Input Tap Fix (`bd90b8c52` + `Basalt 891bfb62`):** Taps post-HC-mix block input instead of layer-output stream mean across **both** decode (`verify.cpp`) and **both** prefill paths (`prefill.cpp`), lifting DFlash2 acceptance `+10+ pp`.
   - **Causal Block Attention in DFlash2 (`PR #7810`):** Applies `is_causal: true` inside `dflash2.cu`'s `attn_part_tc_kernel` (`+21.5%` standalone on RTX 5090).
   - **106K Subset Draft Head (`STRATA_DF2_HEAD=subset`):** Cuts DFlash2 draft-head GEMV rows by **57.2%** (`248,320 → 106,299`) with **bitwise-identical** greedy output (`248,320/248,320` tokenizer parity with Gyro-S `draft_vocab.bin`).
   - **Zero-Rebuild `--prefill 8192 --no-prefill-borrow` + `--conversation-cache-mib 8192`:** Eliminates **357 GB/session** of false expert-borrowing SSD thrashing (`1.5–1.7 GB` / `~500 ms` SSD read on tiny `+19..46`-tok turns) and fixes `skip parking` cache refusals.
   - **Critical Memory Safety (`c1b6a2cb8` / `PR #7835`):** Fixed hardcoded `24 * 256` head stride in `prefill/kernels.cu` causing 50% OOB read/write on 16-head Qwen4 QSA prompt chunks.
2. **BasinKV Forensic KV Discovery (`#30–#33` `350.6/397.1 → 720.2–755.2 tok/s`, `1.90×–2.15×` & `+13.4 pp` acc):**
   - BasinKV proved Qwen4 applies `attn_k_norm` to `K` while leaving **`V` unnormalized with `6.1×` channel-crest outliers** (`pos0_norm = 129.1` vs `8.8`). While 4-bit V (`k8v4`/`q4_0`) passes synthetic RULER needles, **18-turn hidden-`pytest` coding collapsed `83.3% → 33.3%`** and dragged our `#30` (`512K`) to `350.6 tok/s` (`69.0%` acc) and `#32` (`1M`) to `397.1 tok/s`.
   - Switching `#30–#33` (`512K`/`1M`) to **BasinKV Rotated `INT8`** (`STRATA_KV_ROT=1`, `--kv int8 --kv-resident 131072`) + `STRATA_KV_PREFETCH=1` + `STRATA_BATCH_QSA_STREAM_OPT=1` restored **`81.5–82.4%`** acceptance, hit `99.32%` VRAM KV hit rate, and jumped `#30` to **`720.2 tok/s`**, `#31` (512K+V) to **`754.5 tok/s`**, `#32` (1M) to **`755.2 tok/s`** (ALL-TIME PEAK!), and `#33` (1M+V) to **`751.1 tok/s`**!
3. **Wave 3 Blackwell `sm_120a` Kernels & Bugfixes (`695.0 → 730.7–755.2 tok/s`, `de5ea33`):**
   - **Native `STRATA_LFUSE=1` (`T=1..8`) + Sort-Once `PER=8` `redux.sync` Router + All-Resident Planner (`route_and_plan_256x8`):** Eliminates 1/64-rate FP64 `exp((double))` on RTX 5090 and cuts 80 kernel launches/verify window.
   - **HC-Down `RPW=1` (`T=1`, `+3%`) & `RPW=2` (`T=8` Q8, `-1.55 ms/step`) + Split `gr_finalize_lo_kernel` (`#7834`) + Block-Per-Row Prefill HC Write+Norm (`TensorFold 889b58843`)** + `#7854`/`#7924` HC persistence/FMA parity fixes.
   - **QSA `BC=32` Decode Chunks (`Strata-DS b63b3720`, `-31%` @ 131K) + 12-Bit Shared-Histogram Top-K (`kindlingai-tessera 0fa6f99`) + SM-Scaled `4*sm_count` `kv_stream.cu` UVA Copy (`BasinKV 1c80405`).**
   - **Single-Pass Warp-Ballot Top-16 DFlash2 Selection (`wavecut cf79f18`) + `uint4` Tap Gather (`TensorFold abd66432d`) + `STRATA_DF_PLE=1` (8 PLE launches → 1) + Lock-Free/Spin PLE IOCP Reader (`basalt cce2964d`) + AVX2/AVX-512 PLE Dequant Guard Fix (`#7930`).**
   - **Last-Layer Prefill Early Token Crop (`ggml-llama.cpp 3bf4119`) + Win11 `arch_defaults` Unlock + Win11 `cuMemSetAccess` 20× Retry (`origin/pin-vmmretry`) + P0 Fixes:** DFlash2 ring-wrap pinned-heap overflow (`defer_rows`), `#7929`/`#7927` stream race, `TensorFold 9c4a30abc` async-park DMA UAF, and `#7961` MXFP8 Layer-0 HC weight poisoning.
4. **Native CUDA Looped Qwen4 `T=3` (`#34–#35`, `419.4 / 435.6+V tok/s`, 72 eff. layers):**
   - Implemented full `v4` `delta_rms_match` / `rms_match` / sparse-mixer (`mixers=4/16`) / zero-LoRA recurrent-depth execution directly in native CUDA `loop_adapter.cu` (no Python/vLLM overhead), keeping all `10,240` NVFP4 experts shared in VRAM (`3,428–3,566 MiB` free) with **`79.2–81.2%`** DFlash2 acceptance (`435.6 tok/s` on `#35` Vision).

---

## Do Not Re-Try (Verified Qwen4 Guardrails)

- **NEVER use `k8v4` or `q4_0` KV on Qwen4 `512K`/`1M` (`#30–#33`):** Unnormalized `V` channel crests (`6.1×`) cause severe multi-turn coding collapse (`83.3% → 33.3%`) and drop DFlash2 speed by ~2× (`754.5 → 350.6 tok/s`, `755.2 → 397.1 tok/s`). Always use rotated **`int8`** (`STRATA_KV_ROT=1`).
- **REJECTED: `vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw` (Dec 5 Negative Receipt):** Uses mixed per-expert `K` bit-widths inside single layers (`L00/L01/L09–L13`), which is **hard-refused by Basalt** and incompatible with all 6 compiled CUDA engines; requires private `exllamav3`/`tabbyAPI` forks without CUDA graphs (`~4.5–7×` slower decode); measures **worse quality** (`KLD 0.0290` / `93.70%` Top-1 vs RadixArk NVFP4 W4A8 `KLD 0.0196` / `95.69%` Top-1); and drops DFlash2, Looped `T=3`, `512K–1M`, and Vision.
- **NEVER enable `--rope-scaling yarn` on `512K`/`1M` Qwen4:** The `past trained context of 262144` warning is a false alarm — Qwen4 GGUF has native `context_length = 1,048,576` (`rope_type: "default"`). Enabling YaRN corrupts native 1M RoPE.
- **NEVER pass `--no-prefill-borrow` with `--prefill auto`:** `generate.cpp` silently forces chunk size `2048` unless you pass an explicit chunk (`--prefill 8192 --no-prefill-borrow` on text, `--prefill 4096 --no-prefill-borrow` on Vision/Looped).
- **NEVER leave `"STRATA_DF2_HEAD": "native"` in config:** Blocks the 106K subset draft head (`57.2%` more draft GEMV rows for zero quality benefit).
- **NEVER run Looped Qwen4 `T=3` without `delta_rms_match`:** Breaks hidden-state norm calibration across recurrent passes `p=1..2`.
- **Why not replace `strata-q4-lite.exe` with standalone `BasinKV+llama.cpp`, `maya-qwen4moe`, or a duplicate `43.1 GiB` `.basalt` pack?** `BasinKV+llama.cpp` lacks Blackwell NVFP4/DFlash2 kernels (`~5–7×` slower decode, Windows Experimental); `maya-qwen4moe` v1.2.0 GPU backend is incomplete preview; `Qwen4-Basalt-NVFP4` is strong on disk-unconstrained rigs (and its dynamic 768-row context vocab is worth porting) but costs `+43.1 GiB` extra disk vs `0 GB` extra disk on `strata-q4-lite.exe`.
