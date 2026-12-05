# Speculative Decoding & KV-Cache Quantization Playbook

Across all **6 tuned CUDA engines**, speculative decoding delivers `2.5–6.0+` accepted tokens per target pass with **100% mathematical distribution preservation** (both greedy `T=0` and stochastic `T>0`), while tuned KV quantization unlocks `128K`–`1M` all-VRAM or streamed context on a single 32 GiB RTX 5090.

---

## 1. Speculative Decoding Techniques That Actually Scale

### A. Pure Sliding-Window Drafter KV (`SWA-2048` `DFlash 2`)
- **Problem:** 3-layer drafters with even *one* global attention layer grow linearly to `264 MiB` at 256K (`1+ GiB` at 1M) and slow down with context.
- **Solution (`inkling`):** Use a 5-layer drafter where **every** layer is sliding-window `2048`. Drafter KV stays fixed at **`40.3 MiB`** at `256K`, `512K`, and `1M`, lifting block-8 acceptance to **`72.4%`** (`644.9 tok/s` short, `420.3 tok/s` @ 256K).
- **Five surgical `DFlash 2` wins (incl. Dec 4–5 Qwen4 & Wave 3 breakthroughs):**
  1. **Live-partition early exit (`V09`):** Out-of-range attention chunks return immediately instead of writing `10.16 MiB` of `-INF`/`0.0f` partials at short anchors (`0` CUDA Graph shape change via on-device `d_apos`).
  2. **Preserve lookahead across shortlist appends (`V10`):** Never invalidate the already-computed next-round 5-layer lookahead backbone when appending new prompt/continuation tokens to the draft shortlist (`100%` `reused-lookahead`).
  3. **Skip expired prefill taps (`V21`):** `DFlash 2` only reads the last `2,047` ring positions; skip tap ingest on cold-prefill chunks outside the final + checkpoint `2,048` windows.
  4. **3-segment CUDA Graph + fused drafter kernels (`maya` `#22`):** Fuse `qkv_rope_norm`, `gate_up_swiglu`, `rmsnorm_add`, and greedy `argmax` (`~180` launches/round eliminated) and replay in 3 graph segments (`93.4–97.0%` math acc; Dec 5 live A/B confirmed `Anbeeld` `33.0 tok/s` `80.9%` acc beat `peasantsmith` `2026-11-17` `31.9 tok/s` `80.5%` acc).
  5. **Qwen4 `q4_lite` Block-Input Tap + Causal Block Attention + 106K Subset Head + Warp-Ballot + `STRATA_DF_PLE=1` (`#28/#32` `402.5 → 730.7–755.2 tok/s`):** Tapping post-HC-mix block input across decode AND both prefill paths (`bd90b8c52` + `Basalt 891bfb62`), enabling causal block attention (`PR #7810`, `+21.5%`), shrinking the draft head `248,320 → 106,299` (`-57.2%`, bitwise exact), replacing 16-pass/64-barrier smem selection with single-pass warp-ballot (`wavecut cf79f18`) + `uint4` tap gather (`TensorFold abd66432d`), and batching 8 PLE launches → 1 (`STRATA_DF_PLE=1`) lifted Qwen4 `#28` to **`730.7 tok/s`** and `#32` (`1M` Rotated INT8) to **`755.2 tok/s`** (`82.4%` acc)! *(Also fix `Dflash2Drafter::defer_rows` 2048 ring-wrap overflow & `#7929/#7927` stream race, and enable Basalt `#1432` lossless `drawn_drafts` DSpark sampling for `+4.85%` / `+4.62 pp` acc on DS41!)*
  6. **NVFP4 + Embedded `DFlash 2` in Basalt (`#10` QUASAR 27B & `#7` Inkling Unbound v3.1, Dec 5 `de5ea33`):**
     - **Dense 27B Breakthrough (`#10` `Qwen3.8-27B QUASAR NVFP4`):** Combining `16.00 GiB` `QUASAR-QAT` NVFP4 weights (`KLD 0.0259` / `92.89%` top-1) + full `256K` **`INT8`** KV (`8.92 GiB`, `11,177 MiB` free VRAM!) + embedded `z-lab/Qwen3.8-27B-DFlash2` (`--spec 8 --suffix-draft 3`) jumped dense 27B decode to **`368.1 tok/s` combined math** (`299.6` think `56.5%` acc / **`470.3 tok/s` answer `91.1%` acc** `51/56`) — **`2.5×–3.3×`** faster than GGUF `Q6_K` MTP-4 (`110–146 tok/s`) and **`7.09×`** (`9.06×` answer) over stock no-MTP `51.9 tok/s`!
     - **Loop-Hardened Inkling (`#7` `Unbound v3.1 DFlash2`):** Pairing NVFP4 ModelOpt + NVFP4-plane DFlash2 (`-158.9 MiB`) + runtime `data/draft-vocab/inkling2-dflash2.txt` + `--spec 12 --suffix-draft 3` achieved **`456.1 tok/s` combined math** (`418.2` think `76.5%` acc / **`640.3 tok/s` answer `95.1%` acc** `39/41`, `11,715 MiB` free) while slashing loop-prone prompt loops `44.3% → 13.6%` (`-30.7 pp`).

### B. Hybrid Neural + Incremental Suffix Drafting (`hy4` & `basalt`)
- **`Splash` 128K Incremental Suffix Automaton (`hy4`):** $O(1)$ amortized per-token updates, empirical `6×6×3` `(match_len × log2_freq × recency)` survival prior, EOS pruning, two-zone prompt (`>=12`-gram) vs self-loop (`>=8`-gram) thresholds, and a 64-entry rejected-match blacklist. Short `3..7`-gram matches route into `DFly2` Tree-8 as neurally confirmed branches (`65.1–74.4 tok/s` multi-turn coding).
- **Continuation-Consensus `Suffix-3` Yield Gate (`basalt` `TF5`):** Rank suffix candidates by match-length band (`>=32`, `>=16`, `>=8`, `<8`) + next-token consensus across `WAYS` slots, and **yield to neural `DSpark` (`return 0`)** whenever a short match (`len < 5`) has `< 50%` agreement across `>= 3` occurrences (see [`engines/basalt/src/suffix_drafter_consensus.cpp`](../engines/basalt/src/suffix_drafter_consensus.cpp)).

On Radeon 8060S with Laguna Q5 and DFlash, confirming a 32-token suffix before widening verification raised one-line edit generation from 53.20 to 76.15 tok/s. Fresh coding on HumanEval/6 stayed at about 46.5 tok/s. [AMD measurements, rejected configurations and replay](../profiles/amd-vulkan-suffix/README.md)

### C. Eliminating Host-Sync & D2H Logit Bottlenecks
- **2.56 KB GPU Top-64 Gather (`hy4` `k_top64_rows`, `q35` `k_topk64_stage1/2`):** Instead of copying `5 × 248,320 × 4 B = 4.97 MB` of FP32 logits D2H every verify window for sampled `top_k <= 64` rejection, gather the top-64 `(logit, id)` pairs on GPU (`2.56 KB` D2H — **`1,940×` smaller**) while preserving exact CPU RNG + residual $(p-q)_+$ rejection.
- **1-Launch GPU Full-Vocab Rejection Sampling (`inkling`, `top_k=0`):** Uses a `1024`-slot shared-memory proposal hash table + 32-bit IEEE-754 ordinal binary search (`90/90` seeded CPU parity cases).
- **Dynamic Draft Vocabulary Shortlist:** Restricting *drafter* `lm_head` to `32.8K` ranked + `16.4K` context tokens (`inkling`, `4×` smaller) or `98,304` BPE merges (`q35` MTP-4, `60.4%` smaller) slashes draft bandwidth while target verification still evaluates the full `200K–248K` vocab losslessly.
- **KV-Only Prompt MTP Absorption (`q35` `TF3`):** During prompt prefill (`draft == false`), return immediately after `k_attn_prep*` (`kv_only = true`) so the 1-layer MTP head writes its `kc/vc` cache and skips 100% of dead attention/FFN/PCIe streaming (**`3.9×`** faster MTP prompt pass).

---

## 2. KV-Cache Quantization & Extended-Context Packing

Measured on **Inkling-2-Mini** against true `FP16 KV + BF16 dense` full-vocabulary logits (`M=8`):

| KV Mode | Layout | `mean_kl` (nats) | Perplexity Drift | Top-1 Match | Free VRAM @ 256K |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`fp8`** | Per-token/head E4M3 (`amax/448`) | **`0.00964`** | **`+1.0%`** | `23/24` | `7,035 MiB` |
| **`k8v8`** | Multi-clip L2-MSE INT8 (`s8x2 -> half2`) | `0.01119` | `+1.1%` | `23/24` | `7,010 MiB` |
| **Pure `k8v4`** | INT8 K + 4-bit V everywhere | `0.04790` | `+4.9%` | lower | `7,557 MiB` |
| **Hybrid `k8v4`** | **`40` SWA-1024 in `K8V8` + `8` Global in `K8V4`** | **`0.01748`** | **`+1.8%`** | **`24/24`** | **`7,547 MiB`** (`-512 MiB` Global KV) |

<img src="../charts/kv-quality.png" alt="KV Quantization Quality and Speed" width="820" />

### High-ROI KV Architectural Tricks
1. **Hybrid SWA-8bit + Global-4bit (`2.8×` Lower KL):** Keeping tiny sliding-window rings in 8-bit costs only `~10 MiB` while compressing large global KV buffers to 4-bit saves `512 MiB` at 256K (`2.0 GiB` at 1M) and cuts KL divergence by `2.8×`.
2. **Multi-Clip L2-MSE Scale Search + 3-Op IEEE Dequant:** Searching optimal clip scales on `K8V8`/`K8V4` writes + 3-instruction `s8x2 -> half2` / `u4x2 -> half2` tensor-core dequant hits `1,501 GB/s` verify and `126.4 TFLOPS` prefill with `0` spills.
3. **Shared Looped-Core KV (`--kv-last-loop`, `-50%` KV):** Sharing KV across recurrent core passes while keeping per-pass `ShortConv4` states separate unlocks **512K (`fp8`)** and **1M (`Hybrid k8v4`)** all-VRAM on 32 GiB (`0.177` nats KL tradeoff; strictly opt-in for `512K–1M`).
4. **All-GPU `INT8` MLA Beats Streamed KV on Sparse-Attention MoEs (`maya` `E10`):** GLM-5.3-Flash has only 11 DSA layers (`1.05 GiB` total for 128K `INT8` MLA). Disabling `--kv-streaming` freed `+5.9–6.6 GiB` of host pinning headroom for DDR5 experts, eliminated 22 `resolve+copy` launches/tok, and unlocked batched Tensor-Core `mla_attend_batch` for `DFlash 2`.
5. **Ring-Buffer Auxiliary Indexer State (`hy4` `V29`):** Converting `ivg[12]` from `[max_ctx][256]` to a 4,096-slot power-of-two ring saved **`-753 MiB` VRAM** at 128K and cut `.h4cc` SSD checkpoint size by `41.7%` with **100% bit-identical** outputs.
6. **Dual `prompt_ckpt` + Branched `turn_ckpt` (`inkling`):** Snapshotting both before the assistant turn opener and at the end-of-sampling user boundary lifted 220K multi-turn coding sessions from **`0%` -> `99.98%` KV cache reuse** (`38` new tokens prefilled vs `219,800`).
7. **CRITICAL BasinKV Forensic Discovery — Rotated `INT8` vs. 4-Bit `V` Trap on Qwen4 (`#30–#33`, `350.6/397.1 → 720.2–755.2 tok/s`, `1.90×–2.15×`!):**
   - BasinKV (`zellige-ai/basinkv`) proved Qwen4 applies `attn_k_norm` to `K` while leaving **`V` unnormalized with `6.1×` channel-crest outliers** (`pos0_norm = 129.1` vs `8.8`). Synthetic needle tests (RULER 256K) stay 100% green under 4-bit `V`, masking a catastrophic **`83.3% → 33.3%`** collapse on 18-turn hidden-`pytest` coding tasks!
   - On our own `#30` (`512K`) and `#32` (`1M`), `k8v4`/`q4_0` dragged decode down to `350.6 tok/s` (`69.0%` acc) and `397.1 tok/s`. Upgrading `#30–#33` (`512K`/`1M`) to **Rotated `INT8` (`STRATA_KV_ROT=1`, `--kv int8 --kv-resident 131072`)** + `STRATA_KV_PREFETCH=1` + `STRATA_BATCH_QSA_STREAM_OPT=1` restored **`81.5–82.4%`** acceptance, hit **`99.32%`** VRAM KV hit rate, and jumped decode to **`720.2 tok/s`** (`#30` 512K), **`754.5 tok/s`** (`#31` 512K+V, `4,768 MiB` free, **`2.15×`**), **`755.2 tok/s`** (`#32` 1M peak, `2,536 MiB` free, **`1.90×`**!), and **`751.1 tok/s`** (`#33` 1M+V, `3,326 MiB` free)! *(See [`charts/qwen4-basinkv-looped-progression.png`](../charts/qwen4-basinkv-looped-progression.png).)*
