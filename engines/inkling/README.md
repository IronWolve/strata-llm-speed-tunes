# Inkling-2-Mini (`sm_120a` Strata Port)

**Target Model:** `Inkling-2-Mini` (`SQ-20`, 26.4B total / 5.4B active, 24 physical layers × 3-pass looped core = `48` attention/MoE visits, `128×8` MoE, `20` SWA-1024 + `4` Global attention layers, native `1M` context, 23-layer BF16 Vision Encoder)  
**Upstream Base:** Strata `v0.2.21` (`d46f5f268f8ed797e83a5c63a69bffbd7a581cf6`)  
**Reference Cross-Pollinations:** `satellitedown/ingine` / `atlas-ingine` (`187148e`), `Niko1221.Strata` (`8c758f80d`), `inkling-2-mini-abliterated-ingine` (`226aa2e`)  
**Spill Status:** `547` compiled CUDA kernels (`195af3b6c065`, Phase 17 `e6023ac`), **`LOCAL:0, STACK:0`** (`0` register spills)

---

## Headline Results (Single RTX 5090, 32 GiB All-VRAM)

| Metric | Stock Strata | Tuned (`sm_120a`, Phase 5 + Audit) | Gain |
| :--- | ---: | ---: | ---: |
| High-effort math (`effort=high`, `DFlash 2` + 1-warp MoE bin) | `666.7` (P3) | **`714.6 tok/s`** med (**`716.1–717.1`** pk, `68.9%` acc) | **`+7.2%` vs P3** |
| Short decode (`54` prompt, `5×512` out, `T=1.0`) | `215.0 tok/s` | **`644.9 tok/s`** (`697.2` peak) | **`3.00×`** |
| Deep decode (`256,012` prompt, `5×512` out, `T=1.0`) | `51.0 tok/s` | **`420.3 tok/s`** (`475.9` peak) | **`8.25×`** |
| Cold `11.5K` / `4K` prefill (`TR=128` + 1-warp MoE bin + `I09`) | `10.1K / 20.5K tok/s` | **`14.06K / 24.3K tok/s`** (`+10.3%` vs P3 `12.75K`) | **`+39.2%` / `+18.5%`** |
| Effort-none C++20 SPSC coding (`#1`) | `447.1` (P3) | **`477.1 tok/s`** med (**`478.1`** pk, floor `471.1`) | **`+6.7%` vs P3** |
| Cold `256K` prefill wall time | `123.89 s` (`2,066 tok/s`) | **`53.43 s` (`4,791 tok/s`)** | **`2.34×`** |
| Multi-turn `220K` coding replay (`5` turns) | `123.7 tok/s` (`0%` hit) | **`248.5 tok/s` (`99.98%` hit)** | **`2.01×`** |
| All-VRAM context ceiling on 32 GiB | `256K` (tight/spilled) | **`512K` (`fp8`) / `1M` (`Hybrid k8v4`)** | **`2×–4×`** |
| Exact BF16 dense (`#5`, `dense_fp8=false`, Dec 5 `de5ea33`) | `215.0` stock | **`415.4 tok/s`** greedy math (`65.4%` acc `157/240`, `8,952 MiB` free, `12.5 s` load) | **`1.93×`** |

*(Also see [`engines/basalt/`](../basalt/) for **Inkling-2-Mini Unbound v3.1 DFlash2 `.basalt` `NVFP4`** `#7` — **`456.1` comb / `640.3 tok/s` ans (`95.1%` acc, `-30.7 pp` loop reduction `44.3% → 13.6%`, `11,715 MiB` free)** — and **Inkling-2-Mini Cyber v2 `.basalt` `NVFP4`** `#26–#27`: **`468.5 tok/s`** math, **`22.14K tok/s`** cold prefill, and **`445–447 tok/s`** @ `1M` all-VRAM!)*

<img src="../../charts/progression.png" alt="Inkling Step-by-Step Decode Progression on RTX 5090" width="820" />

<img src="../../charts/drafters.png" alt="Inkling Drafter Comparison" width="820" />

---

## Key Source Optimizations

1. **5-Layer Pure `SWA-2048` `DFlash 2` Drafter (`40.3 MiB` flat KV, `72.4%` acc):**
   - Zero global KV growth across `256K`, `512K`, and `1M`.
   - **Live-partition early exit (`V09`, [`src/dflash2_live_partitions.cuh`](src/dflash2_live_partitions.cuh)):** Skips out-of-range attention chunks (`10.16 MiB` of `-INF`/`0.0f` partials avoided at short anchors) while keeping CUDA Graph topology 100% invariant via on-device `d_apos`.
   - **Preserved lookahead across shortlist appends (`V10`):** Keeps the completed next-round 5-layer lookahead backbone alive when appending new context tokens to the draft shortlist (`100%` `reused-lookahead`).
   - **Skip expired prefill taps (`V21`):** Skips `DFlash 2` tap projections on cold-prefill chunks outside the final + checkpoint `2,048` windows.
2. **SM120a Verify & Prefill Attention + MoE:**
   - Double-buffered `cp.async` GQA-3 tree-verify (`42` global splits, `0` spills, **`1,546–1,574 GB/s`** at 256K).
   - SM120a `BM=64, BN=64` FlashAttention prefill (`118–126 TFLOPS`, removes `114 MiB` legacy workspace).
   - Native `mma.m16n8k16` SF4/MX8 MoE decode with warp-level expert deduplication + parallel 9-warp down-proj (`1,720–1,800 GB/s`), plus M-aware prefill schedule `TR={16, 32, 64, 128}` (`k_moe_sf4_tc_tr128_q` persistent 1-CTA/SM K256 for `M >= 1024`, `+26.2%` on 11.5K cold prefill).
   - **Phase 4–5 & Dec 5 Wave 3 (`a25df6c`) — 1-Warp `__match_any_sync` MoE Binning ([`src/k_ink_moe_bin_warp.cuh`](src/k_ink_moe_bin_warp.cuh)), Pigeonhole MoE Tile Bound & `I03/I05/I09`:** Replaced 14-barrier Hillis-Steele scans + atomics with a barrier-free 32-thread warp scan (`0` barriers, `0` atomics for `M<=16`) + 4-warp scan for `M>16` + immediate same-thread `cudaStreamQuery` WDDM kick (`PR #1040`), `SWITCH {2,4,8}` spec graphs, hoisted non-pow2 SWA mod, Win11 EcoQoS opt-out, zero-sync 1-block GPU `k_df2_fill_pos` (`I03`), batched `M>8` `DFlash 2` prefill taps (`I09`), active-row ring checkpoints (`ST10`), and **Dec 5 tight pigeonhole compacted MoE grid bound** (`TensorFold 64af2f691` in `ink_moe_fp4_sm120.cu`, plus `#7636` extra-`}` tool-call recovery) — holding **`714.6 tok/s` med (`716.1–717.1` pk) math**, **`477.1 tok/s` SPSC** (floor `471.1`), and **`14,057 tok/s` cold 11.5K prefill** (`383.9 tok/s` cold wall-time smoke on `a25df6c`)!
   - 16-CTA DSMEM cluster BF16 router + loop controllers emitting `out_f16` directly, 8-way fused FP8 dense projections (`KL = 0.0047`), fused `logit_softcap` unembed, and zero-copy pointer bank swaps.
   - Highest-priority CUDA runtime stream (`cudaStreamCreateWithPriority(..., greatest)`).
3. **KV Quantization & 512K / 1M All-VRAM Fit ([`src/kv_mse_scale_and_roundtrip.cuh`](src/kv_mse_scale_and_roundtrip.cuh)):**
   - **Multi-clip L2-MSE scale search + `#6960` tree-staged quantization roundtrip:** Searches optimal clipping scales on `K8V8` and `K8V4` (`K8V8` beats `FP8` on `rms_logit`) and roundtrips provisional `tree_k`/`tree_v` through the active KV codec so speculative verification matches committed cache reads bit-for-bit.
   - **Hybrid `SWA-K8V8 + Global-K8V4` (`KL = 0.0175`, `24/24` top-1):** Keeps 40 tiny SWA-1024 rings in 8-bit (`+10 MiB`) while compressing 8 Global caches to 4-bit V (`2.8×` lower KL than pure `k8v4`, `-2.0 GiB` at 1M).
   - **`--kv-last-loop` (`-50%` KV):** Shares looped-core KV across passes while preserving all 48 `ShortConv4` states (strictly opt-in for `512K` and `1M` all-VRAM; `+0.177` nats KL).
   - **Unused weight trim (`+582 MiB`)**, Win32 post-load Working-Set trim (`12–33 MiB` idle WorkingSet, `RustingStrata P7`), single upfront `reserve_kv`, dual `prompt_ckpt` / `turn_ckpt` (`99.98%` 220K hit rate), and `SuffixDrafter` `match >= 8` context-burst bypass (`488.0 tok/s` burst, `P4`).
   - **Lazy-loaded 23-layer CUDA BF16 Vision Encoder:** `0` idle VRAM on text; `15.1 ms` at `640×480` + 16-entry FNV-1a `ImageEmbedCache`.

<img src="../../charts/context-scaling.png" alt="Inkling Context Scaling 256K / 512K / 1M" width="780" />

---

## Do Not Re-Try (Bisected Guardrails)

- **`LoopCD`:** Fixed-3-pass Inkling checkpoints lack per-pass readout supervision; `LoopCD` breaks drafter taps, slows decode `18–22%`, and drops accuracy.
- **`STRATA_SPEC_COUPLED=1`** (`-15%` to `-22%`) and **`STRATA_ADAPT_MID=0`** (`-3.6%`).
- **Reverted Phase 9 regressions:** `CONV_U=6` on `wo_ud`, target dense PDL, `Keys=64` SWA verify tile, SWA `L2::evict_first`, and BF16 prefill loop controllers.
- **NEVER apply `Evict::first` (`L1::no_allocate.L2::256B.L2::cache_hint`) to hot SWA / drafter KV rings (`InkDFlash2` `SWA-2048`, `DSpark`, verify `cp.async`):** Phase 5 A/B measured `-6.7%` to `-10.0%` short-context regression (`470 → 423 tok/s`) and `-2.6%` math (`711 → 692`). Reserve `Evict::first` strictly for cold global sweeps exceeding L2 (`> 96 MiB`).
- **Never prune MoE experts (`128 → 96`) on drafter-paired checkpoints or run coding agents at `temp=0`:** Pruning breaks `DFlash 2` alignment (`-13.3%`, `729.6 → 632.5 tok/s`), and greedy `temp=0` loops on coding agents.

---

## Dec 11–16 Phases 13–17 & Audit Wave 4 Upgrades (`e6023ac` / `195af3b6c065`, `547` Kernels, `LOCAL:0, STACK:0`)
- **Phases 13–16:** Warp-parallel `k_ink_attn_res_mix` (`Infernix af86116b9`), explicit `asm volatile("cvta.to.shared.u64 ...")` before `cp.async...L2::cache_hint` (`G16-02`), and 0-ULP `ink_runner.cuh` write gating.
- **Wave 4 (`W4-01`–`W4-04`) Huge Multi-Turn KV Reuse Fix:** Fixed all 4 DFlash2 speculative commit paths failing to advance `df2_ring_end_` (`W4-03` — restoring Turn-2 KV reuse from **`0` → `1,029/1,029` tokens**!), disarmed `hold_budget` cleanly (`W4-01`, `fin=stop`), wired `--cpu-threads`, and reclaimed idle Vision VRAM under KV pressure (`W4-04`).
- **Phase 17 Track 3 (`e6023ac`):** Ported exact FMA RoPE (`wavecut b665e8700`, eliminating up to `0.03 rad` phase drift at 1M) + `STRATA_INK_MIX_DECODE` + single-stream B=1 fast path + wider prefill attn scratch + hoisted DFlash2 selector projection — lifting `#1` warm budgeted math **`573.9 → 619.9 tok/s` (`+8.0%`)** with `596.9 tok/s` coding and **`1,029/1,029` Turn-2 KV reuse (`OK=True`)**.


---

## Dec 22 Phase 19 Serve & Reasoning-Budget Fixes (`c82723c`)
- **Strata PR `#10163` (`inkling_dialect.patch`):** Closes `think_end`/`text_end` cleanly on non-whitespace and recovers special channel tool-call openers (`<|content_invoke_tool_json|>`, `<|content_invoke_tool_text|>`, `<|content_xml|>`) even when the model omits intermediate message boundaries, while keeping literal non-special text safe (`8/8` test cases verified).
- **Strata PR `#10691` (`server.patch`):** Encodes `inkling_dialect.END_MSG` (`<|end_message|>`) instead of `</think>` for Inkling's `HOLD_KEY` reasoning budget cutoff (paired with `ink_serve.h`'s `hold_budget = 0` disarm on `hold_token_id`), preventing drafting engines from overshooting reasoning budgets (`101/101` `serve_patches` hunks verified).

---

## Dec 22–23 Phase 21 Wave 7: Full `Strata v0.2.40` RTX 5090 `sm_120a` Upgrade (`ba56d38`, `ced2c682f1c1`, `659` Kernels `LOCAL:0`)

Upgraded `strata-inkling.exe` from `0.1.67` to **`Niko1221/Strata v0.2.40` (`0.1.92`)**, unlocking the complete RTX 5090 `sm_120a` engine stack (`ink_rtx5090_kernels.cuh`, `ink_rtx5090_fp8.cuh`, `ink_moe_fp4_sm120.cu` `Bk128`/`Tr128`, `ink_5090_draft_policy.cuh`, CUDA-graphed DFlash-2, PDL `924/936` edges, zero-copy CUDA VMM KV grow, DXGI VRAM guard, and multi-turn `ink_pic_reuse.h`) alongside Win11 EcoQoS opt-out and a high-priority primary CUDA stream.

- **Strict Untouched Weights:** Pinned `STRATA_INK_SM120_MX8_TO_SF4=0` in `#1` so all 512 MX8 experts in layers 20–23 stay 100% untouched (zero weight downgrade).
- **Exact Parity & Zero Spills:** `659` CUDA kernels `LOCAL:0`; `--spec-check` confirmed **`64/64` greedy tokens bit-identical** (`7366dade1c12409f`) to Wave 5 while cutting speculative steps `49 → 21` (**`2.33×`** spec efficiency).
- **Verified RTX 5090 A/B (`--kv fp8`, 256K, DFlash2, exact MX8):**
  - Model load (`trunk + 3,072 experts`): `4.93s → 3.42s` (**`-30.6%`**)
  - `pp=256` decode: `502.9 → 586.7 tok/s` (**`+16.7%`**)
  - `pp=4K` prefill / decode: `12,809 → 15,184` (**`+18.5%`**) / **`303.2 → 599.4 tok/s` (`+97.7%`)**
  - `pp=64K` prefill / decode: **`10,327 → 16,793` (`+62.6%`)** / **`136.5 → 392.5 tok/s` (`+187.5%`)**
  - `pp=128K` prefill / decode: **`8,378 → 13,827` (`+65.1%`)** / **`204.7 → 345.1 tok/s` (`+68.6%`)**

---

## Dec 23–24 Phase 22 Waves 8B–10B (`3424f11`, `868f293147f8`, `643` Kernels `LOCAL:0`)

Hardened live profile **`#1` Inkling-2-Mini 256K (`strata-inkling.exe`, SHA-256 `868f293147f8`, `643 / 643` CUDA kernels `LOCAL:0`)** across Waves 8B, 9B, and 10B:
- **Wave 8B (`b52af08e7` / `#11087` + `#11211` + `#11177`):** Added `cudaSetDevice`, `cudaDeviceSynchronize()`, and `drop_all_graphs()` before `kv_vmm_map_all()` (plus post-map sync) in `ink_runner.cuh` to eliminate Win11 WDDM VMM+CUDA Graph freezes; added `#11211` early lookup retry (`16` rounds vs `300`) + cheaper-retry repricing in `draft_policy.{hpp,cpp}`; rejected non-finite `NaN`/`Infinity` float coercion (`#11177`).
- **Wave 9B (`#11052`):** Rebased compiled literal-tag regex plan cache (`_TagsPlan` / `_build_tags_plan`) into `serve_patches/frontend.patch`.
- **Wave 10B (`#11220` + `#11216`, `128/128` `serve_patches` hunks verified):** Added `_element_closes()` + `param_end()` XML `<parameter>` protection (`#11220`) and pre-closed `</think>` answer-mode detection (`#11216`).
- **Verified Live `#1` Results:** Retains `599.4 t/s` 4K / `392.5 t/s` 64K (`pp64K 16.8K`, untouched MX8), with live 256-tok code rising **`278.6 → 301.2 t/s` (W8B, `+8.1%`) / `296.1` (W9B) / `284.1` (W10B)**, `14.9–15.3s` server ready, smoke `17*23 → 391` PASS.

---

## Dec 24 Phase 23: Wave 11C Strata `v0.2.42+` Serve Patches (`2bc4e12`, `868f293147f8`, `659` Kernels `LOCAL:0`)

- **Wave 11C `serve_patches` (`178/178` hunks verified clean across 8 patch files + `111/111 + 6/6 + 3/3` tests PASS):**
  - `#11391` (`watch_lock` disconnect synchronization), `#11314 + #11459` (prefix-safe reasoning scope), `#11177 + 8f301fa62` (deep `strict_json` validation + `charset=utf-8`), and `#11049` (`STRATA_ORJSON=1` fast JSON serialization).
- **Verified Live `#1` Results:** `15s` live boot, live 256-tok code **`301.6–311.7 t/s`** (`+3.5–9.7%` vs W10), `4K dec 599.4 / 64K dec 392.5`, smoke `17*23 → 391` PASS.

---

## Dec 29–30 Phase 24: Wave 14C Strata `v0.2.46+` P0 `spec_cap` & `193/193` `serve_patches` (`14c941c`, `c555446a18f2`, `660` Kernels `LOCAL:0`)

- **P0 `#12294` `ink_serve.h` Hold-Budget `spec_cap` Clamp:** Clamps speculative draft window to remaining `hold_budget` so greedy and sampled requests with reasoning budgets never overshoot (verified live with `hold=64` clamped cleanly @ `345.0` greedy / `181.7` sampled tok/s). Confirmed `#12183` already fixed.
- **`10/10` `serve_patches` (`193/193` Hunks Clean):** Rebased `#12013` (lazy history tools + `_MarkPlan` + `PromptEncoder`), `PolyStrata 8377f6320` `_CHUNK_CACHE` + `50423e62b` `mrab-regex` concurrent gating, and `Niko1221 7d69cd00e` Win11 70% CPU Vision worker cap.
- **Verified Live `#1` Results (`--seed 42`, `660/660` kernels `LOCAL:0`):** **`12s` cold boot**, live **`441.2` short (`+15.0%` vs W13 `383.5`) / `390.5` greedy code (`+18.3%` vs `330.0`) / `369.9` JSON (`+15.2%` vs `321.2`) / `217.4` sampled code / `170.2` sampled prose (`+2.8%`)**, `4K bench 599.4 / 64K 392.5`, smoke `391` PASS.
