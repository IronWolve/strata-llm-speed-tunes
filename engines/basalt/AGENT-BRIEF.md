# Basalt `v0.6.2+` (`Qwen3.8-27B QUASAR`, `Inkling Unbound v3.1 / Cyber v2` & `DeepSeek-V4.1-Flash`) — Coding-Agent Porting Brief

```text
Optimize Basalt v0.6.2+ (-DBASALT_MODELS="deepseek41;inkling2;qwen35") on Windows 11 + RTX 5090 (32 GiB)
+ 9950X3D (64 GiB DDR5) across Qwen3.8-27B QUASAR NVFP4 (16.0 GiB + 256K INT8 KV + DFlash2),
Inkling-2-Mini Unbound v3.1 DF2 (16.57 GiB NVFP4 + data/draft-vocab/inkling2-dflash2.txt + spec=12),
Inkling-2-Mini Cyber v2 (16.48 GiB NVFP4, 256K FP8 & 1M Hybrid FP8/NVFP4 KV), and
DeepSeek-V4.1-Flash-1017 (Uncensored UD-IQ2_XXS & 242.1 GiB UD-IQ1_M .basalt):

1. CRITICAL Windows 11 MemAvailable & Standby reclaim fix (B1, +60-82% decode, 0 Turn-2 aborts):
   - In src/platform/memory.cpp, add win_reclaimable_file_cache() calling
     NtQuerySystemInformation(21 /*SystemFileCacheInformation*/) via ntdll.dll and returning
     max(0, current_size - 512 MiB); add it to os_available_memory() (clamped to total RAM).
   - Replace VirtualUnlock in reclaim_view_now() with
     SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1, 0) so scattered
     clean pages in a sparse 242 GiB MapViewOfFile view return to Standby without touching
     VirtualLock or CUDA Host-VMM pinned expert tiers.
   - Register ExpertTier::file_ with ram_guard_reclaim_view() in src/core/expert_tier.cpp.
2. CRITICAL v0.6.2 InklingModel::take_room free-VRAM fast path (+51.0% solo 1M prefill):
   - In src/models/inkling2/model.cpp InklingModel::take_room(), check cudaMemGetInfo(&room0, ...)
     first and return early when room0 >= keep + bytes so wide prompt chunks do NOT unconditionally
     demote 1,136 MiB (266 experts) from VRAM when 14+ GiB VRAM is free.
3. Continuation-consensus Suffix-3 drafting (TF5):
   - In src/spec/suffix_drafter.cpp propose(), rank candidates by match-length band
     (>=32, >=16, >=8, <8) + next-token consensus votes across WAYS slots, and return 0
     (defer to DSpark) when best_len < 5 && band_cands >= 3 && best_votes * 2 < band_cands.
4. Required Windows + sm_120a PRs on Basalt v0.6.2 (68f775b3):
   - Win32 overlapped pread + TLS event (#711), SetThreadGroupAffinity L3-ordered pinning (#584),
     NVML MemV2 excluding WDDM reserved VRAM (#822), all-VRAM kResidentRow=0.14 prior with safe
     off_card_expert_share()=1.0 default (#929), register-cached prompt router kXregTok=4 (#970),
     ExpertTier RAM-guard view + WDDM stream flushes (#1040), raw image SHA-256 vision cache
     before PIL normalize + compress_level=1 (#1082), MSVC AVX-512 NVFP4 __mmask64 (#1125),
     single-pass mhc_plain (#1146), and inkling2 SWA visit_row_bytes(true) NVFP4 KV fix (#1175).
5. Dec 5 Wave 1-3 + qwen35 / Unbound v3.1 Upgrades (de5ea33):
   - Compile with -DBASALT_MODELS="deepseek41;inkling2;qwen35" (verify LOCAL:0) and copy
     data/draft-vocab/inkling2-dflash2.txt alongside runtime binary for #7 Unbound v3.1 DF2 (spec=12).
   - Fix Windows --pool-affinity auto no-op via SetThreadGroupAffinity (27dc0beb, cpu.cpp), unconditional
     nvml_free on paged WDDM drivers (#1469), 20x cuMemSetAccess retry (pin-vmmretry), DS41 kv_valid_/slot-0
     restore (51303567), inkling2 routed_ids_ spill-slot bug (a72a49ec) & grid.y=65535 1M split (3a47ccc3),
     shared CUDA runtime (d3a06b4c), -1.25 GiB DS41 scratch aliasing (fc16f1da), direct RAM-tier NVMe reads
     (#1356), 1-GPU inter-layer pump (6da1a103), lock-free/spin PLE (cce2964d), lossless drawn_drafts DSpark
     (#1432), 2.09x SM120a TC indexer (#1455), ik_llama #3102 MMQ, FreeToken #967 single-read hc_mixes + PDL,
     and wavecut redux.sync router.
6. Guardrails:
   - Compile with -DBASALT_NATIVE_HOST_AVX2=ON -DCMAKE_CUDA_ARCHITECTURES=120-real (verify LOCAL:0).
   - NEVER leave v0.6.2 default batch_slots=64 (inkling2) or batch_slots=8 (deepseek41) uncapped
     on 32 GiB GPUs: pass --max-running 2 for Inkling Cyber v2 (-46 s startup, -1.33 GiB VRAM)
     and --max-running 1 for DS41 (+1,415 MiB VRAM, +40.1% coding decode 20.7 -> 29.0 tok/s).
   - NEVER default off_card_expert_share() to 0.0 (must stay 1.0 so spilled MoE keeps cost model).
   - Keep --draft-experts <= 32 on 32 GiB VRAM; skip batch ExpertTier promote (c-d5001e12, -4%).
```
