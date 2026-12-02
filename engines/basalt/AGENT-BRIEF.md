# Basalt (`DeepSeek-V4.1-Flash`) — Coding-Agent Porting Brief

```text
Optimize Basalt (DeepSeek-V4.1-Flash-1017 242.1 GiB UD-IQ1_M .basalt, 40x384 MoE + 2L IOCP Engram
+ embedded DSpark + dynamic BF16 ViT) on Windows 11 + RTX 5090 (32 GiB) + 9950X3D (64 GiB DDR5):

1. CRITICAL Windows 11 MemAvailable & Standby reclaim fix (B1, +60-82% decode, 0 Turn-2 aborts):
   - In src/platform/memory.cpp, add win_reclaimable_file_cache() calling
     NtQuerySystemInformation(21 /*SystemFileCacheInformation*/) via ntdll.dll and returning
     max(0, current_size - 512 MiB); add it to os_available_memory() (clamped to total RAM).
   - Replace VirtualUnlock in reclaim_view_now() with
     SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1, 0) so scattered
     clean pages in a sparse 242 GiB MapViewOfFile view return to Standby without touching
     VirtualLock or CUDA Host-VMM pinned expert tiers.
   - Register ExpertTier::file_ with ram_guard_reclaim_view() in src/core/expert_tier.cpp.
2. Continuation-consensus Suffix-3 drafting (TF5):
   - In src/spec/suffix_drafter.cpp propose(), rank candidates by match-length band
     (>=32, >=16, >=8, <8) + next-token consensus votes across WAYS slots, and return 0
     (defer to DSpark) when best_len < 5 && band_cands >= 3 && best_votes * 2 < band_cands.
3. Required Windows + sm_120a PRs & commits on v0.6.0:
   - Win32 overlapped pread + thread_local event (#711), SetThreadGroupAffinity L3-ordered
     pinning (#584), NVML MemV2 excluding WDDM reserved VRAM (#822 + c-36557d30), WDDM pin quota
     (#797), closed-loop ExpertTier + admit_margin=2 (#937), --suffix-draft 3 (#971), zero-copy
     MMQ prefill (#970), SetConsoleCtrlHandler (#c-3bade338), ckd_finish() in ~Runtime(), and
     open_file_utf8 + GGUF 64-bit wraparound safety guards (c-ce7c648a).
4. Guardrails:
   - Compile with -DBASALT_NATIVE_HOST_AVX2=ON -DCMAKE_CUDA_ARCHITECTURES=120-real (verify LOCAL:0).
   - Keep --draft-experts <= 32 on 32 GiB VRAM; skip batch ExpertTier promote (c-d5001e12, -4%).
```
