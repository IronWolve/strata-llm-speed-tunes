# Q35 / Q36 Dense — Build & Runtime How-To

## 1. Build Flags

Built in the same `strata.exe` binary as QFN (`cmake -S <STRATA_DIR>/engine ... -DCMAKE_CUDA_ARCHITECTURES=120a-real -DSTRATA_NATIVE_HOST_AVX2=ON`).

---

## 2. Optimal Launch Flags & Env Vars (Single RTX 5090, 32 GiB)

| Variable / Flag | Recommended Value | Purpose |
| :--- | :---: | :--- |
| `--kv fp4` | `fp4` (`nvfp4`) | 4× KV compression so 64L 27B `Q6_K` + 256K fits 100% in 32 GiB VRAM |
| `--mtp 4 --draft-vocab 98304` | `4` / `98304` | Embedded `blk.64` MTP-4 with English/code BPE shortlist (`-60.4%` draft head BW) |
| `STRATA_Q36_MTP_SAMPLED` | `1` | Lossless sampled MTP-4 verification (`temp > 0`) with `2.56 KB` GPU Top-64 D2H |
| `STRATA_Q36_HEAD_Q8` | `1` | Load-time `BF16 -> Q8_0` `lm_head` (`-734 MiB` VRAM, `+9.4%` on `#20`, `+22%` on `#23`) |
| `STRATA_MMVQ_IL_WIDE` | `1` | Blackwell wide interleaved DP4A `Q6_K`/`UD-Q6_K_XL` MMVQ decode |
| `--dense-ram-mode dma` | `dma` | Interleaved `2x` double-buffered async PCIe 5.0 DMA when offloading layers (`2.35×–2.68×` vs `uva`) |
| `STRATA_Q36_WDDM_RESERVE_MIB` | `800` (text) / `1450` (vision) | NVML physical free VRAM floor to prevent Windows 11 WDDM `8 tok/s` paging cliff |
| `STRATA_Q36_NO_PROMPT_SPLITK` | `0` (active) | Set `1` to disable `TF2` (`9..64`-tok split-K `KV_Q4` follow-up attention) |
| `STRATA_Q36_NO_MTP_KV_ONLY` | `0` (active) | Set `1` to disable `TF3` (`3.9×` faster KV-only MTP prompt pass) |
