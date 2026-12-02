# Q35 / Q36 Dense — Coding-Agent Porting Brief

```text
Optimize a 64-layer dense Qwen3.8-27B (48 GDN + 16 GQA-6 full attn + blk.64 MTP-4) CUDA backend
for single RTX 5090 (32 GiB GDDR7, sm_120a, Windows 11 WDDM, CUDA 13.5) at 256K context:

1. All-VRAM 256K fit & WDDM protection:
   - Place token_embd.weight (1.04 GiB) in cudaHostAllocMapped pinned RAM.
   - Support opt-in load-time BF16->Q8_0 lm_head quantization (STRATA_Q36_HEAD_Q8=1, -734 MiB).
   - Query physical free VRAM via NVML (by PCI bus ID) rather than virtualized cudaMemGetInfo;
     enforce an 800-1450 MiB physical WDDM floor and auto-interleave overflow layers across the
     64-layer trunk via 2x double-buffered async PCIe 5.0 DMA inside the CUDA graph.
   - Release host mmap after dense upload (m.file.reset()).
2. Multi-row FP4 attention & prompt speedups:
   - Pre-FWHT query heads once (k_fwht_rows) and score RT=4 verify rows (24 Q heads) per
     (chunk, kvh) CTA from one reused 24 KiB shared buffer (k_attn_part4_gqa6_rows, LOCAL:0).
   - Route 9..64-token follow-up KV_Q4 turns at p0 >= 4096 into split-K k_attn_part4_gqa6_rows
     across all 170 SMs (killswitch STRATA_Q36_NO_PROMPT_SPLITK=1).
   - Add {4K, 32K, 256K} n_chunk verify graph buckets.
   - Fuse same-input sibling projections into a single kernel launch (TensorFold PR #4664):
     apply_pair(qkv, zg) on GDN layers and apply_triple(wq, wk, wv) on GQA layers via Q8RowSegs /
     k_q8_rows_multi (416 launches/step saved on 64 layers; killswitch STRATA_Q36_NO_FUSE_PROJ=1).
3. Sampled MTP-4 efficiency:
   - Replace full-vocab 4.97 MB FP32 logit D2H with 2-stage GPU k_topk64_stage1/2 (2.56 KB D2H)
     preserving exact CPU RNG + residual rejection.
   - Support --draft-vocab 98304 BPE shortlist on both BF16 and Q8_0 heads.
   - In forward_mtp / mtp_rows, return immediately after k_attn_prep* when draft==false
     (kv_only=true, 3.9x faster MTP prompt pass, killswitch STRATA_Q36_NO_MTP_KV_ONLY=1).
4. Verification & Guardrails:
   - Verify cuobjdump LOCAL:0; do NOT add SMEM tiling to k_gemv_bf16_multi, 1-buffer DMA + mtp=6,
     side-stream L2 prefetch, or IEEE e2m1x2 unpack on Hadamard signed-INT4 KV_Q4.
```
