// Extracted optimization: Zero-Patch DFlash2 CUDA Graphs + Device Sliding-Window `row_base(r)`
// Source paths:
//   - basalt-repo/src/kernels/cuda/gqa_attn.cu (row_base helper for pos_dev sliding windows)
//   - basalt-repo/src/models/qwen4exp/decode/dflash2.cpp (per-session zero-patch graph capture)
// Effect (RTX 5090 Win11 WDDM, isolated BASALT_DF2_GRAPH=1 vs 0, bit-exact accept % & draft len):
//   - #22 Qwen4 256K INT8  : struct 1,080.5 -> 1,228.2 (+13.7%), conv +14.7%, prose +10.8%
//   - #24 Qwen4 1M nvfp4_rk: struct 1,079.3 -> 1,209.9 (+12.1%), conv +11.6%, prose +13.7%
//   - #23 Qwen4 Loop T=3   : struct   656.4 ->   691.4 (+5.3%),  conv  +5.8%, prose +12.3%
//   - Parity: 100.0% exact char match past window=1024 (prompt_tokens=3,204).
// Killswitch: BASALT_DF2_GRAPH=0

// --- Part 1: gqa_attn.cu ---
// Previously, host setup set `r.base = 0` whenever `g.pos_dev != nullptr`, breaking sliding windows
// as soon as `pos0 >= window`. Computing `row_base(r)` on-device keeps captured graphs 100% invariant
// across all positions without patching kernel arguments:
__device__ __forceinline__ int row_base(const Range& r) {
    return (r.pos_dev && r.window > 0) ? (int) (max(r.min_pos, row_pos0(r) - r.window + 1) / CHUNK) : r.base;
}
// Replace the 4 device reads of `r.base` in `decode_merge_kernel` and `decode_mma_kernel` with `row_base(r)`.

// --- Part 2: dflash2.cpp ---
// 1. Keep `ctx_send(&anchor, 1, s, err)` and `h_meta_` host population OUTSIDE the graph.
// 2. Warm all kernels on the first eager call (`draft_warmed_`), then capture the entire ~65-kernel
//    `draft_body(sess, 0, s, /*dev_pos=*/true)` (including H2D `h_meta_ -> tok_`, `attn_qk_prepare`
//    with `cell0_dev=pos3`, `gqa_window_attn_segs` with `gs.pos_dev=pos3`, head top-k, selector, and
//    D2H `ids_/conf_ -> h_ids_/h_conf_`) into `draft_graphs_[sess]` once via `cudaStreamBeginCapture`,
//    `cudaGraphInstantiate`, and `cudaGraphUpload`.
// 3. Likewise capture solo `commit(lane=0, sess, row0=0, n<=16)` into `commit_graphs_[sess][n]`
//    using `cell0_dev=ln.pos3` after the ring-buffered `ln.pos3` H2D copy.
// 4. Destroy cached graphs in `~Dflash2Drafter()` and invalidate on `bind()`.
