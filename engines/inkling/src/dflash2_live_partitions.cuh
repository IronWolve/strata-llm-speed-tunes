// Extracted excerpt: Live-partition short-context early exit for Inkling DFlash 2 attention (V09)
// Source path: engine/src/inkling2/cuda/ink_dflash2.cuh (against Strata v0.2.21 base d46f5f268)
// Effect: Eliminates 10.16 MiB of empty -INF/0.0f partial writes and 20.3 MiB of merge reads at
//         short anchors while keeping CUDA Graph grid shape 100% invariant via on-device *apos_ptr.

__device__ __forceinline__ int df2_attn_keys(int anchor_pos) {
    // Active SWA-2048 ring prefix + kBlock (=8) draft positions
    const int nctx = max(0, min(anchor_pos, kWindow - 1));
    return nctx + kBlock;
}

// Inside k_df2_attn_part_tc(...):
//   Grid = (kKVHeads, kMaxChunks=17), Block = 128
//   Out-of-range chunks return immediately without touching global partial buffers.
//   const int s = *apos_ptr;
//   const int nkeys = df2_attn_keys(s);
//   const int nctx = nkeys - kBlock;
//   const int lo = s - nctx;
//   const int k_begin = chunk * kAttnChunk;
//   if (k_begin >= nkeys) return;

__global__ void __launch_bounds__(128) k_df2_attn_merge_bf16(
    const float* __restrict__ part,
    const int32_t* __restrict__ apos_ptr,
    __nv_bfloat16* __restrict__ out_bf16) {  // [8, 4096]
    const int a = blockIdx.x;  // 0..255 = kvh * 32 + qi
    const int kvh = a >> 5, qi = a & 31, d = threadIdx.x;
    const int chunks = (df2_attn_keys(*apos_ptr) + kAttnChunk - 1) / kAttnChunk;
    float M = -INFINITY;
    for (int c = 0; c < chunks; ++c) {
        M = fmaxf(M, part[(((size_t)c * kKVHeads + kvh) * 32 + qi) * 130]);
    }
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const float* p = part + (((size_t)c * kKVHeads + kvh) * 32 + qi) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = qi >> 2, gq = qi & 3;
    const float val = (L > 0.0f) ? (o / L) : 0.0f;
    out_bf16[((size_t)row * kHeads + kvh * kGqa + gq) * kHeadDim + d] = __float2bfloat16_rn(val);
}
