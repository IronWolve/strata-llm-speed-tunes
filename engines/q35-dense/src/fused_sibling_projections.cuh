// Extracted kernel: Fused Multi-Segment Same-Input Projections (TensorFold PR #4664 generalized)
// Source path: engine/src/qwen35/q36_kernels.cuh (Phase 4 port)
// Hardware scope: Works on ALL CUDA & HIP GPUs (generalizes to GDN qkv+z, Attention q+k+v,
//                 MLA q_a+kv_a, or shared gate+up sibling projections reading the same input x).
// Effect: Launches 2-3 sibling projections reading the same quantized activation `x` in one
//         multi-segment CTA grid, eliminating serial tiny-grid barriers and sharing `x` in L2
//         across all SMs (0 extra VRAM, bit-exact; killswitch STRATA_Q36_NO_FUSE_PROJ=1).

struct Q8RowSegs {
    const uint8_t* w[3];
    float* y[3];
    int n_out[3];
    int gx[3];      // cumulative CTA grid bounds per segment
    int n_segs;     // 2 (e.g. GDN qkv + zg) or 3 (e.g. Attention wq + wk + wv)
};

template <int NC, int NJ, bool PK>
__global__ void __launch_bounds__(256) k_q8_rows_multi(
    Q8RowSegs segs, const QB* __restrict__ x, int nb) {
    int s = 0;
    const int bx = (int) blockIdx.x;
    if (segs.n_segs > 1 && bx >= segs.gx[0]) s = (segs.n_segs > 2 && bx >= segs.gx[1]) ? 2 : 1;
    const int local_bx   = s == 0 ? bx : (bx - segs.gx[s - 1]);
    const int local_grid = s == 0 ? segs.gx[0] : (segs.gx[s] - segs.gx[s - 1]);
    const uint8_t* w     = segs.w[s];
    float* y             = segs.y[s];
    const int n_out      = segs.n_out[s];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int stride = local_grid * (blockDim.x >> 5);
    for (int row = local_bx * (blockDim.x >> 5) + warp; row < n_out; row += stride) {
        float res[NC];
        q8_row_dot<NC, NJ, PK>(w, nullptr, x, row, nb, lane, res);
        if (lane == 0)
#pragma unroll
            for (int c = 0; c < NC; ++c) y[(size_t) c * n_out + row] = res[c];
    }
}
