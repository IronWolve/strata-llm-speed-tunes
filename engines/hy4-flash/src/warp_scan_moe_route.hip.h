// Extracted excerpt: 16-Warp __shfl_up_sync MoE Route Prefix Scan (TensorFold cbbdae648 / #5912)
// Source path: engine/src/hy4flash/run/skmoe.hip.h (Phase 4 port, 512-thread k_moe_route)
// Hardware scope: Works on ALL CUDA GPUs (512-expert / 384-expert MoE routing inside CUDA Graphs)
// Effect: Replaces both 9-step Hillis-Steele shared-memory scans with 16-warp __shfl_up_sync
//         scans, cutting block-wide __syncthreads() barriers from 41 -> 9 per layer (bit-exact,
//         LOCAL:0), lifting Hy4-Flash #28 to a new 75.3 tok/s peak (233 ms TTFT, 0 SSD spill).

// Inside 512-thread k_moe_route (t = threadIdx.x, cv = c[t], f = cv > 0):
__shared__ int sw0[16], sw1[16], sw2[16], sw3[16];
const int warp = t >> 5, lane = t & 31;

// Pass 1: 2-channel inclusive prefix sum over (expert_count, active_flag) -> 2 barriers vs 18
int scv = cv, sfv = f;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xFFFFFFFFu, scv, d);
    const int b = __shfl_up_sync(0xFFFFFFFFu, sfv, d);
    if (lane >= d) { scv += a; sfv += b; }
}
if (lane == 31) { sw0[warp] = scv; sw1[warp] = sfv; }
__syncthreads();
if (warp == 0 && lane < 16) {
    int a0 = sw0[lane], a1 = sw1[lane];
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
        const int n0 = __shfl_up_sync(0xFFFFu, a0, d);
        const int n1 = __shfl_up_sync(0xFFFFu, a1, d);
        if (lane >= d) { a0 += n0; a1 += n1; }
    }
    sw0[lane] = a0; sw1[lane] = a1;
}
__syncthreads();
const int incl  = (warp > 0 ? sw0[warp - 1] : 0) + scv;
const int inclf = (warp > 0 ? sw1[warp - 1] : 0) + sfv;

// Pass 2: 4-channel inclusive prefix sum over compact worklist buckets (wl16, wl32, wl64, wl128)
int p0 = b16, p1 = b32, p2 = b64, p3 = b128;
#pragma unroll
for (int d = 1; d < 32; d <<= 1) {
    const int n0 = __shfl_up_sync(0xFFFFFFFFu, p0, d);
    const int n1 = __shfl_up_sync(0xFFFFFFFFu, p1, d);
    const int n2 = __shfl_up_sync(0xFFFFFFFFu, p2, d);
    const int n3 = __shfl_up_sync(0xFFFFFFFFu, p3, d);
    if (lane >= d) { p0 += n0; p1 += n1; p2 += n2; p3 += n3; }
}
if (lane == 31) { sw0[warp] = p0; sw1[warp] = p1; sw2[warp] = p2; sw3[warp] = p3; }
__syncthreads();
if (warp == 0 && lane < 16) {
    int a0 = sw0[lane], a1 = sw1[lane], a2 = sw2[lane], a3 = sw3[lane];
#pragma unroll
    for (int d = 1; d < 16; d <<= 1) {
        const int n0 = __shfl_up_sync(0xFFFFu, a0, d);
        const int n1 = __shfl_up_sync(0xFFFFu, a1, d);
        const int n2 = __shfl_up_sync(0xFFFFu, a2, d);
        const int n3 = __shfl_up_sync(0xFFFFu, a3, d);
        if (lane >= d) { a0 += n0; a1 += n1; a2 += n2; a3 += n3; }
    }
    sw0[lane] = a0; sw1[lane] = a1; sw2[lane] = a2; sw3[lane] = a3;
}
__syncthreads();
const int i0 = (warp > 0 ? sw0[warp - 1] : 0) + p0;
const int i1 = (warp > 0 ? sw1[warp - 1] : 0) + p1;
const int i2 = (warp > 0 ? sw2[warp - 1] : 0) + p2;
const int i3 = (warp > 0 ? sw3[warp - 1] : 0) + p3;
