// Extracted kernel: 1-Warp Barrier-Free, Atomic-Free MoE Binning (TensorFold cbbdae648 / #5912)
// Source path: engine/src/inkling2/cuda/ink_moe_cuda.cuh (Phase 4 port, sm_70+ CUDA)
// Hardware scope: Works on ALL NVIDIA GPUs sm_70+ (Volta, Turing, Ampere, Ada, Hopper, Blackwell)
// Effect: Replaces 14-barrier Hillis-Steele shared-mem scans + atomicAdd with a single 32-thread
//         warp using __match_any_sync + 5-step __shfl_up_sync (0 __syncthreads(), 0 atomics,
//         1 pass over topk_idx for M <= 16). Lifted Inkling #1 to 711.1 tok/s math (+6.7%),
//         477.9 tok/s C++20 coding (+6.9%), and 13,808 tok/s cold 11.5K prefill (+8.3%).

__global__ void __launch_bounds__(32) k_ink_moe_bin_warp(
    const InkExpertDev* __restrict__ ex,
    const int32_t* __restrict__ topk_idx,
    int M,
    int tile_rows,
    InkMoeTables tb) {
    __shared__ int s_cnt[128], s_off[128];
    const int lane = threadIdx.x;
    const int P = M * kInkTopK;

#pragma unroll
    for (int k = 0; k < 4; ++k) s_cnt[lane + k * 32] = 0;
    __syncwarp();

    int e_reg[4] = {-1, -1, -1, -1};
    int loc_reg[4] = {0, 0, 0, 0};
    const int n_chunks = (P + 31) >> 5;
    for (int c = 0; c < n_chunks; ++c) {
        const int idx = c * 32 + lane;
        int e = -1;
        if (idx < P) {
            const int cand = topk_idx[idx];
            if (ex[cand].tier <= 1) e = cand;
        }
        e_reg[c] = e;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        const unsigned mask = __match_any_sync(0xFFFFFFFFu, e);
        if (e >= 0) {
            const int leader = __ffs(mask) - 1;
            const int rank   = __popc(mask & ((1u << lane) - 1u));
            const int total  = __popc(mask);
            int prev = (lane == leader) ? s_cnt[e] : 0;
            prev = __shfl_sync(mask, prev, leader);
            loc_reg[c] = prev + rank;
            if (lane == leader) s_cnt[e] = prev + total;
        }
#else
        if (e >= 0) loc_reg[c] = atomicAdd(&s_cnt[e], 1);
#endif
        __syncwarp();
    }

    const int e0 = lane * 4;
    int cv[4], act[4], nt[4];
    int sum_c = 0, sum_a = 0, sum_t = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = s_cnt[e0 + k];
        const int a = c > 0 ? 1 : 0;
        const int t = (c + tile_rows - 1) / tile_rows;
        cv[k] = c; act[k] = a; nt[k] = t;
        sum_c += c; sum_a += a; sum_t += t;
    }

    int sc = sum_c, sa = sum_a, st = sum_t;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int nc  = __shfl_up_sync(0xFFFFFFFFu, sc, d);
        const int na  = __shfl_up_sync(0xFFFFFFFFu, sa, d);
        const int nti = __shfl_up_sync(0xFFFFFFFFu, st, d);
        if (lane >= d) { sc += nc; sa += na; st += nti; }
    }

    int off_c = sc - sum_c, off_a = sa - sum_a, off_t = st - sum_t;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int e = e0 + k;
        tb.cnt[e] = cv[k];
        tb.off[e] = off_c;
        s_off[e] = off_c;
        if (act[k]) tb.active[off_a] = e;
        for (int ti = 0; ti < nt[k]; ++ti)
            tb.tiles[off_t + ti] = make_int2(e, off_c + ti * tile_rows);
        off_c += cv[k]; off_a += act[k]; off_t += nt[k];
    }
    if (lane == 31) {
        tb.off[128] = sc;
        *tb.nact = sa;
        *tb.n_tiles = st;
    }
    __syncwarp();
    for (int c = 0; c < n_chunks; ++c) {
        const int idx = c * 32 + lane;
        if (idx < P && e_reg[c] >= 0) {
            tb.pairs[s_off[e_reg[c]] + loc_reg[c]] = idx;
        }
    }
}
