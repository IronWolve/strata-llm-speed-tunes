// Extracted kernel: Multi-row GQA-6 FP4 verify attention (V13) + pre-FWHT query helper
// Source path: engine/src/qwen35/q36_engine.cu (against Strata v0.2.21 base d46f5f268)
// Resource usage (sm_120a, CUDA 13.5): REG:71, STACK:0, LOCAL:0
// Effect: Decodes each 256-cell Hadamard-rotated signed-INT4 K/V chunk once across up to
//         RT=4 MTP verify rows (24 query heads) via a single reused 24 KiB shared buffer,
//         cutting GDDR7 KV traffic 3x-4x on long-context verify windows (76.9 tok/s @ 82.2K)
//         and 5x-12x on 9..64-token follow-up turns (TF2).

__global__ void __launch_bounds__(256) k_fwht_rows(float* q, int n_rows) {
    constexpr int HD = 256;
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    __shared__ float qs[HD];
    const int j = threadIdx.x;
    qs[j] = q[(size_t) r * HD + j];
    __syncthreads();
    fwht256_row(qs);
    q[(size_t) r * HD + j] = qs[j];
}

__global__ void __launch_bounds__(256, 2) k_attn_part4_gqa6_rows(
    const float* q, const int8_t* kc, const int8_t* vc, const __half* ksc, const __half* vsc,
    const int32_t* pos0, int t0, int nt, int ctx, float scale, int n_chunk,
    float* pacc, float* pm, float* pl) {
    constexpr int HD = 256, H = 24, HKV = 4, G = 6, RT = 4, NR = RT * G;
    __shared__ float buf[NR][HD];
    __shared__ float sh[kThreads];
    const int c = blockIdx.x, yg = blockIdx.y;
    const int r0 = (yg / HKV) * RT, kvh = yg % HKV;
    const int rt = min(RT, nt - r0);
    if (rt <= 0) return;
    const int base_pos = *pos0 + t0 + r0;
    const int npos_max = base_pos + rt;
    const int p0 = c * kChunkCells;
    if (p0 >= npos_max) return;

    const int j = threadIdx.x;
    const int nr = rt * G;
    for (int r = 0; r < rt; ++r) {
        const float* qr = q + ((size_t) (t0 + r0 + r) * H + kvh * G) * HD;
        #pragma unroll
        for (int g = 0; g < G; ++g) buf[r * G + g][j] = qr[g * HD + j];
    }
    __syncthreads();

    const int p = p0 + j;
    float s[NR];
    #pragma unroll
    for (int u = 0; u < NR; ++u) s[u] = -INFINITY;
    if (p < npos_max) {
        const int8_t* kp = kc + ((size_t) kvh * ctx + p) * (HD / 2);
        const __half* ksp = ksc + ((size_t) kvh * ctx + p) * (HD / 32);
        float a[NR] = {};
        for (int b = 0; b < HD / 32; ++b) {
            const float bs = __half2float(ksp[b]);
            const int8_t* pk = kp + b * 16;
            for (int t2 = 0; t2 < 16; ++t2) {
                const int by = (int) (unsigned char) pk[t2];
                int lo = by & 0xF, hi = (by >> 4) & 0xF;
                if (lo > 7) lo -= 16;
                if (hi > 7) hi -= 16;
                const int i0 = b * 32 + t2 * 2;
                const float flo = (float) lo, fhi = (float) hi;
                #pragma unroll
                for (int u = 0; u < NR; ++u) {
                    if (u < nr) a[u] += (buf[u][i0] * flo + buf[u][i0 + 1] * fhi) * bs;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < RT; ++r) {
            if (r < rt && p < base_pos + r + 1) {
                #pragma unroll
                for (int g = 0; g < G; ++g) s[r * G + g] = a[r * G + g] * scale;
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < NR; ++u) {
        if (u < nr) buf[u][j] = s[u];
    }

    for (int r = 0; r < rt; ++r) {
        const int npos_r = base_pos + r + 1;
        const bool row_live = p0 < npos_r;
        for (int g = 0; g < G; ++g) {
            const int u = r * G + g;
            const int row = (r0 + r) * H + kvh * G + g;
            const size_t o = (size_t) row * n_chunk + c;
            if (!row_live) {
                buf[u][j] = 0.f;
                if (j == 0) { pm[o] = -INFINITY; pl[o] = 0.f; }
                continue;
            }
            const float su = buf[u][j];
            const float m = block_max(su, sh);
            const float e = (p < npos_r) ? expf(su - m) : 0.f;
            buf[u][j] = e;
            const float l = block_sum(e, sh);
            if (j == 0) { pm[o] = m; pl[o] = l; }
        }
    }

    const int n_max = min(kChunkCells, npos_max - p0);
    float acc[NR] = {};
    const int8_t* vp = vc + ((size_t) kvh * ctx + p0) * (HD / 2);
    const __half* vs = vsc + ((size_t) kvh * ctx + p0) * (HD / 32);
    for (int k = 0; k < n_max; ++k) {
        const int by = (int) (unsigned char) vp[(size_t) k * (HD / 2) + (j >> 1)];
        int nib = (by >> ((j & 1) * 4)) & 0xF;
        if (nib > 7) nib -= 16;
        const float vval = __half2float(vs[(size_t) k * (HD / 32) + (j >> 5)]) * (float) nib;
        #pragma unroll
        for (int u = 0; u < NR; ++u) {
            if (u < nr) acc[u] += buf[u][k] * vval;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int u = 0; u < NR; ++u) {
        if (u < nr) buf[u][j] = acc[u];
    }
    __syncthreads();
    for (int r = 0; r < rt; ++r) {
        if (p0 >= base_pos + r + 1) continue;
        for (int g = 0; g < G; ++g) {
            const int u = r * G + g;
            fwht256_row(buf[u]);
            const int row = (r0 + r) * H + kvh * G + g;
            const size_t o = (size_t) row * n_chunk + c;
            pacc[o * HD + j] = buf[u][j];
        }
    }
}
