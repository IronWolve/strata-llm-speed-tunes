// Extracted device helpers: Multi-Clip L2-MSE Scale Picker + Tree-Staged KV Quantization Roundtrip
// Source path: engine/src/inkling2/cuda/ink_attn.cuh (Strata v0.2.21 base d46f5f268 + #6960)
// Hardware scope: Works on ALL CUDA GPUs (sm_80..sm_120); FP8 branch requires sm_89+ / CUDA 12+
// Effect:
//   - Multi-clip L2-MSE scale search (1.0 / 0.88 / 0.76 for INT8; 1.0 / 0.82 / 0.68 for 4-bit V)
//     prevents single tail outliers from crushing 127 head dims (K8V8 beats FP8 on rms_logit!)
//   - ink_kv_roundtrip_128 quantizes & reconstructs provisional tree_k/tree_v during speculative
//     verify so verification sees the exact same KV values that get committed to cache (#6960).

__device__ __forceinline__ float ink_kv_pick_scale_128(
    uint8_t kv_fmt, int tid, float val, bool is_k, float am, float sh[12], bool use_mse) {
    if (am <= 0.0f) return 1.0f;
    if (kv_fmt == 1) {
        // E4M3: uniform amax/448 preserves smooth per-tile dynamic range (mean_kl = 0.0096 vs FP16 GT)
        return am * (1.0f / 448.0f);
    }
    if (kv_fmt == 2 || is_k) {
        const float s0 = am * (1.0f / 127.0f);
        if (!use_mse) return s0;
        const float s1 = am * (0.88f / 127.0f);
        const float s2 = am * (0.76f / 127.0f);
        auto err_sq = [&](float sc) -> float {
            const int q = max(-127, min(127, __float2int_rn(val / sc)));
            const float d = val - (float)q * sc;
            return d * d;
        };
        float e0 = warp_sum(err_sq(s0));
        float e1 = warp_sum(err_sq(s1));
        float e2 = warp_sum(err_sq(s2));
        if ((tid & 31) == 0) {
            const int w = tid >> 5;
            sh[w] = e0; sh[w + 4] = e1; sh[w + 8] = e2;
        }
        __syncthreads();
        const float t0 = sh[0] + sh[1] + sh[2] + sh[3];
        const float t1 = sh[4] + sh[5] + sh[6] + sh[7];
        const float t2 = sh[8] + sh[9] + sh[10] + sh[11];
        float best = s0, best_e = t0;
        if (t1 < best_e) { best = s1; best_e = t1; }
        if (t2 < best_e) { best = s2; }
        return best;
    }
    // 4-bit V (K8V4): biased [-7..+7] + 8 -> [1..15]
    const float s0 = am * (1.0f / 7.0f);
    if (!use_mse) return s0;
    const float s1 = am * (0.82f / 7.0f);
    const float s2 = am * (0.68f / 7.0f);  // 4-over-6 clip ratio for 4-bit V
    auto err_sq = [&](float sc) -> float {
        const int q = max(-7, min(7, __float2int_rn(val / sc)));
        const float d = val - (float)q * sc;
        return d * d;
    };
    float e0 = warp_sum(err_sq(s0));
    float e1 = warp_sum(err_sq(s1));
    float e2 = warp_sum(err_sq(s2));
    if ((tid & 31) == 0) {
        const int w = tid >> 5;
        sh[w] = e0; sh[w + 4] = e1; sh[w + 8] = e2;
    }
    __syncthreads();
    const float t0 = sh[0] + sh[1] + sh[2] + sh[3];
    const float t1 = sh[4] + sh[5] + sh[6] + sh[7];
    const float t2 = sh[8] + sh[9] + sh[10] + sh[11];
    float best = s0, best_e = t0;
    if (t1 < best_e) { best = s1; best_e = t1; }
    if (t2 < best_e) { best = s2; }
    return best;
}

__device__ __forceinline__ float ink_kv_roundtrip_128(
    uint8_t kv_fmt, int tid, float val, bool is_k, float sh[12], bool use_mse = true) {
    if (kv_fmt == 0) {
        return __half2float(__float2half_rn(fminf(fmaxf(val, -65504.0f), 65504.0f)));
    }
    float mv = warp_max(fabsf(val));
    if ((tid & 31) == 0) sh[tid >> 5] = mv;
    __syncthreads();
    const float am = fmaxf(fmaxf(sh[0], sh[1]), fmaxf(sh[2], sh[3]));
    __syncthreads();
    const float sc = ink_kv_pick_scale_128(kv_fmt, tid, val, is_k, am, sh, use_mse);
    __syncthreads();
    if (kv_fmt == 1) {
        const __nv_fp8_e4m3 qv(fminf(fmaxf(am > 0.0f ? (val / sc) : 0.0f, -448.0f), 448.0f));
        return e4m3_to_f32(qv.__x) * sc;
    }
    if (kv_fmt == 2 || is_k) {
        const int8_t qv = (int8_t)max(-127, min(127, __float2int_rn(am > 0.0f ? (val / sc) : 0.0f)));
        return (float)qv * sc;
    }
    const int q = max(-7, min(7, __float2int_rn(am > 0.0f ? (val / sc) : 0.0f)));
    return (float)q * sc;
}
