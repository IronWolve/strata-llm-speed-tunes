// Extracted kernel helper: Pure-FP32 Dekker Two-Product RoPE (`RopeDekker32`)
// Source path: basalt-repo/include/basalt/kernels/rope_scaling.hpp (Phase 7, Dec 7, 2026)
// Origin: Adapted from ashhart/TensorFold & MiaAI-Lab SM120a RoPE range reduction.
// Effect: Host splits inv_freq / (2*pi) in FP64 into (hi, lo) once; device uses 2 FMAs + rintf +
//         hardware __sincosf with <5e-7 rad error up to 16M context, zero FP64, zero powf(), and
//         REG:21 STACK:0 LOCAL:0 on norm_rope_kernel (eliminating Payne-Hanek register pressure).
#pragma once

#include <cmath>
#include <cstdint>

namespace basalt::kernels {

struct RopeDekker32 {
    float hi[64];
    float lo[64];
    float mscale;
};

inline RopeDekker32 make_rope_dekker32(int pairs, float theta, float mscale, const double* inv_freq_fp64) {
    constexpr double kInvTwoPi = 0.159154943091895335768883763372514362;
    RopeDekker32 t{};
    t.mscale = mscale;
    for (int i = 0; i < pairs && i < 64; ++i) {
        const double turns = inv_freq_fp64[i] * kInvTwoPi;
        const float h = static_cast<float>(turns);
        t.hi[i] = h;
        t.lo[i] = static_cast<float>(turns - static_cast<double>(h));
    }
    return t;
}

#ifdef __CUDACC__
__device__ __forceinline__ void rope_dekker_cs(const RopeDekker32& t, int pair, int64_t pos, float& cs, float& sn) {
    const float p = static_cast<float>(pos);
    const float ph = p * t.hi[pair];
    const float err = fmaf(p, t.hi[pair], -ph);
    const float turns = (ph - rintf(ph)) + fmaf(p, t.lo[pair], err);
    const float ang = turns * 6.2831853071795864769f;
    __sincosf(ang, &sn, &cs);
    cs *= t.mscale;
    sn *= t.mscale;
}
#endif

}  // namespace basalt::kernels
