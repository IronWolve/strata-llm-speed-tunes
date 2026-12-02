// Extracted excerpts:
//   1. Wiring 2nd-gen Zen 5 AVX-512 VBMI+BITALG+VNNI row kernels into pick_rows1 (0.115 ms/exp)
//   2. Passing Turbo skip thresholds + 1-socket WIN_ALLCPU_MAX_T into verify windows (V01 + 1-socket)
// Source paths:
//   - maya-repo/src/kernels/cpu/native_expert.cpp
//   - maya-repo/src/core/glm_window.cu
// Base: project-maya v1.1.86 + glm53-dflash-opt-v2 (c3cd5983)

// --- 1. native_expert.cpp: wire iqv_z512_rows (VBMI+BITALG+VNNI) with 306-vector parity check ---
RowsFn pick_rows1(int type) {
    static const bool on = [] {
        const char* mt = std::getenv("MAYA_GLM_CPU_MT");
        const char* v = std::getenv("MAYA_GLM_CPU_1T");
        return (mt == nullptr || std::atoi(mt) != 0) && (v == nullptr || std::atoi(v) != 0);
    }();
    if (!on) return nullptr;
    // Zen 5 AVX-512 VBMI + BITALG + VNNI (IQ2_XXS / IQ2_S / IQ3_XXS / IQ4_XS)
    if (cpu_z512_ok() && std::getenv("MAYA_NO_IQ512") == nullptr &&
        std::getenv("MAYA_NO_IQVZ") == nullptr && iqv_z512_supported(type)) {
        init_once();
        if (rows_match_ggml(iqv_z512_rows, type, {1}, 306)) return iqv_z512_rows;
    }
    if (std::getenv("MAYA_NO_IQ512") == nullptr && iq512_one_supported(type)) {
        init_once();
        if (rows_match_ggml(iq512_one_rows, type, {1}, 306)) return iq512_one_rows;
    }
    if (!iq256_rows1_supported(type)) return nullptr;
    init_once();
    if (!cpu_avx2_ok() || std::getenv("MAYA_NO_IQ256") != nullptr) return nullptr;
    if (rows_match_ggml(iq256_rows1, type, {1}, 306)) return iq256_rows1;
    return nullptr;
}

// --- 2. glm_window.cu: propagate Turbo skip thresholds + 1-socket WIN_ALLCPU_MAX_T ---
// Fix V01: Previously hardcoded `8, 0.0f, 0.0f` in both gf::moe_route(...) calls, causing
// DFlash2 verify windows to read ~60 SSD experts/tok even when MAYA_GLM_DISK_SKIP_W=0.12 was set.
const int d_skip_from = il == mtp_il_ ? 8 : F->disk_skip_from;
const float d_skip_w  = il == mtp_il_ ? 0.0f : F->disk_skip_w;
const float m_skip_w  = il == mtp_il_ ? 0.0f : [&] {
    const float w    = F->miss_w_req >= 0.0f ? F->miss_w_req : F->miss_w;
    const int   from = F->miss_from_req >= 0 ? F->miss_from_req : F->miss_from;
    return il >= from ? w : 0.0f;
}();

// Fix 1-socket 9950X3D: Allow routing all verify-window RAM misses through the single 16-core
// physical-pinned cpu_pool (MAYA_GLM_WIN_LANES=0 + MAYA_GLM_WIN_CPU_MERGE=1 + WIN_ALLCPU_MAX_T=16)
// instead of requiring 2 dual-socket win_lane pools.
static const int win_allcpu_max_t = [] {
    const char* v = getenv("MAYA_GLM_WIN_ALLCPU_MAX_T");
    return v != nullptr ? std::atoi(v) : 0;
}();
unsigned long long win_plan = F->cpu_plan;
if (F->cpu_plan != 0ull &&
    ((all_cpu_env && F->win_lane[0] != nullptr && F->win_lane[1] != nullptr) ||
     (win_allcpu_max_t > 0 && T <= win_allcpu_max_t))) {
    win_plan = 0ull;
    for (int f = 1; f <= 8; ++f) win_plan |= (unsigned long long) f << (4 * f);
}
