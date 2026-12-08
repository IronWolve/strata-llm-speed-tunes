// Extracted optimization (Phase 9, P9-03): Self-Output min_match+2 Gate & Full-Window Hot Copy-Streak Bypass
// Upstream inspiration: kindlingai/tessera v0.6.5 (#2110) suffix drafter gating
// Source paths:
//   - basalt-repo/include/basalt/spec/suffix_drafter.hpp
//   - basalt-repo/src/spec/suffix_drafter.cpp (propose() self-output length gate)
//   - basalt-repo/src/program/serve/session_engine.cpp (draft_next() sfx_streak_ full-window bypass)
// Effect (RTX 5090 sm_120a, #22 Qwen4-35B 256K & #24 1M nvfp4_rk):
//   - Self-output gate: matches inside the model's own generated output (p >= prompt_len) require min_match_ + 2 = 5
//     tokens while prompt & shadow matches keep min_match_ = 3, cutting false short-phrase suffix overrides on prose.
//   - Hot copy-streak bypass: after >= 2 consecutive accepted suffix rounds (sfx_streak_ >= 2), when suffix lookup
//     already supplies a FULL verify window (pre_k >= max_window() - 1) with pre_match >= LONG_ORDER (8) and
//     lookup_rate >= 0.90, skips the 0.453 ms GPU DFlash2 launch completely.
//   - Lifts #22 struct acceptance 94.0% -> 94.7% (6.77 -> 6.80 dl) and stacks with P9-02 to +2.95% ABBA struct
//     (1,159.8 -> 1,194.0 tok/s) with 100.000% bit-exact SHA parity.
// Guardrail G9-03:
//   - NEVER allow hot_bypass when pre_k < max_window() - 1 (e.g., pre_k >= 4): shrinking verify windows from T=8
//     to T=5 regressed live DiffMirror by -1.4%. Full-window pre_k >= max_window() - 1 prevents window shrinkage.
// Killswitch: BASALT_SUFFIX_STREAK=0

#include <cstdlib>
#include <cstdint>

namespace basalt::spec_excerpt {

// 1) Inside SuffixDrafter::propose() (src/spec/suffix_drafter.cpp):
//    Compute match length `len` at candidate end position `p`:
inline bool accept_suffix_candidate(bool self_gate_enabled, size_t prompt_len, size_t p, int len, int min_match) {
    const int req_len = (self_gate_enabled && prompt_len > 0 && p >= prompt_len)
                            ? (min_match + 2)
                            : min_match;
    return len >= req_len;
}

// 2) Inside SessionRequest::draft_next() (src/program/serve/session_engine.cpp):
//    Track consecutive accepted suffix rounds:
//      if (!own_drafts_ && !grammar_mutated_ && a >= 2) ++sfx_streak_;
//      else sfx_streak_ = 0;
//
//    Before launching GPU DFlash2, check cold_bypass OR full-window hot_bypass:
inline bool should_bypass_gpu_drafter(int sfx_streak, int pre_match, int pre_k, int long_order,
                                      int max_window, double lookup_rate) {
    static const bool streak_on = [] {
        const char* e = std::getenv("BASALT_SUFFIX_STREAK");
        return !e || std::atoi(e) != 0;
    }();
    const bool cold_bypass = pre_match >= 2 * long_order &&
                             pre_k >= long_order &&
                             lookup_rate >= 0.90;
    // G9-03: Require full verify window (pre_k >= max_window - 1) so DiffMirror never shrinks T=8 -> T=5.
    const bool hot_bypass  = streak_on && sfx_streak >= 2 &&
                             pre_match >= long_order &&
                             pre_k >= max_window - 1 &&
                             lookup_rate >= 0.90;
    return cold_bypass || hot_bypass;
}

}  // namespace basalt::spec_excerpt
