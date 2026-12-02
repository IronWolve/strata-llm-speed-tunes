// Extracted summary of surgical host/config bugfixes for QFN (V07 & V08)
// Source paths:
//   - engine/src/core/verify.cpp (V08: eliminate 48-96x CRT getenv locks per verify window)
//   - engine/src/program/generate.cpp (V07: honor explicit --prefill auto:N < 8192)
// Base: Strata v0.2.21 (d46f5f268f8ed797e83a5c63a69bffbd7a581cf6)

// --- V08: engine/src/core/verify.cpp ---
// BEFORE (inside `for (int64_t k = 0; k < steps; ++k)`):
//   const auto verify_timeout = [] {
//       const char* s = std::getenv("STRATA_VERIFY_TIMEOUT_S");
//       ...
//   }();
//
// AFTER (cached once per process, zero CRT lock contention on token thread):
static const auto verify_timeout = [] {
    const char* s = std::getenv("STRATA_VERIFY_TIMEOUT_S");
    const double sec = (s && *s) ? std::atof(s) : 0.0;
    return sec > 0.0 ? sec : 0.0;
}();

// --- V07: engine/src/program/generate.cpp ---
// Problem: Four clamp sites forced `--prefill auto:4096` up to `8192`, causing 78-85 GiB IQ3_S
// MoEs to borrow 1,737-2,313 VRAM expert slots (22-30 GB SSD reload churn) instead of 1,274.
//
// Fix pattern across all 4 sites:
//   - Parse explicit `auto:<N>` into `o.prefill_auto_max = std::clamp<int64_t>(want_max, 256, 32768)`
//     while keeping bare `auto` at default 8192.
//   - Replace hardcoded `std::max<int64_t>(8192, ...)` and `if (c > 8192 && c > o.prefill_auto_max)`
//     with `o.prefill_auto_max` so `auto:4096` is honored end-to-end.
