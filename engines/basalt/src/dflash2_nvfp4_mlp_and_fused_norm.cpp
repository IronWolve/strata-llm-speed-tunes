// Extracted optimization (Phase 8, P8-03a + P8-03b):
//   P8-03a: On-Load In-Place NVFP4 DFlash2 MLP (`Q8_0 -> NVFP4_PLANES`) + Fused NVFP4 `Epilogue::SwiGLU`
//   P8-03b: Bit-Exact Fused `dyn_conv2_add_norm_pack` (Eliminates 10 Launches & 10 Residual Re-Reads/Draft)
// Source paths:
//   - basalt-repo/src/models/qwen4exp/decode/dflash2.cpp
//   - basalt-repo/src/kernels/cuda/dense_ops.cu + include/basalt/kernels/dense_ops.hpp
//   - basalt-repo/src/kernels/cuda/window_gemm.cuh (16B cp.async.cg.shared.global.L2::256B)
// Effect (RTX 5090, DecodeEvents + mirrored ABBA on #22, 1,024/1,024 exact greedy parity):
//   - DFlash2 GPU draft latency: 0.547/0.567 ms -> 0.453/0.463 ms (-17.2% median / -18.3% mean!)
//   - DFlash2 MLP weight reads: 200.5 MB -> 112.8 MB (-87.7 MB/draft, 0 extra VRAM — converts in place!)
//   - P8-03b (`BASALT_DF2_FUSE=1`): 100% bitwise-identical draft acceptance, +1.6% isolated on #22 (693.0 -> 704.3)
//   - P8-03a (`BASALT_DF2_MLP_NVFP4=1` on top of FUSE=1, mirrored ABBA): +3.42% prose (438.5 -> 453.5), +0.62% conv, +0.69% mean
// Killswitches: BASALT_DF2_MLP_NVFP4=0, BASALT_DF2_FUSE=0

// --- Part 1 (P8-03a): In-place Q8_0 -> NVFP4_PLANES conversion for DFlash2 MLP ONLY (keep Q/K/V/O & fc_ in Q8!) ---
// In Dflash2Drafter::load():
//   if (to_nvfp4 && mlp_nvfp4 && kernels::nvfp4p::fits(rows, K) && kernels::nvfp4p::bytes(rows, K) <= n &&
//       (((uintptr_t) (w_ + off)) & 15u) == 0) {
//       float* d = (float*) dev(sizeof(float), ok);
//       kernels::nvfp4p::from_q8(q8_tmp, rows, K, w_ + off, d, nullptr);
//       m.scale = d;
//       m.fmt = wg::Format::Nvfp4;
//   }
// In draft_body() / draft_pass() (also size workspace_need for wg::Epilogue::SwiGLU):
//   wg::Call cl;
//   cl.fmt = wg::Format::Nvfp4; cl.K = N; cl.n = 2; cl.epi = wg::Epilogue::SwiGLU;
//   cl.m[0] = {D.gate.w, c_.ff, D.gate.scale, nullptr, c_.ff};
//   cl.m[1] = {D.up.w,   c_.ff, D.up.scale,   nullptr, c_.ff};
//   cl.act_out = g_;   // BF16 SwiGLU output staged directly into g_ (no aliasing with act_, kills 5x swiglu_bf16!)
//   wg::gemm(cl, act_, B, lane_[0].ws, s);
//   gemm(&D.down, &N, &tmp_, 1, c_.ff, g_, B, lane_[0].ws, s, ...);

// --- Part 2 (P8-03b): Fused dyn_conv2_add_norm_pack_kernel (512 threads/block, REG:62 STACK:0 LOCAL:0) ---
// Preloads static `base[c]`, `base[H + c]`, and `w_norm[c]` BEFORE `pdl_wait()` (G6-06 compliant),
// updates `res[t][c] += dyn_conv2(...)` in place, accumulates `ss = fmaf(v, v, ss)` in exact c=tid, tid+512, ...
// order of `wgemm::norm_pack_kernel<float>` (100% bitwise identical), and writes BF16 `act_out` + FP32 `xn_out`
// for rows `t >= norm_row0` (norm_row0=1 at the last layer of draft_body() to norm rows 1..B-1 directly!).
