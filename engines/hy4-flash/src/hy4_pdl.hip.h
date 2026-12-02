// Extracted self-contained header: Blackwell/Hopper CUDA Graph PDL Rewriter + Coherency Guard (TF1)
// Source path: engine/src/hy4flash/run/hy4_pdl.hip.h (Strata v0.2.21 base d46f5f268 + TF1 fix)
// Effect: Rewrites captured CUDA graph kernel->kernel edges (nblk >= 2) to Programmatic Dependent
//         Launch (`cudaGraphDependencyTypeProgrammatic`) while preventing nvcc/ptxas from hoisting
//         non-coherent LDG.E.CONSTANT (.nc) activation loads above `griddepcontrol.wait`.
#pragma once

#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define HY4_PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#else
#define HY4_PDL_WAIT() ((void)0)
#endif

// CRITICAL (TF1): Mutable predecessor-written activation inputs MUST NOT carry `__restrict__`
// (or be read via `__ldg()`) in PDL-registered CUDA kernels, otherwise nvcc/ptxas may lower reads
// to non-coherent `LDG.E.CONSTANT` (.nc) and hoist them above `griddepcontrol.wait`.
// Keep `__restrict__` strictly on immutable weight matrices and lookup tables!
#if defined(__CUDACC__)
#define HY4_ACT_RESTRICT
#else
#define HY4_ACT_RESTRICT __restrict__
#endif

#if defined(__CUDACC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 13000
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace hy4::pdl {

inline std::mutex& reg_mu() { static std::mutex m; return m; }
inline std::unordered_set<const void*>& reg_set() { static std::unordered_set<const void*> s; return s; }

inline void allow(const void* fn) {
    if (!fn) return;
    std::lock_guard<std::mutex> lk(reg_mu());
    reg_set().insert(fn);
}

inline bool is_allowed(const void* fn) {
    if (!fn) return false;
    bool in_set = false;
    {
        std::lock_guard<std::mutex> lk(reg_mu());
        in_set = reg_set().count(fn) != 0;
    }
    if (!in_set) return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return fa.binaryVersion >= 90 && fa.ptxVersion >= 90;
}

inline bool enabled(int dev) {
    static int cached = -1;
    if (cached >= 0) return cached != 0;
    if (const char* e = std::getenv("HY4_PDL")) {
        cached = std::atoi(e) != 0 ? 1 : 0;
    } else {
        cudaDeviceProp dp{};
        cached = (cudaGetDeviceProperties(&dp, dev) == cudaSuccess &&
                  dp.major >= 9 && dp.multiProcessorCount >= 64) ? 1 : 0;
        (void)cudaGetLastError();
    }
    return cached != 0;
}

inline cudaError_t instantiate(cudaGraphExec_t* out, cudaGraph_t src, int dev = 0) {
    if (!enabled(dev)) return cudaGraphInstantiate(out, src, 0);
    cudaGraph_t g = nullptr;
    if (cudaGraphClone(&g, src) != cudaSuccess || !g) {
        (void)cudaGetLastError();
        return cudaGraphInstantiate(out, src, 0);
    }
    size_t nn = 0, ne = 0;
    if (cudaGraphGetNodes(g, nullptr, &nn) != cudaSuccess ||
        cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &ne) != cudaSuccess || ne == 0) {
        (void)cudaGetLastError();
        (void)cudaGraphDestroy(g);
        return cudaGraphInstantiate(out, src, 0);
    }
    std::vector<cudaGraphNode_t> nodes(nn);
    if (nn > 0 && cudaGraphGetNodes(g, nodes.data(), &nn) != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaGraphDestroy(g);
        return cudaGraphInstantiate(out, src, 0);
    }
    std::unordered_map<cudaGraphNode_t, const void*> kfn;
    std::unordered_map<cudaGraphNode_t, size_t> nblk;
    kfn.reserve(nn);
    nblk.reserve(nn);
    for (cudaGraphNode_t nd : nodes) {
        cudaGraphNodeType ty = cudaGraphNodeTypeEmpty;
        if (cudaGraphNodeGetType(nd, &ty) != cudaSuccess || ty != cudaGraphNodeTypeKernel) continue;
        cudaKernelNodeParams kp{};
        if (cudaGraphKernelNodeGetParams(nd, &kp) != cudaSuccess) {
            (void)cudaGetLastError();
            continue;
        }
        kfn[nd] = kp.func;
        nblk[nd] = (size_t)kp.gridDim.x * (size_t)kp.gridDim.y * (size_t)kp.gridDim.z;
    }
    std::vector<cudaGraphNode_t> from(ne), to(ne);
    std::vector<cudaGraphEdgeData> ed(ne);
    if (cudaGraphGetEdges(g, from.data(), to.data(), ed.data(), &ne) != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaGraphDestroy(g);
        return cudaGraphInstantiate(out, src, 0);
    }
    static const size_t min_up = []() -> size_t {
        const char* s = std::getenv("HY4_PDL_MINBLK");
        const int v = s ? std::atoi(s) : 2;
        return v > 1 ? (size_t)v : 1u;
    }();
    std::vector<cudaGraphNode_t> rf, rt;
    std::vector<cudaGraphEdgeData> rold, rnew;
    for (size_t i = 0; i < ne; ++i) {
        if (ed[i].type != cudaGraphDependencyTypeDefault) continue;
        auto it_f = nblk.find(from[i]);
        auto it_t = kfn.find(to[i]);
        if (it_f == nblk.end() || it_t == kfn.end()) continue;
        if (it_f->second < min_up) continue;  // avoid 1-CTA SM starvation
        if (!is_allowed(it_t->second)) continue;
        cudaGraphEdgeData nw{};
        nw.from_port = cudaGraphKernelNodePortLaunchCompletion;
        nw.to_port = cudaGraphKernelNodePortDefault;
        nw.type = cudaGraphDependencyTypeProgrammatic;
        rf.push_back(from[i]);
        rt.push_back(to[i]);
        rold.push_back(ed[i]);
        rnew.push_back(nw);
    }
    if (!rf.empty()) {
        if (cudaGraphRemoveDependencies(g, rf.data(), rt.data(), rold.data(), rf.size()) != cudaSuccess ||
            cudaGraphAddDependencies(g, rf.data(), rt.data(), rnew.data(), rf.size()) != cudaSuccess) {
            (void)cudaGetLastError();
            (void)cudaGraphDestroy(g);
            return cudaGraphInstantiate(out, src, 0);
        }
    }
    const cudaError_t ie = cudaGraphInstantiate(out, g, 0);
    (void)cudaGraphDestroy(g);
    if (ie != cudaSuccess) {
        (void)cudaGetLastError();
        return cudaGraphInstantiate(out, src, 0);
    }
    return cudaSuccess;
}

}  // namespace hy4::pdl

#define HY4_PDL_REGISTER(fn)                                                         \
    do {                                                                             \
        static const bool _hy4_pdl_reg = (::hy4::pdl::allow((const void*)(fn)), true); \
        (void)_hy4_pdl_reg;                                                          \
    } while (0)
#endif
