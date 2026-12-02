// Extracted utility: Asymmetric 3D V-Cache CCD0 Physical-Core Pinning on Windows (Ryzen 9 9950X3D)
// Source path: engine/src/hy4flash/run/hy4_cpu_experts.cpp (Strata v0.2.21 base d46f5f268)
// Effect: Queries GetLogicalProcessorInformationEx(RelationCache / RelationProcessorCore),
//         detects asymmetric L3 domains (96 MiB CCD0 vs 32 MiB CCD1), and packs physical cores
//         of CCD0 first via SetThreadGroupAffinity (leaving SMT siblings free for CUDA/NVMe I/O).

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <thread>
#include <vector>

struct CpuTarget {
    uint16_t group = 0;
    int cpu = 0;
};

static inline void pin_native_thread(std::thread::native_handle_type h, const CpuTarget& t) {
    GROUP_AFFINITY ga{};
    ga.Group = t.group;
    ga.Mask = (KAFFINITY)1ull << t.cpu;
    SetThreadGroupAffinity((HANDLE)h, &ga, nullptr);
}

inline std::vector<CpuTarget> pin_list_win32_vcache_first(int want) {
    const char* pe = std::getenv("STRATA_CPUEXP_PIN");
    const bool linear = pe && !std::strcmp(pe, "linear");
    std::vector<std::vector<CpuTarget>> prim_g, sec_g;

    auto get_ex = [](LOGICAL_PROCESSOR_RELATIONSHIP rel, std::vector<uint8_t>& buf) -> bool {
        DWORD len = 0;
        GetLogicalProcessorInformationEx(rel, nullptr, &len);
        if (!len) return false;
        buf.resize(len);
        return GetLogicalProcessorInformationEx(
                   rel, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf.data(), &len) != FALSE;
    };

    struct L3Dom { uint16_t group; KAFFINITY mask; };
    std::vector<L3Dom> l3_doms;
    std::vector<uint8_t> cbuf, pbuf;
    bool asym_l3 = false;

    if (!linear && get_ex(RelationCache, cbuf)) {
        struct L3Info { WORD group; KAFFINITY mask; DWORD size; };
        std::vector<L3Info> raw_l3;
        size_t off = 0;
        while (off < cbuf.size()) {
            auto* ex = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(cbuf.data() + off);
            if (ex->Size == 0) break;
            if (ex->Relationship == RelationCache && ex->Cache.Level == 3) {
                raw_l3.push_back({ex->Cache.GroupMask.Group, ex->Cache.GroupMask.Mask, ex->Cache.CacheSize});
            }
            off += ex->Size;
        }
        // Detect asymmetric 3D V-Cache CPUs (e.g. 9950X3D: CCD0 96 MiB vs CCD1 32 MiB)
        if (raw_l3.size() >= 2) {
            DWORD min_sz = raw_l3[0].size, max_sz = raw_l3[0].size;
            for (const auto& d : raw_l3) {
                min_sz = std::min(min_sz, d.size);
                max_sz = std::max(max_sz, d.size);
            }
            if (max_sz >= min_sz * 2) {
                asym_l3 = true;
                std::stable_sort(raw_l3.begin(), raw_l3.end(),
                                 [](const L3Info& a, const L3Info& b) { return a.size > b.size; });
            }
        }
        for (const auto& d : raw_l3) l3_doms.push_back({d.group, d.mask});
    }

    if (get_ex(RelationProcessorCore, pbuf)) {
        const size_t ng = std::max<size_t>(1, l3_doms.size());
        prim_g.resize(ng);
        sec_g.resize(ng);
        size_t off = 0;
        while (off < pbuf.size()) {
            auto* ex = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*)(pbuf.data() + off);
            if (ex->Size == 0) break;
            if (ex->Relationship == RelationProcessorCore) {
                const uint16_t gc = std::max<uint16_t>(1, ex->Processor.GroupCount);
                for (uint16_t gi = 0; gi < gc; ++gi) {
                    const GROUP_AFFINITY& gm = ex->Processor.GroupMask[gi];
                    size_t g = 0;
                    for (size_t k = 0; k < l3_doms.size(); ++k) {
                        if (l3_doms[k].group == gm.Group && (l3_doms[k].mask & gm.Mask)) { g = k; break; }
                    }
                    bool first = true;
                    for (int b = 0; b < (int)(8 * sizeof(KAFFINITY)); ++b) {
                        if ((gm.Mask >> b) & 1ull) {
                            (first ? prim_g[g] : sec_g[g]).push_back({gm.Group, b});
                            first = false;
                        }
                    }
                }
            }
            off += ex->Size;
        }
    }

    std::vector<CpuTarget> all;
    auto spread = [&](const std::vector<std::vector<CpuTarget>>& groups) {
        if (linear || asym_l3) {
            for (const auto& v : groups) all.insert(all.end(), v.begin(), v.end());
            return;
        }
        size_t mx = 0;
        for (const auto& v : groups) mx = std::max(mx, v.size());
        for (size_t r = 0; r < mx; ++r)
            for (const auto& v : groups)
                if (r < v.size()) all.push_back(v[r]);
    };
    spread(prim_g);  // All physical cores first (CCD0 96 MiB V-Cache before CCD1 32 MiB)
    spread(sec_g);   // SMT siblings only if want > physical core count
    if (all.empty() || want > (int)all.size()) return {};
    all.resize((size_t)want);
    return all;
}
#endif
