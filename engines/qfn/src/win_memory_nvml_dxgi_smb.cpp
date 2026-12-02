// Extracted utilities: Windows DXGI Non-Local Pin Budget, NVML Physical Free VRAM,
//                      Remote/UNC/SMB Readahead Guard (RustingStrata P8), and Post-Load Working-Set Trim (P7)
// Source path: engine/src/platform/memory.cpp (Strata v0.2.21 base d46f5f268 + clean-room P7/P8)
// Effect:
//   - Queries true WDDM physical free VRAM via nvml.dll (prevents 110 -> 8 tok/s WDDM paging cliff)
//   - Queries DXGI non-local shared-memory budget by adapter LUID (~50% RAM pin cap on Windows)
//   - Detects UNC / DRIVE_REMOTE network shares so loaders don't double-read models over SMB/NAS
//   - Trims post-load Working Set from 4-20 GiB down to 12-33 MiB when no VirtualLock tier is active

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dxgi1_4.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static std::atomic<uint64_t> g_win_locked_bytes{0};

inline bool gpu_shared_memory_budget(const void* luid, uint64_t& budget, uint64_t& usage, std::string& why) {
    budget = usage = 0;
    HMODULE dxgi = LoadLibraryA("dxgi.dll");
    if (dxgi == nullptr) { why = "dxgi.dll not found"; return false; }
    using CreateFactory = HRESULT(WINAPI*)(REFIID, void**);
    const auto create = (CreateFactory) (void*) GetProcAddress(dxgi, "CreateDXGIFactory1");
    IDXGIFactory1* factory = nullptr;
    if (create == nullptr || FAILED(create(__uuidof(IDXGIFactory1), (void**) &factory)) || factory == nullptr) {
        why = "CreateDXGIFactory1 failed";
        FreeLibrary(dxgi);
        return false;
    }
    bool ok = false;
    why = "no DXGI adapter has the CUDA device's LUID";
    for (UINT i = 0; !ok; ++i) {
        IDXGIAdapter1* a = nullptr;
        if (factory->EnumAdapters1(i, &a) == DXGI_ERROR_NOT_FOUND || a == nullptr) break;
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && std::memcmp(&d.AdapterLuid, luid, sizeof d.AdapterLuid) == 0) {
            IDXGIAdapter3* a3 = nullptr;
            DXGI_QUERY_VIDEO_MEMORY_INFO info{};
            if (SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), (void**) &a3)) && a3 != nullptr &&
                SUCCEEDED(a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &info))) {
                budget = info.Budget;
                usage = info.CurrentUsage;
                ok = budget > 0;
                why = ok ? "" : "adapter reports no shared-memory budget";
            }
            if (a3 != nullptr) a3->Release();
            a->Release();
            break;
        }
        a->Release();
    }
    factory->Release();
    FreeLibrary(dxgi);
    return ok;
}

inline bool is_remote_file(const std::string& path) {
    if (path.empty()) return false;
    if (path.size() >= 2 && (path[0] == '\\' || path[0] == '/') && (path[1] == '\\' || path[1] == '/')) {
        if (path.rfind("\\\\?\\UNC\\", 0) == 0 || path.rfind("//?/UNC/", 0) == 0) return true;
        if (path.rfind("\\\\?\\", 0) != 0 && path.rfind("\\\\.\\", 0) != 0 &&
            path.rfind("//?/", 0) != 0 && path.rfind("//./", 0) != 0) return true;
    }
    const int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    if (n <= 0) return false;
    std::vector<wchar_t> wpath((size_t) n);
    if (MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), n) <= 0) return false;
    wchar_t root[MAX_PATH] = {};
    if (!GetVolumePathNameW(wpath.data(), root, MAX_PATH)) return false;
    return GetDriveTypeW(root) == DRIVE_REMOTE;
}

inline void trim_working_set() {
    if (const char* e = std::getenv("STRATA_NO_WS_TRIM"); e != nullptr && e[0] == '1') return;
    if (g_win_locked_bytes.load(std::memory_order_relaxed) > 0) return;  // never trim locked expert tiers
    (void) SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T) -1, (SIZE_T) -1);
}

inline bool gpu_physical_free_bytes(const char* pci_bus_id, uint64_t& free_bytes) {
    free_bytes = 0;
    if (pci_bus_id == nullptr || pci_bus_id[0] == '\0') return false;
    HMODULE nvml = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (nvml == nullptr) return false;
    using InitFn = int (*)();
    using ShutFn = int (*)();
    using ByBusFn = int (*)(const char*, void**);
    struct NvmlMem { unsigned long long total, free, used; };
    using MemFn = int (*)(void*, NvmlMem*);
    const auto init_fn = (InitFn) (void*) GetProcAddress(nvml, "nvmlInit_v2");
    const auto shut_fn = (ShutFn) (void*) GetProcAddress(nvml, "nvmlShutdown");
    const auto bus_fn = (ByBusFn) (void*) GetProcAddress(nvml, "nvmlDeviceGetHandleByPciBusId_v2");
    const auto mem_fn = (MemFn) (void*) GetProcAddress(nvml, "nvmlDeviceGetMemoryInfo");
    bool ok = false;
    if (init_fn && bus_fn && mem_fn && init_fn() == 0) {
        void* dev = nullptr;
        NvmlMem m{};
        if (bus_fn(pci_bus_id, &dev) == 0 && dev != nullptr && mem_fn(dev, &m) == 0) {
            free_bytes = (uint64_t) m.free;
            ok = true;
        }
        if (shut_fn) (void) shut_fn();
    }
    FreeLibrary(nvml);
    return ok;
}
#endif
