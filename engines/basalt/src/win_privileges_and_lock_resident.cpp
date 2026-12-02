// Extracted utility: Windows Privilege Elevation (SeLockMemoryPrivilege / SeIncreaseWorkingSetPrivilege)
//                    + Hard Working-Set Minimum + Chunked VirtualLock for Large Expert Tiers
// Source path: basalt-repo/src/platform/memory.cpp (against jesdga95/basalt v0.6.0 b691f4ac)
// Effect: Enables account-granted Lock Pages in Memory + Working Set privileges inside the process
//         token, raises the hard minimum working set by (bytes + 512 MiB), and locks multi-10-GiB
//         RAM expert tiers in 256 MiB / 1 GiB chunks so partial locks survive quota limits.

#if defined(_WIN32)
#include <windows.h>
#include <cstdint>
#include <functional>
#include <string>

struct LockResult {
    bool ok = false;
    uint64_t locked_bytes = 0;
    std::string note;
};

using LockProgress = std::function<void(uint64_t)>;

namespace {
// Enables one privilege in this process's token. Even when granted in Local Security Policy
// ("Lock pages in memory" / secpol.msc), a privilege starts disabled in an interactive token
// until the process explicitly activates it with AdjustTokenPrivileges.
void enable_privilege(LPCWSTR name) {
    HANDLE tok = nullptr;
    if (!OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &tok)) return;
    TOKEN_PRIVILEGES tp{};
    tp.PrivilegeCount = 1;
    if (LookupPrivilegeValueW(nullptr, name, &tp.Privileges[0].Luid)) {
        tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
        (void) AdjustTokenPrivileges(tok, FALSE, &tp, 0, nullptr, nullptr);
    }
    CloseHandle(tok);
}
}  // namespace

inline LockResult lock_resident_win32(void* p, uint64_t bytes, const LockProgress& progress = {}) {
    LockResult r;
    if (p == nullptr || bytes == 0) { r.note = "nothing to lock"; return r; }
    enable_privilege(L"SeIncreaseWorkingSetPrivilege");  // raise process working-set quota
    enable_privilege(L"SeLockMemoryPrivilege");          // lock pages in RAM / unlock 2 MiB large pages
    HANDLE self = GetCurrentProcess();
    SIZE_T min_ws = 0, max_ws = 0;
    DWORD flags = 0;
    std::string quota_note;
    if (!GetProcessWorkingSetSizeEx(self, &min_ws, &max_ws, &flags)) {
        quota_note = "GetProcessWorkingSetSizeEx failed (error " + std::to_string(GetLastError()) + ")";
    } else {
        const SIZE_T margin = (SIZE_T) 512 << 20;
        const SIZE_T new_min = min_ws + (SIZE_T) bytes + margin;
        const SIZE_T new_max = max_ws > new_min + margin ? max_ws : new_min + margin;
        // Hard minimum prevents Windows from trimming locked pages; soft maximum lets the process grow.
        if (!SetProcessWorkingSetSizeEx(self, new_min, new_max,
                                        QUOTA_LIMITS_HARDWS_MIN_ENABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE))
            quota_note = "SetProcessWorkingSetSizeEx(" +
                         std::to_string((unsigned long long) (new_min >> 20)) +
                         " MiB) failed (error " + std::to_string(GetLastError()) + ")";
    }
    // Chunked VirtualLock: one giant call fails atomically if the tail exceeds quota.
    const uint64_t chunk = progress ? 256ull << 20 : 1ull << 30;
    uint8_t* base = (uint8_t*) p;
    for (uint64_t off = 0; off < bytes; off += chunk) {
        const uint64_t n = bytes - off < chunk ? bytes - off : chunk;
        if (!VirtualLock(base + off, (SIZE_T) n)) {
            r.note = (quota_note.empty() ? "" : quota_note + "; ") + "VirtualLock stopped at " +
                     std::to_string((unsigned long long) (off >> 20)) + " of " +
                     std::to_string((unsigned long long) (bytes >> 20)) + " MiB (error " +
                     std::to_string(GetLastError()) + ")";
            r.ok = off > 0;
            return r;
        }
        r.locked_bytes = off + n;
        if (progress) progress(r.locked_bytes);
    }
    r.ok = true;
    r.note = "locked " + std::to_string((unsigned long long) (bytes >> 20)) + " MiB";
    return r;
}
#endif
