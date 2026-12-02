# Windows 10/11 OS Tuning: Model ACLs, Privileges, Large Pages, WDDM & Direct I/O

Running `25 GB`–`250 GB` models natively on **Windows 10/11** (on *any* NVIDIA/AMD GPU and *any* CPU) exposes OS-level bottlenecks that never appear in Linux benchmarks: NTFS ACLs & Defender I/O filtering, missing `SeLockMemoryPrivilege` for large pages / `VirtualLock`, WDDM VRAM virtualization cliffs, `ullAvailPhys` excluding `MmSystemCacheWs`, and TDR timeouts.

Fixing these OS and loader layers regularly delivers **`+30%` to `10×` speedups** and eliminates Turn-2 OOMs/aborts before touching a single GPU kernel.

---

## 1. Windows NTFS Model ACLs & Defender Exclusions (Fast, Error-Free Model Loading)

### A. Model & Cache Directory ACLs (`icacls`)
When model weights (`.gguf`, `.strata`, `.basalt`) are downloaded via WSL2 (`/mnt/c/...` or `/mnt/d/...`), moved across drives, or shared between an interactive user shell and an elevated/background inference service, broken NTFS inheritance or missing read/traverse ACEs cause `CreateFileW` (`ERROR_ACCESS_DENIED`), silent mmap failures, or unreadable `mmproj`/drafter files.

Normalize inherited read/execute ACLs on your model root and full-control ACLs on your cache root from an **Administrator PowerShell**:
```powershell
# Grant clean inherited Read+Execute ACLs for your user & Administrators on model weights
icacls "<MODELS_DIR>" /inheritance:e /grant:r "$env:USERNAME:(OI)(CI)(RX)" "BUILTIN\Administrators:(OI)(CI)(F)" /T /C

# Grant Read+Write+Modify ACLs on persistent KV / ConvCache / prompt-cache directories
icacls "<CACHE_DIR>" /inheritance:e /grant:r "$env:USERNAME:(OI)(CI)(M)" "BUILTIN\Administrators:(OI)(CI)(F)" /T /C
```
*(If sharing models across a non-admin local service account, add `"NT AUTHORITY\Authenticated Users:(OI)(CI)(RX)"` to `<MODELS_DIR>`.)*

### B. Windows Defender Exclusions (`WdFilter.sys` / `MsMpEng.exe`)
Windows Defender's real-time minifilter (`WdFilter.sys`) intercepts 4 KiB overlapped IOCP reads (Engram tables, cold MoE experts, memory-mapped GGUF/Basalt loads), slashing NVMe random-read throughput and spiking CPU jitter. Exclude model/pack/cache folders and inference binaries in **Administrator PowerShell**:
```powershell
Add-MpPreference -ExclusionPath "<MODELS_DIR>", "<WORK_DIR>", "<CACHE_DIR>"
Add-MpPreference -ExclusionProcess `
  "strata.exe", "strata-inkling.exe", "strata-hy4.exe", `
  "strata-maya.exe", "strata-maya-vision.exe", `
  "strata-basalt.exe", "basalt.exe", "basalt-bench.exe"
Get-MpPreference | Select-Object ExclusionPath, ExclusionProcess
```

---

## 2. Windows Privileges: `SeLockMemoryPrivilege` ("Lock Pages in Memory") & Large Pages

Large multi-GB expert arenas streamed by CPU AVX-512/AVX2 workers and CUDA host-registered PCIe DMA suffer severe TLB thrashing on 4 KiB pages (`~800` page walks per 3.3 MB expert). Furthermore, `VirtualLock` fails silently once a process hits Windows' default minimum working-set quota (`~200 KB`).

### Step 1 — Grant the Account Privilege Once (Windows Local Security Policy)
1. Open **`secpol.msc`** → **Local Policies** → **User Rights Assignment** → **Lock pages in memory** (`SeLockMemoryPrivilege`), add your Windows account (or `Administrators`), and sign out/in (or reboot).
   - Equivalent CLI via `ntrights` / `secedit` export-import: add your SID to `SeLockMemoryPrivilege` (and `SeIncreaseWorkingSetPrivilege` if non-admin).
2. **Payoff:** Unlocks `MEM_LARGE_PAGES` (`2 MiB` pages = **`512×` fewer TLB and CUDA host-registration page-table entries**) and allows `SetProcessWorkingSetSizeEx` with `QUOTA_LIMITS_HARDWS_MIN_ENABLE` to lock multi-10-GiB expert tiers in physical RAM without Windows trimming them back to disk.

### Step 2 — Enable Both Privileges In-Process (`AdjustTokenPrivileges`)
Even after a privilege is granted to your Windows account, it starts **disabled** in an interactive process token until the executable explicitly enables it via `OpenProcessToken` + `LookupPrivilegeValueW` + `AdjustTokenPrivileges`:
- Enable **`SeIncreaseWorkingSetPrivilege`** (raises hard working-set minimum by `bytes + 512 MiB` headroom)
- Enable **`SeLockMemoryPrivilege`** (permits `VirtualLock` and `MEM_LARGE_PAGES`)
- Call `VirtualLock` in **`256 MiB`–`1 GiB` chunks** (a single oversized `VirtualLock` call fails atomically and locks `0 B`, whereas chunked locking preserves whatever fits).

See verbatim implementation in [`engines/basalt/src/win_privileges_and_lock_resident.cpp`](../engines/basalt/src/win_privileges_and_lock_resident.cpp).

---

## 3. Windows 11 Memory Accounting & Working-Set Hygiene

### A. `MemAvailable` Fix — Include Reclaimable `MmSystemCacheWs` (`B1`, `+60–82%` decode)
- Unlike Linux `/proc/meminfo` `MemAvailable`, Windows `MEMORYSTATUSEX::ullAvailPhys` counts `Zero + Free + Standby` and **excludes `MmSystemCacheWs`** (`~6–8 GiB` of clean `.basalt`/`.gguf` file-cache pages held by the Windows Cache Manager).
- And `VirtualUnlock` stops at the first non-resident PTE in a sparse multi-hundred-GiB `MapViewOfFile` view, failing to release faulted pages!
- **Fix ([`engines/basalt/src/win_mem_available_and_reclaim.cpp`](../engines/basalt/src/win_mem_available_and_reclaim.cpp)):**
  1. Query `NtQuerySystemInformation(21 /*SystemFileCacheInformation*/)` via `ntdll.dll` and add `max(0, current_size - 512 MiB)` to `os_available_memory()`.
  2. Trim unlocked mapped view pages back to Standby via `SetProcessWorkingSetSizeEx(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1, 0)` (leaves `VirtualLock` and CUDA Host-VMM pinned tiers intact).

### B. Post-Load Working-Set Trim (`RustingStrata P7`, `4–20 GiB -> 12–33 MiB`)
- After uploading all-VRAM models from `.strata`/`.safetensors`/`.gguf`, call `SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1)` **only when `g_win_locked_bytes == 0`** (see [`engines/qfn/src/win_memory_nvml_dxgi_smb.cpp`](../engines/qfn/src/win_memory_nvml_dxgi_smb.cpp)).
- Drops idle process Working Set from multi-GB to **`12.4–33.5 MiB`** while keeping the model file warm in Windows Standby Cache for instant reloads!

---

## 4. WDDM VRAM Accounting, DXGI Shared Budget & `TdrDelay`

1. **NVML `MemV2` Physical Free VRAM (Fixes WDDM `110 -> 8 tok/s` Paging Cliff):**
   - On Windows 10/11 WDDM, `cudaMemGetInfo` reports a virtualized per-process budget without subtracting desktop D3D VRAM (`dwm.exe`, browsers) or ~550 MiB of WDDM driver-reserved memory.
   - Always query `nvmlDeviceGetMemoryInfo_v2` (matched by PCI bus ID; see [`engines/qfn/src/win_memory_nvml_dxgi_smb.cpp`](../engines/qfn/src/win_memory_nvml_dxgi_smb.cpp)) and keep an `800–1,450 MiB` physical WDDM reserve floor.
2. **DXGI Non-Local Shared-Memory Budget (`IDXGIAdapter3::QueryVideoMemoryInfo`):**
   - Windows WDDM caps CUDA host-pinned memory (`cudaHostRegister`) at roughly **~50% of physical RAM** (`~31.5 GiB` on 64 GiB DDR5) via `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL`. Query DXGI dynamically by adapter LUID so pinned host allocations stay cleanly inside WDDM's non-local budget and spill remaining RAM experts to unpinned/VirtualLock CPU tiers cleanly.
3. **Raise `TdrDelay` on Display-Attached GPUs:**
   - Long cold prefills (`128K–256K`) or heavy MoE sweeps on a display-driving GPU can hit Windows' 2-second Timeout Detection and Recovery (TDR) watchdog. Raise `TdrDelay` (DWORD, e.g., `30` or `60` seconds) under:
     `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` (reboot required).

---

## 5. Win32 Direct I/O, UTF-8 Paths, SMB Guard & Clean Ctrl+C

- **Overlapped Direct I/O + `thread_local` `HANDLE`/`EVENT` (`hy4`, `maya`, `basalt` PR `#711`):**
  - Open model/Engram files with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS` and reuse a `thread_local` RAII `OVERLAPPED` event (`CreateEventA`) — **never** call `CloseHandle(ev)` inside the read loop (fixes double-close `V03`) and **never** call `CreateFileW`/`CloseHandle` per token (`61 µs -> 3–5 µs`, `10–20×` faster).
- **Network / NAS / SMB Readahead Guard (`is_remote_file`, `RustingStrata P8`):**
  - Check UNC prefix (`\\server\share` / `\\?\UNC\...`) and `GetDriveTypeW(root) == DRIVE_REMOTE`; skip `PrefetchVirtualMemory` / pre-touch loops on network drives so NAS models aren't read twice!
- **UTF-8 File Open (`open_file_utf8`), `\\?\` Long Paths (`>= 248` UTF-16) & Ctrl+C Handler (`SetConsoleCtrlHandler`):**
  - Convert UTF-8 paths via `MultiByteToWideChar(CP_UTF8, ...)` + `_wfopen`/`CreateFileW` (prepending `\\?\` when UTF-16 length `>= 248` so deeply nested HuggingFace caches never hit Windows `MAX_PATH = 260`), and install `SetConsoleCtrlHandler` for clean subprocess interrupt teardown.
- **WDDM Immediate `cudaStreamQuery` Flush Rule (`Basalt PR #1040` + Phase 4 Guardrail):**
  - Flushing async copy/graph launches with `cudaStreamQuery(stream)` **from the same producer thread** immediately after `cudaGraphLaunch` eliminates WDDM command-buffer batching stalls (verified win in `basalt` and `inkling` `#1`).
  - **CRITICAL GUARDRAIL:** **NEVER** call `cudaStreamQuery` from a *second* concurrent polling/service thread on CUDA WDDM (live Maya A/B measured **`-38.1%`** decode and **`-60.8%`** warmup loss from cross-thread `CUcontext` mutex contention against main-thread graph launches!).
