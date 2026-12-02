# Multimodal GPU Vision Without Paying Idle VRAM Tax

Naively keeping a `1–6 GiB` Vision Transformer (`mmproj` / SigLIP2 / ViT) permanently resident in VRAM steals hundreds of hot MoE expert slots or forces KV eviction on **text-only turns** (95%+ of typical coding/chat traffic). Across all 5 engines, we eliminated idle vision VRAM while keeping image encoding at **`15–60 ms`** on GPU and preserving **100% post-image speculative decoding**.

---

## Five Zero-Idle-VRAM Vision Patterns

| Engine | Vision Architecture | Idle Text VRAM | Image Encode / Post-Image Speed | Key Pattern |
| :--- | :--- | :---: | :--- | :--- |
| **Inkling** (`#1–#7`) | 23-layer CUDA BF16 Tensor-Core ViT | **`0 MiB`** (until 1st image) | **`15.1 ms`** (`640×480`) · **`60.6 ms`** (`1280×960`) vs `2,626 ms` CPU (`rel_rms=0.012`) | **Lazy upload + phase-liveness scratch union + `Q_CHUNK=512` chunked batched attention + 16-entry FNV-1a `ImageEmbedCache`** |
| **Maya** (`#35`) | Subprocess `strata-maya-vision.exe` (`mmproj-F16.gguf` `1.14 GB`) | **`0 MiB`** | **`22.7 tok/s`** image turn → **`38+ tok/s`** follow-up text | **`VLEND` / `VRECLAIM` expert-tail borrowing** (`--prefill 16384` shrinks borrowed expert tail from `6.68 GiB` / `882` experts) |
| **Hy4-Flash** (`#29`) | Native GPU Tensor-Core SigLIP2 (27L) | **`0 MiB`** | **`~5–20 ms`** encode · **`52.9 tok/s`** vision · **`54.4–61.6 tok/s`** text (`62.7%` post-image `DFly2` acc) | **cuBLAS FP16 TC ViT (`V28`) + immediate `vcache_regrow_vram()` after `venc.unload()` (`V25`) + scalar M-RoPE `rope_delta` keeping CUDA Graphs & `DFly2` active (`V26`)** |
| **Q35 Dense** (`#22`, `#32`) | Elastic `SafeVision` (`mmproj-F16`) | **`0 MiB`** | **`56.2 tok/s`** vision · **`67.1+ tok/s`** text | **NVML `1,450 MiB` physical WDDM headroom floor** so on-demand `980 MiB` GPU ViT never triggers WDDM paging |
| **QFN & Basalt** (`#15–#19`, `#25`, `#27`, `#37–#39`, `#44`) | On-demand `strata-vision.exe` / dynamic in-engine BF16 ViT | **`0 MiB`** | **`27.8 tok/s`** (`#44` 96L Looped) · **`16.5 tok/s`** (`#37` 242G DS41) | **Isolated subprocess or dynamic unload** + incompatible sibling `mmproj-*.gguf` auto-skip (`RustingStrata P8`) |

---

## Crucial Implementation Details (Applies to Any Multimodal Engine)

1. **Phase-Liveness Workspace Union + Query Chunking (`inkling`):**
   - Alias mutually exclusive ViT scratch buffers (`patch`, `qkv`, `attn`, `mlp`, `merge`) in a single 256-byte-aligned union (`union_bytes = max(...)`).
   - Chunk batched self-attention along the query axis (`Q_CHUNK = 512`) so scratch scales **$O(S)$** instead of $O(S^2)$ up to `4096×4096` images.
2. **Content-Hashed `ImageEmbedCache` + Raw Image SHA-256 Cache Before PIL Normalize (`Basalt PR #1082`):**
   - Hash raw input image bytes with SHA-256 **before** PIL decode & PNG re-encode (`compress_level=1`), skipping redundant PNG compression on repeated multi-turn images (shipped in `basalt` and `maya`, `176/176` server tests pass).
   - Hash `(grid_h, grid_w, pixel_values)` with FNV-1a into a 16-entry / `512 MiB` LRU cache (`ImageSpan {start, len, hash}`). Multi-turn GUI/browser agents that resend screenshots skip re-running ViT **and** keep `prompt_ckpt` KV cache hits intact!
3. **Never Permanently Drop Speculative Decoding After an Image (`hy4` `V26`):**
   - For all generated text tokens after an image (`p0 >= vis->tab_n`), 3D M-RoPE collapses to a **uniform scalar shift `idx + pos.delta`** across all 3 axes.
   - Pass scalar `rope_delta` into both the target verify CUDA Graph (`DevStepArgs`) and the drafter (`DevDraftArgs`), and restrict slow 3D M-RoPE table lookup strictly to `p0 < vis->tab_n`. Restores `100%` CUDA Graph + `DFly2`/`DFlash2` speed after images (`52.9 -> 64+ tok/s`) and fixes silent `k_pe` RoPE corruption!
4. **Always Reclaim Borrowed Expert Slots (`hy4` `V25`, `maya` `VLEND`/`VRECLAIM`):**
   - If you release `1.25–6.68 GiB` of dynamic VRAM expert cache (`vcache_release_vram` / `VLEND`) to run ViT, immediately call `vcache_regrow_vram()` / `VRECLAIM` right after `venc.unload()` so subsequent text turns don't run crippled with 440–882 missing VRAM experts for the rest of the session.
5. **Vision URL SSRF Guard (`scripts/run_server.py`):**
   - When accepting `image_url` HTTP(S) links, block loopback/private/link-local/cloud-metadata IPs using DNS-pinned socket connections (preventing DNS-rebinding bypasses) and restrict `file://`/local paths when bound non-loopback.
