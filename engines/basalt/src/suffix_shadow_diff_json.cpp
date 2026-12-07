// Extracted optimization: Lazy DiffMirror + JsonCopy Shadow Suffix Proposers
// Source paths:
//   - basalt-repo/include/basalt/spec/suffix_drafter.hpp (ShadowCodec + ShadowIndex + DiffCue)
//   - basalt-repo/src/spec/suffix_drafter.cpp (lazy build, cue scanning, automatic independent backoff)
//   - basalt-repo/src/program/serve/{state.hpp,protocol.cpp,session_engine.cpp} (thread-safe wiring)
// Origin: Ported from MiaAI-Lab / ashhart/TensorFold `diff_mirror.zig` and `json_copy.zig`.
// Effect (RTX 5090 #24 live HTTP, isolated BASALT_SUFFIX_SHADOW=1 vs 0, T=0 seed=42, 100% SHA match):
//   - Unified Diff edit (1,314 tok): 873.7 -> 1,103.6 tok/s (+26.3% engine / +27.9% wall)
//   - JSON File Write   (1,238 tok): 656.1 -> 1,066.6 tok/s (+62.6% engine / +54.8% wall)
//   - Prose / non-cue workloads: 0 B allocated, <10 ns/token incremental cue scan.
// Killswitch: BASALT_SUFFIX_SHADOW=0

// Key Design Invariants:
// 1. Decoupled `ShadowCodec{ctx, piece(ctx, id), encode(ctx, text, out)}` avoids any circular library
//    dependency from `spec` onto `program::Tokenizer`. Guard `encode()` with a dedicated mutex because
//    the stdin protocol thread also calls `text_tokenizer.encode()` concurrently.
// 2. Call `sfx->set_prompt_len(prompt_tokens)` at decode start so cue scanners inspect ONLY generated
//    tokens past the prompt (ignoring prompt formatting or bare Markdown `---`).
// 3. `DiffMirror` cue triggers on `@@`, (`--- ` && `+++ `), or (`\n-` && `\n+`); lazily decodes up to
//    the last 16,384 prompt tokens, prefixes every line with `' '` and `'-'` separated by sentinel `-1`,
//    re-tokenizes, and indexes trigrams.
// 4. `JsonCopy` cue triggers on literal `\n` or `\"` across token boundaries (`prev_bs`); lazily escapes
//    `"`, `\`, `\n`, `\r`, `\t` over the last 16,384 prompt tokens, re-tokenizes, and indexes trigrams.
// 5. Pick whichever of {raw SuffixDrafter, DiffMirror, JsonCopy} yields the strictly longest backward
//    match (ties stay with raw SuffixDrafter). Track each shadow's last proposed first token at
//    `last_prop_pos` to drive independent 4-miss -> 16-round silence backoff automatically.
