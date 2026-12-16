# Serving Layer, Grammar/Tool Safety, Multi-Turn Continuity & Telemetry

These host-side and serving optimizations are **100% hardware-agnostic** (work on any GPU, CPU, OS, and model family) and fix real bottlenecks in agentic coding, structured outputs, high-speed SSE streaming, and observability.

---

## 1. Agentic Tool-Call & Structured Output Fixes (`RustingStrata P3` + Maya `#1412`)

1. **Per-Row `<tool_call>` Penalty Exemption (20-Line C++ Win):**
   - Applying `repetition_penalty > 1.0`, `frequency_penalty`, `presence_penalty`, or `DRY` *inside* `<tool_call>...</tool_call>` or `<|content_invoke_tool_json|>...<|end|>` actively forces models to corrupt repeated JSON keys, file paths, and code identifiers!
   - Track a lightweight per-row boolean state on emitted tokens across `sampling.hpp`, `generate.cpp`, and `ink_serve.h`, suspending all repetition/DRY penalties between the tool-call open and close markers using zero-allocation `thread_local` flat counts.
2. **DRY Sequence-Repetition Penalty:**
   - Supports `dry_multiplier`, `dry_base` (`1.75`), `dry_allowed_length` (`2`), and `dry_penalty_last_n`, scanning recent suffix matches bounded by sequence breakers (`\n`, `:`, `"`, `*`) to eliminate multi-line reasoning loops without hurting variable/identifier reuse.
3. **Bounded DoS-Safe `json_schema -> GBNF` Compiler & Validator (`scripts/gbnf_grammar.py`):**
   - Enforces hard compile and mask budgets (`MAX_SCHEMA_DEPTH = 32`, `MAX_GRAMMAR_CHARS = 64K`, `MAX_PARSE_STEPS = 200K` rejecting left-recursive grammars with HTTP `400`, `MAX_STACKS = 1,024`, `MAX_MASK_STEPS = 50M`, bounded `{m,n}` quantifiers) with a 256-bucket first-byte token index.
   - **Fast speculative path:** Check drafted / top-1 tokens against active GBNF stacks first (`O(token_bytes)` microseconds) and compute the full vocabulary bitmask only on grammar violations or stochastic sampling — avoiding the full speculative shutdown other engines suffer under grammar.
4. **Literal `<|tool_call|>` Protocol Injection Guard & Quoted `</think>` Parser Fix (Maya `#1412`):**
   - Reject literal `<|tool_call|>` injection attempts in user inputs with HTTP `400` (`reject_tool_protocol`) and ignore quoted `</think>` strings inside code/markdown explanations so reasoning parsers don't prematurely flip to content.

---

## 2. Reasoning & Multi-Turn Prefix Continuity

1. **`--preserve-thinking` (`STRATA_PRESERVE_THINKING=1`):**
   - Standard Qwen3/Qwen3.8 templates strip `<think>...</think>` from prior assistant turns on turn `N+1`, invalidating 100% of turn `N`'s cached KV + GDN state. Opt-in `--preserve-thinking` preserves `<think>` traces across multi-turn agentic tool loops so prefix caches stay hot (`0 ms` re-prefill).
2. **Model-Specific Thinking-Budget Wrap-Up (`V27` & `#6869`):**
   - Never inject hardcoded Qwen `\n</think>\n\n` when `thinking_budget` expires on non-Qwen models!
   - **Hy4-Flash:** Inject `</think:opensource>` (`Hy4OutputParser.wrap_up` + honor top-level `req["enable_thinking"]`).
   - **Inkling-2-Mini:** Inject native `<|end_message|><|message_model|><|content_text|>`.
3. **Live `POST /settings` Reasoning Effort (Incl. `"off"` Alias Fix, `RustingStrata 72e75bbee`):**
   - Supports switching default `reasoning_effort` (`none`, `off` → normalized to `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`) live at runtime without restarting the engine or reloading weights. Previously `POST /settings {"reasoning_effort": "off"}` returned HTTP `400` and was silently dropped from shared settings; fixed and live-verified against `strata-basalt.exe` (`#26`) in `de5ea33`.
4. **Dec 5 Cross-Stack Tool-Calling, Parser & Encoding Hardening (`a25df6c`):**
   - **Stray `<tool_call>` Inner-Opener Rescan (`TensorFold 339665212` + `14476f515`):** On malformed close, rescan `body` for a nearer inner opener instead of swallowing subsequent valid tool calls across all 4 serve stacks (`strata`, `basalt`, `maya`, `hy4f`).
   - **Qwen4 & Inkling Parser Fixes (`strata #8215/#8073/#7636/#7671/#7747/#7748`, `project-maya 1f4b7ed0`):** `QWEN4_EFFORT_SWAPS` loop recovery, inline `</think><tool_call>` recovery, Qwen4 `StormDetector` & `answer_salad`, Inkling extra-`}` `raw_decode`, and `PR #7546` (`tool_choice: "none"` no longer wipes KV cache to `0%` reuse!).
   - **Windows UTF-8 & Surrogate Safety (`project-maya 7035440f`, `basalt 647054a8`):** Sanitizes lone UTF-16 surrogates + `\r\n` CRLF tool params and reconfigures Windows `stdout`/`stderr` to UTF-8 (eliminating `cp1252` encoding crashes).
   - **Graceful `QUIT` Reload (`project-maya bc3b273d`) + Basalt `#1465`/`#1474`:** Uses `engine.close()` (`QUIT`) on context resize so persisted conversations save cleanly, and fixes code-fence/cancelled-slot/nested-JSON grammar edge cases.
5. **Phases 13–16 Serving, Tool-Call & Cache-Continuity Hardening (`fde35bb`):**
   - **Stripped-`<think>` Multi-Turn Cache Hits (`basalt` PR `#2470` + `#2471`):** `PMATCH ...:turn` + `respell_cap` (`clip=1`) matches multi-turn histories even when clients strip `<think>...</think>` blocks from earlier assistant turns (live-verified `COBALT-7741` / `ZEBRA-7491` recall PASS) without disabling thinking.
   - **Live Cache Reset Endpoint (`basalt #2576`):** `CACHE CLEAR` + `POST /v1/cache/clear` clears KV/prompt caches on demand without restarting the server.
   - **Malformed Tool-Call & Structured Output Recovery (`Tessera #3102`, `basalt 54a12eadb` / `39b6b0540` / `d0392782e` / `26ce5808f`, `ninfer 10fed7e8`):** Recovers `{`-prefixed malformed replayed tool-call JSON (`qwen4_encoding.py` & `ernie55.py`), retries Hermes trailing broken `<tool_call>` blocks, drops truncated Qwen4 `<tool_call>` outputs cleanly, fixes Qwen3.8 `#9` tool wrapping, supports bare-type `anyOf`/`oneOf` schema unions, and handles GLM nullable-string bare `null`.
   - **Inkling-2 Thinking-Budget & Cancel/Resume Fixes (`basalt` PR `#2519`, `#2491`, 5 `RESUME` fixes):** Eliminates empty answers when `reasoning_budget_tokens` expires under `--max-running 2` (live PASS on `#4`), fixes `BYIELD`+cancel hangs, and fixes 5 post-merge `RESUME` effective-cap bugs.
   - **O(N) Streaming, Windows Socket Hygiene & Responses API (`#2540–#2542`, `9bbf4e386`, `51746b7db`, `0b46683ff`, `b4e2f205f`):** Replaces quadratic string buffers + deep-copied tool dicts, short-circuits inactive grammar checks, adds Win32 TCP RST drain and `_watch_client` `DefaultSelector` busy-spin fix, adds Responses API reasoning summaries, and speeds up host BPE tokenization (`StringIdMap`) + SWAR JSON scanning + parallel XXH64.
   - **Atomic Prompt-Cache & Short-Prompt Checkpoints (`strata` PR `#9486` & `#9729`):** Makes `ConversationCache::put` atomic (`1,120` cases PASS) and adds `<8K` system-prompt checkpointing (`root_boundary.hpp`).
6. **Phase 17 Track 0 & Audit Waves 1–2 Serving Hardening (`e6023ac`, `100/100` patch hunks, `23/23` `test_wave2_fixes.py` + `18/18` `test_phase17_fixes.py` PASS):**
   - **DS4.1 Unclosed `</｜DSML｜invoke>` Flush (`0.1`, `vllm #71698`):** Flushes active tool calls when `</｜DSML｜calls>` or a new `invoke` arrives without a closing tag, stopping silently dropped DS4.1 `#15` tool calls.
   - **Hy4-Flash Bare `</think>` Fallback Close (`0.2`, `wavecut`):** Accepts bare `</think>` in `Hy4Rewriter` so answers/tool calls never stay trapped inside `reasoning_content` on `#13`.
   - **PNG `eXIf` Orientation (`0.3`) + SSE Error/`[DONE]` Flush (`0.4`, `basalt #2764`) + Atomic `_SPAWN_LOCK`/`_ENDING` Latch (`0.5`, `project-maya 97d1222f`):** Fixes sideways PNGs sent to ViT, prevents truncated/hanging SSE streams on errors, and stops Maya/Hy4 shutdown-vs-restart races from orphaning 30 GiB VRAM engines.
   - **Eliminated `O(N²)` Streaming Rescans (`0.6`, `basalt #2532`) + Ecosystem Endpoints (`0.7`):** Linear-time `StopMatcher`/`CodeTracker`/`ToolMarkupHold`, media token counting in Anthropic `/v1/messages/count_tokens`, Anthropic `thinking.display`, Responses `agent_message`, `/v1/models` `supported_efforts`, `--reasoning-wrap-up bare`, and `>4 GiB` disk convcache streaming (`#22–#28`).

---

## 3. High-Speed SSE Transport & Ecosystem Endpoints

- **SSE `TCP_NODELAY` (`V11`, Eliminates 40 ms Nagle Stalls):**
  - Python's `socketserver.StreamRequestHandler` leaves `disable_nagle_algorithm = False` by default. At `170–645 tok/s`, Windows delayed-ACK + Nagle batches small per-token SSE `send()` calls into stuttering 40 ms bursts. Setting `disable_nagle_algorithm = True` on the HTTP handler fixes streaming latency instantly.
- **Full Endpoint Parity (`scripts/run_server.py`):**
  - OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/models`), Anthropic (`/v1/messages`, `/v1/messages/count_tokens`), `llama-server` drop-ins (`POST /tokenize`, `POST /detokenize` with 32-bit token bounds), plus `/health` and `/metrics`.

---

## 4. Observability: Go TUI Launcher & 7-View Live Monitor

- **Cross-Compiled Go TUI (`tui/llm-tui.exe`):** Single-key profile switching across all **28 consolidated Vision-ready live-measured profiles (`#1–#28`, `e6023ac`, `0` unmeasured)**, live GPU VRAM/temp/power/`tok/s`/draft-acceptance header, exact PID/path-isolated shutdown, load-time `--lora` alias support (`hermes`/`omp`), and `FileStream`-polled live log tailing (works cleanly over UNC/network shares).
- **7-View Strata Monitor (`<0.1 s` launch, headless `-Once` / `-Json` supported):**
  1. `Overview` (hero `tok/s` sparkline, TTFT/TPOT, 4-tier expert residency bar, GPU/CPU/PCIe strip)
  2. `Engine` · 3. `Speculative` (`DFly2`/`DFlash2`/`MTP-4`/`Suffix` acceptance & tokens/step) · 4. `Memory` (VRAM trunk + `vcache` + pinned DDR5 + KV + SSD) · 5. `Requests` · 6. `Benchmark` · 7. `Hardware` (NVML clocks/power/temp + live **PCIe Gen5 x16 MB/s**).
- **Split Host-Wait Diagnostics (`V06`):** Always separate `t_spin` (GPU doorbell wait), `t_miss_host` (DMA/LFU submission), and `t_cpu_only_wait` (`cpu.wait()`), and log per-request `[spec]` deltas separately from lifetime process counters so telemetry never misattributes GPU compute to CPU stalls.
