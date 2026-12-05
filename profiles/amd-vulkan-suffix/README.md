# Confirm longer suffix drafts on Radeon 8060S

On a Ryzen AI Max+ 395, extending a speculative draft after a 32-token exact match raised Laguna's median generation speed from 53.20 to 76.15 tok/s on a one-line edit. The full request fell from 5.45 to 4.23 seconds. A fresh HumanEval coding problem took 3.52 seconds in both configurations. The workload determines whether a wider verification batch pays for itself.

## Hardware and serving conditions

- Radeon 8060S integrated GPU, 96 GiB GPU allocation, Debian 13, Mesa RADV Vulkan. All target and draft layers were on Vulkan0.
- Laguna-S-2.1-UD-Q5_K_M (three shards), BF16 Laguna DFlash, Q8_0 K/V, Flash Attention on, one slot, 262,144-token capacity, batch 2,048, microbatch 512, 16 CPU threads.
- Downstream llama.cpp based on `d3c3e242`, with Laguna DFlash support and a request-scoped adaptive draft governor. Both arms had the same weights, tokenizer and server settings except for the draft policy and the sampler-clone cleanup described below. [Base llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/d3c3e242c16b8cbf51400fad410cd69b22d64f35)
- Each timed request used a fresh chat, disabled prompt reuse and reported zero reused tokens. Greedy requests used seed 12345. The sampled coding check used temperature 0.7, top-p 0.95 and seeds 23, 41 and 79. Short fixtures had three requests per arm. Long edit and IFEval had one each. The arms ran in separate processes. The final comparison reused the identical recorded short-window control from the 16×64 comparison.

## Generation speed and request time

| Task | Short tok/s | Confirmed tok/s | Short wall (s) | Confirmed wall (s) | Passes per arm |
|---|---:|---:|---:|---:|---:|
| Copy source exactly | 56.21 | 100.24 | 5.16 | 3.50 | 3/3 |
| Return an approved version | 57.82 | 108.85 | 5.49 | 3.72 | 3/3 |
| Change one line | 53.20 | 76.15 | 5.45 | 4.23 | 3/3 |
| Change every line | 48.64 | 48.73 | 5.74 | 5.72 | 3/3 |
| HumanEval/6, greedy | 46.39 | 46.53 | 3.52 | 3.52 | 3/3 |
| HumanEval/6, sampled | 46.49 | 46.50 | 3.51 | 3.51 | 3/3 |
| One-line edit, 7,116 input tokens | 49.98 | 71.87 | 20.84 | 19.56 | 1/1 |
| IFEval/1000 | 22.83 | 22.74 | 22.68 | 19.49 | 1/1 |

Cells show medians. Generation speed comes from the server, wall time from the client. Source edits passed byte-for-byte checks. HumanEval/6 returned the same code across both arms and all six requests per arm. Both instruction outputs passed, but the candidate wrote 335 words versus 384, accounting for part of its wall-time difference. The long edit spent 16.51 seconds in candidate prefill. These measurements cover one APU and two public benchmark items. Full Pi sessions, occupied 256K contexts and CUDA engine throughput remain unmeasured here. [Per-request measurements and output hashes](trials.csv)

## When to widen verification

The existing short profile looks up eight exact tokens and proposes at most seven. On a miss, DFlash handles new text. The candidate keeps that lookup first. If it finds a short match, the request permits more than seven proposals, and the adaptive window is healthy, try the native matcher with a 32-token key and a maximum of 64 following tokens. The native matcher also needs at least 32 available continuation tokens. If the longer lookup fails, keep the short proposal. The target verifies every token. [Measured matcher excerpt](confirmed-suffix.h) · [Native lookup](https://github.com/ggml-org/llama.cpp/blob/d3c3e242c16b8cbf51400fad410cd69b22d64f35/common/ngram-map.cpp)

Integration points in the tested downstream server:

1. In `common_speculative_impl_ngram_simple::draft`, use the confirmed lookup for this hybrid profile. The coordinator clips its result to the request, context and output budgets. Keep the neural proposal cap at seven.
2. In the single-slot server, reserve room for the proposals plus the anchor. Pass the larger ceiling only for exactly the two active drafters `ngram-simple,draft-dflash`. Ignore the parser's `none` sentinel when counting active types.
3. Give the existing governor credit proportional to acceptance. A wide batch with `a` acceptances and `p` proposals contributes `floor(7*a/p)` acceptances out of seven at full neural width. Short-window cooldown stays available when yield is low.
4. In the target verification loop, clone the sampler only when partial acceptance can require a checkpoint restore. The tested backend needs that clone for full rollback, or for a recurrent draft exceeding its stored sequence snapshots. The measurements include this change. Its individual throughput contribution was not isolated.

The baseline used `--spec-draft-n-max 7 --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 8` with a seven-proposal serving limit. The candidate changed the last two flags to `32` and `64` and used the policy above. Changing these flags on stock llama.cpp does not implement the two-stage lookup or the adaptive serving limits. The matcher excerpt follows this repository's convention of publishing the transferable portion of a downstream implementation.

## Two variants worth checking before adopting a larger window

| Draft policy | Copy tok/s | One-line edit tok/s | Fresh code tok/s | IFEval/1000 |
|---|---:|---:|---:|---|
| Eight-token key, up to 32 proposals | 76.98 | 57.36 | 43.22 | Failed the 300-word minimum with 282 words |
| Sixteen-token key, up to 64 proposals | 95.69 | 80.21 | 38.74 | Passed |
| Short lookup followed by 32-token confirmation | 100.24 | 76.15 | 46.53 | Passed |

The 16-token key produced the fastest one-line edit, but it proposed 169 tokens on greedy HumanEval/6 and accepted 89. The short control proposed 112 for the same 89 acceptances. Its generation speed was 46.39 tok/s. Exposing both counts makes the extra verification work visible. Five explicit request-cap settings, a five-token output budget and a schema-constrained copy also passed on the final profile. The JSON copy accepted 131 of 163 proposals. [All three alternatives and both recorded controls](trials.csv)

A separate earlier A/B measured host-side expert telemetry. Disabling a synchronous per-routing-layer readback raised copy generation from 43.76 to 51.43 tok/s (two requests per arm) and 4,096-token prefill from 463.88 to 495.20 tok/s (one per arm). Both used neural drafting alone. An opt-in observer can still collect expert counts during diagnostics. These runs used a different baseline from the suffix comparison. [Observer measurements](observer.csv)

## Replay

Point the runner at each already-configured server in turn. It uses Python's standard library, sends five synthetic copy/edit tasks and returns a nonzero exit status on a wrong answer, model mismatch or cache reuse. `LLAMA_API_KEY` is optional. It writes generated-token counts, proposal and acceptance counts, output hashes and client wall times. Downloading public benchmark datasets or executing model-generated code is unnecessary for these five tasks.

```sh
python3 profiles/amd-vulkan-suffix/replay.py --arm short --model laguna-s-2.1-q5 \
  --url http://127.0.0.1:8080/v1/chat/completions > short.csv
# Repeat on the server configured for the two-stage policy with --arm two-stage.
```

In `trials.csv`, `short-early` is the control for `8x32`. `short` supplies the shared control for `16x64` and `two-stage` and is stored once. For sampled coding the trial column is the seed. The archived long edit ran once per arm. The replay tool repeats it along with the other four fixtures, so readers can estimate its variability on their hardware.

Run the following boundary test against a built llama.cpp tree at the pinned revision. Set `LLAMA_SRC` to the source tree and `LLAMA_LIB` to its shared-library directory.

```sh
c++ -std=c++17 -I"$LLAMA_SRC/common" -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  profiles/amd-vulkan-suffix/matcher_test.cpp -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" \
  -l:libllama-common.so.1 -l:libllama.so.1 -l:libggml.so.1 -l:libggml-base.so.1 -o /tmp/check-confirmed-suffix
/tmp/check-confirmed-suffix
```

## Separate CPU check of the Basalt excerpt

The Basalt change discards lower-band candidates before the vote. It removes a band field, a counter and two band checks inside the voting loops. It preserves order among the remaining occurrences, including the original tie break. A differential harness supplies both implementations with the same slots and token histories. Five boundary cases and 10,000 seeded histories agreed on the proposal length, output tokens and recorded match length. The harness stubs table lookup and measures `propose()` with supplied slots.

On one Zen 5 CPU core, the median nanoseconds per proposal went from 129.6 to 120.4 on mixed-length occurrences, from 78.4 to 70.5 on short occurrences and from 212.5 to 163.9 on long ones. Each sample covered 192 fixtures × 160 repetitions. Old and new ran in alternating order for ten measured pairs following warm-up. These host timings cover the excerpt in isolation. The Vulkan inference above uses llama.cpp's native matcher. [CPU trials](../../engines/basalt/tests/consensus_cpu.csv)

```sh
git show 75df475:engines/basalt/src/suffix_drafter_consensus.cpp > /tmp/basalt-before.cpp
c++ -std=c++17 -O3 -DBEFORE='"/tmp/basalt-before.cpp"' \
  engines/basalt/tests/consensus_parity.cpp -o /tmp/basalt-consensus
/tmp/basalt-consensus
/tmp/basalt-consensus --bench
```

*(Post-merge note: `engines/basalt/src/suffix_drafter_consensus.cpp` and live `basalt-repo/src/spec/suffix_drafter.cpp` were updated with a 3-line `size_t seen[2 * WAYS]` deduplication guard so resetting `nc = 0` on a higher band never re-scans previously checked lower-band positions across `slots[0]` / `slots[1]`.)*

---

## RTX 5090 CUDA (`sm_120a`) Replication of the Exact `replay.py` Fixtures

To compare against the Radeon 8060S Vulkan MoE measurements from the opposite hardware regime, all five exact `replay.py` source-edit fixtures plus HumanEval/6 (greedy and sampled seeds `23, 41, 79` at `T=0.7, top_p=0.95`) were run live on a single **RTX 5090 (`32 GiB` GDDR7, `sm_120a`)** serving **`strata-basalt.exe` Profile `#10` (`Qwen3.8-27B QUASAR NVFP4 256K`, embedded `DFlash2`, `INT8` KV)** with `--prompt-cache 0 --conversation-cache-disk-mib 0` (`cache_n == 0` verified on every request, medians of 3 trials per speculated arm).

All five source-edit fixtures passed **100% byte-for-byte (`3/3`)** with **identical output token counts (`214, 220, 217, 214, 217`) and bit-identical SHA-256 hashes** to `trials.csv`:

| Fixture (`cache_n = 0`) | Radeon 8060S (`short → two-stage`) | RTX 5090 `--spec 0` | RTX 5090 `--spec 8` DF2 | RTX 5090 `--spec 16` DF2 | RTX 5090 `--spec 16` + Suffix-3 | Wall (`--spec 16 + Sfx3`) |
|---|---:|---:|---:|---:|---:|---:|
| `copy` (`214` out, `f54486d9`) | `56.21 → 100.24` (`3.50 s`) | `91.4 tok/s` | `540.5 tok/s` | `889.4 tok/s` | **`959.2 tok/s`** | **`0.318 s`** |
| `repeat-edit` (`220` out, `078f2261`) | `57.82 → 108.85` (`3.72 s`) | `90.5 tok/s` | `542.5 tok/s` | `871.6 tok/s` | **`998.6 tok/s`** (peak `1,023.7`) | **`0.325 s`** |
| `one-line-edit` (`217` out, `92344151`) | `53.20 → 76.15` (`4.23 s`) | `90.6 tok/s` | `558.7 tok/s` | `863.2 tok/s` | **`897.4 tok/s`** | **`0.345 s`** |
| `many-edits` (`214` out, `eeef0708`) | `48.64 → 48.73` (`5.72 s`) | `91.8 tok/s` | `547.3 tok/s` | **`871.0 tok/s`** | `858.4 tok/s` | **`0.342 s`** |
| `long-edit` (`7.1K` in, `217` out) | `49.98 → 71.87` (`19.56 s`) | `88.4 tok/s` | `521.9 tok/s` | **`805.5 tok/s`** | `748.0 tok/s` | **`0.776 s`** (`423 ms` pf) |
| HumanEval/6 greedy | `46.39 → 46.53` (`3.52 s`) | — | `507.2 tok/s` | `696.9 tok/s` | **`708.6 tok/s`** | **`0.237 s`** |
| HumanEval/6 sampled (`23/41/79`) | `46.49 → 46.50` (`1` hash) | — | `496.1` (`3` hashes) | `677.6` (`3` hashes) | **`692.3`** (`3` hashes, `4/4` parity/seed) | **`0.245 s`** |

### Architectural Contrast & Follow-Up Findings
- **Why Dense 27B Blackwell has no `K=16` valley (while Radeon 8060S MoE does):** On `copy`, Radeon 8060S MoE per-step verify latency climbs from `42.6 ms` (`cap-0`, `1.00×`) → `131.0 ms` (`cap-7`, `3.07×`) → `235–273 ms` (`cap-16`, `5.52×–6.40×`, creating the `56.3 → 53.5 tok/s` valley before flattening at `cap-24..64`). On RTX 5090 Dense 27B Tensor Cores, `T = 1 → 8 → 16` scales only `10.94 → 13.65 → 15.04–15.94 ms` (`1.00× → 1.25× → 1.37–1.46×`), so `--spec 8 → 16` wins unconditionally everywhere (`+37%` to `+59%`!), and adding `--suffix-draft` adds another `+4%–+15%` on copy/repeat/one-line-edit.
- **Noisy long prompts still validate confirmation gating on CUDA:** On `long-edit`'s 420-line archive, `--suffix-draft 3` proposed 15 extra tokens and dipped `805.5 → 748.0 tok/s` (`-7.1%`). On Sparse MoE (`Inkling-2-Mini` 128×8 `--spec 12`), `--suffix-draft 3` delivered a much larger `+26%–+29%` boost on copy/edit prompts, mirroring the Radeon MoE pattern.
- **Open follow-up checks noted on PR #1:** (1) Isolate conditional sampler cloning on `IFEval/1000` (which diverged 4 ways across arms) vs benign RADV batch-size FP drift; (2) test sampled parity at higher entropy (`T=0.8, top_p=1.0, top_k=0`) since `sampled-coding` collapsed to identical greedy hash `c249ca04...` across all 30 runs at `T=0.7, top_p=0.95`.
