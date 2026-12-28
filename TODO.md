# Optimization roadmap — Drafts on Two Clocks

Status legend: `[ ]` pending · `[~]` in progress · `[x]` done

## 0. Baseline artifacts and deliverables
- [x] Static-slot KV cache, batched exact forward, packed prefill, adaptive chunking, chained block-hash prefix reuse
- [x] `@torch.inference_mode()` fix for T4 OOM (commit `92ca400`)
- [x] T4 practice measurements: exact 1.000, Burst p95 TTFT 4.26×, Pressure p95 worst gap 3.58× (commit `ebf0377`)
- [x] `README.md` reproduction command, `report.pdf`, `results/practice.json`, `results/canary.json`
- [x] Save current `results/practice.json` as fixed reference before tuning

## 1. Benchmarking / profiling harness (current focus)
- [x] `benchmark/profile_shapes.py` — CUDA-event + host timings of `batch_forward` across decode/prefill/ragged shapes; SDPA backend and `GQA_EXPAND` matrix; optional `torch.profiler` kernel breakdown
- [x] `benchmark/step_trace.py` — per-step JSONL for a real replay: ms, batch/chunk sizes, queue depth, commits, counters, and per-request TTFT/gaps
- [x] `benchmark/sweep.py` — `IIPC_*` env-knob grid runner writing `results/sweep.jsonl` without touching `results/practice.json`
- [x] Run profiling pass on Colab T4 (`results/profile-shapes.json`, `results/step-trace-pressure.json`, `results/sweep.jsonl`)
  - `host ≈ cuda` (within 0.05 ms): GPU kernels dominate, not Python enqueue
  - `decode_b8` = 42–44 ms, `prefill_4x128` = 77 ms, `prefill_1x512` = 78 ms; `GQA_EXPAND=1` (explicit `repeat_kv`) is 5–10% faster than `enable_gqa=True` and enables the sm75 `fmha_cutlassF_f16_aligned_32x128_rf_sm75` fused kernel
  - `torch.profiler` decode_b8: `aten::copy_` 20.8 ms (23%) from ~448 per-job KV writes + `aten::index` 6.8 ms (7.5%); GEMMs 40.9 ms (45%), attention 15.7 ms (17%)
  - Pressure worst gap 130.7 ms occurs on `(n_decode=7, prefill_tokens=256)` steps: ~44 ms decode forward + ~85 ms prefill forward serialized
  - `JITTER_MS` sweep (20/40/60/80/120): all exact 1.000 and guard-passing; 20 gives best Pressure gap (97.6 ms), 120 gives best Burst TTFT (1683 ms) but Pressure regresses to 209.9 ms

## 2. Execution / kernel experiments (ranked)
- [x] Vectorized KV writes (`IIPC_VEC_WRITE=1` now default): one scatter kernel per layer instead of ~448 per-job copies; T4 A/B at 3 trials: Burst 1809.6 → 1651.8 ms, Pressure 108.4 → 97.0 ms (JITTER=20), exact 1.000, guards pass
- [x] Hybrid single-forward decode+prefill (`IIPC_HYBRID=1`) — **ruled out, measured regression**: Burst 1651.8 → 3411.3 ms (2.07×), Pressure 97.0 → 365.0 ms (3.76×) despite fewer forwards (73→56, 101→62), because padding q_len=1 decode rows to q_max=128 inflates QKV/GEMM and attention work 128×
- [ ] SDPA backend matrix: `EFFICIENT_ATTENTION` vs `MATH`, `repeat_kv` vs `enable_gqa=True`
- [ ] Mask-free decode forward (q_len=1): explicit score/bias/softmax/bmm instead of masked SDPA
- [ ] Length bucketing for prefill packing (reduce `q_max` padding waste)
- [ ] CUDA graphs / `torch.compile` with fixed shape buckets pre-captured in warmup (only if profile shows CPU launch overhead dominates)
- [x] Layer-level yielding implemented (`batch_forward_staged` + `IIPC_YIELD_LAYERS`), awaiting T4 A/B

## 3. Scheduler / admission sweeps
- [x] `IIPC_JITTER_MS` 20 / 40 / 60 / 80 / 120 baseline sweep (20 and 60 best; 120 hurts Pressure gap)
- [ ] `IIPC_CHUNK_ALIGN` 32 / 64 / 128 × `IIPC_YIELD_LAYERS` 0 / 14 sweep (next T4 run)
- [ ] `RESERVE_*`, `BANK_MAX_MS`, `MAX_IDLE_CHUNK`, `PREFILL_PACK` sweeps
- [x] Admission order (`IIPC_ADMIT_ORDER=fifo|shortest`) — **ruled out, shortest regresses**: Burst 1713.8 → 1888.1 ms, forwards 74 → 78 at JITTER=20; FIFO stays default (delaying long prompts directly hurts the max-TTFT p95 with 12 requests)
- [x] Early decode emission (`IIPC_EARLY_EMIT=1` default): neutral alone (Burst 1669.3 → 1726.8 ms, Pressure 111.3 → 113.6 ms), essential for yielding
- [~] Layer-level yielding (`IIPC_YIELD_LAYERS=0` default, 14 best): staged prefill forward yields mid-layer-stack so a second decode forward/emit runs between the two halves; exactness 1.000 on all 9 T4 configs. With EARLY_EMIT=1, YIELD=14 cuts Pressure gap 113.6 → 71.4–75.7 ms (~1.55×) but regresses Burst TTFT 1726.8 → 1991.7 ms (~15%); step trace confirms worst gap 73.9 ms with 2 decode passes per heavy step. Kept off until alignment sweep shows a better Burst/Pressure tradeoff
- [~] `IIPC_CHUNK_ALIGN` 32 / 64 / 128: finer prefill chunks reduce jitter miss without adding an extra decode forward; T4 A/B pending (tiny CPU: align=32 cuts Pressure gap 111 → 54 ms but doubles forwards)"}
- [ ] Keep decode-first scheduling (prefill-first is ruled out: long steady-stream stalls)

## 4. Prefix reuse validation
- [ ] Synthetic ≥128-token shared-prefix trace: verify exactness and measure gain
- [ ] Decide `PREFIX_SLOTS=0` vs `2..4` and `PREFIX_BLOCK=64` vs `128` for hidden traces

## 5. Guardrails for every experiment
- [ ] Canary `[16, 13, 220, 16]` and `exact_fraction == 1.000` on all 3 trials × 2 workloads
- [ ] Burst makespan ≤125% baseline; Pressure makespan and p95 TTFT ≤125% baseline
- [ ] Peak <~10 GiB (14.6 GiB T4), replay <90 s, no hardcoded public-fixture parameters
- [ ] Regenerate `results/practice.json` and `report.pdf` only from the final chosen commit via the documented command

## 6. Explicitly ruled out (with reasons)
- [x] Intake SPSC ring / spin-wait / pinned threads — judge calls `step()` synchronously; no control over driver threading
- [x] Paged KV blocks — static slots cost ~182 MiB and need no compaction
- [x] EDF / least-slack deadline — requires inventing a deadline; lower value than shortest-remaining-prefill
- [x] Radix tree / Bloom filter / B-tree prefix index — ≤8 active requests, chained block hashes suffice
- [x] 0.5B draft / token-lookup speculation — exactness requires target verification; decode is already batched
- [x] Custom CUDA / C++ / Rust — only if profiling proves Python dispatch is still the bottleneck after graph/backend work
