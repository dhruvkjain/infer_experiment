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
  - ~~`host ≈ cuda`: GPU kernels dominate, not Python enqueue~~ **Retracted**: `time_call` reads the host clock after `synchronize()`, so the two match by construction. Measured properly, small decode is limited by the CPU launching kernels (see 1b)
  - `decode_b8` = 42–44 ms, `prefill_4x128` = 77 ms, `prefill_1x512` = 78 ms; `GQA_EXPAND=1` (explicit `repeat_kv`) is 5–10% faster than `enable_gqa=True` and enables the sm75 `fmha_cutlassF_f16_aligned_32x128_rf_sm75` fused kernel
  - `torch.profiler` decode_b8: `aten::copy_` 20.8 ms (23%) from ~448 per-job KV writes + `aten::index` 6.8 ms (7.5%); GEMMs 40.9 ms (45%), attention 15.7 ms (17%)
  - Pressure worst gap 130.7 ms occurs on `(n_decode=7, prefill_tokens=256)` steps: ~44 ms decode forward + ~85 ms prefill forward serialized
  - `JITTER_MS` sweep (20/40/60/80/120): all exact 1.000 and guard-passing; 20 gives best Pressure gap (97.6 ms), 120 gives best Burst TTFT (1683 ms) but Pressure regresses to 209.9 ms
- [x] `benchmark/ab_sweep.py` — loads the model once and interleaves configs in shuffled rounds, always checks tokens against a baseline run in the same process, and prints min–max spread
- [x] Harness fixes: `sweep.py` now compares tokens with the baseline in `results/practice.json` (it never did before); `step_trace.py` no longer doubles `n_decode` and reports `decode_passes`

## 1b. T4 session 2026-12-30 (commit `7f298dd`, 5 interleaved rounds per config)
**Exactness, fix before any more tuning**
- [x] **FP16 near-tie flips a token** (fixed by exact mode, see 1c). Pressure `s0` token 15 has top-2 logits 24.2344 and 24.2188, exactly one FP16 step apart, so batch shape decides the winner. One wrong request fails exactness and makes that trace ineligible for latency points
  - `YIELD_LAYERS=14`: wrong in 13 of 13 Pressure runs. `MAX_IDLE_CHUNK=256`: 9 of 13, depending on the schedule. `JITTER_MS=80`: wrong in at least 1 of 5
  - The old defaults were exact in every run, but only by luck of the trace: see the flip rate in 1c
- [x] **KV pool was uninitialised** (`torch.empty` in `engine/cache.py`). NaN or Inf left in reused memory leaks through masked positions. T4 pools were clean in all observed runs, but filling with NaN drops exactness to 0.167, and it happened naturally on CPU (0.33–0.42). Fixed with `torch.zeros`
- [x] `IIPC_VEC_WRITE=0` crashed (`UnboundLocalError: write_b` in `_prepare`); fixed
- Earlier `sweep.py` results saying "exact 1.000" were **never checked**: it ran without a baseline, and `exact_fraction` returns 1.0 in that case. `results/practice.json` is unaffected

**Where the time goes**
- Decode is CPU-bound: ~1,300 kernel launches per forward, GPU busy 42–55% for batch 1–8 at position 300 (3 probe runs). Kernel time is only 16.8 ms at batch 1 and 22.4 ms at batch 8, while wall time is 32–41 ms
- Scheduler work outside the forwards is ~0.1 ms per step. Decode-only steps are 47% of Burst time; 128-token mixed steps are 58% of Pressure time
- In `decode_b8` at long context, `repeat_kv` materialising K/V is 20% of GPU time, more than all indexing including `gather()` (9%). The older note blaming `copy_` on per-job KV writes looks wrong: it was 20.8 ms before vectorizing and 19.6 ms after, of which 18.6 ms is the `repeat_kv` clone

**Noise**
- The T4 hits its ~70 W power cap: under load the clock ranges 675–1455 MHz (p10–p90; max 1590). The same Burst schedule took 1762–2290 ms, and the same Pressure schedule gave gaps of 93–149 ms
- Back-to-back 3-trial sweeps cannot resolve differences smaller than that, so treat earlier A/B gains under ~30% as unconfirmed. Use `ab_sweep.py` and compare within rounds

| Config (default = `JITTER_MS=20`) | Burst p95 TTFT, median [min–max] | Pressure p95 gap, median [min–max] | Exact (min) |
| --- | ---: | ---: | ---: |
| default (sweep 1) | 2281.5 [1762.5–2343.1] | 101.6 [94.7–122.3] | 1.000 |
| `PREFIX_SLOTS=8` | **1589.2** [1514.3–1879.3] | 101.2 [93.0–111.1] | 1.000 |
| `PREFILL_PACK=0` | 1865.9 [1798.0–1953.7] | 114.6 [112.5–121.8] | 1.000 |
| `MAX_IDLE_CHUNK=1024` | 1859.0 [1769.3–2249.6] | 119.5 [96.3–149.4] | 1.000 |
| `MAX_IDLE_CHUNK=256` | 1887.9 [1813.7–2250.3] | 110.8 [101.1–112.3] | **0.917** |
| `YIELD_LAYERS=14` | 2282.8 [2081.6–2707.3] | 71.1 [69.9–88.8] | **0.917** |
| default (sweep 2) | 2134.7 [1805.5–2272.6] | 104.2 [101.2–112.5] | 1.000 |
| `JITTER_MS=40` | 1875.5 [1824.7–2273.3] | 114.9 [105.0–260.1] | 1.000 |
| `JITTER_MS=60` | 1871.7 [1794.5–2120.9] | 122.0 [116.9–127.6] | 1.000 |
| `JITTER_MS=80` | 1950.3 [1929.5–2365.0] | 154.5 [120.7–178.3] | **0.917** |
| `RESERVE_MAX_MS=2, BANK_MAX_MS=40` | 1841.3 [1827.0–1887.7] | 115.0 [101.4–127.7] | 1.000 |
| `JITTER_MS=80, RESERVE_MAX_MS=2, BANK_MAX_MS=40` | 1739.3 [1694.2–2313.1] | 153.2 [150.3–210.0] | 1.000 |

Baselines this session: Burst 8520.6 / 7940.3 ms, Pressure gap 387.9 / 410.4 ms (one run per sweep).

## 1c. Bit-exact mode (`IIPC_EXACT=1`, now default)
**Why:** the old engine's logits were never identical to the reference, even for a single request. Over 6 batch shapes × 1,152 tokens, 7 tokens flipped (~0.1%). At ~300 output tokens per trace that is roughly a 1-in-4 chance of a wrong token, which costs exactness and that trace's latency points. Speed beyond 2× the baseline scores nothing, so speed was traded for certainty.

**What changes bits on the T4** (`benchmark/op_invariance.py`)
- `GQA_EXPAND=1` uses a different attention kernel from Transformers, which calls SDPA with `enable_gqa=True` for the first chunk and every decode step
- Linear layers: stacking requests makes cuBLAS pick another GEMM kernel. A strided-batched GEMM keeps the bits for q/o/gate/up/down in decode, but not for k, v or `lm_head`, and not for prompt chunks
- `lm_head` on the last row alone differs from `lm_head` on the whole chunk
- RMSNorm: CUDA reorders the mean from 4 rows up
- Decode attention: padding a row to a longer neighbour, or grouping 3+ rows, changes the result

**Proof:** with exact mode every logit and every prompt KV value is bitwise equal to the one-request reference, at batch 2, 4, 5, 7 and 8, for prompts of 1, 37, 128, 129, 300, 511, 640 and 768 tokens (`benchmark/exactness_probe.py`). This holds for the T4 with the pinned torch build; rerun the probe if either changes.

**Cost and how it was recovered:** one exact decode row costs about the same at any batch size, because each row rereads the weights. `DECODE_CAP` therefore stops new streams from joining decode while prompts wait. Every request still gets its first token straight away, and running streams are never paused.

| Config (4 rounds each, all exact 1.000) | Burst p95 TTFT, median [min–max] | vs baseline | Pressure p95 gap, median [min–max] | vs baseline |
| --- | ---: | ---: | ---: | ---: |
| old default (`EXACT=0`) | 1787.5 [1776.8–2156.7] | 4.56× | 107.3 [104.1–114.4] | 4.02× |
| `EXACT=1` | 5366.5 [5247.8–5434.1] | 1.52× | 248.4 [243.8–254.1] | 1.74× |
| `EXACT=1, PREFIX_SLOTS=8` | 5103.3 [5048.0–6007.9] | 1.60× | 267.7 [257.5–295.2] | 1.61× |
| `EXACT=1, YIELD_LAYERS=14` | 5611.1 [5360.9–5897.8] | 1.45× | 229.9 [224.6–296.4] | 1.88× |
| `EXACT=1, DECODE_CAP=1` | 4479.3 [4396.5–5176.0] | 1.77× | 193.4 [154.3–248.1] | 2.35× |
| `EXACT=1, DECODE_CAP=2` | 4014.6 [3738.7–4324.3] | 1.98× | 172.0 [163.4–248.3] | 2.64× |
| `EXACT=1, DECODE_CAP=4` | 3811.6 [3204.6–3935.9] | 2.08× | 166.4 [160.5–232.1] | 2.73× |
| `EXACT=1, DECODE_CAP=2, PREFIX_SLOTS=8` | 3329.8 [3321.1–3521.1] | 2.38× | 177.3 [159.4–219.7] | 2.56× |

Rows 1–4 and 5–8 come from two sweeps, each compared with its own single baseline run.

**First exact defaults** (`EXACT=1, DECODE_CAP=4, PREFIX_SLOTS=8`, commit `92e56ad`), official `practice.py`, 3 trials, medians: Burst 8528.8 → 2943.2 ms (**2.90×**), Pressure gap 422.0 → 164.9 ms (**2.56×**), all trials exact, canary OK, guards pass. The ablation reaches 1.65× and 1.75×, so scheduling now accounts for a large part of the gain.

- [x] Replace `results/practice.json` with this run's file
- [~] Refresh `report.pdf`: a working draft now covers the final engine and its official run. The team still has to rewrite the text in its own words and answer the yellow notes
- [x] Find the cause of the occasional Pressure spike: see below
- [x] Replace `results/practice.json` again with the run at commit `14a40fe`

**Pressure spikes: two causes** (per-step traces, 16 Pressure runs on the T4)
1. *Garbage collection.* One full collection takes 220–270 ms with the model loaded; it hit 1 of 8 traced runs and made a 310 ms gap. `GC_FREEZE=1` hides loaded objects while an engine is alive (0 ms afterwards) and undoes it when the engine is gone, so the baseline is unaffected.
2. *Slow host CPU.* Something outside the Colab container uses a full CPU for ~1.9 s in every ~12 s, even when the notebook is idle (`benchmark/host_noise.py`). The VM has one physical core with two threads, and exact decode is limited by the host, so steps slow down by 25–60%. In slow steps outside CPU use is 111 ms per step against 2 ms normally (correlation with step time 0.84), while the GPU clock is higher and power lower. Steps with a 256-token prefill then pass 200 ms.

`JITTER_MS=20` is far below one exact decode step (~77 ms), so the budget is always negative: the chunk was 128 tokens, or 256 with 4+ prompts queued, whatever the speed.

| Config (5 interleaved rounds, GC freeze on, all exact) | Burst p95 TTFT, median [min–max] | Pressure p95 gap, median [min–max] |
| --- | ---: | ---: |
| 256 tokens when 4+ queued (`WIDE_QUEUE=4`, old) | 3069.8 [2985.9–3509.8] | 216.3 [162.3–256.9] |
| 256 only if the last step times predict a gap under 170 ms (dropped) | 3069.7 [2994.4–3392.1] | 168.9 [163.5–200.9] |
| always 128 (`WIDE_QUEUE=0`, **default**) | 3508.9 [3034.4–3873.5] | 138.8 [130.5–199.7] |

**Current defaults, official `practice.py`** (3 trials, commit `14a40fe`, all exact, canary OK, guards pass): Burst 7633.6 → 3006.2 ms (**2.54×**, slowest trial 2.42×), Pressure gap 402.7 → 127.9 ms (**3.15×**, slowest trial 190.1 ms = 2.12×). An earlier run whose GC freeze leaked into the baseline gave 2.68× and 2.40× (slowest Pressure trial 1.92×), so a trial just under 2× is still possible.

- [x] Make decode less dependent on the host CPU: CUDA graphs, see 1d
- [x] Watch Pressure p95 TTFT (guard: 125% of baseline): at most 90% of the baseline on 16 random Pressure traces with the current engine
- [x] Test traces with more than 4 decoding streams: `pressure-sparse`, `pressure-20` and `pressure-repeats` in `benchmark/trace_suite.py`

## 1d. Random traces, CUDA graphs and live prefix reuse
**Why random traces:** the official score uses eight hidden traces (1–24 Burst requests, 5–24 Pressure requests, prompts of 1–768 tokens, repeats and shared prefixes). Being above 2× on the public pair says little about a trace with one request. `benchmark/trace_suite.py` draws eight traces per seed from the official limits and scores them with the official formula and guards.

**Where one exact forward spent its time** (`torch.profiler`, wall ms, GPU kernel ms in brackets)

| Forward | Before | With graphs |
| --- | ---: | ---: |
| decode, 1 row | 45.5 (17.9) | 20.0 (18.3) |
| decode, 2 rows | 62.8 (32.3) | 35.5 (34.1) |
| decode, 4 rows | 92.8 (61.2) | 66.9 (64.9) |
| decode, 8 rows | 149.7 (121.1) | 130.9 (124.1) |
| 128-token chunk at position 512 | 40.0 (24.8) | 27.5 (27.1) |
| 40-token prompt tail | 41.6 (23.4) | 25.2 (24.3) |

- [x] **CUDA graphs** (`engine/graphs.py`, `IIPC_GRAPHS=1`): everything between two attention calls is one graph, for decode batches 1–8 and every chunk length 1–128 (`IIPC_GRAPH_TAILS=1`). Attention stays eager because its length changes each token. Logits and prompt KV stay bitwise equal to the reference at batch 1, 2, 3, 4, 5 and 8 and at 15 prompt lengths. Cost: 13 s when the first engine is created (before the clock) and ~1.8 GiB of GPU memory that `peak_allocated_mib` does not show
- [x] **Prefix reuse from live slots** (`engine/cache.py`): a block is reusable as soon as its chunk has run, in the slot that computed it. Twins wait for the first copy instead of computing it again, and an exact repeat of a prompt needs no forward. On the repeat traces of seeds 1 and 2 it reuses 6,657 tokens in total; the old version reused 768
- [x] **Decode cap always on** (`IIPC_CAP_ALWAYS=1`): exact rows cost the same at any batch size, so decoding eight streams at once finishes nothing sooner and only makes each step twice as long. Trade-off: a stream that gets its first token while four others run waits longer for its second one
- [x] **Score simulator** (`benchmark/simulate.py`): the real scheduler and cache on a virtual clock with measured forward costs. On seeds 1–4 it gives 37.5 of 40 points where the T4 gave 37.4. Its costs were set with those runs in view, so treat it as a ranking tool
- [x] Short outputs join decode first while others queue: Burst with 24 requests improves ~7% (sim), but a steady stream that is still in prefill can be overtaken and then stall, so it was dropped

| Engine, T4, every trace exact and inside the guards | Seeds | Burst /20 | Pressure /20 |
| --- | --- | ---: | ---: |
| commit `14a40fe` | 1, 2 | 15.6 | 17.7 |
| + graphs, live prefix reuse (`22cd525`) | 1, 2 | 17.4 | 18.3 |
| + tail graphs, cap always on (`f45df63`) | 1, 2 | 17.7 | 19.8 |
| same | 3, 4 | 18.1 | 19.4 |

One run per trace against one baseline run, so single traces move by ~10%. The default now also runs one prompt piece per step (`82c4fcc`), compared in 1f.

| Engine at `f45df63`, seeds 1–4 | Speedup range | Points, mean |
| --- | ---: | ---: |
| `burst-lone` (1 request) | 1.18–1.31× | 12.5 |
| `burst-sparse` (5–6) | 1.86–3.56× | 19.6 |
| `burst-24` | 1.90–1.96× | 19.3 |
| `burst-repeats` (12) | 2.35–3.27× | 20.0 |
| `pressure-one` (4 steady + 1) | 1.48–2.33× | 18.3 |
| `pressure-sparse` (4 + 6) | 2.46–3.29× | 20.0 |
| `pressure-20` (4 + 20) | 2.31–3.26× | 20.0 |
| `pressure-repeats` (4 + 10) | 3.10–3.59× | 20.0 |

**Latest official `practice.py`** (3 trials, commit `92c22ab`, all exact, canary OK, guards pass): Burst 8025.9 → 2431.4 ms (**3.30×**, slowest trial 3.28×), Pressure gap 336.4 → 113.4 ms (**2.97×**, slowest trial 2.81×), ablation 2.18× and 1.98×. Both public traces would score full points

**The run before** (3 trials, commit `f45df63`, all exact, canary OK, guards pass): Burst 8269.4 → 2560.3 ms (**3.23×**, slowest trial 3.21×), Pressure gap 469.8 → 118.9 ms (**3.95×**, slowest trial 3.78×), ablation 1.99× and 2.36×

That earlier Pressure baseline was unusually slow. A separate check of 12 baseline runs gave gaps of 341–408 ms (median 380) before the graphs were built and 312–440 ms (median 406) after, so having them in the same process changes the baseline by less than the noise. Against 380–410 ms the Pressure gain is about 3.3×. The latest run had a fast baseline (336 ms), hence 2.97× with a slightly shorter gap of our own

- [x] Replace `results/practice.json` with this run's file
- [ ] **A lone request is what is left.** Nothing can be batched or shared, the GPU is busy 98% of each chunk, and the reference needs only ~37 ms per chunk, so ~1.3× is close to the limit for bit-exact kernels
- [ ] Fewer weight reads per exact decode row: each row still streams all weights (~16 ms), which now sets the decode speed
- [x] Ride-along prefill (4b, A): no net gain on the T4, see 1f

## 1e. Cores, memory and ideas from recent papers
`benchmark/resource_profile.py` on the T4 (40 SMs, 2,560 CUDA cores, 16 GB; the VM has one physical CPU core with two threads).

| GPU memory | MiB |
| --- | ---: |
| Weights (FP16) | 2,944 |
| KV pool, 16 slots of 22.8 | 364 |
| Fixed buffers of the graphs | 146 |
| CUDA graphs themselves, outside PyTorch's count | ~1,630 |
| **In use on the device during a replay** | **~5,490 of 15,360** |

| Replay, median of `nvidia-smi` samples | GPU busy | Memory bus busy | SM clock | Power | Own CPU use |
| --- | ---: | ---: | ---: | ---: | ---: |
| Burst, baseline | 43% | 39% | 1590 MHz | 56 W | one thread, 99% |
| Burst, optimized | 98% | 94% | 1298 MHz | 68 W | one thread, 98% |
| Pressure, baseline | 44% | 40% | 1575 MHz | 58 W | one thread, 98% |
| Pressure, optimized | 97% | 87% | 1230 MHz | 67 W | one thread, 97% |

| One forward | Kernel time | Matrix multiply | Copy, index | Elementwise | Attention | RMSNorm mean | Thread slots filled |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| decode, 4 rows | 62.4 ms | 83% | 8% | 6% | 1% | 2% | 79% |
| decode, 1 row | 18.4 ms | 77% | 10% | 11% | 0% | 2% | 70% |
| 128-token chunk | 30.2 ms | 68% | 9% | 13% | 7% | 3% | 23% |

- Decode is limited by memory: each row reads all weights, 12.3 GB for four rows, which is ~240 GB/s during the matrix multiplies (75% of the 320 GB/s peak)
- The GPU now runs at its ~70 W limit, so the clock falls from 1590 to ~1250 MHz. Extra work per second mostly costs clock speed

**Ideas from recent papers**
- [x] **Run kernels side by side on several CUDA streams** (as in [MuxWise](https://arxiv.org/abs/2504.14489), DuetServe, Nexus), because a prompt chunk fills only 23% of the thread slots: **no gain**. Two to four prompts at once 1–4% faster, one 512-token prompt split over 2–4 streams between 4% faster and 4% slower, decode beside a chunk 1% faster with its tokens arriving no earlier. Bits were not checked properly, since there was nothing to gain
- [ ] **Fast first token** (idea from [LLM-42](https://arxiv.org/abs/2601.17768): fast pass, exact check): when nothing else runs, push the whole prompt through one forward, emit the first token if its top-2 margin is large, then run the exact chunks so that every later token stays bit-exact. Measured: 512 tokens 88 ms against 116 ms (384: 63 / 87, 768: 134 / 174). Over 400 prompts the margin moved by at most 2 FP16 steps, and the only 2 wrong first tokens were exact ties; 93% of prompts have a margin above 16 steps
  - Would lift a one-request trace from ~1.3× to ~1.7×, about +1 point of 40 if one hidden Burst trace is like that
  - The first token would then be "safe by a wide measured margin", not proven bit-exact, and the exact pass delays the second token (makespan guard: tight for 768-token prompts with 2–3 output tokens)
  - [Vega-Fafnir](https://arxiv.org/abs/2611.27554) finds that margin checks fail when the KV cache comes from the fast path. Here the cache would always come from the exact chunks
- [ ] **Pause a prompt chunk between layers** ([FlowPrefill](https://arxiv.org/abs/2602.16603)): `IIPC_YIELD_LAYERS` does this without graphs today. At most +0.4 points of 40 (`pressure-one`)
- [x] Fixed batch geometry ([BlockLock](https://arxiv.org/abs/2611.06977)) and kernels chosen independently of engine state ([Vosti](https://arxiv.org/abs/2609.38981)): the same principle as our exact mode
- [x] Speculative decoding with adaptive length ([Nightjar](https://arxiv.org/abs/2512.22420)): not used. Checking several tokens in one pass changes the kernels; Vega-Fafnir saw 60% of greedy outputs change that way

## 1f. Ride-along prefill and one prompt piece per step
**Ride-along prefill is not used**; `METHODS.md` explains why. It was run on the T4 with `benchmark/ride_test.py` from branch `ride-along`, which holds the code.

- [x] **Shared pass** (4 decode rows and a 128-token chunk in one matrix multiply): **much faster, but not exact**. All matrix multiplies of one step take 26.5 ms instead of 42.8 + 19.8 = 62.6 ms. But no layer type gives the same bits in any of the 28 layers, neither for the decode rows (0.5–2.8% of values change in the worst layer) nor for the prompt rows, whichever comes first
- [x] **Layer slices** (14 of 28 layers of the chunk per step): exact in all 24 runs, but **no net gain**. The steady gap gets 1–16% shorter, the late prompt's first token later

| T4, seeds 1–4, 3 rounds each, points of 20 | Whole chunk (now) | 14 layers per step |
| --- | ---: | ---: |
| `pressure-one` | 19.18 | 19.21 |
| `burst-sparse` | 18.26 | 18.13 |

- **Even a perfect shared pass would add little score.** The simulator (`benchmark/ride_bound.py`, bits ignored) gives 5.5× and 4.5× on the public pair instead of 3.4× and 3.0×, but only 37.9 instead of 37.6 of 40 points on seeds 100–139. Anything past 2× earns nothing, and a lone request has no decode step to ride along with. The simulator assumed a saving of 61 ms per step; the T4 shows 36 ms

**Found on the way: two short prompt pieces in one step**
- [x] **One piece per step is now the default** (`82c4fcc`). The 128-token budget can hold the ends of two prompts. In exact mode each piece is a forward of its own (~25 ms), so such a step takes ~125 instead of ~100 ms. While streams decode, only the oldest waiting prompt gets a piece; `IIPC_PREFILL_PACK=1` brings the old behaviour back. It changes nothing on the public pair, where every piece has 128 tokens: all 77 and 85 steps are identical in the simulator

| T4, 2–3 rounds each, all exact | Before | One piece per step |
| --- | ---: | ---: |
| `pressure-20` gap, seeds 1 / 2 | 137 / 129 ms | 111 / 111 ms |
| `pressure-one` gap, seed 3 | 121 ms (1.92×) | 98 ms (2.36×) |
| `pressure-one` gap, seeds 1 / 2 / 4 | 100 / 116 / 104 ms | 103 / 114 / 104 ms |
| `burst-24` p95 TTFT, seeds 1 / 2 | 7330 / 8410 ms | 7398 / 8463 ms |
| `burst-sparse` p95 TTFT, seeds 1 / 2 | 198 / 328 ms | 198 / 331 ms |

- The gain in points is small: 37.68 instead of 37.66 of 40 on seeds 100–144 in the simulator, 37.70 instead of 37.47 on seeds 1–4. It mainly protects Pressure traces close to 2×
- Repeat it with `python benchmark/trace_suite.py --public-inputs public-inputs.json --seed 1 --rounds 2 --only pressure-one,pressure-20 --config "" --config PREFILL_PACK=1`
- [x] Rerun `practice.py` on the T4 with this change: done at `92c22ab`, see 1d. Same tokens and the same number of forwards as at `f45df63`

## 2. Execution / kernel experiments (ranked)
- [x] Vectorized KV writes (`IIPC_VEC_WRITE=1` now default): one scatter kernel per layer instead of ~448 per-job copies; T4 A/B at 3 trials: Burst 1809.6 → 1651.8 ms, Pressure 108.4 → 97.0 ms (JITTER=20), exact 1.000, guards pass
- [x] Hybrid single-forward decode+prefill (`IIPC_HYBRID=1`) — **ruled out, measured regression**: Burst 1651.8 → 3411.3 ms (2.07×), Pressure 97.0 → 365.0 ms (3.76×) despite fewer forwards (73→56, 101→62), because padding q_len=1 decode rows to q_max=128 inflates QKV/GEMM and attention work 128×
- [x] SDPA backend matrix — **keep the current default**: `auto` already picks `EFFICIENT_ATTENTION` once K/V are expanded. `MATH` is slower (`decode_b8` 62.9 vs 36.8 ms), and unmasked `enable_gqa=True` has no fused kernel on the T4 (`prefill_1x512` 147 vs 117 ms)
- [x] Mask-free decode forward: exact mode already calls SDPA per request without mask or padding
- [x] Length bucketing for prefill packing — **not needed**: exact mode never pads prompts
- [x] CUDA graphs — **done, in use** (see 1d). `torch.compile` not tried: it may fuse operations, which can change bits
- [x] Layer-level yielding implemented (`batch_forward_staged` + `IIPC_YIELD_LAYERS`); T4 A/B done, fails exactness unless `EXACT=1` (see 1b, 1c)

## 3. Scheduler / admission sweeps
- [x] `IIPC_JITTER_MS` 20 / 40 / 60 / 80 / 120 baseline sweep (20 and 60 best; 120 hurts Pressure gap)
- [x] `IIPC_CHUNK_ALIGN` 32 / 64 / 128 × `IIPC_YIELD_LAYERS` 0 / 14 sweep (T4, 3 trials, `EARLY_EMIT=1`; the reported exact 1.000 was not actually checked, see 1b) — **finer alignment ruled out, 128 stays**

  | align | yield | Burst p95 TTFT (ms) | Pressure p95 gap (ms) | Forwards (B / P) | Public score proxy |
  | ---: | ---: | ---: | ---: | ---: | ---: |
  | 128 | 0 | 1686.3 | 112.8 | 73 / 101 | 40.00 |
  | 128 | 14 | 1982.9 | 78.4 | 81 / 133 | 40.00 |
  | 64 | 0 | 2455.1 | 90.5 | 98 / 171 | 40.00 |
  | 64 | 14 | 4815.3 | 66.2 | 147 / 195 | 35.66 |
  | 32 | 0 | 6225.6 | 103.9 | 188 / 241 | 32.12 |
  | 32 | 14 | 7474.5 | 63.6 | 230 / 230 | 30.09 |

  `128 / yield 14` beats `64 / yield 0` on both metrics. Smaller chunks add forwards, and each forward carries a fixed cost, so Burst pays more than Pressure gains
- [x] `RESERVE_*`, `BANK_MAX_MS`, `MAX_IDLE_CHUNK`, `PREFILL_PACK` sweeps — **keep defaults**: no Burst difference beyond noise, and none improves the Pressure gap (table in 1b). At `JITTER_MS` ≤ 60 the prefill budget is negative once `base_ms` settles near 37 ms, so the chunk is pinned at 128 and reserve/bank have no effect
- [x] Admission order (`IIPC_ADMIT_ORDER=fifo|shortest`) — **ruled out, shortest regresses**: Burst 1713.8 → 1888.1 ms, forwards 74 → 78 at JITTER=20; FIFO stays default (delaying long prompts directly hurts the max-TTFT p95 with 12 requests)
- [x] Early decode emission (`IIPC_EARLY_EMIT=1` default): neutral alone (Burst 1669.3 → 1726.8 ms, Pressure 111.3 → 113.6 ms), essential for yielding
- [~] Layer-level yielding (`IIPC_YIELD_LAYERS=0` default, 14 best): staged prefill forward yields mid-layer-stack so a second decode forward/emit runs between the two halves. With EARLY_EMIT=1, YIELD=14 cuts Pressure gap 113.6 → 71.4–75.7 ms (~1.55×) but regresses Burst TTFT 1726.8 → 1991.7 ms (~15%). Produced a wrong token on Pressure in every checked run with `EXACT=0`; safe with `EXACT=1` (1c), where it is not needed to reach 2×
- [ ] Keep decode-first scheduling (prefill-first is ruled out: long steady-stream stalls)

## 4. Prefix reuse validation
- [x] Synthetic ≥128-token shared-prefix traces: `burst-repeats` and `pressure-repeats` in `trace_suite.py`, exact on seeds 1–4 (see 1d)
- [x] Decide `PREFIX_SLOTS` — **8**: Burst improved from 4015 to 3330 ms in exact mode (`DECODE_CAP=2`), and Pressure stayed within noise. It adds ~182 MiB. Exact mode reuses prefixes only up to a 128-token chunk boundary (512 tokens on Burst instead of 766).

## 4b. Ideas to try later (cross-domain survey, 2026-12-30)
B and C are done (see 1d), D no longer applies, A was tried (see 1f). The notes below are the original ideas.

- [x] **A. Ride-along prefill, tried in 1f** (HPC roofline + limited preemption from real-time systems): run prefill inside the decode forward, `m` layers per step
  - At each shared layer the linear layers take one flat list of rows (e.g. 7 decode + 128 prefill, no padding); attention runs separately per group. `IIPC_HYBRID=1` regressed because it padded every decode row to 128 tokens
  - Rationale: weights are ~3.1 GB and T4 bandwidth peaks at 320 GB/s, so each forward spends roughly 10 ms streaming weights. Fusing the two forwards saves one weight pass and one round of per-layer Python
  - Build `m = 28` (plain fusion) first and check every token. Lower `m` only if the gap needs it, because that delays first tokens. Pick `m` from recent layer times plus a safety margin
  - Unlike `IIPC_YIELD_LAYERS`, this adds no extra decode pass
  - Do not call it novel in the report: it combines hybrid batching with layer preemption
- [x] **B. Compute shared prompts once** (from databases): fix prefix reuse, which currently reuses 0 tokens
  - Practice Burst b8–b11 repeat the start or all of an earlier prompt: 1,020 of 3,840 prompt tokens are reusable
  - Was broken before 1d: with all 8 slots busy there is no free slot to register into (`PREFIX_SLOTS=0`); 128-token prompts are never registered (`PrefixCache.register` trims to `len - 1`, giving 0 blocks); registration waits until the request finishes
  - Fix: give the cache its own slots (24 entries ≈ 0.53 GiB), register when prefill ends, match the longest common prefix, and make duplicates that arrive mid-prefill wait and copy
  - Related: [MiniPIC](https://arxiv.org/pdf/2606.13126) prefills each repeated span once
- [x] **C. Optimize the score itself** (from operations research): measure a cost table on the T4, then simulate thousands of random traces on CPU, scoring each with `min(1, B / 2T)` and the guards
  - Related: [Vidur](https://arxiv.org/pdf/2405.05465) profiles then simulates, and reports under 9% error in its own setups
  - A trace with one short prompt has nothing to batch, so matching the baseline earns only half its points. Only a faster forward helps there
- [x] **D. Swap-remove slots, ruled out: exact mode slices each slot and never gathers.** (from game engines): keep decoding requests packed in slots `0..n-1` by moving the last one into any freed slot, then slice instead of `gather()`, which copies each request's K/V at every layer of every step
  - Expect a smaller gain: indexing was 7.5% of `decode_b8` time in the T4 profile. This would reverse the current "slots are never compacted" design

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
