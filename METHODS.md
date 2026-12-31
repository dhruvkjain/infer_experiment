# Architecture and every method considered

Numbers are T4 measurements unless marked "sim" (`benchmark/simulate.py`).
Details, tables and commands are in `TODO.md`.

```text
 [*] in use    [~] built, but off or without effect    [x] measured, rejected
 [-] ruled out by reasoning, never run    [?] open idea    [B] baseline/ablation

 JUDGE DRIVER  ------------ step(arrivals, emit) ------------>  ENGINE
              ^                                                    |
              +---------------- emit(id, token) -------------------+

+----------------------------------------------------------------------------+
| 1. INTAKE QUEUE                                                            |
|    [*] deque                                                               |
|    [-] SPSC ring, spin wait, pinned threads (the judge calls step itself)  |
+-------------------------------------+--------------------------------------+
                                      v
+----------------------------------------------------------------------------+
| 2. ADMISSION (max 8 active)                                                |
|    [*] FIFO                                                                |
|    [x] shortest prompt first      Burst 1714 -> 1888 ms                    |
|    [-] EDF / least slack          needs a deadline we would have to invent |
+-------------------------------------+--------------------------------------+
                                      v
+----------------------------------------------------------------------------+
| 3. SCHEDULER: decode first, then one 128-token prompt chunk                |
|    [B] fixed chunk, oldest prompt only, no decode cap (ablation)           |
|    [*] decode cap 4: late streams get token 1 at once, then wait their     |
|        turn; running streams never pause   Burst 5367 -> 3812 ms           |
|    [*] cap stays on when no prompt waits   Pressure 19.2 -> 20.0 /20 (sim) |
|    [*] one prompt piece per step    gap 133 -> 111 ms with 20 mixed        |
|        prompts, same steps as before on the public pair                    |
|    [*] emit decode tokens before the prefill forward                       |
|    [*] freeze garbage collector            removes 220-270 ms pauses       |
|    [~] time-based chunk size               budget always negative in exact |
|        mode, so the chunk is always 128 while streams run                  |
|    [~] +128 tokens when 4+ prompts queue   gap 139 -> 216 ms               |
|    [~] yield in mid-prefill (14 layers)    shorter gap, Burst 15% slower   |
|    [x] 32 / 64-token chunks                Burst 3.7x / 1.5x slower        |
|    [x] predicted gap limit (170 ms)        gap 169 vs 139 ms for plain 128 |
|    [x] short outputs join decode first     can stall a stream (sim)        |
|    [-] prefill first                       long stalls for running streams |
|    [x] ride-along prefill, 14 layers per step   no net gain                |
|    [x] ride-along prefill, one shared pass   62.6 -> 26.5 ms, but the      |
|        results change in all 28 layers                                     |
+------------------+--------------------------------------+------------------+
                   v                                      v
+-------------------------------------+ +------------------------------------+
| 4. BATCHING                         | | 5. PREFIX REUSE                    |
| [*] bit-exact rows: each request    | | [*] chained 128-token block ids    |
|     gets the GPU kernels it would   | | [*] reuse from live slots, as soon |
|     get alone, unpadded (0 bits off)| |     as a block has been computed   |
| [~] padded + mask: 4.6x / 4.0x, but | | [*] twins wait and copy, no double |
|     ~0.1% wrong tokens              | |     work; exact repeat = 0 forwards|
| [x] one padded decode+prefill batch | | [*] 8 extra slots keep old prompts |
|     Burst 2.1x, Pressure 3.8x worse | |     Burst 4015 -> 3330 ms          |
| [x] stacked rows in one GEMM        | | [x] copy only after a request ends |
|     changes the bits                | |     (old version, reused little)   |
| [-] length buckets: nothing to pad  | | [-] radix tree, Bloom, B-tree      |
+------------------+------------------+ +-----------------+------------------+
                   v                                      v
+----------------------------------------------------------------------------+
| 6. KV CACHE                                                                |
|    [*] static slots + free list, 8 + 8 slots, zeroed at start              |
|    [*] one scatter write per layer         Burst 1810 -> 1652 ms           |
|    [x] uninitialised pool                  old NaNs leaked into results    |
|    [B] growing concat     [-] paged blocks, slot compaction                |
|    [-] swap-remove slots                   exact rows are not gathered     |
+-------------------------------------+--------------------------------------+
                                      v
+----------------------------------------------------------------------------+
| 7. EXECUTION                                                               |
|    [*] CUDA graphs for all but attention   1 row   45.5 -> 20.0 ms         |
|        (135 shapes x 29 graphs, 13 s       4 rows  92.8 -> 66.9 ms         |
|        before the clock, +1.8 GiB memory)  prompt tail  41.6 -> 25.2 ms    |
|    [*] attention eager: its length changes with every token                |
|    Kernel    [*] SDPA as Transformers calls it                             |
|              [x] expanded K/V: 5-10% faster, different bits                |
|              [x] math backend: 63 vs 37 ms    [-] FlashInfer, varlen       |
|    Language  [*] Python   [-] C++ / Rust / custom CUDA: with graphs the    |
|              GPU is now busy 91-99% of every forward                       |
|    [-] torch.compile: may fuse operations and change bits                  |
|    [x] several CUDA streams at once: 1-4% faster, GPU is at its power cap  |
|    [?] fewer weight reads per exact row (this is now the limit)            |
+-------------------------------------+--------------------------------------+
                                      v
+----------------------------------------------------------------------------+
| 8. COMMIT: argmax (lowest id on ties) -> emit                              |
|    [*] no speculation   [-] 0.5B draft   [-] token lookup                  |
|    [?] fast first token: one quick forward + margin check, exact KV after  |
+----------------------------------------------------------------------------+

 CHECKS   [*] token diff vs baseline     [*] bitwise logits + KV probe
          [*] per-operation bit test     [*] step trace, profiler, host noise
          [*] interleaved A/B rounds     [*] random traces with official score
          [*] CPU score simulator for hundreds of traces
```

## Progress

| Step | Exact tokens | Burst, public trace | Pressure, public trace | Random traces, Burst / Pressure of 20 |
| --- | --- | ---: | ---: | ---: |
| First engine: static slots, padded batches (`7f298dd`) | ~0.1% wrong | 4.26× | 3.58× | not run |
| Bit-exact kernels, decode cap 4 (`92e56ad`) | all | 2.90× | 2.56× | not run |
| No garbage-collector pauses, always 128 tokens (`14a40fe`) | all | 2.54× | 3.15× | 15.6 / 17.7 |
| CUDA graphs, live prefix reuse (`22cd525`) | all | not run | not run | 17.4 / 18.3 |
| Graphs for prompt tails, cap always on (`f45df63`) | all | 3.23× | 3.95× | **17.7 / 19.8** |
| One prompt piece per step (`82c4fcc`) | all | **3.30×** | **2.97×** | four trace types, see below |

Random traces are seeds 1 and 2 here, so the rows compare; seeds 3 and 4 gave 18.1 / 19.4.
The Pressure ratio moves with the baseline, whose median gap was 399, 422, 403, 470 and 336 ms in
these official runs. Our own gap was 111, 165, 128, 119 and 113 ms, so the last step did not make
Pressure slower: 3.95× had an unusually slow baseline and 2.97× a fast one.

**One prompt piece per step.** The 128-token budget of a step could hold the ends of two short prompts.
Each piece is a forward of its own in exact mode (~25 ms), so running streams waited longer for their
next token. Now only the oldest waiting prompt gets a piece while streams decode. On the T4 the gap with
20 mixed prompts fell from 137 / 129 to 111 / 111 ms (seeds 1 / 2), and `pressure-one` with seed 3 went
from 1.92× to 2.36×. Burst with 24 requests was about 1% slower, which is within noise. The
public traces run the same steps as before (same steps in the simulator, same number of forwards on the T4).

## Why ride-along prefill is not used

The idea: a prompt chunk and the decode rows each stream all the weights from GPU memory. If the chunk
rides along in the decode forward, the weights are read once. We tested two forms on the T4.

| Form | Speed | Exact |
| --- | --- | --- |
| Shared pass: decode rows and chunk in one matrix multiply | 26.5 instead of 62.6 ms for all matrix multiplies of a step | no, results change in all 28 layers |
| Layer slices: 14 of the chunk's 28 layers per decode step | token gap 1–16% shorter, first token of the late prompt later | yes, 24 of 24 runs |

1. **The fast form breaks exactness.** A different matrix shape makes the GPU library pick a different kernel, which rounds FP16 differently. In the worst layer 0.5–2.8% of the decode values changed, depending on the layer type. Most of these changes would not flip a token, but our first engine had the same kind of error and got about 0.1% of its tokens wrong. One wrong token costs a trace all its latency points. We did not build the full engine for this form, so its token error rate is not measured.
2. **The exact form saves no work.** It still reads the weights twice and only spreads the chunk over two steps. What running streams gain, the new prompt loses: 19.21 instead of 19.18 of 20 points on `pressure-one`, 18.13 instead of 18.26 on `burst-sparse`. Both differences are within noise.
3. **There is little left to win.** Points stop at 2×, and most traces are already past that. Even a perfect shared pass, with the changed bits ignored, gives 37.9 instead of 37.6 of 40 points in the simulator. The weakest trace, a lone request, has no decode step to ride along with.

It would be worth another look with a kernel that reads the weights once and keeps the bits of both
shapes. The code is on branch `ride-along`; all measurements are in `TODO.md` 1f.

## Still open

1. **A trace with one request** reaches only ~1.3×. The GPU is busy 98% of the time, so this is close to the limit for bit-exact kernels. A fast first token with a margin check could reach ~1.7× (`TODO.md` 1e).
2. **Four streams meeting one long prompt** is the only Pressure case that can still fall below 2×. One prompt piece per step lifted seed 3 above it, but seed 2 stayed at 1.72× on the T4 (`TODO.md` 1f).
3. **Fewer weight reads per exact decode row** would speed up decode, but needs a kernel that keeps the bits.
