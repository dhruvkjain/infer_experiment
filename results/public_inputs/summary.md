# Public-inputs benchmark - 2027-01-02T15:19:48.766967+00:00

- Git commit: `38f96335373c79b1886afaa5f070f9d3f8eff8fe`
- Environment: `{"gpu": "Tesla T4", "torch": "2.12.0+cu126", "transformers": "5.15.1", "target_revision": "8faed761d45a263340a0528343f099c05c9a4323"}`
- Args: trials=3, variants=['baseline', 'optimized', 'ablation'], workloads=['burst', 'pressure'], extra env=`{}`

Medians over timed trials; exactness is every request's token IDs and count vs baseline. Official per-trace points: `20 * min(1, B / (2 * T))` if exact and within all 125% guards, else 0. Public traces are practice only (official score uses 4 hidden Burst + 4 hidden Pressure traces).

## burst (primary: p95 TTFT ms)

| Variant | p95 TTFT ms med | TTFT med | Makespan med | Primary speedup | Makespan speedup | Exact min | Guards | Points /20 | Peak MiB med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| baseline | 8687.4 | 8687.4 | 12095.0 | 1.00x | 1.00x | 1.000 | OK | 10.00 | 3216 |
| optimized | 2241.2 | 2241.2 | 5078.8 | 3.88x | 2.38x | 1.000 | OK | 20.00 | 7837 |
| ablation | 3336.1 | 3336.1 | 5012.6 | 2.60x | 2.41x | 1.000 | OK | 20.00 | 7836 |

_All values are medians across trials._

## pressure (primary: p95 worst gap ms)

| Variant | p95 worst gap ms med | TTFT med | Makespan med | Primary speedup | Makespan speedup | Exact min | Guards | Points /20 | Peak MiB med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| baseline | 421.4 | 12623.9 | 14038.3 | 1.00x | 1.00x | 1.000 | OK | 10.00 | 3230 |
| optimized | 97.3 | 5261.5 | 6432.1 | 4.33x | 2.18x | 1.000 | OK | 20.00 | 7837 |
| ablation | 147.2 | 5460.9 | 6399.8 | 2.86x | 2.19x | 1.000 | OK | 20.00 | 7836 |

_All values are medians across trials._

## Interleaved A/B: `DECODE_CACHED_SCALED` (`1` = cached FP32 K/V, `0` = SDPA branch)

| Workload | Config | Primary med [min-max] ms | Speedup vs baseline | TTFT med ms | Makespan med ms | Exact min | Peak MiB med |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| burst | `DECODE_CACHED_SCALED=1` | 2307.2 [2288.6-2320.2] | 3.61x | 2307.2 | 5200.4 | 1.000 | 7837 |
| burst | `DECODE_CACHED_SCALED=0` | 2500.7 [2472.4-2502.4] | 3.33x | 2500.7 | 5691.5 | 1.000 | 3473 |
| pressure | `DECODE_CACHED_SCALED=1` | 98.0 [97.3-100.1] | 3.83x | 5318.5 | 6489.3 | 1.000 | 7837 |
| pressure | `DECODE_CACHED_SCALED=0` | 103.3 [101.6-104.3] | 3.64x | 5782.6 | 7104.9 | 1.000 | 3478 |
