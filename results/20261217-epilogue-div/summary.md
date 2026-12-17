# Epilogue division: reciprocal + FMA vs vdivps

```
date: 2026-12-17 (box clock, IST)
machine: 8-vCPU Intel Xeon VM (model 207, AVX-512 F/BW/VNNI/VBMI + GFNI, 2 MiB L2/core), shared with other tenants
pin: taskset -c 4, one replay at a time, variants interleaved per round
slice: 2019-01-30 Nasdaq ITCH, AAPL/AMD/CSCO/INTC/MSFT, 7,189,693 messages
model: results/itch-20261125/models/qat.tgmlp (ternary [64, 256, 256, 1])
binaries: --features avx512 (default features on)
A: main 06ecb60, B: perf/lanes-epilogue-div
latency: latency --cpu-only --skip-reference, 20,000 requests after 2,000 warm-up, 5 interleaved runs
itch: itch replay --engine ternary, 5 interleaved runs
```

## Signal-model latency

| model | path | A p50 (median) | A p50 min-max | A p99 (median) | A runs | B p50 (median) | B p50 min-max | B p99 (median) | B runs | A/B p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| tiny 64-256-256-1 | CPU ternary SIMD (CpuEngine) | 0.700 | 0.697-0.700 | 0.71 | 5 | 0.658 | 0.655-0.690 | 0.69 | 5 | 1.064x |
| small 256-1024-1024-16 | CPU ternary SIMD (CpuEngine) | 6.848 | 6.808-6.951 | 9.47 | 5 | 6.848 | 6.708-6.935 | 8.95 | 5 | 1.000x |
| medium 1024-1024-1024-1024-4 | CPU ternary SIMD (CpuEngine) | 15.717 | 15.659-15.747 | 20.02 | 5 | 15.610 | 15.389-15.765 | 23.48 | 5 | 1.007x |

All values in microseconds, end to end per request, batch 1, CPU only.

## ITCH replay

- A: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes], 6971855 decisions, 5 runs
- B: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes], 6971855 decisions, 5 runs

| stage (ns) | A p50 (median) | A p50 min-max | A p99 (median) | B p50 (median) | B p50 min-max | B p99 (median) | A/B p50 |
|---|---|---|---|---|---|---|---|
| parse (all messages) | 30.0 | 28.3-30.8 | 54.2 | 29.2 | 28.3-30.0 | 47.5 | 1.027x |
| book update (all messages) | 80.8 | 80.0-88.3 | 584.2 | 80.8 | 79.2-85.0 | 532.5 | 1.000x |
| parse + book (decision msgs) | 109.2 | 107.5-119.2 | 589.2 | 108.3 | 106.7-113.3 | 546.7 | 1.008x |
| features + normalize | 292.5 | 266.7-336.7 | 910.0 | 284.2 | 271.7-322.5 | 817.5 | 1.029x |
| inference | 664.2 | 663.3-665.0 | 1240.0 | 625.8 | 623.3-626.7 | 857.5 | 1.061x |
| end-to-end msg -> decision | 1105.8 | 1060.8-1218.3 | 2214.2 | 1048.3 | 1031.7-1126.7 | 1793.3 | 1.055x |

One pinned core, batch 1, CPU only. Bit-exactness (engine vs scalar reference, features vs
features_reference) is checked inside every replay.
