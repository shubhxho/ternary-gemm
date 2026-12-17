# ITCH book: sorted-Vec ladder vs BTreeMap

```
date: 2026-12-17 (box clock, IST)
machine: 8-vCPU Intel Xeon VM (model 207, AVX-512 F/BW/VNNI/VBMI + GFNI, 2 MiB L2/core), shared with other tenants
pin: taskset -c 4, one replay at a time, variants interleaved per round
slice: 2019-01-30 Nasdaq ITCH, AAPL/AMD/CSCO/INTC/MSFT, 7,189,693 messages
model: results/itch-20261125/models/qat.tgmlp (ternary [64, 256, 256, 1])
binaries: --features avx512 (default features on)
A: main 06ecb60, B: perf/itch-ladder-book; itch replay --engine ternary, 5 interleaved runs
```

- A: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes], 6971855 decisions, 5 runs
- B: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes], 6971855 decisions, 5 runs

| stage (ns) | A p50 (median) | A p50 min-max | A p99 (median) | B p50 (median) | B p50 min-max | B p99 (median) | A/B p50 |
|---|---|---|---|---|---|---|---|
| parse (all messages) | 30.0 | 28.3-30.8 | 54.2 | 28.3 | 28.3-30.0 | 52.5 | 1.060x |
| book update (all messages) | 80.8 | 80.0-88.3 | 584.2 | 57.5 | 55.8-60.0 | 590.8 | 1.405x |
| parse + book (decision msgs) | 109.2 | 107.5-119.2 | 589.2 | 84.2 | 82.5-88.3 | 591.7 | 1.297x |
| features + normalize | 292.5 | 266.7-336.7 | 910.0 | 265.0 | 224.2-286.7 | 863.3 | 1.104x |
| inference | 664.2 | 663.3-665.0 | 1240.0 | 665.0 | 663.3-674.2 | 961.7 | 0.999x |
| end-to-end msg -> decision | 1105.8 | 1060.8-1218.3 | 2214.2 | 1064.2 | 1005.0-1125.8 | 1946.7 | 1.039x |

One pinned core, batch 1, CPU only. Bit-exactness (engine vs scalar reference, features vs
features_reference) is checked inside every replay.
