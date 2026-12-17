```
date: 2026-12-17T23:16:20+05:30
A: origin/main 06ecb60192d2dcb88440cdc6ccaeb00c9455c128
B: 06ecb60192d2dcb88440cdc6ccaeb00c9455c128
rustc: rustc 1.100.1 (20ddd0171 2026-11-25)
features: avx512, engine: ternary, model: /tmp/tg-work/ternary-gemm/results/itch-20261125/models/qat.tgmlp, runs: 3, pin: taskset -c 4
slice: /workspace/itch-data/slice5.itch 219414116 bytes
CPU(s):                                  8
Model name:                              Intel(R) Xeon(R) Processor
L1d cache:                               384 KiB (8 instances)
L2 cache:                                16 MiB (8 instances)
L3 cache:                                320 MiB (1 instance)
load average at start: 1.45 1.94 1.72
load average at end: 1.39 1.86 1.74
```

- A: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes], 6971855 decisions, 3 runs
- B: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes], 6971855 decisions, 3 runs

| stage (ns) | A p50 (median) | A p50 min-max | A p99 (median) | B p50 (median) | B p50 min-max | B p99 (median) | A/B p50 |
|---|---|---|---|---|---|---|---|
| parse (all messages) | 28.3 | 28.3-30.0 | 45.8 | 28.3 | 28.3-30.0 | 44.2 | 1.000x |
| book update (all messages) | 78.3 | 78.3-80.0 | 508.3 | 79.2 | 78.3-82.5 | 545.0 | 0.989x |
| parse + book (decision msgs) | 105.0 | 105.0-107.5 | 510.0 | 105.8 | 105.0-110.8 | 554.2 | 0.992x |
| features + normalize | 271.7 | 268.3-309.2 | 782.5 | 291.7 | 255.8-312.5 | 861.7 | 0.931x |
| inference | 669.2 | 668.3-693.3 | 1090.0 | 664.2 | 664.2-665.0 | 827.5 | 1.008x |
| end-to-end msg -> decision | 1085.8 | 1070.0-1135.0 | 1932.5 | 1107.5 | 1038.3-1120.8 | 1781.7 | 0.980x |

One pinned core, batch 1, CPU only. Bit-exactness (engine vs scalar reference, features vs
features_reference) is checked inside every replay.
