```
date: 2026-12-17T19:18:45+05:30
A: origin/main b814b3119fe9e6a3c544f7c7a3aaaea8710b9752
B: e66c7c2f0fdc860760b638290e3bb489ab8b4ffe
rustc: rustc 1.100.1 (20ddd0171 2026-11-25)
features: avx512, threads: 1, iters: 20000, runs: 5, pin: taskset -c 4
CPU(s):                                  8
Model name:                              Intel(R) Xeon(R) Processor
L1d cache:                               384 KiB (8 instances)
L2 cache:                                16 MiB (8 instances)
L3 cache:                                320 MiB (1 instance)
load average at start: 2.28 2.71 1.97
load average at end: 1.59 2.30 1.95
```

| model | path | A p50 (median) | A p50 min-max | A p99 (median) | A runs | B p50 (median) | B p50 min-max | B p99 (median) | B runs | A/B p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| tiny 64-256-256-1 | CPU ternary SIMD (CpuEngine) | 0.732 | 0.728-0.859 | 0.75 | 5 | 0.700 | 0.694-0.811 | 0.77 | 5 | 1.046x |
| small 256-1024-1024-16 | CPU ternary SIMD (CpuEngine) | 7.784 | 7.709-10.152 | 11.29 | 5 | 6.904 | 6.783-6.963 | 11.36 | 5 | 1.127x |
| medium 1024-1024-1024-1024-4 | CPU ternary SIMD (CpuEngine) | 17.803 | 17.680-18.047 | 28.33 | 5 | 15.785 | 15.498-17.359 | 23.28 | 5 | 1.128x |

All values in microseconds, end to end per request, batch 1, CPU only.
