```
date: 2026-12-17T19:23:26+05:30
A: origin/main b814b3119fe9e6a3c544f7c7a3aaaea8710b9752
B: e66c7c2f0fdc860760b638290e3bb489ab8b4ffe
rustc: rustc 1.100.1 (20ddd0171 2026-11-25)
features: avx512, threads: 4, iters: 20000, runs: 5, pin: taskset -c 4-7
CPU(s):                                  8
Model name:                              Intel(R) Xeon(R) Processor
L1d cache:                               384 KiB (8 instances)
L2 cache:                                16 MiB (8 instances)
L3 cache:                                320 MiB (1 instance)
load average at start: 2.49 2.27 1.97
load average at end: 2.08 2.16 1.99
```

| model | path | A p50 (median) | A p50 min-max | A p99 (median) | A runs | B p50 (median) | B p50 min-max | B p99 (median) | B runs | A/B p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| tiny 64-256-256-1 | CPU ternary SIMD (CpuEngine) | 0.733 | 0.730-0.897 | 1.01 | 5 | 0.701 | 0.700-0.730 | 0.91 | 5 | 1.046x |
| tiny 64-256-256-1 | CPU ternary SIMD x4 threads | 0.736 | 0.730-0.893 | 1.02 | 5 | 0.705 | 0.702-0.737 | 0.93 | 5 | 1.044x |
| small 256-1024-1024-16 | CPU ternary SIMD (CpuEngine) | 7.875 | 7.868-10.495 | 12.07 | 5 | 6.946 | 6.842-8.132 | 12.71 | 5 | 1.134x |
| small 256-1024-1024-16 | CPU ternary SIMD x4 threads | 5.642 | 5.107-6.095 | 9.19 | 5 | 5.162 | 4.844-5.861 | 9.15 | 5 | 1.093x |
| medium 1024-1024-1024-1024-4 | CPU ternary SIMD (CpuEngine) | 17.810 | 17.683-24.433 | 27.27 | 5 | 15.732 | 15.580-19.105 | 22.91 | 5 | 1.132x |
| medium 1024-1024-1024-1024-4 | CPU ternary SIMD x4 threads | 11.760 | 10.355-11.934 | 21.79 | 5 | 10.281 | 9.603-10.477 | 17.05 | 5 | 1.144x |

All values in microseconds, end to end per request, batch 1, CPU only.
