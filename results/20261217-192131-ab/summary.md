```
date: 2026-12-17T19:21:35+05:30
A: origin/main b814b3119fe9e6a3c544f7c7a3aaaea8710b9752
B: e66c7c2f0fdc860760b638290e3bb489ab8b4ffe
rustc: rustc 1.100.1 (20ddd0171 2026-11-25)
features: avx512, threads: 4, iters: 20000, runs: 3, pin: taskset -c 4-7
CPU(s):                                  8
Model name:                              Intel(R) Xeon(R) Processor
L1d cache:                               384 KiB (8 instances)
L2 cache:                                16 MiB (8 instances)
L3 cache:                                320 MiB (1 instance)
load average at start: 1.82 2.32 1.96
load average at end: 1.82 2.14 1.92
```

| model | path | A p50 (median) | A p50 min-max | A p99 (median) | A runs | B p50 (median) | B p50 min-max | B p99 (median) | B runs | A/B p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| tiny 64-256-256-1 | CPU ternary SIMD (CpuEngine) | 0.737 | 0.734-0.858 | 1.01 | 3 | 0.828 | 0.702-0.857 | 1.23 | 3 | 0.890x |
| tiny 64-256-256-1 | CPU ternary SIMD x4 threads | 0.733 | 0.730-0.858 | 0.99 | 3 | 0.879 | 0.705-0.907 | 1.21 | 3 | 0.834x |
| small 256-1024-1024-16 | CPU ternary SIMD (CpuEngine) | 7.826 | 7.593-7.902 | 11.08 | 3 | 8.432 | 6.833-8.860 | 12.10 | 3 | 0.928x |
| small 256-1024-1024-16 | CPU ternary SIMD x4 threads | 5.176 | 5.035-6.367 | 8.38 | 3 | 5.772 | 5.235-6.979 | 12.01 | 3 | 0.897x |
| medium 1024-1024-1024-1024-4 | CPU ternary SIMD (CpuEngine) | 17.822 | 17.779-17.944 | 25.61 | 3 | 15.635 | 15.533-15.682 | 21.59 | 3 | 1.140x |
| medium 1024-1024-1024-1024-4 | CPU ternary SIMD x4 threads | 10.954 | 10.124-11.151 | 15.18 | 3 | 10.338 | 10.269-10.933 | 19.06 | 3 | 1.060x |

All values in microseconds, end to end per request, batch 1, CPU only.
