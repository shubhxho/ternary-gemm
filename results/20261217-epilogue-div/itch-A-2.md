slice: 219414116 bytes, symbols [(14, "AAPL"), (331, "AMD"), (1718, "CSCO"), (4118, "INTC"), (5217, "MSFT")]
engine: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes]
cpu simd level: avx512-vnni
messages: 7189693, decisions (RTH book updates, two-sided): 6971855, unknown order refs: 0
tsc: 0.4167 ns/tick; timer overhead p50 14.2 ns (included in each stage below)
ternary engine bit-exact vs scalar reference on 2000 replayed decisions
features bit-exact vs features_reference on 6971855 decisions (warm-up pass)

| stage (ns)                         |          n |     mean |      p50 |      p90 |      p99 |    p99.9 |        max |
|---|---|---|---|---|---|---|---|
| parse (all messages)               |    7189693 |     32.7 |     30.0 |     36.7 |      50.0 |     3472.5 |    28289.8 |
| book update (all messages)         |    7189693 |    112.8 |     80.0 |    202.5 |     485.8 |     1918.3 | 29146654.3 |
| parse + book (decision msgs)       |    6971855 |    141.5 |    107.5 |    225.0 |     505.0 |     3959.1 | 29146686.8 |
| features + normalize               |    6971855 |    300.2 |    266.7 |    509.2 |     770.0 |     3675.8 | 16634174.1 |
| inference                          |    6971855 |    684.2 |    664.2 |    670.0 |    1236.7 |     2095.0 | 20884835.6 |
| end-to-end msg -> decision         |    6971855 |   1125.9 |   1060.8 |   1312.5 |    2095.8 |     6977.5 | 29163675.8 |

replay throughput (untimed pass): 0.92 M msgs/s, 0.89 M decisions/s, 7.805 s wall
timed pass: 8.465 s wall, 8.470 s CPU (100% of one core)
inference share of mean end-to-end decision latency: 60.8%
wrote r3/itch-main-2.json
