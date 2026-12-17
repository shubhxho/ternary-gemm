slice: 219414116 bytes, symbols [(14, "AAPL"), (331, "AMD"), (1718, "CSCO"), (4118, "INTC"), (5217, "MSFT")]
engine: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes]
cpu simd level: avx512-vnni
messages: 7189693, decisions (RTH book updates, two-sided): 6971855, unknown order refs: 0
tsc: 0.4167 ns/tick; timer overhead p50 14.2 ns (included in each stage below)
ternary engine bit-exact vs scalar reference on 2000 replayed decisions
features bit-exact vs features_reference on 6971855 decisions (warm-up pass)

| stage (ns)                         |          n |     mean |      p50 |      p90 |      p99 |    p99.9 |        max |
|---|---|---|---|---|---|---|---|
| parse (all messages)               |    7189693 |     27.4 |     29.2 |     35.0 |      50.8 |      139.2 |    88495.1 |
| book update (all messages)         |    7189693 |    123.4 |     81.7 |    231.7 |     615.8 |     1862.5 |  1950181.6 |
| parse + book (decision msgs)       |    6971855 |    145.9 |    109.2 |    252.5 |     610.8 |      984.2 |  1950220.8 |
| features + normalize               |    6971855 |    360.9 |    303.3 |    643.3 |     916.7 |     3759.1 |  1369835.3 |
| inference                          |    6971855 |    646.0 |    625.0 |    631.7 |    1005.8 |     2385.8 |  2123597.8 |
| end-to-end msg -> decision         |    6971855 |   1152.8 |   1089.2 |   1430.0 |    2011.7 |     6425.8 |  2124729.4 |

replay throughput (untimed pass): 0.91 M msgs/s, 0.88 M decisions/s, 7.889 s wall
timed pass: 8.641 s wall, 8.600 s CPU (100% of one core)
inference share of mean end-to-end decision latency: 56.0%
wrote r3/itch-div-4.json
