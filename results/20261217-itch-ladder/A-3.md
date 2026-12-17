slice: 219414116 bytes, symbols [(14, "AAPL"), (331, "AMD"), (1718, "CSCO"), (4118, "INTC"), (5217, "MSFT")]
engine: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes]
cpu simd level: avx512-vnni
messages: 7189693, decisions (RTH book updates, two-sided): 6971855, unknown order refs: 0
tsc: 0.4167 ns/tick; timer overhead p50 14.2 ns (included in each stage below)
ternary engine bit-exact vs scalar reference on 2000 replayed decisions
features bit-exact vs features_reference on 6971855 decisions (warm-up pass)

| stage (ns)                         |          n |     mean |      p50 |      p90 |      p99 |    p99.9 |        max |
|---|---|---|---|---|---|---|---|
| parse (all messages)               |    7189693 |     32.1 |     30.8 |     45.8 |      71.7 |      303.3 |    71310.3 |
| book update (all messages)         |    7189693 |    134.6 |     88.3 |    270.0 |     650.0 |     1886.7 |  1194558.4 |
| parse + book (decision msgs)       |    6971855 |    163.2 |    119.2 |    302.5 |     670.8 |     1139.2 |  1194596.8 |
| features + normalize               |    6971855 |    390.4 |    332.5 |    684.2 |     982.5 |     4485.0 |  2181296.7 |
| inference                          |    6971855 |    754.2 |    663.3 |    979.2 |    1250.8 |     2533.3 |  8934689.4 |
| end-to-end msg -> decision         |    6971855 |   1307.9 |   1197.5 |   1785.0 |    2371.7 |    10312.4 |  8934957.7 |

replay throughput (untimed pass): 0.88 M msgs/s, 0.85 M decisions/s, 8.172 s wall
timed pass: 9.837 s wall, 9.820 s CPU (100% of one core)
inference share of mean end-to-end decision latency: 57.7%
wrote r3/itch-main-3.json
