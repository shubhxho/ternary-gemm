slice: 219414116 bytes, symbols [(14, "AAPL"), (331, "AMD"), (1718, "CSCO"), (4118, "INTC"), (5217, "MSFT")]
engine: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes]
cpu simd level: avx512-vnni
messages: 7189693, decisions (RTH book updates, two-sided): 6971855, unknown order refs: 0
tsc: 0.4167 ns/tick; timer overhead p50 14.2 ns (included in each stage below)
ternary engine bit-exact vs scalar reference on 2000 replayed decisions
features bit-exact vs features_reference on 6971855 decisions (warm-up pass)

| stage (ns)                         |          n |     mean |      p50 |      p90 |      p99 |    p99.9 |        max |
|---|---|---|---|---|---|---|---|
| parse (all messages)               |    7189693 |     32.1 |     28.3 |     38.3 |      47.5 |     1945.0 |   292352.3 |
| book update (all messages)         |    7189693 |    112.3 |     80.8 |    201.7 |     454.2 |     2016.7 | 17264211.6 |
| parse + book (decision msgs)       |    6971855 |    139.7 |    109.2 |    224.2 |     475.0 |     2365.8 | 17264248.2 |
| features + normalize               |    6971855 |    322.7 |    273.3 |    490.0 |     727.5 |     3914.1 |  7882548.4 |
| inference                          |    6971855 |    681.4 |    664.2 |    670.0 |     807.5 |     2466.7 | 21260026.3 |
| end-to-end msg -> decision         |    6971855 |   1143.8 |   1080.8 |   1295.8 |    1662.5 |     7463.3 | 21260416.3 |

replay throughput (untimed pass): 0.85 M msgs/s, 0.82 M decisions/s, 8.470 s wall
timed pass: 8.622 s wall, 8.620 s CPU (100% of one core)
inference share of mean end-to-end decision latency: 59.6%
wrote r3/itch-main-1.json
