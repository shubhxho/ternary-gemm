slice: 219414116 bytes, symbols [(14, "AAPL"), (331, "AMD"), (1718, "CSCO"), (4118, "INTC"), (5217, "MSFT")]
engine: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes]
cpu simd level: avx512-vnni
messages: 7189693, decisions (RTH book updates, two-sided): 6971855, unknown order refs: 0
tsc: 0.4167 ns/tick; timer overhead p50 14.2 ns (included in each stage below)
ternary engine bit-exact vs scalar reference on 2000 replayed decisions
features bit-exact vs features_reference on 6971855 decisions (warm-up pass)

| stage (ns)                         |          n |     mean |      p50 |      p90 |      p99 |    p99.9 |        max |
|---|---|---|---|---|---|---|---|
| parse (all messages)               |    7189693 |     26.8 |     28.3 |     35.0 |      42.5 |      107.5 |    25741.5 |
| book update (all messages)         |    7189693 |    109.2 |     79.2 |    205.0 |     477.5 |     1967.5 | 12930679.2 |
| parse + book (decision msgs)       |    6971855 |    131.7 |    106.7 |    226.7 |     479.2 |      823.3 | 12930699.2 |
| features + normalize               |    6971855 |    306.6 |    271.7 |    519.2 |     757.5 |     3855.0 |  2686712.7 |
| inference                          |    6971855 |    636.4 |    626.7 |    632.5 |     780.0 |     2136.6 |   797360.3 |
| end-to-end msg -> decision         |    6971855 |   1074.8 |   1031.7 |   1275.8 |    1602.5 |     7332.4 | 12943731.6 |

replay throughput (untimed pass): 0.98 M msgs/s, 0.95 M decisions/s, 7.340 s wall
timed pass: 8.105 s wall, 8.100 s CPU (100% of one core)
inference share of mean end-to-end decision latency: 59.2%
wrote r3/itch-div-2.json
