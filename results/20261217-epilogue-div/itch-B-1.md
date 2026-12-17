slice: 219414116 bytes, symbols [(14, "AAPL"), (331, "AMD"), (1718, "CSCO"), (4118, "INTC"), (5217, "MSFT")]
engine: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes]
cpu simd level: avx512-vnni
messages: 7189693, decisions (RTH book updates, two-sided): 6971855, unknown order refs: 0
tsc: 0.4167 ns/tick; timer overhead p50 14.2 ns (included in each stage below)
ternary engine bit-exact vs scalar reference on 2000 replayed decisions
features bit-exact vs features_reference on 6971855 decisions (warm-up pass)

| stage (ns)                         |          n |     mean |      p50 |      p90 |      p99 |    p99.9 |        max |
|---|---|---|---|---|---|---|---|
| parse (all messages)               |    7189693 |     30.3 |     29.2 |     35.8 |      47.5 |      329.2 |    59854.7 |
| book update (all messages)         |    7189693 |    111.0 |     80.0 |    212.5 |     511.7 |     2013.3 |   311866.1 |
| parse + book (decision msgs)       |    6971855 |    135.7 |    107.5 |    235.0 |     522.5 |     2161.7 |    61399.7 |
| features + normalize               |    6971855 |    326.1 |    280.8 |    550.8 |     799.2 |     3785.8 | 13568835.9 |
| inference                          |    6971855 |    643.4 |    625.8 |    632.5 |     857.5 |     2374.2 | 13049950.6 |
| end-to-end msg -> decision         |    6971855 |   1105.3 |   1045.8 |   1317.5 |    1748.3 |     7355.0 | 13576261.7 |

replay throughput (untimed pass): 0.95 M msgs/s, 0.92 M decisions/s, 7.567 s wall
timed pass: 8.352 s wall, 8.350 s CPU (100% of one core)
inference share of mean end-to-end decision latency: 58.2%
wrote r3/itch-div-1.json
