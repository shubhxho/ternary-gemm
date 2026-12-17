slice: 219414116 bytes, symbols [(14, "AAPL"), (331, "AMD"), (1718, "CSCO"), (4118, "INTC"), (5217, "MSFT")]
engine: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes]
cpu simd level: avx512-vnni
messages: 7189693, decisions (RTH book updates, two-sided): 6971855, unknown order refs: 0
tsc: 0.4167 ns/tick; timer overhead p50 14.2 ns (included in each stage below)
ternary engine bit-exact vs scalar reference on 2000 replayed decisions
features bit-exact vs features_reference on 6971855 decisions (warm-up pass)

| stage (ns)                         |          n |     mean |      p50 |      p90 |      p99 |    p99.9 |        max |
|---|---|---|---|---|---|---|---|
| parse (all messages)               |    7189693 |     35.5 |     30.0 |     40.8 |      60.0 |      392.5 | 14510031.9 |
| book update (all messages)         |    7189693 |    135.7 |     85.8 |    262.5 |     696.7 |     2476.6 |   448134.8 |
| parse + book (decision msgs)       |    6971855 |    165.9 |    115.0 |    286.7 |     717.5 |     4165.0 | 14512631.9 |
| features + normalize               |    6971855 |    400.8 |    336.7 |    726.7 |    1028.3 |     4103.3 |   620517.7 |
| inference                          |    6971855 |    722.4 |    665.0 |    825.0 |    1276.7 |     3675.0 | 26592351.9 |
| end-to-end msg -> decision         |    6971855 |   1289.1 |   1218.3 |   1670.8 |    2433.3 |     8889.1 | 26593125.2 |

replay throughput (untimed pass): 0.88 M msgs/s, 0.85 M decisions/s, 8.167 s wall
timed pass: 9.684 s wall, 9.690 s CPU (100% of one core)
inference share of mean end-to-end decision latency: 56.0%
wrote r3/itch-main-4.json
