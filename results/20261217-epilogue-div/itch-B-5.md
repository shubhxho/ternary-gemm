slice: 219414116 bytes, symbols [(14, "AAPL"), (331, "AMD"), (1718, "CSCO"), (4118, "INTC"), (5217, "MSFT")]
engine: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes]
cpu simd level: avx512-vnni
messages: 7189693, decisions (RTH book updates, two-sided): 6971855, unknown order refs: 0
tsc: 0.4167 ns/tick; timer overhead p50 14.2 ns (included in each stage below)
ternary engine bit-exact vs scalar reference on 2000 replayed decisions
features bit-exact vs features_reference on 6971855 decisions (warm-up pass)

| stage (ns)                         |          n |     mean |      p50 |      p90 |      p99 |    p99.9 |        max |
|---|---|---|---|---|---|---|---|
| parse (all messages)               |    7189693 |     35.9 |     30.0 |     40.0 |      59.2 |     3987.5 |  4313433.0 |
| book update (all messages)         |    7189693 |    130.6 |     85.0 |    249.2 |     636.7 |     2884.1 |  6800222.0 |
| parse + book (decision msgs)       |    6971855 |    161.4 |    113.3 |    274.2 |     660.8 |     4693.3 |  6800250.3 |
| features + normalize               |    6971855 |    383.0 |    322.5 |    672.5 |     970.8 |     3932.5 | 36644152.8 |
| inference                          |    6971855 |    680.7 |    625.8 |    801.7 |    1253.3 |     4750.0 |    96216.0 |
| end-to-end msg -> decision         |    6971855 |   1225.1 |   1126.7 |   1583.3 |    2369.1 |     8866.6 | 36653068.6 |

replay throughput (untimed pass): 0.94 M msgs/s, 0.91 M decisions/s, 7.658 s wall
timed pass: 9.178 s wall, 9.180 s CPU (100% of one core)
inference share of mean end-to-end decision latency: 55.6%
wrote r3/itch-div-5.json
