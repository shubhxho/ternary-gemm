slice: 219414116 bytes, symbols [(14, "AAPL"), (331, "AMD"), (1718, "CSCO"), (4118, "INTC"), (5217, "MSFT")]
engine: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes]
cpu simd level: avx512-vnni
messages: 7189693, decisions (RTH book updates, two-sided): 6971855, unknown order refs: 0
tsc: 0.4167 ns/tick; timer overhead p50 14.2 ns (included in each stage below)
ternary engine bit-exact vs scalar reference on 2000 replayed decisions
features bit-exact vs features_reference on 6971855 decisions (warm-up pass)

| stage (ns)                         |          n |     mean |      p50 |      p90 |      p99 |    p99.9 |        max |
|---|---|---|---|---|---|---|---|
| parse (all messages)               |    7189693 |     30.9 |     28.3 |     35.0 |      46.7 |      332.5 |  1017845.4 |
| book update (all messages)         |    7189693 |    116.1 |     80.8 |    218.3 |     532.5 |     2386.6 |  2986252.6 |
| parse + book (decision msgs)       |    6971855 |    142.2 |    108.3 |    240.8 |     546.7 |     3989.1 |  2988249.2 |
| features + normalize               |    6971855 |    334.1 |    284.2 |    563.3 |     817.5 |     4373.3 | 25406279.7 |
| inference                          |    6971855 |    640.4 |    623.3 |    629.2 |     845.0 |     4391.6 |    61557.0 |
| end-to-end msg -> decision         |    6971855 |   1116.7 |   1048.3 |   1328.3 |    1793.3 |     9334.1 | 25417866.3 |

replay throughput (untimed pass): 0.94 M msgs/s, 0.91 M decisions/s, 7.671 s wall
timed pass: 8.474 s wall, 8.470 s CPU (100% of one core)
inference share of mean end-to-end decision latency: 57.4%
wrote r3/itch-div-3.json
