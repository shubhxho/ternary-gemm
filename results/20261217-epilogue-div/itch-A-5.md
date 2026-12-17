slice: 219414116 bytes, symbols [(14, "AAPL"), (331, "AMD"), (1718, "CSCO"), (4118, "INTC"), (5217, "MSFT")]
engine: ternary W2A8 [64, 256, 256, 1] CpuEngine [avx512-vnni-gfni lanes]
cpu simd level: avx512-vnni
messages: 7189693, decisions (RTH book updates, two-sided): 6971855, unknown order refs: 0
tsc: 0.4167 ns/tick; timer overhead p50 14.2 ns (included in each stage below)
ternary engine bit-exact vs scalar reference on 2000 replayed decisions
features bit-exact vs features_reference on 6971855 decisions (warm-up pass)

| stage (ns)                         |          n |     mean |      p50 |      p90 |      p99 |    p99.9 |        max |
|---|---|---|---|---|---|---|---|
| parse (all messages)               |    7189693 |     28.0 |     29.2 |     36.7 |      54.2 |      192.5 |    42680.6 |
| book update (all messages)         |    7189693 |    116.1 |     80.8 |    223.3 |     584.2 |     1882.5 |   341800.6 |
| parse + book (decision msgs)       |    6971855 |    139.5 |    108.3 |    245.8 |     589.2 |      977.5 |    42957.3 |
| features + normalize               |    6971855 |    343.5 |    292.5 |    612.5 |     910.0 |     3703.3 |   579191.0 |
| inference                          |    6971855 |    689.4 |    665.0 |    671.7 |    1240.0 |     2490.8 |   120811.8 |
| end-to-end msg -> decision         |    6971855 |   1172.4 |   1105.8 |   1445.0 |    2214.2 |     6346.6 |   581661.8 |

replay throughput (untimed pass): 0.88 M msgs/s, 0.85 M decisions/s, 8.164 s wall
timed pass: 8.789 s wall, 8.790 s CPU (100% of one core)
inference share of mean end-to-end decision latency: 58.8%
wrote r3/itch-main-5.json
