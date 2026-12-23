# Evaluation run - real_games

**2026-12-23T18:01:23+00:00** | commit `83d18476` (dirty) | Stockfish 19 Lite WASM depth 8, Threads=1, Hash=16MB

Positions: **200**


## Headline metrics

| Metric | Value | n |
|---|---:|---:|
| Legality rate | 100.0% | 200/200 |
| Top-1 agreement | 23.5% | 47/200 |
| Top-3 containment | 35.0% | 70/200 |
| Mean move regret | 343.05 cp | 191 |
| Median move regret | 150 cp | 191 |
| p95 move regret | 1119 cp | 191 |
| Blunder rate (>300cp) | 39.79% | 76/191 |
| Engine latency p50 / p95 | 354.31 / 748.57 ms | 200 |
| Stockfish latency p50 / p95 | 4.32 / 16.02 ms | 200 |

> **Latency is host-dependent and is the one metric here that does NOT reproduce.** Repeated runs of identical code on the same machine in a single session produced median engine latencies between roughly 620ms and 1300ms depending on what else the host was doing. Quality metrics above reproduced exactly across runs; latency did not. Do not read a latency change between runs or phases as an engine change.


### Chance reference

A uniformly random legal move would agree with Stockfish's top move **8.49%** of the time and fall in its top 3 **19.47%** of the time on this suite (mean over positions of min(N, legal_moves)/legal_moves).


## Mate handling

Regret is defined for **191/200** positions. Mate scores are ordinals, not centipawns, so mate-involved positions are excluded from every centipawn aggregate and counted here instead.

| Mate status | Count |
|---|---:|
| `none` | 191 |
| `missed_forced_mate` | 5 |
| `both_moves_lose_to_forced_mate` | 3 |
| `both_forced_mate_for_mover` | 1 |

## By category

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| endgame | 21 | 19.05% | 28.57% | 180.61 | 107.0 |
| middlegame | 179 | 24.02% | 35.75% | 359.95 | 179 |

Small groups are descriptive only - no significance is implied.


## By side to move

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| black | 85 | 27.06% | 37.65% | 332.2 | 128 |
| white | 115 | 20.87% | 33.04% | 351.05 | 205.0 |

Small groups are descriptive only - no significance is implied.


## Rank correlation

Spearman rho between the engine's ranking and Stockfish's ranking of the **same** candidate moves (Stockfish's top 8), computed on ranks only so the engine's non-centipawn scale is irrelevant.

Mean **0.16**, median **0.14**, over 191 positions.


## Per-position results

| ID | Cat | STM | Engine | Stockfish | Regret cp | Mate status | ms |
|---|---|---|---|---|---:|---|---:|
| RG001 | middlegame | W | `e4c6` | `f1f8` | 750 |  | 412 |
| RG002 | middlegame | W | `e3e6` | `f3h4` | 364 |  | 205 |
| RG003 | middlegame | B | `e7f7` | `h5g6` | 38 |  | 404 |
| RG004 | middlegame | W | `c4f1` | `c4f1` | 0 |  | 12 |
| RG005 | middlegame | W | `g1f3` | `g1f3` | 0 |  | 257 |
| RG006 | endgame | W | `c5c4` | `c5c6` | 274 |  | 122 |
| RG007 | middlegame | B | `f6e4` | `f6g4` | 616 |  | 564 |
| RG008 | middlegame | B | `b2a1` | `b2a1` | 0 |  | 322 |
| RG009 | endgame | W | `b7b8q` | `b7b8q` | - | both_forced_mate_for_mover | 31 |
| RG010 | middlegame | B | `h4f6` | `g7f6` | 1081 |  | 59 |
| RG011 | middlegame | B | `e6c5` | `f7e7` | 537 |  | 294 |
| RG012 | middlegame | B | `c4c3` | `c4c7` | 242 |  | 233 |
| RG013 | middlegame | B | `c8g4` | `g8h7` | 71 |  | 315 |
| RG014 | middlegame | W | `h5d5` | `b2g7` | 1119 |  | 510 |
| RG015 | middlegame | W | `e2h5` | `h1g1` | 450 |  | 461 |
| RG016 | middlegame | W | `b1c3` | `e1g1` | 119 |  | 360 |
| RG017 | middlegame | B | `f8e7` | `f8e7` | 0 |  | 11 |
| RG018 | middlegame | B | `c6f3` | `c6f3` | 0 |  | 484 |
| RG019 | middlegame | W | `h5e5` | `d1e1` | 827 |  | 375 |
| RG020 | middlegame | W | `c2g6` | `e2f2` | 82 |  | 734 |
| RG021 | middlegame | B | `d8d5` | `c8e6` | 1263 |  | 340 |
| RG022 | middlegame | W | `d1g4` | `f1e1` | - | missed_forced_mate | 381 |
| RG023 | endgame | B | `e5d4` | `f8e8` | 1057 |  | 391 |
| RG024 | middlegame | B | `d8d1` | `d8d1` | 0 |  | 307 |
| RG025 | middlegame | B | `b4c2` | `b4c2` | 0 |  | 403 |
| RG026 | middlegame | B | `b2c3` | `a8e8` | 870 |  | 382 |
| RG027 | middlegame | B | `c8g4` | `c8g4` | 0 |  | 405 |
| RG028 | middlegame | B | `g8h7` | `g8f8` | -14 |  | 76 |
| RG029 | middlegame | B | `c8c7` | `c8c7` | 0 |  | 615 |
| RG030 | middlegame | W | `d3g6` | `e6f7` | 229 |  | 563 |
| RG031 | middlegame | W | `d6c6` | `c3e2` | 647 |  | 238 |
| RG032 | middlegame | B | `b2a1` | `b7a6` | 938 |  | 356 |
| RG033 | middlegame | W | `d2c2` | `b1a3` | 1105 |  | 361 |
| RG034 | middlegame | W | `e3e4` | `a1d1` | 115 |  | 360 |
| RG035 | middlegame | W | `d5e6` | `d5d6` | 1188 |  | 331 |
| RG036 | middlegame | B | `g7h6` | `g8h8` | 110 |  | 32 |
| RG037 | middlegame | B | `b2d4` | `f6g6` | -7 |  | 313 |
| RG038 | endgame | B | `f4b4` | `f4f3` | 104 |  | 47 |
| RG039 | middlegame | W | `e1e7` | `d4f3` | 234 |  | 590 |
| RG040 | endgame | W | `f6f4` | `e7g7` | - | missed_forced_mate | 193 |
| RG041 | middlegame | W | `g3g4` | `d2c4` | -8 |  | 71 |
| RG042 | middlegame | W | `h4f6` | `d3c2` | 74 |  | 353 |
| RG043 | middlegame | B | `e6d5` | `g8h8` | 3 |  | 208 |
| RG044 | middlegame | B | `d4b2` | `d4e3` | 341 |  | 258 |
| RG045 | middlegame | W | `b1e1` | `b3b4` | 59 |  | 169 |
| RG046 | middlegame | B | `f7f6` | `f7f6` | 0 |  | 491 |
| RG047 | middlegame | B | `d8c7` | `d8c7` | 0 |  | 380 |
| RG048 | middlegame | W | `e5e6` | `f3d1` | 290 |  | 347 |
| RG049 | middlegame | B | `d8d4` | `d8f6` | 1270 |  | 372 |
| RG050 | endgame | W | `b4a4` | `b4c3` | 52 |  | 59 |
| RG051 | middlegame | B | `f6h8` | `f6h8` | 0 |  | 27 |
| RG052 | middlegame | W | `f4d6` | `f4d6` | 0 |  | 303 |
| RG053 | middlegame | W | `h1h4` | `h1h4` | 0 |  | 500 |
| RG054 | middlegame | W | `d4f6` | `g5f6` | 1097 |  | 434 |
| RG055 | middlegame | W | `e4c2` | `e4c2` | 0 |  | 404 |
| RG056 | middlegame | W | `d2c2` | `d4d5` | -15 |  | 250 |
| RG057 | endgame | W | `e4e7` | `e4e7` | 0 |  | 232 |
| RG058 | middlegame | W | `c3e4` | `c3e4` | 0 |  | 528 |
| RG059 | middlegame | W | `a7c6` | `a7c6` | 0 |  | 688 |
| RG060 | middlegame | B | `c6c7` | `c6d6` | 551 |  | 412 |
| RG061 | middlegame | W | `g2f3` | `b1d2` | 234 |  | 342 |
| RG062 | middlegame | W | `d1c2` | `d1c2` | 0 |  | 49 |
| RG063 | middlegame | W | `c1d1` | `e2d1` | -10 |  | 25 |
| RG064 | middlegame | W | `e5f7` | `f2f4` | 64 |  | 575 |
| RG065 | middlegame | B | `f5e3` | `d8h4` | 263 |  | 316 |
| RG066 | middlegame | B | `d8d1` | `d8e7` | 491 |  | 468 |
| RG067 | endgame | W | `g3h2` | `g3f4` | 58 |  | 19 |
| RG068 | middlegame | B | `e7f6` | `g8f6` | 21 |  | 97 |
| RG069 | middlegame | W | `f2g3` | `f2g3` | 0 |  | 17 |
| RG070 | middlegame | W | `f6c6` | `c1e3` | 98 |  | 417 |
| RG071 | middlegame | B | `a5c3` | `c8c1` | 497 |  | 619 |
| RG072 | middlegame | B | `h8g7` | `h8g7` | 0 |  | 24 |
| RG073 | middlegame | B | `d8e7` | `d8e7` | 0 |  | 38 |
| RG074 | middlegame | B | `f6d5` | `f6d5` | 0 |  | 426 |
| RG075 | middlegame | W | `g5e7` | `h5h6` | 202 |  | 302 |
| RG076 | middlegame | B | `a2h2` | `a2g2` | - | missed_forced_mate | 815 |
| RG077 | middlegame | W | `d3b5` | `c2c3` | 559 |  | 104 |
| RG078 | middlegame | B | `f8d6` | `d8d3` | 150 |  | 329 |
| RG079 | middlegame | W | `f7e6` | `f7g8` | 435 |  | 340 |
| RG080 | middlegame | W | `g6f4` | `g6f4` | 0 |  | 146 |
| RG081 | middlegame | B | `a4d4` | `b6b5` | -117 |  | 453 |
| RG082 | middlegame | W | `f4c7` | `d1h5` | 528 |  | 587 |
| RG083 | endgame | W | `f4f5` | `b4a5` | 174 |  | 78 |
| RG084 | middlegame | B | `e8e7` | `e8e7` | 0 |  | 46 |
| RG085 | middlegame | W | `g7h8` | `g2c6` | 923 |  | 315 |
| RG086 | middlegame | W | `f2d4` | `d2b2` | 153 |  | 155 |
| RG087 | middlegame | W | `d1d8` | `d1c2` | 22 |  | 577 |
| RG088 | middlegame | B | `d6f4` | `d4h4` | 128 |  | 407 |
| RG089 | middlegame | B | `h7h5` | `c7b6` | 134 |  | 457 |
| RG090 | endgame | W | `e2f1` | `e2e3` | 6 |  | 89 |
| RG091 | middlegame | B | `h2g2` | `h2h4` | 753 |  | 502 |
| RG092 | middlegame | B | `d5c3` | `d5c3` | 0 |  | 167 |
| RG093 | middlegame | W | `d1d6` | `a6c8` | 607 |  | 99 |
| RG094 | middlegame | B | `d7e6` | `d7e6` | 0 |  | 42 |
| RG095 | middlegame | B | `d8f6` | `a1f6` | 157 |  | 346 |
| RG096 | middlegame | B | `e7c6` | `a5a4` | 130 |  | 172 |
| RG097 | middlegame | W | `d1d5` | `e2h5` | 719 |  | 448 |
| RG098 | middlegame | B | `f8d8` | `b6b5` | 96 |  | 399 |
| RG099 | middlegame | W | `c5e6` | `a3b4` | 240 |  | 472 |
| RG100 | middlegame | W | `e5f7` | `d2f3` | 432 |  | 361 |
| RG101 | middlegame | W | `g5e7` | `g5f6` | 0 |  | 305 |
| RG102 | middlegame | W | `e6f7` | `h1g1` | 936 |  | 186 |
| RG103 | middlegame | W | `c4c6` | `c4c2` | 920 |  | 655 |
| RG104 | middlegame | B | `f6d5` | `f6d5` | 0 |  | 375 |
| RG105 | middlegame | W | `e1f1` | `e1f1` | 0 |  | 434 |
| RG106 | middlegame | W | `b3e6` | `d4d5` | 555 |  | 343 |
| RG107 | middlegame | B | `d6f6` | `d6d7` | 39 |  | 368 |
| RG108 | middlegame | W | `b2d4` | `f2f4` | 593 |  | 606 |
| RG109 | endgame | W | `d7e7` | `d2d6` | -13 |  | 170 |
| RG110 | middlegame | B | `h6g8` | `h6g8` | - | both_moves_lose_to_forced_mate | 44 |
| RG111 | middlegame | B | `d7e5` | `e7f5` | -170 |  | 366 |
| RG112 | middlegame | B | `d5f3` | `c7c3` | 104 |  | 635 |
| RG113 | middlegame | B | `f4e4` | `e8g8` | 1287 |  | 475 |
| RG114 | middlegame | W | `d2e4` | `f3g4` | 148 |  | 421 |
| RG115 | middlegame | W | `c7c6` | `c7a7` | 1139 |  | 212 |
| RG116 | middlegame | W | `f3f6` | `f1e1` | 1025 |  | 591 |
| RG117 | middlegame | W | `g5f6` | `g5f6` | 0 |  | 469 |
| RG118 | middlegame | W | `h8g8` | `e1g1` | 1167 |  | 248 |
| RG119 | middlegame | W | `d4e6` | `b3e6` | 236 |  | 577 |
| RG120 | middlegame | W | `g1h1` | `g1h1` | 0 |  | 46 |
| RG121 | middlegame | B | `e8e1` | `e8e1` | 0 |  | 298 |
| RG122 | middlegame | W | `d3c2` | `a2a4` | 208 |  | 59 |
| RG123 | middlegame | B | `b2b3` | `b2b3` | - | both_moves_lose_to_forced_mate | 29 |
| RG124 | endgame | B | `c2f2` | `c2f2` | 0 |  | 299 |
| RG125 | middlegame | B | `h4e4` | `h4g5` | 1495 |  | 422 |
| RG126 | middlegame | W | `f1f7` | `f1f7` | 0 |  | 702 |
| RG127 | middlegame | W | `g4e6` | `f1b1` | -19 |  | 245 |
| RG128 | middlegame | B | `e1f2` | `e1a5` | 710 |  | 602 |
| RG129 | middlegame | W | `g5h4` | `d2c4` | 241 |  | 608 |
| RG130 | endgame | B | `d8g8` | `d8d3` | 364 |  | 302 |
| RG131 | middlegame | B | `c6c2` | `b4a3` | 987 |  | 809 |
| RG132 | middlegame | W | `a4c6` | `f2f3` | 389 |  | 503 |
| RG133 | middlegame | B | `e4f4` | `e4e3` | 140 |  | 317 |
| RG134 | middlegame | W | `f3g4` | `d3d4` | 917 |  | 275 |
| RG135 | middlegame | W | `c3b4` | `g2h3` | 1006 |  | 508 |
| RG136 | middlegame | W | `a7d4` | `e4f5` | 66 |  | 821 |
| RG137 | middlegame | B | `f6e4` | `g4d7` | 564 |  | 526 |
| RG138 | middlegame | B | `g7f7` | `g8h8` | 396 |  | 48 |
| RG139 | middlegame | W | `g5f6` | `b2b4` | 701 |  | 414 |
| RG140 | middlegame | B | `d8d4` | `c6a5` | 868 |  | 571 |
| RG141 | middlegame | W | `c1b2` | `e1d1` | -101 |  | 160 |
| RG142 | endgame | B | `a2g2` | `h7h8` | 122 |  | 89 |
| RG143 | middlegame | W | `c3d5` | `g1f3` | 566 |  | 579 |
| RG144 | middlegame | W | `e4f6` | `d4d5` | 773 |  | 417 |
| RG145 | middlegame | W | `e3c5` | `e3f2` | 179 |  | 639 |
| RG146 | middlegame | B | `f8f7` | `d4f5` | 908 |  | 838 |
| RG147 | middlegame | W | `h4f6` | `h4e1` | 186 |  | 902 |
| RG148 | middlegame | W | `d5d8` | `d5c5` | -161 |  | 902 |
| RG149 | middlegame | W | `d1d5` | `b2b4` | 765 |  | 554 |
| RG150 | middlegame | W | `e3e5` | `f3f4` | 469 |  | 682 |
| RG151 | middlegame | W | `d1d4` | `c1g5` | 700 |  | 567 |
| RG152 | middlegame | B | `h3g2` | `h3g2` | 0 |  | 528 |
| RG153 | endgame | W | `f1d1` | `f2f4` | 117 |  | 278 |
| RG154 | middlegame | B | `h3h4` | `h3e6` | 1119 |  | 233 |
| RG155 | middlegame | W | `e2f2` | `g1f3` | 62 |  | 71 |
| RG156 | middlegame | B | `h7h6` | `g8f8` | 63 |  | 491 |
| RG157 | middlegame | W | `b7f3` | `h3h4` | 842 |  | 42 |
| RG158 | middlegame | W | `d3d4` | `b7c6` | 81 |  | 245 |
| RG159 | middlegame | W | `f1f2` | `f1f2` | 0 |  | 32 |
| RG160 | middlegame | W | `e4c6` | `b2b4` | 606 |  | 410 |
| RG161 | middlegame | W | `d5e4` | `d5e4` | 0 |  | 432 |
| RG162 | middlegame | W | `f3f6` | `d5d6` | 1168 |  | 471 |
| RG163 | middlegame | W | `b7a8` | `b7c6` | -142 |  | 879 |
| RG164 | middlegame | B | `f6e4` | `b2c3` | 58 |  | 584 |
| RG165 | middlegame | W | `e7f7` | `d1e1` | 583 |  | 489 |
| RG166 | middlegame | B | `d8d4` | `h7h5` | - | both_moves_lose_to_forced_mate | 321 |
| RG167 | middlegame | W | `b3d5` | `f1e1` | 515 |  | 749 |
| RG168 | middlegame | W | `b3a4` | `b3a4` | 0 |  | 14 |
| RG169 | middlegame | W | `e4c6` | `e4f3` | 692 |  | 788 |
| RG170 | middlegame | B | `c6d5` | `e6d5` | 42 |  | 727 |
| RG171 | middlegame | B | `c8h3` | `g8e7` | 433 |  | 457 |
| RG172 | middlegame | W | `d1d2` | `d1d2` | 0 |  | 15 |
| RG173 | middlegame | B | `e7b4` | `a6b4` | 634 |  | 300 |
| RG174 | endgame | W | `c5f5` | `b8f4` | 355 |  | 106 |
| RG175 | endgame | W | `h7d7` | `h7h8` | - | missed_forced_mate | 168 |
| RG176 | middlegame | W | `e3d1` | `e3d1` | 0 |  | 23 |
| RG177 | middlegame | B | `c6d4` | `e6f5` | 442 |  | 138 |
| RG178 | middlegame | W | `e4e8` | `a1d1` | - | missed_forced_mate | 176 |
| RG179 | middlegame | B | `h6f5` | `e5e4` | 207 |  | 277 |
| RG180 | middlegame | W | `g3g4` | `g3g4` | 0 |  | 189 |
| RG181 | middlegame | B | `f6f3` | `g6g5` | 130 |  | 522 |
| RG182 | middlegame | B | `e2g3` | `h7h5` | 68 |  | 696 |
| RG183 | middlegame | B | `e4c4` | `g3f1` | 872 |  | 413 |
| RG184 | middlegame | W | `d6c8` | `c2c3` | -8 |  | 543 |
| RG185 | middlegame | W | `c3d5` | `h2h3` | 561 |  | 984 |
| RG186 | middlegame | W | `e5e7` | `e5d5` | 1329 |  | 571 |
| RG187 | middlegame | B | `d2b2` | `f7e6` | 671 |  | 1256 |
| RG188 | middlegame | W | `f3d4` | `f3d4` | 0 |  | 378 |
| RG189 | middlegame | W | `b3e6` | `e1c1` | 476 |  | 744 |
| RG190 | middlegame | B | `e4f3` | `d4d3` | 930 |  | 275 |
| RG191 | middlegame | B | `d8h4` | `a1c2` | 1115 |  | 291 |
| RG192 | middlegame | W | `c7e5` | `c7f4` | 1228 |  | 151 |
| RG193 | middlegame | W | `c1c6` | `c1c6` | 0 |  | 162 |
| RG194 | endgame | B | `a5b6` | `d2a2` | 110 |  | 151 |
| RG195 | middlegame | W | `b3d5` | `h6f8` | 858 |  | 360 |
| RG196 | endgame | W | `d2e3` | `d2c1` | 45 |  | 78 |
| RG197 | endgame | B | `b3e3` | `g8h7` | 426 |  | 220 |
| RG198 | endgame | B | `f4g2` | `f4g2` | 0 |  | 81 |
| RG199 | middlegame | W | `c1b1` | `c7b7` | 242 |  | 170 |
| RG200 | middlegame | W | `h4f6` | `d2g5` | 918 |  | 385 |

---

POV convention: All evaluations are expressed from the perspective of the side to move in the ORIGINAL position (the player choosing the move). Positive centipawns are good for that player.

Regret: move_regret_cp = eval_after_stockfish_move - eval_after_engine_move, both produced by the same Stockfish configuration and both converted to the mover's POV. Positive means the engine gave up that many centipawns. Negative values are retained, not clamped.

