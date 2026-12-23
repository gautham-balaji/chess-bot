# Evaluation run - real_games

**2026-12-23T18:01:39+00:00** | commit `83d18476` (dirty) | Stockfish 19 Lite WASM depth 8, Threads=1, Hash=16MB

Positions: **200**


## Headline metrics

| Metric | Value | n |
|---|---:|---:|
| Legality rate | 100.0% | 200/200 |
| Top-1 agreement | 37.5% | 75/200 |
| Top-3 containment | 57.0% | 114/200 |
| Mean move regret | 77.83 cp | 191 |
| Median move regret | 21 cp | 191 |
| p95 move regret | 366 cp | 191 |
| Blunder rate (>300cp) | 7.33% | 14/191 |
| Engine latency p50 / p95 | 358.71 / 831.35 ms | 200 |
| Stockfish latency p50 / p95 | 3.95 / 15.72 ms | 200 |

> **Latency is host-dependent and is the one metric here that does NOT reproduce.** Repeated runs of identical code on the same machine in a single session produced median engine latencies between roughly 620ms and 1300ms depending on what else the host was doing. Quality metrics above reproduced exactly across runs; latency did not. Do not read a latency change between runs or phases as an engine change.


### Chance reference

A uniformly random legal move would agree with Stockfish's top move **8.49%** of the time and fall in its top 3 **19.47%** of the time on this suite (mean over positions of min(N, legal_moves)/legal_moves).


## Mate handling

Regret is defined for **191/200** positions. Mate scores are ordinals, not centipawns, so mate-involved positions are excluded from every centipawn aggregate and counted here instead.

| Mate status | Count |
|---|---:|
| `none` | 191 |
| `both_forced_mate_for_mover` | 5 |
| `both_moves_lose_to_forced_mate` | 3 |
| `missed_forced_mate` | 1 |

## By category

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| endgame | 21 | 33.33% | 42.86% | 100.5 | 87.0 |
| middlegame | 179 | 37.99% | 58.66% | 75.47 | 0 |

Small groups are descriptive only - no significance is implied.


## By side to move

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| black | 85 | 37.65% | 54.12% | 92.91 | 42 |
| white | 115 | 37.39% | 59.13% | 66.72 | 0.0 |

Small groups are descriptive only - no significance is implied.


## Rank correlation

Spearman rho between the engine's ranking and Stockfish's ranking of the **same** candidate moves (Stockfish's top 8), computed on ranks only so the engine's non-centipawn scale is irrelevant.

Mean **0.29**, median **0.33**, over 191 positions.


## Per-position results

| ID | Cat | STM | Engine | Stockfish | Regret cp | Mate status | ms |
|---|---|---|---|---|---:|---|---:|
| RG001 | middlegame | W | `f1f8` | `f1f8` | 0 |  | 523 |
| RG002 | middlegame | W | `e3d3` | `f3h4` | 216 |  | 241 |
| RG003 | middlegame | B | `e7f7` | `h5g6` | 38 |  | 545 |
| RG004 | middlegame | W | `c4f1` | `c4f1` | 0 |  | 20 |
| RG005 | middlegame | W | `g1f3` | `g1f3` | 0 |  | 370 |
| RG006 | endgame | W | `c5c6` | `c5c6` | 0 |  | 176 |
| RG007 | middlegame | B | `b6b2` | `f6g4` | 114 |  | 805 |
| RG008 | middlegame | B | `b2a1` | `b2a1` | 0 |  | 307 |
| RG009 | endgame | W | `b7b8q` | `b7b8q` | - | both_forced_mate_for_mover | 33 |
| RG010 | middlegame | B | `g7f6` | `g7f6` | 0 |  | 31 |
| RG011 | middlegame | B | `f7f6` | `f7e7` | 63 |  | 309 |
| RG012 | middlegame | B | `c4c8` | `c4c7` | 75 |  | 192 |
| RG013 | middlegame | B | `c8g4` | `g8h7` | 71 |  | 348 |
| RG014 | middlegame | W | `c1b1` | `b2g7` | 159 |  | 512 |
| RG015 | middlegame | W | `f2f3` | `h1g1` | 127 |  | 496 |
| RG016 | middlegame | W | `c2c4` | `e1g1` | 83 |  | 368 |
| RG017 | middlegame | B | `f8e7` | `f8e7` | 0 |  | 16 |
| RG018 | middlegame | B | `c6f3` | `c6f3` | 0 |  | 767 |
| RG019 | middlegame | W | `a2a3` | `d1e1` | 158 |  | 612 |
| RG020 | middlegame | W | `c2g6` | `e2f2` | 82 |  | 831 |
| RG021 | middlegame | B | `f8e8` | `c8e6` | 157 |  | 337 |
| RG022 | middlegame | W | `d1g4` | `f1e1` | - | missed_forced_mate | 396 |
| RG023 | endgame | B | `f8d8` | `f8e8` | -26 |  | 395 |
| RG024 | middlegame | B | `d8d1` | `d8d1` | 0 |  | 306 |
| RG025 | middlegame | B | `b4c2` | `b4c2` | 0 |  | 423 |
| RG026 | middlegame | B | `f7f6` | `a8e8` | 165 |  | 387 |
| RG027 | middlegame | B | `c8g4` | `c8g4` | 0 |  | 424 |
| RG028 | middlegame | B | `g8h7` | `g8f8` | -14 |  | 41 |
| RG029 | middlegame | B | `c8c7` | `c8c7` | 0 |  | 391 |
| RG030 | middlegame | W | `g5f7` | `e6f7` | -107 |  | 649 |
| RG031 | middlegame | W | `d6d1` | `c3e2` | 60 |  | 255 |
| RG032 | middlegame | B | `e8e7` | `b7a6` | 85 |  | 384 |
| RG033 | middlegame | W | `d2d3` | `b1a3` | 434 |  | 353 |
| RG034 | middlegame | W | `e3e4` | `a1d1` | 115 |  | 365 |
| RG035 | middlegame | W | `d5d6` | `d5d6` | 0 |  | 355 |
| RG036 | middlegame | B | `g7h6` | `g8h8` | 110 |  | 37 |
| RG037 | middlegame | B | `b2d4` | `f6g6` | -7 |  | 359 |
| RG038 | endgame | B | `f4g4` | `f4f3` | 98 |  | 52 |
| RG039 | middlegame | W | `d4f3` | `d4f3` | 0 |  | 467 |
| RG040 | endgame | W | `e7g7` | `e7g7` | - | both_forced_mate_for_mover | 191 |
| RG041 | middlegame | W | `g3g4` | `d2c4` | -8 |  | 66 |
| RG042 | middlegame | W | `h4f6` | `d3c2` | 74 |  | 338 |
| RG043 | middlegame | B | `e6d5` | `g8h8` | 3 |  | 218 |
| RG044 | middlegame | B | `d4b2` | `d4e3` | 341 |  | 284 |
| RG045 | middlegame | W | `c2c4` | `b3b4` | 24 |  | 168 |
| RG046 | middlegame | B | `f7f6` | `f7f6` | 0 |  | 398 |
| RG047 | middlegame | B | `d8c7` | `d8c7` | 0 |  | 383 |
| RG048 | middlegame | W | `e5e3` | `f3d1` | 679 |  | 357 |
| RG049 | middlegame | B | `f2h3` | `d8f6` | 159 |  | 387 |
| RG050 | endgame | W | `f4f5` | `b4c3` | 82 |  | 58 |
| RG051 | middlegame | B | `f6h8` | `f6h8` | 0 |  | 32 |
| RG052 | middlegame | W | `f4d6` | `f4d6` | 0 |  | 284 |
| RG053 | middlegame | W | `h1h4` | `h1h4` | 0 |  | 535 |
| RG054 | middlegame | W | `g5f6` | `g5f6` | 0 |  | 415 |
| RG055 | middlegame | W | `e4c2` | `e4c2` | 0 |  | 390 |
| RG056 | middlegame | W | `d2c3` | `d4d5` | -29 |  | 245 |
| RG057 | endgame | W | `e4e7` | `e4e7` | 0 |  | 236 |
| RG058 | middlegame | W | `c3e4` | `c3e4` | 0 |  | 734 |
| RG059 | middlegame | W | `a7c6` | `a7c6` | 0 |  | 669 |
| RG060 | middlegame | B | `c6c7` | `c6d6` | 551 |  | 376 |
| RG061 | middlegame | W | `g2f3` | `b1d2` | 234 |  | 288 |
| RG062 | middlegame | W | `c3e1` | `d1c2` | 146 |  | 45 |
| RG063 | middlegame | W | `c1d1` | `e2d1` | -10 |  | 24 |
| RG064 | middlegame | W | `e5f7` | `f2f4` | 64 |  | 638 |
| RG065 | middlegame | B | `g4e3` | `d8h4` | 228 |  | 519 |
| RG066 | middlegame | B | `d8e7` | `d8e7` | 0 |  | 908 |
| RG067 | endgame | W | `g3h2` | `g3f4` | 58 |  | 17 |
| RG068 | middlegame | B | `e7f6` | `g8f6` | 21 |  | 101 |
| RG069 | middlegame | W | `f2g3` | `f2g3` | 0 |  | 20 |
| RG070 | middlegame | W | `f6c6` | `c1e3` | 98 |  | 478 |
| RG071 | middlegame | B | `c8c1` | `c8c1` | 0 |  | 741 |
| RG072 | middlegame | B | `h8g7` | `h8g7` | 0 |  | 18 |
| RG073 | middlegame | B | `d8e7` | `d8e7` | 0 |  | 34 |
| RG074 | middlegame | B | `f6d5` | `f6d5` | 0 |  | 505 |
| RG075 | middlegame | W | `g5e7` | `h5h6` | 202 |  | 545 |
| RG076 | middlegame | B | `a2g2` | `a2g2` | - | both_forced_mate_for_mover | 743 |
| RG077 | middlegame | W | `c2c3` | `c2c3` | 0 |  | 147 |
| RG078 | middlegame | B | `d8d3` | `d8d3` | 0 |  | 534 |
| RG079 | middlegame | W | `f1f2` | `f7g8` | 576 |  | 479 |
| RG080 | middlegame | W | `g6f4` | `g6f4` | 0 |  | 159 |
| RG081 | middlegame | B | `a4d4` | `b6b5` | -117 |  | 495 |
| RG082 | middlegame | W | `g1f3` | `d1h5` | 70 |  | 334 |
| RG083 | endgame | W | `a3a4` | `b4a5` | 174 |  | 144 |
| RG084 | middlegame | B | `e8e7` | `e8e7` | 0 |  | 61 |
| RG085 | middlegame | W | `g2c6` | `g2c6` | 0 |  | 311 |
| RG086 | middlegame | W | `f2h4` | `d2b2` | 29 |  | 163 |
| RG087 | middlegame | W | `d1d8` | `d1c2` | 22 |  | 629 |
| RG088 | middlegame | B | `d6b6` | `d4h4` | 114 |  | 774 |
| RG089 | middlegame | B | `h7h5` | `c7b6` | 134 |  | 842 |
| RG090 | endgame | W | `e2f1` | `e2e3` | 6 |  | 51 |
| RG091 | middlegame | B | `f6h5` | `h2h4` | 53 |  | 296 |
| RG092 | middlegame | B | `d5c3` | `d5c3` | 0 |  | 191 |
| RG093 | middlegame | W | `a6c8` | `a6c8` | 0 |  | 140 |
| RG094 | middlegame | B | `d7e6` | `d7e6` | 0 |  | 79 |
| RG095 | middlegame | B | `g6f7` | `a1f6` | 83 |  | 641 |
| RG096 | middlegame | B | `e7g6` | `a5a4` | -4 |  | 260 |
| RG097 | middlegame | W | `b2b4` | `e2h5` | -24 |  | 814 |
| RG098 | middlegame | B | `f8d8` | `b6b5` | 96 |  | 660 |
| RG099 | middlegame | W | `c1c4` | `a3b4` | 208 |  | 529 |
| RG100 | middlegame | W | `c1c3` | `d2f3` | -2 |  | 407 |
| RG101 | middlegame | W | `g5e7` | `g5f6` | 0 |  | 421 |
| RG102 | middlegame | W | `e6e5` | `h1g1` | 133 |  | 249 |
| RG103 | middlegame | W | `b1b7` | `c4c2` | -9 |  | 769 |
| RG104 | middlegame | B | `f6d5` | `f6d5` | 0 |  | 694 |
| RG105 | middlegame | W | `e1f1` | `e1f1` | 0 |  | 254 |
| RG106 | middlegame | W | `a3c1` | `d4d5` | 164 |  | 479 |
| RG107 | middlegame | B | `d6f6` | `d6d7` | 39 |  | 383 |
| RG108 | middlegame | W | `e4b7` | `f2f4` | 142 |  | 667 |
| RG109 | endgame | W | `d7d5` | `d2d6` | 92 |  | 164 |
| RG110 | middlegame | B | `h6g8` | `h6g8` | - | both_moves_lose_to_forced_mate | 89 |
| RG111 | middlegame | B | `d7c5` | `e7f5` | -36 |  | 552 |
| RG112 | middlegame | B | `d5f3` | `c7c3` | 104 |  | 623 |
| RG113 | middlegame | B | `f4h6` | `e8g8` | 122 |  | 280 |
| RG114 | middlegame | W | `f3g4` | `f3g4` | 0 |  | 257 |
| RG115 | middlegame | W | `b2b4` | `c7a7` | 167 |  | 163 |
| RG116 | middlegame | W | `c3e4` | `f1e1` | 54 |  | 343 |
| RG117 | middlegame | W | `g5f6` | `g5f6` | 0 |  | 654 |
| RG118 | middlegame | W | `h8e5` | `e1g1` | 125 |  | 283 |
| RG119 | middlegame | W | `d4e6` | `b3e6` | 236 |  | 955 |
| RG120 | middlegame | W | `g1h1` | `g1h1` | 0 |  | 47 |
| RG121 | middlegame | B | `e8e1` | `e8e1` | 0 |  | 323 |
| RG122 | middlegame | W | `c3c4` | `a2a4` | 219 |  | 38 |
| RG123 | middlegame | B | `b2b3` | `b2b3` | - | both_moves_lose_to_forced_mate | 26 |
| RG124 | endgame | B | `c2f2` | `c2f2` | 0 |  | 251 |
| RG125 | middlegame | B | `a6a5` | `h4g5` | 139 |  | 247 |
| RG126 | middlegame | W | `c1g5` | `f1f7` | 161 |  | 781 |
| RG127 | middlegame | W | `e2e3` | `f1b1` | -20 |  | 244 |
| RG128 | middlegame | B | `c8d8` | `e1a5` | 55 |  | 606 |
| RG129 | middlegame | W | `a4d7` | `d2c4` | -2 |  | 1000 |
| RG130 | endgame | B | `d8g8` | `d8d3` | 364 |  | 387 |
| RG131 | middlegame | B | `b6c5` | `b4a3` | 172 |  | 1017 |
| RG132 | middlegame | W | `h4h5` | `f2f3` | 293 |  | 443 |
| RG133 | middlegame | B | `e4f4` | `e4e3` | 140 |  | 456 |
| RG134 | middlegame | W | `f1e1` | `d3d4` | 177 |  | 479 |
| RG135 | middlegame | W | `g2h3` | `g2h3` | 0 |  | 1250 |
| RG136 | middlegame | W | `a7d4` | `e4f5` | 66 |  | 1504 |
| RG137 | middlegame | B | `g4h5` | `g4d7` | 276 |  | 503 |
| RG138 | middlegame | B | `g7f7` | `g8h8` | 396 |  | 56 |
| RG139 | middlegame | W | `d1d2` | `b2b4` | 71 |  | 395 |
| RG140 | middlegame | B | `c6a5` | `c6a5` | 0 |  | 504 |
| RG141 | middlegame | W | `c1b2` | `e1d1` | -101 |  | 171 |
| RG142 | endgame | B | `a2g2` | `h7h8` | 122 |  | 70 |
| RG143 | middlegame | W | `g1f3` | `g1f3` | 0 |  | 523 |
| RG144 | middlegame | W | `d1c2` | `d4d5` | 241 |  | 788 |
| RG145 | middlegame | W | `e1f2` | `e3f2` | -1 |  | 885 |
| RG146 | middlegame | B | `d4c2` | `d4f5` | 367 |  | 889 |
| RG147 | middlegame | W | `h4g3` | `h4e1` | 361 |  | 565 |
| RG148 | middlegame | W | `d5d8` | `d5c5` | -161 |  | 671 |
| RG149 | middlegame | W | `f1e1` | `b2b4` | 64 |  | 438 |
| RG150 | middlegame | W | `f3f4` | `f3f4` | 0 |  | 280 |
| RG151 | middlegame | W | `d1f3` | `c1g5` | 95 |  | 343 |
| RG152 | middlegame | B | `h3g2` | `h3g2` | 0 |  | 322 |
| RG153 | endgame | W | `f1d1` | `f2f4` | 117 |  | 171 |
| RG154 | middlegame | B | `h3f3` | `h3e6` | 46 |  | 185 |
| RG155 | middlegame | W | `e2f2` | `g1f3` | 62 |  | 58 |
| RG156 | middlegame | B | `h7h6` | `g8f8` | 63 |  | 433 |
| RG157 | middlegame | W | `h3h4` | `h3h4` | 0 |  | 40 |
| RG158 | middlegame | W | `b7c6` | `b7c6` | 0 |  | 246 |
| RG159 | middlegame | W | `f1f2` | `f1f2` | 0 |  | 36 |
| RG160 | middlegame | W | `a2a3` | `b2b4` | -2 |  | 626 |
| RG161 | middlegame | W | `d5e4` | `d5e4` | 0 |  | 482 |
| RG162 | middlegame | W | `f3f5` | `d5d6` | 366 |  | 640 |
| RG163 | middlegame | W | `b7c6` | `b7c6` | 0 |  | 1045 |
| RG164 | middlegame | B | `d8a5` | `b2c3` | 613 |  | 686 |
| RG165 | middlegame | W | `e7b7` | `d1e1` | -14 |  | 507 |
| RG166 | middlegame | B | `h7h6` | `h7h5` | - | both_moves_lose_to_forced_mate | 358 |
| RG167 | middlegame | W | `b3c4` | `f1e1` | 34 |  | 453 |
| RG168 | middlegame | W | `b3a4` | `b3a4` | 0 |  | 29 |
| RG169 | middlegame | W | `e4f3` | `e4f3` | 0 |  | 800 |
| RG170 | middlegame | B | `c6d5` | `e6d5` | 42 |  | 515 |
| RG171 | middlegame | B | `c8h3` | `g8e7` | 433 |  | 479 |
| RG172 | middlegame | W | `d1d2` | `d1d2` | 0 |  | 18 |
| RG173 | middlegame | B | `f8g7` | `a6b4` | 165 |  | 318 |
| RG174 | endgame | W | `c5b5` | `b8f4` | 141 |  | 114 |
| RG175 | endgame | W | `h7h8` | `h7h8` | - | both_forced_mate_for_mover | 175 |
| RG176 | middlegame | W | `e3d1` | `e3d1` | 0 |  | 27 |
| RG177 | middlegame | B | `c6b8` | `e6f5` | 51 |  | 144 |
| RG178 | middlegame | W | `a1d1` | `a1d1` | - | both_forced_mate_for_mover | 240 |
| RG179 | middlegame | B | `h6g4` | `e5e4` | 543 |  | 550 |
| RG180 | middlegame | W | `g3g4` | `g3g4` | 0 |  | 258 |
| RG181 | middlegame | B | `h7h6` | `g6g5` | 136 |  | 492 |
| RG182 | middlegame | B | `e2g3` | `h7h5` | 68 |  | 459 |
| RG183 | middlegame | B | `g3f1` | `g3f1` | 0 |  | 594 |
| RG184 | middlegame | W | `d6c8` | `c2c3` | -8 |  | 368 |
| RG185 | middlegame | W | `a3a4` | `h2h3` | 188 |  | 550 |
| RG186 | middlegame | W | `e5g5` | `e5d5` | -200 |  | 288 |
| RG187 | middlegame | B | `f7e6` | `f7e6` | 0 |  | 643 |
| RG188 | middlegame | W | `f3d4` | `f3d4` | 0 |  | 523 |
| RG189 | middlegame | W | `f3e5` | `e1c1` | 81 |  | 483 |
| RG190 | middlegame | B | `e8c8` | `d4d3` | -21 |  | 295 |
| RG191 | middlegame | B | `a1c2` | `a1c2` | 0 |  | 309 |
| RG192 | middlegame | W | `a1d1` | `c7f4` | -280 |  | 159 |
| RG193 | middlegame | W | `c1c6` | `c1c6` | 0 |  | 166 |
| RG194 | endgame | B | `a5b6` | `d2a2` | 110 |  | 149 |
| RG195 | middlegame | W | `h6f8` | `h6f8` | 0 |  | 316 |
| RG196 | endgame | W | `d2e3` | `d2c1` | 45 |  | 72 |
| RG197 | endgame | B | `b3e3` | `g8h7` | 426 |  | 228 |
| RG198 | endgame | B | `f4g2` | `f4g2` | 0 |  | 87 |
| RG199 | middlegame | W | `c1b1` | `c7b7` | 242 |  | 240 |
| RG200 | middlegame | W | `d2g5` | `d2g5` | 0 |  | 460 |

---

POV convention: All evaluations are expressed from the perspective of the side to move in the ORIGINAL position (the player choosing the move). Positive centipawns are good for that player.

Regret: move_regret_cp = eval_after_stockfish_move - eval_after_engine_move, both produced by the same Stockfish configuration and both converted to the mover's POV. Positive means the engine gave up that many centipawns. Negative values are retained, not clamped.

