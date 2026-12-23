# Evaluation run - real_games

**2026-12-23T18:45:24+00:00** | commit `664297fe` (dirty) | Stockfish 19 Lite WASM depth 8, Threads=1, Hash=16MB

Positions: **200**


## Headline metrics

| Metric | Value | n |
|---|---:|---:|
| Legality rate | 100.0% | 200/200 |
| Top-1 agreement | 38.0% | 76/200 |
| Top-3 containment | 57.0% | 114/200 |
| Mean move regret | 75.81 cp | 191 |
| Median move regret | 6 cp | 191 |
| p95 move regret | 366 cp | 191 |
| Blunder rate (>300cp) | 7.33% | 14/191 |
| Engine latency p50 / p95 | 358.98 / 790.67 ms | 200 |
| Stockfish latency p50 / p95 | 3.91 / 13.4 ms | 200 |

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
| endgame | 21 | 33.33% | 42.86% | 98.78 | 87.0 |
| middlegame | 179 | 38.55% | 58.66% | 73.42 | 0 |

Small groups are descriptive only - no significance is implied.


## By side to move

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| black | 85 | 37.65% | 54.12% | 92.53 | 42 |
| white | 115 | 38.26% | 59.13% | 63.5 | 0.0 |

Small groups are descriptive only - no significance is implied.


## Rank correlation

Spearman rho between the engine's ranking and Stockfish's ranking of the **same** candidate moves (Stockfish's top 8), computed on ranks only so the engine's non-centipawn scale is irrelevant.

Mean **0.3**, median **0.36**, over 191 positions.


## Per-position results

| ID | Cat | STM | Engine | Stockfish | Regret cp | Mate status | ms |
|---|---|---|---|---|---:|---|---:|
| RG001 | middlegame | W | `f1f8` | `f1f8` | 0 |  | 467 |
| RG002 | middlegame | W | `e3d3` | `f3h4` | 216 |  | 229 |
| RG003 | middlegame | B | `e7f7` | `h5g6` | 38 |  | 663 |
| RG004 | middlegame | W | `c4f1` | `c4f1` | 0 |  | 22 |
| RG005 | middlegame | W | `g1f3` | `g1f3` | 0 |  | 458 |
| RG006 | endgame | W | `c5c6` | `c5c6` | 0 |  | 143 |
| RG007 | middlegame | B | `b6b2` | `f6g4` | 114 |  | 1049 |
| RG008 | middlegame | B | `b2a1` | `b2a1` | 0 |  | 331 |
| RG009 | endgame | W | `b7b8q` | `b7b8q` | - | both_forced_mate_for_mover | 50 |
| RG010 | middlegame | B | `g7f6` | `g7f6` | 0 |  | 67 |
| RG011 | middlegame | B | `f7f6` | `f7e7` | 63 |  | 578 |
| RG012 | middlegame | B | `c4c8` | `c4c7` | 75 |  | 373 |
| RG013 | middlegame | B | `c8g4` | `g8h7` | 71 |  | 634 |
| RG014 | middlegame | W | `c1b1` | `b2g7` | 159 |  | 896 |
| RG015 | middlegame | W | `f2f3` | `h1g1` | 127 |  | 507 |
| RG016 | middlegame | W | `c2c4` | `e1g1` | 83 |  | 392 |
| RG017 | middlegame | B | `f8e7` | `f8e7` | 0 |  | 16 |
| RG018 | middlegame | B | `c6f3` | `c6f3` | 0 |  | 570 |
| RG019 | middlegame | W | `a2a3` | `d1e1` | 158 |  | 607 |
| RG020 | middlegame | W | `c2g6` | `e2f2` | 82 |  | 1094 |
| RG021 | middlegame | B | `f8e8` | `c8e6` | 157 |  | 441 |
| RG022 | middlegame | W | `d1g4` | `f1e1` | - | missed_forced_mate | 432 |
| RG023 | endgame | B | `f8d8` | `f8e8` | -26 |  | 423 |
| RG024 | middlegame | B | `d8d1` | `d8d1` | 0 |  | 328 |
| RG025 | middlegame | B | `b4c2` | `b4c2` | 0 |  | 761 |
| RG026 | middlegame | B | `f7f6` | `a8e8` | 165 |  | 626 |
| RG027 | middlegame | B | `c8g4` | `c8g4` | 0 |  | 468 |
| RG028 | middlegame | B | `g8h7` | `g8f8` | -14 |  | 44 |
| RG029 | middlegame | B | `c8c7` | `c8c7` | 0 |  | 439 |
| RG030 | middlegame | W | `g5f7` | `e6f7` | -107 |  | 855 |
| RG031 | middlegame | W | `d6d1` | `c3e2` | 60 |  | 500 |
| RG032 | middlegame | B | `e8e7` | `b7a6` | 85 |  | 576 |
| RG033 | middlegame | W | `d2d3` | `b1a3` | 434 |  | 554 |
| RG034 | middlegame | W | `e3e4` | `a1d1` | 115 |  | 608 |
| RG035 | middlegame | W | `d5d6` | `d5d6` | 0 |  | 609 |
| RG036 | middlegame | B | `g7h6` | `g8h8` | 110 |  | 62 |
| RG037 | middlegame | B | `b2d4` | `f6g6` | -7 |  | 555 |
| RG038 | endgame | B | `f4g4` | `f4f3` | 98 |  | 81 |
| RG039 | middlegame | W | `d4f3` | `d4f3` | 0 |  | 780 |
| RG040 | endgame | W | `e7g7` | `e7g7` | - | both_forced_mate_for_mover | 377 |
| RG041 | middlegame | W | `g3g4` | `d2c4` | -8 |  | 75 |
| RG042 | middlegame | W | `h4f6` | `d3c2` | 74 |  | 374 |
| RG043 | middlegame | B | `e6d5` | `g8h8` | 3 |  | 242 |
| RG044 | middlegame | B | `d4b2` | `d4e3` | 341 |  | 539 |
| RG045 | middlegame | W | `c2c4` | `b3b4` | 24 |  | 285 |
| RG046 | middlegame | B | `f7f6` | `f7f6` | 0 |  | 744 |
| RG047 | middlegame | B | `d8c7` | `d8c7` | 0 |  | 417 |
| RG048 | middlegame | W | `e5e3` | `f3d1` | 679 |  | 407 |
| RG049 | middlegame | B | `f2h3` | `d8f6` | 159 |  | 495 |
| RG050 | endgame | W | `f4f5` | `b4c3` | 82 |  | 61 |
| RG051 | middlegame | B | `f6h8` | `f6h8` | 0 |  | 54 |
| RG052 | middlegame | W | `f4d6` | `f4d6` | 0 |  | 566 |
| RG053 | middlegame | W | `h1h4` | `h1h4` | 0 |  | 995 |
| RG054 | middlegame | W | `g5f6` | `g5f6` | 0 |  | 781 |
| RG055 | middlegame | W | `e4c2` | `e4c2` | 0 |  | 428 |
| RG056 | middlegame | W | `d2c3` | `d4d5` | -29 |  | 457 |
| RG057 | endgame | W | `e4e7` | `e4e7` | 0 |  | 249 |
| RG058 | middlegame | W | `c3e4` | `c3e4` | 0 |  | 855 |
| RG059 | middlegame | W | `a7c6` | `a7c6` | 0 |  | 1171 |
| RG060 | middlegame | B | `c6c7` | `c6d6` | 551 |  | 307 |
| RG061 | middlegame | W | `e1f1` | `b1d2` | 83 |  | 322 |
| RG062 | middlegame | W | `c3e1` | `d1c2` | 146 |  | 57 |
| RG063 | middlegame | W | `c1d1` | `e2d1` | -10 |  | 32 |
| RG064 | middlegame | W | `e5f7` | `f2f4` | 64 |  | 623 |
| RG065 | middlegame | B | `g4e3` | `d8h4` | 228 |  | 791 |
| RG066 | middlegame | B | `d8e7` | `d8e7` | 0 |  | 890 |
| RG067 | endgame | W | `g3h2` | `g3f4` | 58 |  | 28 |
| RG068 | middlegame | B | `e7f6` | `g8f6` | 21 |  | 119 |
| RG069 | middlegame | W | `f2g3` | `f2g3` | 0 |  | 22 |
| RG070 | middlegame | W | `f6c6` | `c1e3` | 98 |  | 455 |
| RG071 | middlegame | B | `c8c1` | `c8c1` | 0 |  | 846 |
| RG072 | middlegame | B | `h8g7` | `h8g7` | 0 |  | 24 |
| RG073 | middlegame | B | `d8e7` | `d8e7` | 0 |  | 37 |
| RG074 | middlegame | B | `f6d5` | `f6d5` | 0 |  | 507 |
| RG075 | middlegame | W | `g5e7` | `h5h6` | 202 |  | 347 |
| RG076 | middlegame | B | `a2g2` | `a2g2` | - | both_forced_mate_for_mover | 510 |
| RG077 | middlegame | W | `c2c3` | `c2c3` | 0 |  | 191 |
| RG078 | middlegame | B | `d8d3` | `d8d3` | 0 |  | 461 |
| RG079 | middlegame | W | `f1f2` | `f7g8` | 576 |  | 357 |
| RG080 | middlegame | W | `g6f4` | `g6f4` | 0 |  | 164 |
| RG081 | middlegame | B | `a4d4` | `b6b5` | -117 |  | 506 |
| RG082 | middlegame | W | `g1f3` | `d1h5` | 70 |  | 368 |
| RG083 | endgame | W | `a3a4` | `b4a5` | 174 |  | 74 |
| RG084 | middlegame | B | `e8e7` | `e8e7` | 0 |  | 47 |
| RG085 | middlegame | W | `g2c6` | `g2c6` | 0 |  | 313 |
| RG086 | middlegame | W | `f2h4` | `d2b2` | 29 |  | 158 |
| RG087 | middlegame | W | `d1d8` | `d1c2` | 22 |  | 526 |
| RG088 | middlegame | B | `d6b6` | `d4h4` | 114 |  | 429 |
| RG089 | middlegame | B | `h7h5` | `c7b6` | 134 |  | 494 |
| RG090 | endgame | W | `e2f1` | `e2e3` | 6 |  | 53 |
| RG091 | middlegame | B | `f6h5` | `h2h4` | 53 |  | 298 |
| RG092 | middlegame | B | `d5c3` | `d5c3` | 0 |  | 180 |
| RG093 | middlegame | W | `a6c8` | `a6c8` | 0 |  | 103 |
| RG094 | middlegame | B | `d7e6` | `d7e6` | 0 |  | 46 |
| RG095 | middlegame | B | `g6f7` | `a1f6` | 83 |  | 366 |
| RG096 | middlegame | B | `e7g6` | `a5a4` | -4 |  | 176 |
| RG097 | middlegame | W | `b2b4` | `e2h5` | -24 |  | 475 |
| RG098 | middlegame | B | `f8d8` | `b6b5` | 96 |  | 373 |
| RG099 | middlegame | W | `c1c4` | `a3b4` | 208 |  | 516 |
| RG100 | middlegame | W | `c1c3` | `d2f3` | -2 |  | 389 |
| RG101 | middlegame | W | `g5e7` | `g5f6` | 0 |  | 353 |
| RG102 | middlegame | W | `e6e5` | `h1g1` | 133 |  | 203 |
| RG103 | middlegame | W | `b1b7` | `c4c2` | -9 |  | 448 |
| RG104 | middlegame | B | `f6d5` | `f6d5` | 0 |  | 388 |
| RG105 | middlegame | W | `e1f1` | `e1f1` | 0 |  | 264 |
| RG106 | middlegame | W | `a3c1` | `d4d5` | 164 |  | 361 |
| RG107 | middlegame | B | `d6f6` | `d6d7` | 39 |  | 217 |
| RG108 | middlegame | W | `e4b7` | `f2f4` | 142 |  | 464 |
| RG109 | endgame | W | `d7d5` | `d2d6` | 92 |  | 116 |
| RG110 | middlegame | B | `h6g8` | `h6g8` | - | both_moves_lose_to_forced_mate | 47 |
| RG111 | middlegame | B | `d7c5` | `e7f5` | -36 |  | 314 |
| RG112 | middlegame | B | `d5f3` | `c7c3` | 104 |  | 368 |
| RG113 | middlegame | B | `f4h6` | `e8g8` | 122 |  | 280 |
| RG114 | middlegame | W | `f3g4` | `f3g4` | 0 |  | 259 |
| RG115 | middlegame | W | `b2b4` | `c7a7` | 167 |  | 168 |
| RG116 | middlegame | W | `c3e4` | `f1e1` | 54 |  | 344 |
| RG117 | middlegame | W | `g5f6` | `g5f6` | 0 |  | 503 |
| RG118 | middlegame | W | `h8e5` | `e1g1` | 125 |  | 269 |
| RG119 | middlegame | W | `d2e2` | `b3e6` | 99 |  | 562 |
| RG120 | middlegame | W | `g1h1` | `g1h1` | 0 |  | 45 |
| RG121 | middlegame | B | `e8e1` | `e8e1` | 0 |  | 250 |
| RG122 | middlegame | W | `c3c4` | `a2a4` | 219 |  | 35 |
| RG123 | middlegame | B | `b2b3` | `b2b3` | - | both_moves_lose_to_forced_mate | 21 |
| RG124 | endgame | B | `c2f2` | `c2f2` | 0 |  | 167 |
| RG125 | middlegame | B | `a6a5` | `h4g5` | 139 |  | 241 |
| RG126 | middlegame | W | `c1g5` | `f1f7` | 161 |  | 464 |
| RG127 | middlegame | W | `e2e3` | `f1b1` | -20 |  | 262 |
| RG128 | middlegame | B | `c8d8` | `e1a5` | 55 |  | 377 |
| RG129 | middlegame | W | `a4d7` | `d2c4` | -2 |  | 650 |
| RG130 | endgame | B | `d8g8` | `d8d3` | 364 |  | 195 |
| RG131 | middlegame | B | `b6c5` | `b4a3` | 172 |  | 483 |
| RG132 | middlegame | W | `h4h5` | `f2f3` | 293 |  | 284 |
| RG133 | middlegame | B | `e4f4` | `e4e3` | 140 |  | 245 |
| RG134 | middlegame | W | `f1e1` | `d3d4` | 177 |  | 402 |
| RG135 | middlegame | W | `g2h3` | `g2h3` | 0 |  | 752 |
| RG136 | middlegame | W | `e4f5` | `e4f5` | 0 |  | 859 |
| RG137 | middlegame | B | `g4h5` | `g4d7` | 276 |  | 495 |
| RG138 | middlegame | B | `g7f7` | `g8h8` | 396 |  | 45 |
| RG139 | middlegame | W | `d1d2` | `b2b4` | 71 |  | 416 |
| RG140 | middlegame | B | `c6a5` | `c6a5` | 0 |  | 523 |
| RG141 | middlegame | W | `c1b2` | `e1d1` | -101 |  | 168 |
| RG142 | endgame | B | `a2g2` | `h7h8` | 122 |  | 74 |
| RG143 | middlegame | W | `g1f3` | `g1f3` | 0 |  | 322 |
| RG144 | middlegame | W | `d1c2` | `d4d5` | 241 |  | 434 |
| RG145 | middlegame | W | `e1f2` | `e3f2` | -1 |  | 490 |
| RG146 | middlegame | B | `d4c2` | `d4f5` | 367 |  | 508 |
| RG147 | middlegame | W | `h4g3` | `h4e1` | 361 |  | 339 |
| RG148 | middlegame | W | `d5d8` | `d5c5` | -161 |  | 465 |
| RG149 | middlegame | W | `f1e1` | `b2b4` | 64 |  | 318 |
| RG150 | middlegame | W | `f3f4` | `f3f4` | 0 |  | 304 |
| RG151 | middlegame | W | `d1f3` | `c1g5` | 95 |  | 377 |
| RG152 | middlegame | B | `h3g2` | `h3g2` | 0 |  | 359 |
| RG153 | endgame | W | `f1d1` | `f2f4` | 117 |  | 192 |
| RG154 | middlegame | B | `h3f3` | `h3e6` | 46 |  | 150 |
| RG155 | middlegame | W | `e2f2` | `g1f3` | 62 |  | 39 |
| RG156 | middlegame | B | `h7h6` | `g8f8` | 63 |  | 327 |
| RG157 | middlegame | W | `h3h4` | `h3h4` | 0 |  | 41 |
| RG158 | middlegame | W | `b7c6` | `b7c6` | 0 |  | 278 |
| RG159 | middlegame | W | `f1f2` | `f1f2` | 0 |  | 33 |
| RG160 | middlegame | W | `a2a3` | `b2b4` | -2 |  | 441 |
| RG161 | middlegame | W | `d5e4` | `d5e4` | 0 |  | 519 |
| RG162 | middlegame | W | `f3f5` | `d5d6` | 366 |  | 512 |
| RG163 | middlegame | W | `b7c6` | `b7c6` | 0 |  | 514 |
| RG164 | middlegame | B | `d8a5` | `b2c3` | 613 |  | 359 |
| RG165 | middlegame | W | `e7b7` | `d1e1` | -14 |  | 302 |
| RG166 | middlegame | B | `h7h6` | `h7h5` | - | both_moves_lose_to_forced_mate | 185 |
| RG167 | middlegame | W | `b3c4` | `f1e1` | 34 |  | 452 |
| RG168 | middlegame | W | `b3a4` | `b3a4` | 0 |  | 17 |
| RG169 | middlegame | W | `e4f3` | `e4f3` | 0 |  | 471 |
| RG170 | middlegame | B | `c6d5` | `e6d5` | 42 |  | 581 |
| RG171 | middlegame | B | `c8h3` | `g8e7` | 433 |  | 517 |
| RG172 | middlegame | W | `d1d2` | `d1d2` | 0 |  | 17 |
| RG173 | middlegame | B | `f8g7` | `a6b4` | 165 |  | 348 |
| RG174 | endgame | W | `c5b5` | `b8f4` | 141 |  | 146 |
| RG175 | endgame | W | `h7h8` | `h7h8` | - | both_forced_mate_for_mover | 207 |
| RG176 | middlegame | W | `e3d1` | `e3d1` | 0 |  | 27 |
| RG177 | middlegame | B | `c6b8` | `e6f5` | 51 |  | 215 |
| RG178 | middlegame | W | `a1d1` | `a1d1` | - | both_forced_mate_for_mover | 202 |
| RG179 | middlegame | B | `h6g4` | `e5e4` | 543 |  | 345 |
| RG180 | middlegame | W | `g3g4` | `g3g4` | 0 |  | 224 |
| RG181 | middlegame | B | `h7h6` | `g6g5` | 136 |  | 566 |
| RG182 | middlegame | B | `e2g3` | `h7h5` | 68 |  | 490 |
| RG183 | middlegame | B | `g3f1` | `g3f1` | 0 |  | 449 |
| RG184 | middlegame | W | `d6c8` | `c2c3` | -8 |  | 363 |
| RG185 | middlegame | W | `a3a4` | `h2h3` | 188 |  | 567 |
| RG186 | middlegame | W | `e5g5` | `e5d5` | -200 |  | 300 |
| RG187 | middlegame | B | `f7e6` | `f7e6` | 0 |  | 607 |
| RG188 | middlegame | W | `f3d4` | `f3d4` | 0 |  | 412 |
| RG189 | middlegame | W | `f3e5` | `e1c1` | 81 |  | 452 |
| RG190 | middlegame | B | `e8c8` | `d4d3` | -21 |  | 362 |
| RG191 | middlegame | B | `a1c2` | `a1c2` | 0 |  | 325 |
| RG192 | middlegame | W | `a1d1` | `c7f4` | -280 |  | 164 |
| RG193 | middlegame | W | `c1c6` | `c1c6` | 0 |  | 174 |
| RG194 | endgame | B | `a5b6` | `d2a2` | 110 |  | 163 |
| RG195 | middlegame | W | `h6f8` | `h6f8` | 0 |  | 317 |
| RG196 | endgame | W | `d2e3` | `d2c1` | 45 |  | 77 |
| RG197 | endgame | B | `b3d3` | `g8h7` | 395 |  | 240 |
| RG198 | endgame | B | `f4g2` | `f4g2` | 0 |  | 87 |
| RG199 | middlegame | W | `c1b1` | `c7b7` | 242 |  | 188 |
| RG200 | middlegame | W | `d2g5` | `d2g5` | 0 |  | 326 |

---

POV convention: All evaluations are expressed from the perspective of the side to move in the ORIGINAL position (the player choosing the move). Positive centipawns are good for that player.

Regret: move_regret_cp = eval_after_stockfish_move - eval_after_engine_move, both produced by the same Stockfish configuration and both converted to the mover's POV. Positive means the engine gave up that many centipawns. Negative values are retained, not clamped.

