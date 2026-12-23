# Evaluation run - real_openings

**2026-12-23T18:42:48+00:00** | commit `664297fe` (dirty) | Stockfish 19 Lite WASM depth 8, Threads=1, Hash=16MB

Positions: **200**


## Headline metrics

| Metric | Value | n |
|---|---:|---:|
| Legality rate | 100.0% | 200/200 |
| Top-1 agreement | 31.0% | 62/200 |
| Top-3 containment | 58.0% | 116/200 |
| Mean move regret | 36.67 cp | 199 |
| Median move regret | 8 cp | 199 |
| p95 move regret | 157 cp | 199 |
| Blunder rate (>300cp) | 1.51% | 3/199 |
| Engine latency p50 / p95 | 391.95 / 667.86 ms | 200 |
| Stockfish latency p50 / p95 | 8.28 / 24.01 ms | 200 |

> **Latency is host-dependent and is the one metric here that does NOT reproduce.** Repeated runs of identical code on the same machine in a single session produced median engine latencies between roughly 620ms and 1300ms depending on what else the host was doing. Quality metrics above reproduced exactly across runs; latency did not. Do not read a latency change between runs or phases as an engine change.


### Chance reference

A uniformly random legal move would agree with Stockfish's top move **3.49%** of the time and fall in its top 3 **10.48%** of the time on this suite (mean over positions of min(N, legal_moves)/legal_moves).


## Mate handling

Regret is defined for **199/200** positions. Mate scores are ordinals, not centipawns, so mate-involved positions are excluded from every centipawn aggregate and counted here instead.

| Mate status | Count |
|---|---:|
| `none` | 199 |
| `engine_move_allows_forced_mate` | 1 |

## By category

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| opening | 200 | 31.0% | 58.0% | 36.67 | 8 |

Small groups are descriptive only - no significance is implied.


## By side to move

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| black | 96 | 32.29% | 62.5% | 31.51 | 9.5 |
| white | 104 | 29.81% | 53.85% | 41.49 | 8 |

Small groups are descriptive only - no significance is implied.


## Rank correlation

Spearman rho between the engine's ranking and Stockfish's ranking of the **same** candidate moves (Stockfish's top 8), computed on ranks only so the engine's non-centipawn scale is irrelevant.

Mean **0.31**, median **0.38**, over 200 positions.


## Per-position results

| ID | Cat | STM | Engine | Stockfish | Regret cp | Mate status | ms |
|---|---|---|---|---|---:|---|---:|
| RO001 | opening | W | `f3e5` | `c2c4` | 40 |  | 522 |
| RO002 | opening | W | `e4e5` | `a2a3` | 117 |  | 417 |
| RO003 | opening | W | `e5d6` | `e5f6` | 36 |  | 420 |
| RO004 | opening | W | `b1c3` | `d2d4` | 55 |  | 389 |
| RO005 | opening | B | `b8d7` | `b8d7` | 0 |  | 186 |
| RO006 | opening | W | `h2h4` | `c1g5` | 74 |  | 404 |
| RO007 | opening | W | `e4d5` | `e4d5` | 0 |  | 528 |
| RO008 | opening | W | `b1c3` | `f1c4` | 78 |  | 398 |
| RO009 | opening | B | `c6d4` | `f8b4` | 7 |  | 506 |
| RO010 | opening | B | `f5g4` | `e7e6` | 55 |  | 615 |
| RO011 | opening | W | `d2c2` | `d2c2` | 0 |  | 621 |
| RO012 | opening | B | `c8g4` | `e7e6` | 24 |  | 269 |
| RO013 | opening | B | `d7d6` | `c5a7` | 0 |  | 445 |
| RO014 | opening | W | `d2d4` | `c1b2` | 28 |  | 190 |
| RO015 | opening | B | `g8f6` | `b8c6` | -7 |  | 238 |
| RO016 | opening | W | `c4d5` | `c5d6` | 17 |  | 477 |
| RO017 | opening | B | `e5d4` | `e5d4` | 0 |  | 576 |
| RO018 | opening | B | `g8f6` | `g8f6` | 0 |  | 333 |
| RO019 | opening | B | `d8d5` | `c6d4` | 157 |  | 530 |
| RO020 | opening | B | `c8f5` | `c8f5` | 0 |  | 376 |
| RO021 | opening | B | `b8c6` | `b8c6` | 0 |  | 312 |
| RO022 | opening | B | `g4e2` | `g4e2` | 0 |  | 301 |
| RO023 | opening | W | `f4d6` | `a2a3` | 212 |  | 767 |
| RO024 | opening | B | `b8c6` | `e7e6` | -4 |  | 209 |
| RO025 | opening | W | `d4e5` | `h2h3` | 3 |  | 839 |
| RO026 | opening | B | `e8f7` | `e7e6` | 82 |  | 523 |
| RO027 | opening | W | `b1c3` | `b1c3` | 0 |  | 528 |
| RO028 | opening | W | `d1g4` | `b1c3` | 142 |  | 190 |
| RO029 | opening | W | `e1g1` | `a2a4` | 0 |  | 338 |
| RO030 | opening | W | `d3d4` | `e1g1` | 74 |  | 276 |
| RO031 | opening | B | `g8f6` | `d7d5` | 79 |  | 229 |
| RO032 | opening | B | `a5c3` | `a5c3` | 0 |  | 249 |
| RO033 | opening | W | `d1d4` | `c1e3` | 38 |  | 339 |
| RO034 | opening | B | `b8c6` | `f8c5` | 8 |  | 339 |
| RO035 | opening | B | `g8e7` | `d7d5` | 36 |  | 444 |
| RO036 | opening | B | `g7g6` | `g8e7` | 68 |  | 252 |
| RO037 | opening | B | `d6d5` | `d6d5` | 0 |  | 427 |
| RO038 | opening | B | `e8f8` | `c6c5` | 70 |  | 212 |
| RO039 | opening | W | `d4c5` | `f3e5` | -2 |  | 347 |
| RO040 | opening | W | `e1g1` | `d2b3` | 8 |  | 299 |
| RO041 | opening | W | `e2e4` | `e2e4` | 0 |  | 454 |
| RO042 | opening | W | `e2e4` | `g2g3` | 122 |  | 355 |
| RO043 | opening | B | `c6d5` | `c6d5` | 0 |  | 441 |
| RO044 | opening | W | `d4e5` | `d4e5` | 0 |  | 409 |
| RO045 | opening | B | `g8e7` | `g8f6` | 60 |  | 592 |
| RO046 | opening | B | `g8f6` | `b8d7` | 25 |  | 761 |
| RO047 | opening | W | `e5f6` | `b1c3` | 42 |  | 668 |
| RO048 | opening | W | `f7h8` | `d2d3` | - | engine_move_allows_forced_mate | 693 |
| RO049 | opening | B | `d7d6` | `c6d4` | 15 |  | 697 |
| RO050 | opening | B | `d5c4` | `g8f6` | 80 |  | 550 |
| RO051 | opening | B | `d6e5` | `d6e5` | 0 |  | 348 |
| RO052 | opening | W | `f3f5` | `b2b4` | 102 |  | 571 |
| RO053 | opening | B | `b4c3` | `e8g8` | 33 |  | 386 |
| RO054 | opening | W | `c3d5` | `c3d5` | 0 |  | 606 |
| RO055 | opening | B | `g7f6` | `d7d6` | 87 |  | 299 |
| RO056 | opening | W | `d1d2` | `h2h3` | 65 |  | 377 |
| RO057 | opening | W | `b2c3` | `b2c3` | 0 |  | 479 |
| RO058 | opening | W | `d1e2` | `f1d3` | 33 |  | 378 |
| RO059 | opening | W | `f4d5` | `f4h5` | 414 |  | 373 |
| RO060 | opening | B | `d6e5` | `d6e5` | 0 |  | 399 |
| RO061 | opening | B | `d5c4` | `e7e6` | 8 |  | 404 |
| RO062 | opening | B | `c5b4` | `c5c4` | 175 |  | 390 |
| RO063 | opening | W | `b5c6` | `d2e4` | 151 |  | 407 |
| RO064 | opening | B | `f8g7` | `f8g7` | 0 |  | 586 |
| RO065 | opening | B | `h8h7` | `c6b4` | -182 |  | 223 |
| RO066 | opening | B | `c7c5` | `c7c5` | 0 |  | 421 |
| RO067 | opening | W | `f3g5` | `e1g1` | -36 |  | 398 |
| RO068 | opening | W | `c3d4` | `e3d4` | -41 |  | 668 |
| RO069 | opening | W | `d2d4` | `e1g1` | 8 |  | 316 |
| RO070 | opening | W | `e3f4` | `e3f4` | 0 |  | 587 |
| RO071 | opening | B | `e5d4` | `b8d7` | 1 |  | 363 |
| RO072 | opening | W | `d2d4` | `b1c3` | -1 |  | 215 |
| RO073 | opening | W | `d4c5` | `d4c5` | 0 |  | 409 |
| RO074 | opening | B | `b8c6` | `d7d6` | 38 |  | 371 |
| RO075 | opening | B | `e4g2` | `e4g6` | 265 |  | 315 |
| RO076 | opening | W | `g2g3` | `g1f3` | 70 |  | 315 |
| RO077 | opening | W | `c4d5` | `e1e7` | 398 |  | 334 |
| RO078 | opening | W | `f1g2` | `g1f3` | 0 |  | 283 |
| RO079 | opening | B | `b4c6` | `e6e5` | -21 |  | 309 |
| RO080 | opening | B | `c5d4` | `c5d4` | 0 |  | 446 |
| RO081 | opening | B | `c7c5` | `c7c5` | 0 |  | 439 |
| RO082 | opening | W | `g2c6` | `e2e3` | 91 |  | 455 |
| RO083 | opening | B | `b7c6` | `d7c6` | 18 |  | 276 |
| RO084 | opening | W | `b1c3` | `e2e4` | 5 |  | 227 |
| RO085 | opening | B | `c8g4` | `b8c6` | 4 |  | 277 |
| RO086 | opening | B | `c7c5` | `h7h6` | 81 |  | 352 |
| RO087 | opening | B | `b8c6` | `e7e5` | 39 |  | 211 |
| RO088 | opening | W | `f4b8` | `e2e3` | 59 |  | 410 |
| RO089 | opening | B | `d4c3` | `g8f6` | 13 |  | 435 |
| RO090 | opening | W | `d2c4` | `d2c4` | 0 |  | 294 |
| RO091 | opening | W | `d2d4` | `d2d4` | 0 |  | 300 |
| RO092 | opening | W | `b1c3` | `g1h3` | 5 |  | 363 |
| RO093 | opening | W | `d5c6` | `d5a2` | 49 |  | 338 |
| RO094 | opening | B | `c6d4` | `g8e7` | 5 |  | 494 |
| RO095 | opening | B | `d5c4` | `e7e6` | 29 |  | 335 |
| RO096 | opening | W | `d3g6` | `c1e3` | -14 |  | 510 |
| RO097 | opening | W | `f1g2` | `g1f3` | 2 |  | 248 |
| RO098 | opening | B | `e7g6` | `e7g6` | 0 |  | 187 |
| RO099 | opening | W | `d4d5` | `c1f4` | 85 |  | 404 |
| RO100 | opening | W | `e2e3` | `b1c3` | 1 |  | 319 |
| RO101 | opening | W | `h4g3` | `h4g3` | 0 |  | 244 |
| RO102 | opening | W | `b1c3` | `c2c4` | 27 |  | 222 |
| RO103 | opening | B | `g8f6` | `g8f6` | 0 |  | 552 |
| RO104 | opening | B | `d5d4` | `h7h5` | 155 |  | 536 |
| RO105 | opening | B | `d5e4` | `d5e4` | 0 |  | 274 |
| RO106 | opening | W | `e2e4` | `e2e4` | 0 |  | 240 |
| RO107 | opening | W | `d4d5` | `e1g1` | 26 |  | 485 |
| RO108 | opening | W | `f3d4` | `c3d4` | -9 |  | 446 |
| RO109 | opening | W | `c2c3` | `c2c3` | 0 |  | 77 |
| RO110 | opening | B | `g8e7` | `a5a4` | 30 |  | 489 |
| RO111 | opening | B | `f5c2` | `b8a6` | 61 |  | 414 |
| RO112 | opening | W | `c4d5` | `d2d4` | 87 |  | 529 |
| RO113 | opening | W | `b2c3` | `b2c3` | 0 |  | 107 |
| RO114 | opening | W | `c3d4` | `c3d4` | 0 |  | 532 |
| RO115 | opening | W | `d4c6` | `c1e3` | 16 |  | 434 |
| RO116 | opening | W | `c3d5` | `e1g1` | 54 |  | 445 |
| RO117 | opening | B | `g8f6` | `g8f6` | 0 |  | 278 |
| RO118 | opening | B | `f6e4` | `d7d6` | 141 |  | 325 |
| RO119 | opening | B | `d7d5` | `b8c6` | -66 |  | 286 |
| RO120 | opening | W | `a4c5` | `c2c3` | -83 |  | 339 |
| RO121 | opening | B | `c6e5` | `d7d5` | 129 |  | 209 |
| RO122 | opening | B | `e7e6` | `e7e5` | 62 |  | 206 |
| RO123 | opening | B | `b8c6` | `b8c6` | 0 |  | 638 |
| RO124 | opening | W | `d1g4` | `d2d4` | 86 |  | 249 |
| RO125 | opening | W | `b1d2` | `b2b4` | -14 |  | 305 |
| RO126 | opening | W | `c1g5` | `b1a3` | -7 |  | 378 |
| RO127 | opening | W | `d1g4` | `d2d3` | 25 |  | 398 |
| RO128 | opening | W | `c4d5` | `e2e3` | 29 |  | 405 |
| RO129 | opening | W | `b2f6` | `f3e5` | 33 |  | 314 |
| RO130 | opening | W | `g2f3` | `d1f3` | 198 |  | 436 |
| RO131 | opening | W | `e3e4` | `d1b3` | 39 |  | 398 |
| RO132 | opening | W | `b1c3` | `b1c3` | 0 |  | 320 |
| RO133 | opening | B | `c6d4` | `f8e7` | 20 |  | 348 |
| RO134 | opening | W | `d3d4` | `d3d4` | 0 |  | 362 |
| RO135 | opening | B | `b8c6` | `c7c6` | 16 |  | 108 |
| RO136 | opening | W | `d1d8` | `d1d8` | 0 |  | 383 |
| RO137 | opening | W | `f3e5` | `f3e5` | 0 |  | 622 |
| RO138 | opening | B | `a7b6` | `a7b6` | 0 |  | 585 |
| RO139 | opening | B | `c8g4` | `c8f5` | 16 |  | 415 |
| RO140 | opening | W | `d2d4` | `d2d4` | 0 |  | 227 |
| RO141 | opening | B | `c5b4` | `g8f6` | 15 |  | 335 |
| RO142 | opening | W | `b1c3` | `e1f1` | -169 |  | 56 |
| RO143 | opening | B | `c6c5` | `b6a6` | 89 |  | 443 |
| RO144 | opening | W | `c2c3` | `c2c4` | 42 |  | 373 |
| RO145 | opening | W | `d2d4` | `e2e3` | 28 |  | 163 |
| RO146 | opening | B | `d7d5` | `d7d6` | -16 |  | 224 |
| RO147 | opening | W | `d2d4` | `e2e3` | 40 |  | 134 |
| RO148 | opening | B | `b4c3` | `e8g8` | 51 |  | 607 |
| RO149 | opening | B | `b4c3` | `b4c3` | 0 |  | 461 |
| RO150 | opening | B | `f5c2` | `f5e6` | 31 |  | 567 |
| RO151 | opening | B | `f8b4` | `f8b4` | 0 |  | 398 |
| RO152 | opening | B | `e5e2` | `e5e2` | 0 |  | 378 |
| RO153 | opening | B | `f6d5` | `f6d5` | 0 |  | 559 |
| RO154 | opening | W | `c3e4` | `c3e4` | 0 |  | 474 |
| RO155 | opening | B | `f6e4` | `c7c5` | 26 |  | 300 |
| RO156 | opening | B | `g4h5` | `g4h5` | 0 |  | 353 |
| RO157 | opening | B | `f8a3` | `f8a3` | 0 |  | 255 |
| RO158 | opening | B | `e5d4` | `e5d4` | 0 |  | 423 |
| RO159 | opening | W | `e4e5` | `e4e5` | 0 |  | 301 |
| RO160 | opening | W | `c2c3` | `c2c3` | 0 |  | 423 |
| RO161 | opening | W | `g5f6` | `g5f6` | 0 |  | 374 |
| RO162 | opening | B | `b8d7` | `e7e6` | 32 |  | 396 |
| RO163 | opening | W | `h4g6` | `h4g6` | 0 |  | 498 |
| RO164 | opening | W | `c4f7` | `c2c3` | 179 |  | 764 |
| RO165 | opening | W | `h1g1` | `f1b5` | 260 |  | 756 |
| RO166 | opening | W | `e4e5` | `e4e5` | 0 |  | 271 |
| RO167 | opening | W | `d2d4` | `d2d4` | 0 |  | 301 |
| RO168 | opening | W | `b1c3` | `d2d4` | 1 |  | 239 |
| RO169 | opening | W | `e1f2` | `f1d3` | 261 |  | 416 |
| RO170 | opening | B | `c5d4` | `b8c6` | 2 |  | 420 |
| RO171 | opening | B | `c8g4` | `g8f6` | -49 |  | 524 |
| RO172 | opening | B | `d8h4` | `g6h5` | 377 |  | 643 |
| RO173 | opening | B | `f6e4` | `e7e6` | 46 |  | 395 |
| RO174 | opening | B | `f5g4` | `f8b4` | 78 |  | 509 |
| RO175 | opening | W | `c1e3` | `f3g3` | 4 |  | 551 |
| RO176 | opening | B | `d5e4` | `c7c5` | 53 |  | 315 |
| RO177 | opening | B | `f6e4` | `f6e4` | 0 |  | 399 |
| RO178 | opening | W | `d1e2` | `d1d2` | 121 |  | 553 |
| RO179 | opening | B | `d4c3` | `d4d3` | 108 |  | 449 |
| RO180 | opening | W | `d2d4` | `d2d4` | 0 |  | 288 |
| RO181 | opening | W | `b1c3` | `f1g2` | 63 |  | 253 |
| RO182 | opening | W | `d2d3` | `c1b2` | 129 |  | 306 |
| RO183 | opening | W | `c2c3` | `c1d2` | 76 |  | 190 |
| RO184 | opening | B | `e8g8` | `e8g8` | 0 |  | 305 |
| RO185 | opening | W | `b1c3` | `d2d4` | 16 |  | 280 |
| RO186 | opening | B | `a6b5` | `a6b5` | 0 |  | 401 |
| RO187 | opening | W | `c3d4` | `c3d4` | 0 |  | 538 |
| RO188 | opening | B | `d5d4` | `c8e6` | -32 |  | 775 |
| RO189 | opening | B | `c8b8` | `h7h6` | 11 |  | 451 |
| RO190 | opening | B | `e5d4` | `b8c6` | 3 |  | 594 |
| RO191 | opening | W | `c1g5` | `c4f7` | 77 |  | 367 |
| RO192 | opening | B | `f6d7` | `c6a5` | 39 |  | 412 |
| RO193 | opening | W | `f1b5` | `c1f4` | 48 |  | 379 |
| RO194 | opening | B | `g4f3` | `e7e6` | 11 |  | 384 |
| RO195 | opening | B | `g8e7` | `a7a6` | 132 |  | 780 |
| RO196 | opening | W | `d4c6` | `d4c6` | 0 |  | 733 |
| RO197 | opening | B | `d5d4` | `c8g4` | 58 |  | 293 |
| RO198 | opening | B | `c6d4` | `e7e6` | 48 |  | 394 |
| RO199 | opening | W | `d4c5` | `h4h5` | -6 |  | 434 |
| RO200 | opening | W | `d4e5` | `h2h3` | 66 |  | 499 |

---

POV convention: All evaluations are expressed from the perspective of the side to move in the ORIGINAL position (the player choosing the move). Positive centipawns are good for that player.

Regret: move_regret_cp = eval_after_stockfish_move - eval_after_engine_move, both produced by the same Stockfish configuration and both converted to the mover's POV. Positive means the engine gave up that many centipawns. Negative values are retained, not clamped.

