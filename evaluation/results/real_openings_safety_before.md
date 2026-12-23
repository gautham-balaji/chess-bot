# Evaluation run - real_openings

**2026-12-23T18:42:53+00:00** | commit `664297fe` (dirty) | Stockfish 19 Lite WASM depth 8, Threads=1, Hash=16MB

Positions: **200**


## Headline metrics

| Metric | Value | n |
|---|---:|---:|
| Legality rate | 100.0% | 200/200 |
| Top-1 agreement | 21.5% | 43/200 |
| Top-3 containment | 40.5% | 81/200 |
| Mean move regret | 217.34 cp | 200 |
| Median move regret | 63.0 cp | 200 |
| p95 move regret | 781 cp | 200 |
| Blunder rate (>300cp) | 31.0% | 62/200 |
| Engine latency p50 / p95 | 403.2 / 666.03 ms | 200 |
| Stockfish latency p50 / p95 | 8.39 / 25.15 ms | 200 |

> **Latency is host-dependent and is the one metric here that does NOT reproduce.** Repeated runs of identical code on the same machine in a single session produced median engine latencies between roughly 620ms and 1300ms depending on what else the host was doing. Quality metrics above reproduced exactly across runs; latency did not. Do not read a latency change between runs or phases as an engine change.


### Chance reference

A uniformly random legal move would agree with Stockfish's top move **3.49%** of the time and fall in its top 3 **10.48%** of the time on this suite (mean over positions of min(N, legal_moves)/legal_moves).


## Mate handling

Regret is defined for **200/200** positions. Mate scores are ordinals, not centipawns, so mate-involved positions are excluded from every centipawn aggregate and counted here instead.

| Mate status | Count |
|---|---:|
| `none` | 200 |

## By category

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| opening | 200 | 21.5% | 40.5% | 217.34 | 63.0 |

Small groups are descriptive only - no significance is implied.


## By side to move

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| black | 96 | 25.0% | 48.96% | 172.18 | 27.5 |
| white | 104 | 18.27% | 32.69% | 259.04 | 90.0 |

Small groups are descriptive only - no significance is implied.


## Rank correlation

Spearman rho between the engine's ranking and Stockfish's ranking of the **same** candidate moves (Stockfish's top 8), computed on ranks only so the engine's non-centipawn scale is irrelevant.

Mean **0.31**, median **0.36**, over 200 positions.


## Per-position results

| ID | Cat | STM | Engine | Stockfish | Regret cp | Mate status | ms |
|---|---|---|---|---|---:|---|---:|
| RO001 | opening | W | `f3e5` | `c2c4` | 40 |  | 508 |
| RO002 | opening | W | `e3b6` | `a2a3` | 987 |  | 442 |
| RO003 | opening | W | `d1d6` | `e5f6` | 872 |  | 417 |
| RO004 | opening | W | `b1c3` | `d2d4` | 55 |  | 490 |
| RO005 | opening | B | `b8d7` | `b8d7` | 0 |  | 281 |
| RO006 | opening | W | `h2h4` | `c1g5` | 74 |  | 382 |
| RO007 | opening | W | `e4d5` | `e4d5` | 0 |  | 578 |
| RO008 | opening | W | `h5e5` | `f1c4` | 818 |  | 414 |
| RO009 | opening | B | `c6d4` | `f8b4` | 7 |  | 477 |
| RO010 | opening | B | `c6d4` | `e7e6` | 532 |  | 337 |
| RO011 | opening | W | `d2c2` | `d2c2` | 0 |  | 536 |
| RO012 | opening | B | `c8h3` | `e7e6` | 734 |  | 269 |
| RO013 | opening | B | `d7d6` | `c5a7` | 0 |  | 427 |
| RO014 | opening | W | `d2d4` | `c1b2` | 28 |  | 201 |
| RO015 | opening | B | `g8f6` | `b8c6` | -7 |  | 251 |
| RO016 | opening | W | `c4d5` | `c5d6` | 17 |  | 441 |
| RO017 | opening | B | `e5d4` | `e5d4` | 0 |  | 346 |
| RO018 | opening | B | `b8c6` | `g8f6` | 20 |  | 339 |
| RO019 | opening | B | `d8d5` | `c6d4` | 157 |  | 505 |
| RO020 | opening | B | `d6d5` | `c8f5` | 115 |  | 396 |
| RO021 | opening | B | `b8c6` | `b8c6` | 0 |  | 291 |
| RO022 | opening | B | `g4e2` | `g4e2` | 0 |  | 491 |
| RO023 | opening | W | `f4d6` | `a2a3` | 212 |  | 493 |
| RO024 | opening | B | `b8c6` | `e7e6` | -4 |  | 368 |
| RO025 | opening | W | `d4e5` | `h2h3` | 3 |  | 485 |
| RO026 | opening | B | `f5f4` | `e7e6` | 306 |  | 476 |
| RO027 | opening | W | `f3e5` | `b1c3` | 529 |  | 288 |
| RO028 | opening | W | `d1g4` | `b1c3` | 142 |  | 189 |
| RO029 | opening | W | `f3f6` | `a2a4` | 841 |  | 339 |
| RO030 | opening | W | `g5f7` | `e1g1` | 594 |  | 269 |
| RO031 | opening | B | `g8f6` | `d7d5` | 79 |  | 230 |
| RO032 | opening | B | `a5c3` | `a5c3` | 0 |  | 254 |
| RO033 | opening | W | `d1d6` | `c1e3` | 731 |  | 315 |
| RO034 | opening | B | `g4e5` | `f8c5` | 575 |  | 344 |
| RO035 | opening | B | `c6d4` | `d7d5` | 524 |  | 519 |
| RO036 | opening | B | `g7g6` | `g8e7` | 68 |  | 229 |
| RO037 | opening | B | `d6d5` | `d6d5` | 0 |  | 456 |
| RO038 | opening | B | `c6c5` | `c6c5` | 0 |  | 215 |
| RO039 | opening | W | `g5f6` | `f3e5` | 12 |  | 346 |
| RO040 | opening | W | `f3d4` | `d2b3` | 573 |  | 537 |
| RO041 | opening | W | `c3d5` | `e2e4` | 540 |  | 436 |
| RO042 | opening | W | `d3d4` | `g2g3` | 145 |  | 229 |
| RO043 | opening | B | `b8d7` | `c6d5` | 288 |  | 356 |
| RO044 | opening | W | `a4c5` | `d4e5` | 402 |  | 724 |
| RO045 | opening | B | `e6e5` | `g8f6` | 82 |  | 585 |
| RO046 | opening | B | `g8f6` | `b8d7` | 25 |  | 695 |
| RO047 | opening | W | `e5f6` | `b1c3` | 42 |  | 661 |
| RO048 | opening | W | `c4e2` | `d2d3` | 150 |  | 688 |
| RO049 | opening | B | `f6e4` | `c6d4` | 286 |  | 591 |
| RO050 | opening | B | `g8e7` | `g8f6` | 511 |  | 398 |
| RO051 | opening | B | `d6e5` | `d6e5` | 0 |  | 420 |
| RO052 | opening | W | `f3f6` | `b2b4` | 792 |  | 561 |
| RO053 | opening | B | `b4c3` | `e8g8` | 33 |  | 611 |
| RO054 | opening | W | `d3d4` | `c3d5` | 170 |  | 358 |
| RO055 | opening | B | `g7d4` | `d7d6` | 689 |  | 306 |
| RO056 | opening | W | `f4c7` | `h2h3` | 325 |  | 401 |
| RO057 | opening | W | `b2c3` | `b2c3` | 0 |  | 462 |
| RO058 | opening | W | `d1e2` | `f1d3` | 33 |  | 399 |
| RO059 | opening | W | `g1f3` | `f4h5` | 401 |  | 396 |
| RO060 | opening | B | `d6e5` | `d6e5` | 0 |  | 415 |
| RO061 | opening | B | `c8g4` | `e7e6` | 62 |  | 326 |
| RO062 | opening | B | `c6b4` | `c5c4` | 588 |  | 405 |
| RO063 | opening | W | `b5c6` | `d2e4` | 151 |  | 425 |
| RO064 | opening | B | `f6e4` | `f8g7` | 859 |  | 581 |
| RO065 | opening | B | `h8h7` | `c6b4` | -182 |  | 243 |
| RO066 | opening | B | `c7c5` | `c7c5` | 0 |  | 432 |
| RO067 | opening | W | `f3e5` | `e1g1` | 463 |  | 549 |
| RO068 | opening | W | `f4d6` | `e3d4` | 555 |  | 516 |
| RO069 | opening | W | `c4e6` | `e1g1` | 576 |  | 292 |
| RO070 | opening | W | `e3f4` | `e3f4` | 0 |  | 571 |
| RO071 | opening | B | `e5d4` | `b8d7` | 1 |  | 376 |
| RO072 | opening | W | `d2d4` | `b1c3` | -1 |  | 221 |
| RO073 | opening | W | `a4c6` | `d4c5` | 731 |  | 405 |
| RO074 | opening | B | `f6f3` | `d7d6` | 666 |  | 364 |
| RO075 | opening | B | `d8d2` | `e4g6` | 322 |  | 324 |
| RO076 | opening | W | `g2g3` | `g1f3` | 70 |  | 314 |
| RO077 | opening | W | `c4d5` | `e1e7` | 398 |  | 335 |
| RO078 | opening | W | `e2e4` | `g1f3` | 83 |  | 279 |
| RO079 | opening | B | `b4c2` | `e6e5` | 85 |  | 313 |
| RO080 | opening | B | `c6d4` | `c5d4` | 558 |  | 451 |
| RO081 | opening | B | `c7c5` | `c7c5` | 0 |  | 457 |
| RO082 | opening | W | `g2c6` | `e2e3` | 91 |  | 310 |
| RO083 | opening | B | `b7c6` | `d7c6` | 18 |  | 292 |
| RO084 | opening | W | `b1c3` | `e2e4` | 5 |  | 244 |
| RO085 | opening | B | `c8g4` | `b8c6` | 4 |  | 295 |
| RO086 | opening | B | `c7c5` | `h7h6` | 81 |  | 358 |
| RO087 | opening | B | `b8c6` | `e7e5` | 39 |  | 213 |
| RO088 | opening | W | `f4b8` | `e2e3` | 59 |  | 412 |
| RO089 | opening | B | `d4c3` | `g8f6` | 13 |  | 465 |
| RO090 | opening | W | `d2c4` | `d2c4` | 0 |  | 295 |
| RO091 | opening | W | `f3e5` | `d2d4` | 416 |  | 294 |
| RO092 | opening | W | `g2b7` | `g1h3` | 735 |  | 422 |
| RO093 | opening | W | `d5c6` | `d5a2` | 49 |  | 316 |
| RO094 | opening | B | `c6d4` | `g8e7` | 5 |  | 574 |
| RO095 | opening | B | `d5c4` | `e7e6` | 29 |  | 336 |
| RO096 | opening | W | `d3g6` | `c1e3` | -14 |  | 440 |
| RO097 | opening | W | `e2e4` | `g1f3` | 134 |  | 263 |
| RO098 | opening | B | `c6d4` | `e7g6` | 89 |  | 186 |
| RO099 | opening | W | `d4d5` | `c1f4` | 85 |  | 501 |
| RO100 | opening | W | `f4c7` | `b1c3` | 639 |  | 319 |
| RO101 | opening | W | `f3g5` | `h4g3` | 296 |  | 227 |
| RO102 | opening | W | `e2e4` | `c2c4` | 89 |  | 228 |
| RO103 | opening | B | `c8g4` | `g8f6` | 636 |  | 393 |
| RO104 | opening | B | `d5d4` | `h7h5` | 155 |  | 555 |
| RO105 | opening | B | `d5e4` | `d5e4` | 0 |  | 458 |
| RO106 | opening | W | `e2e4` | `e2e4` | 0 |  | 224 |
| RO107 | opening | W | `d4d5` | `e1g1` | 26 |  | 708 |
| RO108 | opening | W | `f3d4` | `c3d4` | -9 |  | 471 |
| RO109 | opening | W | `c2c3` | `c2c3` | 0 |  | 81 |
| RO110 | opening | B | `d8d2` | `a5a4` | 736 |  | 368 |
| RO111 | opening | B | `f8c5` | `b8a6` | 369 |  | 509 |
| RO112 | opening | W | `c4e6` | `d2d4` | 786 |  | 307 |
| RO113 | opening | W | `b2c3` | `b2c3` | 0 |  | 62 |
| RO114 | opening | W | `c3d4` | `c3d4` | 0 |  | 432 |
| RO115 | opening | W | `d4c6` | `c1e3` | 16 |  | 419 |
| RO116 | opening | W | `c3d5` | `e1g1` | 54 |  | 444 |
| RO117 | opening | B | `g8f6` | `g8f6` | 0 |  | 278 |
| RO118 | opening | B | `b6d4` | `d7d6` | 684 |  | 323 |
| RO119 | opening | B | `d7d5` | `b8c6` | -66 |  | 294 |
| RO120 | opening | W | `a4c5` | `c2c3` | -83 |  | 329 |
| RO121 | opening | B | `c6e5` | `d7d5` | 129 |  | 384 |
| RO122 | opening | B | `b7g2` | `e7e5` | 781 |  | 336 |
| RO123 | opening | B | `b8c6` | `b8c6` | 0 |  | 364 |
| RO124 | opening | W | `d1g4` | `d2d4` | 86 |  | 258 |
| RO125 | opening | W | `d1d4` | `b2b4` | 338 |  | 329 |
| RO126 | opening | W | `f3e5` | `b1a3` | 345 |  | 402 |
| RO127 | opening | W | `d1g4` | `d2d3` | 25 |  | 410 |
| RO128 | opening | W | `f4d6` | `e2e3` | 725 |  | 490 |
| RO129 | opening | W | `b2f6` | `f3e5` | 33 |  | 307 |
| RO130 | opening | W | `g2f3` | `d1f3` | 198 |  | 587 |
| RO131 | opening | W | `c3d5` | `d1b3` | 343 |  | 555 |
| RO132 | opening | W | `d2d4` | `b1c3` | 64 |  | 322 |
| RO133 | opening | B | `c6d4` | `f8e7` | 20 |  | 365 |
| RO134 | opening | W | `d3d4` | `d3d4` | 0 |  | 643 |
| RO135 | opening | B | `b8c6` | `c7c6` | 16 |  | 93 |
| RO136 | opening | W | `d1d8` | `d1d8` | 0 |  | 435 |
| RO137 | opening | W | `e2e6` | `f3e5` | 888 |  | 339 |
| RO138 | opening | B | `a7b6` | `a7b6` | 0 |  | 623 |
| RO139 | opening | B | `c8g4` | `c8f5` | 16 |  | 414 |
| RO140 | opening | W | `d2d4` | `d2d4` | 0 |  | 422 |
| RO141 | opening | B | `c5b4` | `g8f6` | 15 |  | 341 |
| RO142 | opening | W | `a4b4` | `e1f1` | 1056 |  | 56 |
| RO143 | opening | B | `b6d4` | `b6a6` | 643 |  | 510 |
| RO144 | opening | W | `f3e5` | `c2c4` | 654 |  | 652 |
| RO145 | opening | W | `d2d4` | `e2e3` | 28 |  | 171 |
| RO146 | opening | B | `d7d5` | `d7d6` | -16 |  | 280 |
| RO147 | opening | W | `d2d4` | `e2e3` | 40 |  | 138 |
| RO148 | opening | B | `f6e4` | `e8g8` | 381 |  | 390 |
| RO149 | opening | B | `b4c3` | `b4c3` | 0 |  | 415 |
| RO150 | opening | B | `f6e4` | `f5e6` | 595 |  | 548 |
| RO151 | opening | B | `f8b4` | `f8b4` | 0 |  | 444 |
| RO152 | opening | B | `e5e2` | `e5e2` | 0 |  | 531 |
| RO153 | opening | B | `f6d5` | `f6d5` | 0 |  | 520 |
| RO154 | opening | W | `c3e4` | `c3e4` | 0 |  | 462 |
| RO155 | opening | B | `f6e4` | `c7c5` | 26 |  | 284 |
| RO156 | opening | B | `d5c4` | `g4h5` | 539 |  | 343 |
| RO157 | opening | B | `f8a3` | `f8a3` | 0 |  | 423 |
| RO158 | opening | B | `e5d4` | `e5d4` | 0 |  | 413 |
| RO159 | opening | W | `e4e5` | `e4e5` | 0 |  | 298 |
| RO160 | opening | W | `f3e5` | `c2c3` | 617 |  | 424 |
| RO161 | opening | W | `g5f6` | `g5f6` | 0 |  | 666 |
| RO162 | opening | B | `b8d7` | `e7e6` | 32 |  | 640 |
| RO163 | opening | W | `h4g6` | `h4g6` | 0 |  | 650 |
| RO164 | opening | W | `b1c3` | `c2c3` | 221 |  | 438 |
| RO165 | opening | W | `b7a8` | `f1b5` | 673 |  | 456 |
| RO166 | opening | W | `e4e5` | `e4e5` | 0 |  | 250 |
| RO167 | opening | W | `f3e5` | `d2d4` | 234 |  | 264 |
| RO168 | opening | W | `b1c3` | `d2d4` | 1 |  | 240 |
| RO169 | opening | W | `d1d7` | `f1d3` | 1121 |  | 383 |
| RO170 | opening | B | `c5d4` | `b8c6` | 2 |  | 498 |
| RO171 | opening | B | `c8g4` | `g8f6` | -49 |  | 372 |
| RO172 | opening | B | `g6f5` | `g6h5` | 320 |  | 650 |
| RO173 | opening | B | `c6d4` | `e7e6` | 510 |  | 489 |
| RO174 | opening | B | `f5c2` | `f8b4` | 702 |  | 487 |
| RO175 | opening | W | `f3f6` | `f3g3` | 603 |  | 475 |
| RO176 | opening | B | `d5e4` | `c7c5` | 53 |  | 455 |
| RO177 | opening | B | `f6e4` | `f6e4` | 0 |  | 564 |
| RO178 | opening | W | `d4f5` | `d1d2` | 634 |  | 706 |
| RO179 | opening | B | `g7g6` | `d4d3` | 226 |  | 462 |
| RO180 | opening | W | `d2d4` | `d2d4` | 0 |  | 282 |
| RO181 | opening | W | `e2e4` | `f1g2` | 257 |  | 239 |
| RO182 | opening | W | `d2d3` | `c1b2` | 129 |  | 183 |
| RO183 | opening | W | `c2c3` | `c1d2` | 76 |  | 105 |
| RO184 | opening | B | `e8g8` | `e8g8` | 0 |  | 336 |
| RO185 | opening | W | `b1c3` | `d2d4` | 16 |  | 173 |
| RO186 | opening | B | `a6b5` | `a6b5` | 0 |  | 735 |
| RO187 | opening | W | `c3d4` | `c3d4` | 0 |  | 715 |
| RO188 | opening | B | `d5d4` | `c8e6` | -32 |  | 758 |
| RO189 | opening | B | `f6e4` | `h7h6` | 514 |  | 463 |
| RO190 | opening | B | `e5d4` | `b8c6` | 3 |  | 498 |
| RO191 | opening | W | `f1e1` | `c4f7` | 265 |  | 375 |
| RO192 | opening | B | `f6e4` | `c6a5` | 83 |  | 533 |
| RO193 | opening | W | `c3d5` | `c1f4` | 336 |  | 415 |
| RO194 | opening | B | `g4f3` | `e7e6` | 11 |  | 532 |
| RO195 | opening | B | `g8e7` | `a7a6` | 132 |  | 766 |
| RO196 | opening | W | `d4e6` | `d4c6` | 558 |  | 572 |
| RO197 | opening | B | `d5d4` | `c8g4` | 58 |  | 281 |
| RO198 | opening | B | `c6d4` | `e7e6` | 48 |  | 394 |
| RO199 | opening | W | `d4c5` | `h4h5` | -6 |  | 464 |
| RO200 | opening | W | `f3e5` | `h2h3` | 454 |  | 878 |

---

POV convention: All evaluations are expressed from the perspective of the side to move in the ORIGINAL position (the player choosing the move). Positive centipawns are good for that player.

Regret: move_regret_cp = eval_after_stockfish_move - eval_after_engine_move, both produced by the same Stockfish configuration and both converted to the mover's POV. Positive means the engine gave up that many centipawns. Negative values are retained, not clamped.

