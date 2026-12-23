# Evaluation run - extended

**2026-12-23T17:58:47+00:00** | commit `83d18476` (dirty) | Stockfish 19 Lite WASM depth 8, Threads=1, Hash=16MB

Positions: **160**


## Headline metrics

| Metric | Value | n |
|---|---:|---:|
| Legality rate | 100.0% | 160/160 |
| Top-1 agreement | 18.75% | 30/160 |
| Top-3 containment | 36.88% | 59/160 |
| Mean move regret | 172.93 cp | 152 |
| Median move regret | 41.5 cp | 152 |
| p95 move regret | 715 cp | 152 |
| Blunder rate (>300cp) | 25.66% | 39/152 |
| Engine latency p50 / p95 | 315.83 / 528.82 ms | 160 |
| Stockfish latency p50 / p95 | 7.81 / 22.9 ms | 160 |

> **Latency is host-dependent and is the one metric here that does NOT reproduce.** Repeated runs of identical code on the same machine in a single session produced median engine latencies between roughly 620ms and 1300ms depending on what else the host was doing. Quality metrics above reproduced exactly across runs; latency did not. Do not read a latency change between runs or phases as an engine change.


### Chance reference

A uniformly random legal move would agree with Stockfish's top move **4.31%** of the time and fall in its top 3 **12.93%** of the time on this suite (mean over positions of min(N, legal_moves)/legal_moves).


## Mate handling

Regret is defined for **152/160** positions. Mate scores are ordinals, not centipawns, so mate-involved positions are excluded from every centipawn aggregate and counted here instead.

| Mate status | Count |
|---|---:|
| `none` | 152 |
| `missed_forced_mate` | 4 |
| `engine_move_allows_forced_mate` | 4 |

## By category

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| defensive | 5 | 40.0% | 80.0% | -8.33 | 0 |
| endgame | 21 | 47.62% | 66.67% | 32.57 | 0 |
| middlegame | 64 | 10.94% | 26.56% | 229.41 | 72.0 |
| opening | 60 | 18.33% | 40.0% | 166.68 | 46.5 |
| tactical | 10 | 0.0% | 0.0% | 235.75 | 120.5 |

Small groups are descriptive only - no significance is implied.


## By side to move

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| black | 75 | 14.67% | 34.67% | 156.45 | 42 |
| white | 85 | 22.35% | 38.82% | 187.37 | 32 |

Small groups are descriptive only - no significance is implied.


## Rank correlation

Spearman rho between the engine's ranking and Stockfish's ranking of the **same** candidate moves (Stockfish's top 8), computed on ranks only so the engine's non-centipawn scale is irrelevant.

Mean **0.26**, median **0.33**, over 160 positions.


## Per-position results

| ID | Cat | STM | Engine | Stockfish | Regret cp | Mate status | ms |
|---|---|---|---|---|---:|---|---:|
| X01P06 | opening | W | `b5c6` | `b5c6` | 0 |  | 440 |
| X01P07 | opening | B | `c6d4` | `g8f6` | 60 |  | 262 |
| X01P11 | middlegame | B | `c6d4` | `b7b5` | 86 |  | 251 |
| X01P12 | middlegame | W | `a4b5` | `a4b3` | 580 |  | 316 |
| X02P06 | opening | W | `b5c6` | `e1g1` | 52 |  | 371 |
| X02P07 | opening | B | `c6d4` | `f6e4` | 42 |  | 228 |
| X02P11 | middlegame | B | `d7c6` | `d7c6` | 0 |  | 265 |
| X02P12 | middlegame | W | `d4e5` | `d4e5` | 0 |  | 280 |
| X03P06 | opening | W | `f3e5` | `c2c3` | 486 |  | 338 |
| X03P07 | opening | B | `g8f6` | `g8f6` | 0 |  | 348 |
| X03P11 | middlegame | B | `c8g4` | `c5b6` | 22 |  | 407 |
| X03P12 | middlegame | W | `f3e5` | `a2a4` | 565 |  | 369 |
| X04P06 | opening | W | `f3e5` | `d2d4` | 399 |  | 382 |
| X04P07 | opening | B | `f6e4` | `d7d5` | 144 |  | 491 |
| X04P11 | middlegame | B | `c7c6` | `c8d7` | 17 |  | 113 |
| X04P12 | middlegame | W | `g5f7` | `d5c6` | 478 |  | 587 |
| X05P06 | opening | W | `d1d4` | `f3d4` | 777 |  | 333 |
| X05P07 | opening | B | `c6d4` | `g8f6` | 28 |  | 376 |
| X05P11 | middlegame | B | `f6d4` | `g8e7` | 733 |  | 679 |
| X05P12 | middlegame | W | `d1g4` | `d1a4` | 84 |  | 929 |
| X06P06 | opening | W | `e5f7` | `e5f3` | 68 |  | 549 |
| X06P07 | opening | B | `c8g4` | `f6e4` | 153 |  | 260 |
| X06P11 | middlegame | B | `c8f5` | `f8d6` | -2 |  | 687 |
| X06P12 | middlegame | W | `d3e4` | `e1g1` | 143 |  | 483 |
| X07P06 | opening | W | `d1d4` | `f3d4` | 16 |  | 346 |
| X07P07 | opening | B | `c8g4` | `g7g6` | 545 |  | 343 |
| X07P11 | middlegame | B | `f6e4` | `e7e5` | 432 |  | 676 |
| X07P12 | middlegame | W | `c3d5` | `d4f3` | 357 |  | 442 |
| X08P11 | middlegame | B | `f6e4` | `f8g7` | 403 |  | 420 |
| X08P12 | middlegame | W | `d4e6` | `f2f3` | 746 |  | 449 |
| X09P06 | opening | W | `d1d4` | `f3d4` | 628 |  | 477 |
| X09P07 | opening | B | `c6d4` | `g8f6` | 65 |  | 510 |
| X09P11 | middlegame | B | `f6e4` | `d7d6` | 223 |  | 356 |
| X09P12 | middlegame | W | `d1d6` | `c1g5` | 646 |  | 371 |
| X10P06 | opening | W | `d1d4` | `f3d4` | 32 |  | 337 |
| X10P07 | opening | B | `b8c6` | `g8f6` | -27 |  | 433 |
| X10P11 | middlegame | B | `c6d4` | `a7a6` | 73 |  | 514 |
| X10P12 | middlegame | W | `d4e6` | `d1d2` | 531 |  | 553 |
| X11P06 | opening | W | `d1g4` | `e4e5` | 47 |  | 591 |
| X11P07 | opening | B | `b4c3` | `c7c5` | 60 |  | 315 |
| X11P11 | middlegame | B | `c5d4` | `g8e7` | 71 |  | 284 |
| X11P12 | middlegame | W | `f1d3` | `d1g4` | 55 |  | 271 |
| X12P06 | opening | W | `c2c3` | `e4e5` | 121 |  | 529 |
| X12P07 | opening | B | `f6e4` | `f6e4` | 0 |  | 283 |
| X12P11 | middlegame | B | `c5d4` | `b7b6` | 14 |  | 335 |
| X12P12 | middlegame | W | `g1f3` | `g1e2` | 56 |  | 405 |
| X13P06 | opening | W | `c3e4` | `c3e4` | 0 |  | 342 |
| X13P07 | opening | B | `g8f6` | `g8f6` | 0 |  | 366 |
| X13P11 | middlegame | B | `g6c2` | `h7h6` | 563 |  | 411 |
| X13P12 | middlegame | W | `g3e4` | `h4h5` | 642 |  | 336 |
| X14P06 | opening | W | `d1e2` | `g2g4` | 68 |  | 315 |
| X14P07 | opening | B | `f5c2` | `e7e6` | 641 |  | 291 |
| X14P11 | middlegame | B | `f5c2` | `d8b6` | 533 |  | 372 |
| X14P12 | middlegame | W | `d4c5` | `b1c3` | 61 |  | 362 |
| X15P06 | opening | W | `c4d5` | `c1g5` | 7 |  | 421 |
| X15P07 | opening | B | `d5c4` | `f8e7` | 12 |  | 339 |
| X15P11 | middlegame | B | `d5c4` | `h7h6` | 9 |  | 390 |
| X15P12 | middlegame | W | `g5f6` | `g5f6` | 0 |  | 350 |
| X16P06 | opening | W | `d4d5` | `b1c3` | 245 |  | 284 |
| X16P07 | opening | B | `c8g4` | `c7c5` | 41 |  | 304 |
| X16P11 | middlegame | B | `c5d4` | `a7a6` | 15 |  | 352 |
| X16P12 | middlegame | W | `c4e6` | `d4c5` | 545 |  | 328 |
| X17P06 | opening | W | `c4d5` | `b1c3` | 10 |  | 294 |
| X17P07 | opening | B | `d5c4` | `d5c4` | 0 |  | 345 |
| X17P11 | middlegame | B | `f6e4` | `e7e6` | 56 |  | 419 |
| X17P12 | middlegame | W | `f1c4` | `f1c4` | 0 |  | 424 |
| X18P11 | middlegame | B | `f8b4` | `f8d6` | 9 |  | 376 |
| X18P12 | middlegame | W | `f3e5` | `d3c4` | 714 |  | 402 |
| X19P06 | opening | W | `c4c5` | `c1d2` | 89 |  | 247 |
| X19P07 | opening | B | `b4c3` | `c7c5` | 19 |  | 288 |
| X19P11 | middlegame | B | `b4c3` | `c7c5` | 30 |  | 338 |
| X19P12 | middlegame | W | `d4c5` | `e1g1` | 84 |  | 322 |
| X20P06 | opening | W | `b1c3` | `b1c3` | 0 |  | 253 |
| X20P07 | opening | B | `h7h6` | `c8b7` | 46 |  | 267 |
| X20P11 | middlegame | B | `b7f3` | `c7c5` | 132 |  | 345 |
| X20P12 | middlegame | W | `b1c3` | `b1c3` | 0 |  | 316 |
| X21P06 | opening | W | `e2e4` | `e2e4` | 0 |  | 240 |
| X21P07 | opening | B | `f6e4` | `d7d6` | 370 |  | 286 |
| X21P11 | middlegame | B | `f6e4` | `e7e5` | 446 |  | 344 |
| X21P12 | middlegame | W | `d4e5` | `d4d5` | 21 |  | 344 |
| X22P06 | opening | W | `c4d5` | `c4d5` | 0 |  | 283 |
| X22P07 | opening | B | `d8d5` | `f6d5` | 715 |  | 272 |
| X22P11 | middlegame | B | `d8d4` | `c7c5` | 743 |  | 304 |
| X22P12 | middlegame | W | `f1b5` | `g1f3` | 2 |  | 362 |
| X23P06 | opening | W | `b1c3` | `b1c3` | 0 |  | 236 |
| X23P07 | opening | B | `e6d5` | `e6d5` | 0 |  | 242 |
| X23P11 | middlegame | B | `b8c6` | `g7g6` | 512 |  | 372 |
| X23P12 | middlegame | W | `d1g4` | `g1f3` | 907 |  | 368 |
| X24P06 | opening | W | `g2b7` | `c2c4` | 753 |  | 297 |
| X24P07 | opening | B | `e8f7` | `d7d5` | 96 |  | 277 |
| X24P11 | middlegame | B | `d7d5` | `f6e4` | 1 |  | 288 |
| X24P12 | middlegame | W | `b1c3` | `b1c3` | 0 |  | 282 |
| X25P06 | opening | W | `d2d4` | `e2e3` | -20 |  | 205 |
| X25P07 | opening | B | `c6d4` | `d7d5` | 55 |  | 211 |
| X25P11 | middlegame | B | `d7d5` | `d8b6` | -7 |  | 267 |
| X25P12 | middlegame | W | `d2d4` | `d2d4` | 0 |  | 266 |
| X26P06 | opening | W | `d2d4` | `e2e3` | 12 |  | 239 |
| X26P07 | opening | B | `e5e4` | `d7d5` | 71 |  | 243 |
| X26P11 | middlegame | B | `d5c3` | `c8e6` | -2 |  | 380 |
| X26P12 | middlegame | W | `f3e5` | `d2d3` | 427 |  | 362 |
| X27P06 | opening | W | `b1c3` | `c4d5` | 50 |  | 232 |
| X27P07 | opening | B | `b8c6` | `f8e7` | 2 |  | 271 |
| X27P11 | middlegame | B | `c7c5` | `d5c4` | 5 |  | 295 |
| X27P12 | middlegame | W | `c4d5` | `d1c2` | 43 |  | 280 |
| X28P06 | opening | W | `f4c7` | `c2c3` | 720 |  | 333 |
| X28P07 | opening | B | `c7c5` | `f8d6` | 0 |  | 324 |
| X28P11 | middlegame | B | `d6g3` | `c7c5` | 23 |  | 354 |
| X28P12 | middlegame | W | `g3d6` | `c2c3` | 29 |  | 376 |
| X29P06 | opening | W | `f4e5` | `e4d5` | -11 |  | 337 |
| X29P07 | opening | B | `d5e4` | `f6e4` | 398 |  | 335 |
| X29P11 | middlegame | B | `e4c3` | `c7c5` | 2 |  | 423 |
| X29P12 | middlegame | W | `c3e4` | `f1d3` | 278 |  | 393 |
| X30P06 | opening | W | `d1h5` | `d2d4` | 829 |  | 338 |
| X30P07 | opening | B | `a5c3` | `g8f6` | 600 |  | 367 |
| X30P11 | middlegame | B | `a5c3` | `c8g4` | 629 |  | 491 |
| X30P12 | middlegame | W | `c4f7` | `f3e5` | 327 |  | 467 |
| X31P06 | opening | W | `c1g5` | `g1f3` | -5 |  | 350 |
| X31P07 | opening | B | `f6e4` | `f8g7` | 451 |  | 342 |
| X31P11 | middlegame | B | `f6e4` | `b8d7` | 472 |  | 310 |
| X31P12 | middlegame | W | `e4e5` | `h2h3` | 32 |  | 325 |
| X32P06 | opening | W | `e5d6` | `g1f3` | 26 |  | 329 |
| X32P07 | opening | B | `d6e5` | `c8f5` | 15 |  | 308 |
| X32P11 | middlegame | B | `g4f3` | `d6e5` | 74 |  | 334 |
| X32P12 | middlegame | W | `e5d6` | `h2h3` | 12 |  | 312 |
| XEG01 | endgame | W | `e3d3` | `e3f3` | 2 |  | 14 |
| XEG02 | endgame | B | `e5d5` | `e5f5` | 68 |  | 16 |
| XEG03 | endgame | W | `g2g1` | `g2g3` | 27 |  | 20 |
| XEG04 | endgame | W | `g2h1` | `a1h1` | 10 |  | 107 |
| XEG05 | endgame | B | `h1a1` | `h1a1` | 0 |  | 106 |
| XEG06 | endgame | W | `g2h1` | `g2h1` | 0 |  | 95 |
| XEG07 | endgame | B | `h1a1` | `h1a1` | 0 |  | 102 |
| XEG08 | endgame | W | `e3d3` | `e3d3` | 0 |  | 38 |
| XEG09 | endgame | B | `e6f7` | `e6d5` | 15 |  | 38 |
| XEG10 | endgame | B | `e6f7` | `e6f5` | 89 |  | 48 |
| XEG11 | endgame | B | `g7h7` | `g7g6` | 17 |  | 36 |
| XEG12 | endgame | W | `f3g1` | `f3g1` | 0 |  | 56 |
| XEG13 | endgame | W | `e2f1` | `e2f1` | 0 |  | 68 |
| XEG14 | endgame | W | `g2h1` | `g2h1` | 0 |  | 126 |
| XEG15 | endgame | B | `h1d1` | `h1d1` | 0 |  | 127 |
| XEG16 | endgame | W | `g2g1` | `g2g1` | 0 |  | 65 |
| XEG17 | endgame | W | `f2f4` | `e2e3` | 22 |  | 54 |
| XEG18 | endgame | W | `g2h1` | `a1h1` | -56 |  | 92 |
| XEG19 | endgame | W | `e2f3` | `e3e4` | 8 |  | 54 |
| XEG20 | endgame | W | `g2h1` | `g2f3` | 482 |  | 29 |
| XEG21 | endgame | B | `g1f2` | `g1f2` | 0 |  | 61 |
| XTC01 | tactical | W | `a1a4` | `a1a8` | - | missed_forced_mate | 49 |
| XTC02 | tactical | B | `a8a5` | `a8a1` | - | missed_forced_mate | 44 |
| XTC03 | tactical | W | `e5f7` | `f2f4` | - | engine_move_allows_forced_mate | 85 |
| XTC04 | tactical | W | `e5f7` | `g2g3` | - | engine_move_allows_forced_mate | 135 |
| XTC05 | tactical | W | `b1f5` | `b1b8` | - | missed_forced_mate | 62 |
| XTC06 | tactical | W | `b4d6` | `h2h4` | 28 |  | 40 |
| XTC07 | tactical | W | `d1d5` | `d1e2` | 674 |  | 63 |
| XTC08 | tactical | W | `e5c4` | `e1f2` | 65 |  | 24 |
| XTC09 | tactical | W | `e7e8q` | `e1d2` | 176 |  | 39 |
| XTC10 | tactical | B | `f8b4` | `g8f6` | - | engine_move_allows_forced_mate | 372 |
| XDF01 | defensive | B | `g8h8` | `g7g5` | - | engine_move_allows_forced_mate | 47 |
| XDF02 | defensive | W | `h2h3` | `g2g3` | -25 |  | 62 |
| XDF03 | defensive | B | `c7c6` | `c7c6` | 0 |  | 60 |
| XDF04 | defensive | B | `d7d5` | `d8h4` | - | missed_forced_mate | 168 |
| XDF05 | defensive | W | `h2h3` | `h2h3` | 0 |  | 30 |

---

POV convention: All evaluations are expressed from the perspective of the side to move in the ORIGINAL position (the player choosing the move). Positive centipawns are good for that player.

Regret: move_regret_cp = eval_after_stockfish_move - eval_after_engine_move, both produced by the same Stockfish configuration and both converted to the mover's POV. Positive means the engine gave up that many centipawns. Negative values are retained, not clamped.

