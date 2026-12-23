# Evaluation run - extended

**2026-12-23T18:45:01+00:00** | commit `664297fe` (dirty) | Stockfish 19 Lite WASM depth 8, Threads=1, Hash=16MB

Positions: **160**


## Headline metrics

| Metric | Value | n |
|---|---:|---:|
| Legality rate | 100.0% | 160/160 |
| Top-1 agreement | 31.88% | 51/160 |
| Top-3 containment | 53.75% | 86/160 |
| Mean move regret | 34.49 cp | 156 |
| Median move regret | 12.0 cp | 156 |
| p95 move regret | 98 cp | 156 |
| Blunder rate (>300cp) | 1.92% | 3/156 |
| Engine latency p50 / p95 | 348.66 / 773.85 ms | 160 |
| Stockfish latency p50 / p95 | 8.32 / 31.42 ms | 160 |

> **Latency is host-dependent and is the one metric here that does NOT reproduce.** Repeated runs of identical code on the same machine in a single session produced median engine latencies between roughly 620ms and 1300ms depending on what else the host was doing. Quality metrics above reproduced exactly across runs; latency did not. Do not read a latency change between runs or phases as an engine change.


### Chance reference

A uniformly random legal move would agree with Stockfish's top move **4.31%** of the time and fall in its top 3 **12.93%** of the time on this suite (mean over positions of min(N, legal_moves)/legal_moves).


## Mate handling

Regret is defined for **156/160** positions. Mate scores are ordinals, not centipawns, so mate-involved positions are excluded from every centipawn aggregate and counted here instead.

| Mate status | Count |
|---|---:|
| `none` | 156 |
| `both_forced_mate_for_mover` | 4 |

## By category

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| defensive | 5 | 60.0% | 100.0% | -15.0 | -12.5 |
| endgame | 21 | 47.62% | 66.67% | 32.57 | 0 |
| middlegame | 64 | 21.88% | 43.75% | 42.89 | 21.5 |
| opening | 60 | 31.67% | 56.67% | 27.55 | 11.5 |
| tactical | 10 | 50.0% | 50.0% | 51.29 | 28 |

Small groups are descriptive only - no significance is implied.


## By side to move

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| black | 75 | 26.67% | 53.33% | 35.64 | 15 |
| white | 85 | 36.47% | 54.12% | 33.48 | 10 |

Small groups are descriptive only - no significance is implied.


## Rank correlation

Spearman rho between the engine's ranking and Stockfish's ranking of the **same** candidate moves (Stockfish's top 8), computed on ranks only so the engine's non-centipawn scale is irrelevant.

Mean **0.31**, median **0.38**, over 160 positions.


## Per-position results

| ID | Cat | STM | Engine | Stockfish | Regret cp | Mate status | ms |
|---|---|---|---|---|---:|---|---:|
| X01P06 | opening | W | `b5c6` | `b5c6` | 0 |  | 671 |
| X01P07 | opening | B | `g8f6` | `g8f6` | 0 |  | 286 |
| X01P11 | middlegame | B | `d7d6` | `b7b5` | 30 |  | 416 |
| X01P12 | middlegame | W | `a4b3` | `a4b3` | 0 |  | 426 |
| X02P06 | opening | W | `b5c6` | `e1g1` | 52 |  | 493 |
| X02P07 | opening | B | `c6d4` | `f6e4` | 42 |  | 525 |
| X02P11 | middlegame | B | `d7c6` | `d7c6` | 0 |  | 493 |
| X02P12 | middlegame | W | `d4e5` | `d4e5` | 0 |  | 321 |
| X03P06 | opening | W | `d2d3` | `c2c3` | 29 |  | 386 |
| X03P07 | opening | B | `g8f6` | `g8f6` | 0 |  | 389 |
| X03P11 | middlegame | B | `c8g4` | `c5b6` | 22 |  | 592 |
| X03P12 | middlegame | W | `c1g5` | `a2a4` | 21 |  | 714 |
| X04P06 | opening | W | `d2d3` | `d2d4` | -37 |  | 303 |
| X04P07 | opening | B | `d7d5` | `d7d5` | 0 |  | 339 |
| X04P11 | middlegame | B | `c7c6` | `c8d7` | 17 |  | 81 |
| X04P12 | middlegame | W | `d5c6` | `d5c6` | 0 |  | 459 |
| X05P06 | opening | W | `f3d4` | `f3d4` | 0 |  | 394 |
| X05P07 | opening | B | `c6d4` | `g8f6` | 28 |  | 406 |
| X05P11 | middlegame | B | `c6d4` | `g8e7` | 56 |  | 852 |
| X05P12 | middlegame | W | `f1e2` | `d1a4` | -7 |  | 799 |
| X06P06 | opening | W | `f1b5` | `e5f3` | 357 |  | 337 |
| X06P07 | opening | B | `f6e4` | `f6e4` | 0 |  | 280 |
| X06P11 | middlegame | B | `c8f5` | `f8d6` | -2 |  | 583 |
| X06P12 | middlegame | W | `d3e4` | `e1g1` | 143 |  | 818 |
| X07P06 | opening | W | `d1d4` | `f3d4` | 16 |  | 371 |
| X07P07 | opening | B | `c8d7` | `g7g6` | 11 |  | 612 |
| X07P11 | middlegame | B | `c8g4` | `e7e5` | 90 |  | 720 |
| X07P12 | middlegame | W | `d4f5` | `d4f3` | 42 |  | 774 |
| X08P11 | middlegame | B | `c8g4` | `f8g7` | 98 |  | 790 |
| X08P12 | middlegame | W | `d1f3` | `f2f3` | 72 |  | 843 |
| X09P06 | opening | W | `f3d4` | `f3d4` | 0 |  | 326 |
| X09P07 | opening | B | `c6d4` | `g8f6` | 65 |  | 316 |
| X09P11 | middlegame | B | `f8c5` | `d7d6` | 58 |  | 672 |
| X09P12 | middlegame | W | `c1g5` | `c1g5` | 0 |  | 714 |
| X10P06 | opening | W | `d1d4` | `f3d4` | 32 |  | 505 |
| X10P07 | opening | B | `b8c6` | `g8f6` | -27 |  | 458 |
| X10P11 | middlegame | B | `c6d4` | `a7a6` | 73 |  | 967 |
| X10P12 | middlegame | W | `d4c6` | `d1d2` | -1 |  | 1008 |
| X11P06 | opening | W | `d1g4` | `e4e5` | 47 |  | 578 |
| X11P07 | opening | B | `b4c3` | `c7c5` | 60 |  | 353 |
| X11P11 | middlegame | B | `c5d4` | `g8e7` | 71 |  | 549 |
| X11P12 | middlegame | W | `f1d3` | `d1g4` | 55 |  | 291 |
| X12P06 | opening | W | `e4d5` | `e4e5` | 85 |  | 565 |
| X12P07 | opening | B | `f6e4` | `f6e4` | 0 |  | 479 |
| X12P11 | middlegame | B | `c5d4` | `b7b6` | 14 |  | 606 |
| X12P12 | middlegame | W | `g1f3` | `g1e2` | 56 |  | 446 |
| X13P06 | opening | W | `c3e4` | `c3e4` | 0 |  | 373 |
| X13P07 | opening | B | `g8f6` | `g8f6` | 0 |  | 369 |
| X13P11 | middlegame | B | `g6c2` | `h7h6` | 563 |  | 353 |
| X13P12 | middlegame | W | `a2a4` | `h4h5` | 29 |  | 505 |
| X14P06 | opening | W | `d1e2` | `g2g4` | 68 |  | 520 |
| X14P07 | opening | B | `b8d7` | `e7e6` | 20 |  | 319 |
| X14P11 | middlegame | B | `c5d4` | `d8b6` | 23 |  | 460 |
| X14P12 | middlegame | W | `d4c5` | `b1c3` | 61 |  | 798 |
| X15P06 | opening | W | `c4d5` | `c1g5` | 7 |  | 354 |
| X15P07 | opening | B | `d5c4` | `f8e7` | 12 |  | 402 |
| X15P11 | middlegame | B | `d5c4` | `h7h6` | 9 |  | 382 |
| X15P12 | middlegame | W | `g5f6` | `g5f6` | 0 |  | 626 |
| X16P06 | opening | W | `f3e5` | `b1c3` | 37 |  | 303 |
| X16P07 | opening | B | `c8g4` | `c7c5` | 41 |  | 312 |
| X16P11 | middlegame | B | `c5d4` | `a7a6` | 15 |  | 365 |
| X16P12 | middlegame | W | `d4c5` | `d4c5` | 0 |  | 342 |
| X17P06 | opening | W | `c4d5` | `b1c3` | 10 |  | 301 |
| X17P07 | opening | B | `d5c4` | `d5c4` | 0 |  | 328 |
| X17P11 | middlegame | B | `f6e4` | `e7e6` | 56 |  | 408 |
| X17P12 | middlegame | W | `f1c4` | `f1c4` | 0 |  | 440 |
| X18P11 | middlegame | B | `f8b4` | `f8d6` | 9 |  | 405 |
| X18P12 | middlegame | W | `d3c4` | `d3c4` | 0 |  | 420 |
| X19P06 | opening | W | `c4c5` | `c1d2` | 89 |  | 264 |
| X19P07 | opening | B | `b4c3` | `c7c5` | 19 |  | 306 |
| X19P11 | middlegame | B | `b4c3` | `c7c5` | 30 |  | 371 |
| X19P12 | middlegame | W | `d4c5` | `e1g1` | 84 |  | 414 |
| X20P06 | opening | W | `b1c3` | `b1c3` | 0 |  | 289 |
| X20P07 | opening | B | `h7h6` | `c8b7` | 46 |  | 277 |
| X20P11 | middlegame | B | `b7f3` | `c7c5` | 132 |  | 374 |
| X20P12 | middlegame | W | `b1c3` | `b1c3` | 0 |  | 358 |
| X21P06 | opening | W | `e2e4` | `e2e4` | 0 |  | 262 |
| X21P07 | opening | B | `h7h6` | `d7d6` | 59 |  | 326 |
| X21P11 | middlegame | B | `c7c5` | `e7e5` | 26 |  | 368 |
| X21P12 | middlegame | W | `d4e5` | `d4d5` | 21 |  | 386 |
| X22P06 | opening | W | `c4d5` | `c4d5` | 0 |  | 347 |
| X22P07 | opening | B | `f6d5` | `f6d5` | 0 |  | 296 |
| X22P11 | middlegame | B | `f8g7` | `c7c5` | 5 |  | 328 |
| X22P12 | middlegame | W | `f1b5` | `g1f3` | 2 |  | 387 |
| X23P06 | opening | W | `b1c3` | `b1c3` | 0 |  | 254 |
| X23P07 | opening | B | `e6d5` | `e6d5` | 0 |  | 267 |
| X23P11 | middlegame | B | `f8e7` | `g7g6` | 6 |  | 398 |
| X23P12 | middlegame | W | `c1g5` | `g1f3` | 41 |  | 417 |
| X24P06 | opening | W | `c2c3` | `c2c4` | 30 |  | 331 |
| X24P07 | opening | B | `e8f7` | `d7d5` | 96 |  | 299 |
| X24P11 | middlegame | B | `d7d5` | `f6e4` | 1 |  | 299 |
| X24P12 | middlegame | W | `b1c3` | `b1c3` | 0 |  | 291 |
| X25P06 | opening | W | `d2d4` | `e2e3` | -20 |  | 220 |
| X25P07 | opening | B | `c6d4` | `d7d5` | 55 |  | 222 |
| X25P11 | middlegame | B | `d7d5` | `d8b6` | -7 |  | 282 |
| X25P12 | middlegame | W | `d2d4` | `d2d4` | 0 |  | 264 |
| X26P06 | opening | W | `d2d4` | `e2e3` | 12 |  | 252 |
| X26P07 | opening | B | `e5e4` | `d7d5` | 71 |  | 260 |
| X26P11 | middlegame | B | `d5c3` | `c8e6` | -2 |  | 419 |
| X26P12 | middlegame | W | `h1g1` | `d2d3` | 59 |  | 381 |
| X27P06 | opening | W | `c4d5` | `c4d5` | 0 |  | 250 |
| X27P07 | opening | B | `d5c4` | `f8e7` | -5 |  | 282 |
| X27P11 | middlegame | B | `d5c4` | `d5c4` | 0 |  | 298 |
| X27P12 | middlegame | W | `c4d5` | `d1c2` | 43 |  | 289 |
| X28P06 | opening | W | `f1d3` | `c2c3` | 12 |  | 343 |
| X28P07 | opening | B | `c7c5` | `f8d6` | 0 |  | 368 |
| X28P11 | middlegame | B | `d6g3` | `c7c5` | 23 |  | 505 |
| X28P12 | middlegame | W | `g3d6` | `c2c3` | 29 |  | 547 |
| X29P06 | opening | W | `f4e5` | `e4d5` | -11 |  | 398 |
| X29P07 | opening | B | `f6e4` | `f6e4` | 0 |  | 377 |
| X29P11 | middlegame | B | `e4c3` | `c7c5` | 2 |  | 458 |
| X29P12 | middlegame | W | `c3e4` | `f1d3` | 278 |  | 439 |
| X30P06 | opening | W | `f1b5` | `d2d4` | 42 |  | 373 |
| X30P07 | opening | B | `e7e6` | `g8f6` | 2 |  | 385 |
| X30P11 | middlegame | B | `a5c7` | `c8g4` | 89 |  | 487 |
| X30P12 | middlegame | W | `f3e5` | `f3e5` | 0 |  | 481 |
| X31P06 | opening | W | `c1g5` | `g1f3` | -5 |  | 365 |
| X31P07 | opening | B | `c7c5` | `f8g7` | 165 |  | 351 |
| X31P11 | middlegame | B | `e7e5` | `b8d7` | 92 |  | 333 |
| X31P12 | middlegame | W | `e4e5` | `h2h3` | 32 |  | 344 |
| X32P06 | opening | W | `e5d6` | `g1f3` | 26 |  | 359 |
| X32P07 | opening | B | `d6e5` | `c8f5` | 15 |  | 339 |
| X32P11 | middlegame | B | `g4f3` | `d6e5` | 74 |  | 379 |
| X32P12 | middlegame | W | `e5d6` | `h2h3` | 12 |  | 388 |
| XEG01 | endgame | W | `e3d3` | `e3f3` | 2 |  | 14 |
| XEG02 | endgame | B | `e5d5` | `e5f5` | 68 |  | 14 |
| XEG03 | endgame | W | `g2g1` | `g2g3` | 27 |  | 26 |
| XEG04 | endgame | W | `g2h1` | `a1h1` | 10 |  | 114 |
| XEG05 | endgame | B | `h1a1` | `h1a1` | 0 |  | 126 |
| XEG06 | endgame | W | `g2h1` | `g2h1` | 0 |  | 103 |
| XEG07 | endgame | B | `h1a1` | `h1a1` | 0 |  | 124 |
| XEG08 | endgame | W | `e3d3` | `e3d3` | 0 |  | 39 |
| XEG09 | endgame | B | `e6f7` | `e6d5` | 15 |  | 45 |
| XEG10 | endgame | B | `e6f7` | `e6f5` | 89 |  | 66 |
| XEG11 | endgame | B | `g7h7` | `g7g6` | 17 |  | 36 |
| XEG12 | endgame | W | `f3g1` | `f3g1` | 0 |  | 70 |
| XEG13 | endgame | W | `e2f1` | `e2f1` | 0 |  | 81 |
| XEG14 | endgame | W | `g2h1` | `g2h1` | 0 |  | 150 |
| XEG15 | endgame | B | `h1d1` | `h1d1` | 0 |  | 141 |
| XEG16 | endgame | W | `g2g1` | `g2g1` | 0 |  | 74 |
| XEG17 | endgame | W | `f2f4` | `e2e3` | 22 |  | 58 |
| XEG18 | endgame | W | `g2h1` | `a1h1` | -56 |  | 108 |
| XEG19 | endgame | W | `e2f3` | `e3e4` | 8 |  | 59 |
| XEG20 | endgame | W | `g2h1` | `g2f3` | 482 |  | 30 |
| XEG21 | endgame | B | `g1f2` | `g1f2` | 0 |  | 69 |
| XTC01 | tactical | W | `a1a8` | `a1a8` | - | both_forced_mate_for_mover | 50 |
| XTC02 | tactical | B | `a8a1` | `a8a1` | - | both_forced_mate_for_mover | 51 |
| XTC03 | tactical | W | `f2f4` | `f2f4` | 0 |  | 91 |
| XTC04 | tactical | W | `f2f4` | `g2g3` | 70 |  | 147 |
| XTC05 | tactical | W | `b1b8` | `b1b8` | - | both_forced_mate_for_mover | 70 |
| XTC06 | tactical | W | `b4d6` | `h2h4` | 28 |  | 46 |
| XTC07 | tactical | W | `d1d6` | `d1e2` | 20 |  | 69 |
| XTC08 | tactical | W | `e5c4` | `e1f2` | 65 |  | 33 |
| XTC09 | tactical | W | `e7e8q` | `e1d2` | 176 |  | 40 |
| XTC10 | tactical | B | `g8f6` | `g8f6` | 0 |  | 468 |
| XDF01 | defensive | B | `f7f5` | `g7g5` | -35 |  | 82 |
| XDF02 | defensive | W | `h2h3` | `g2g3` | -25 |  | 65 |
| XDF03 | defensive | B | `c7c6` | `c7c6` | 0 |  | 67 |
| XDF04 | defensive | B | `d8h4` | `d8h4` | - | both_forced_mate_for_mover | 180 |
| XDF05 | defensive | W | `h2h3` | `h2h3` | 0 |  | 37 |

---

POV convention: All evaluations are expressed from the perspective of the side to move in the ORIGINAL position (the player choosing the move). Positive centipawns are good for that player.

Regret: move_regret_cp = eval_after_stockfish_move - eval_after_engine_move, both produced by the same Stockfish configuration and both converted to the mover's POV. Positive means the engine gave up that many centipawns. Negative values are retained, not clamped.

