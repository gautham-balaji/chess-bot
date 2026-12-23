# Evaluation run - phase0_52

**2026-12-23T17:56:59+00:00** | commit `83d18476` (dirty) | Stockfish 19 Lite WASM depth 8, Threads=1, Hash=16MB

Positions: **52**


## Headline metrics

| Metric | Value | n |
|---|---:|---:|
| Legality rate | 100.0% | 52/52 |
| Top-1 agreement | 17.31% | 9/52 |
| Top-3 containment | 36.54% | 19/52 |
| Mean move regret | 113.38 cp | 45 |
| Median move regret | 32 cp | 45 |
| p95 move regret | 605 cp | 45 |
| Blunder rate (>300cp) | 15.56% | 7/45 |
| Engine latency p50 / p95 | 214.0 / 606.35 ms | 52 |
| Stockfish latency p50 / p95 | 9.98 / 19.91 ms | 52 |

> **Latency is host-dependent and is the one metric here that does NOT reproduce.** Repeated runs of identical code on the same machine in a single session produced median engine latencies between roughly 620ms and 1300ms depending on what else the host was doing. Quality metrics above reproduced exactly across runs; latency did not. Do not read a latency change between runs or phases as an engine change.


### Chance reference

A uniformly random legal move would agree with Stockfish's top move **5.91%** of the time and fall in its top 3 **17.72%** of the time on this suite (mean over positions of min(N, legal_moves)/legal_moves).


## Mate handling

Regret is defined for **45/52** positions. Mate scores are ordinals, not centipawns, so mate-involved positions are excluded from every centipawn aggregate and counted here instead.

| Mate status | Count |
|---|---:|
| `none` | 45 |
| `missed_forced_mate` | 4 |
| `engine_move_allows_forced_mate` | 3 |

## By category

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| defensive | 4 | 0.0% | 75.0% | 28.5 | 28.5 |
| endgame | 12 | 41.67% | 58.33% | 17.75 | 6.0 |
| middlegame | 12 | 8.33% | 16.67% | 286.67 | 136.5 |
| opening | 18 | 11.11% | 33.33% | 77.33 | 39.5 |
| tactical | 6 | 16.67% | 16.67% | 0.0 | 0 |

Small groups are descriptive only - no significance is implied.


## By side to move

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| black | 22 | 13.64% | 36.36% | 98.78 | 35.0 |
| white | 30 | 20.0% | 36.67% | 123.11 | 23 |

Small groups are descriptive only - no significance is implied.


## Rank correlation

Spearman rho between the engine's ranking and Stockfish's ranking of the **same** candidate moves (Stockfish's top 8), computed on ranks only so the engine's non-centipawn scale is irrelevant.

Mean **0.25**, median **0.33**, over 52 positions.


## Per-position results

| ID | Cat | STM | Engine | Stockfish | Regret cp | Mate status | ms |
|---|---|---|---|---|---:|---|---:|
| OP01 | opening | W | `d2d4` | `e2e4` | 2 |  | 129 |
| OP02 | opening | B | `e7e5` | `c7c5` | -15 |  | 173 |
| OP03 | opening | W | `d2d4` | `b1c3` | 9 |  | 240 |
| OP04 | opening | W | `d1g4` | `b1c3` | 78 |  | 185 |
| OP05 | opening | W | `d1h5` | `d2d4` | 63 |  | 249 |
| OP06 | opening | W | `d1g4` | `d2d4` | 85 |  | 215 |
| OP07 | opening | B | `c8g4` | `d5c4` | 125 |  | 240 |
| OP08 | opening | W | `c4d5` | `g1f3` | 23 |  | 247 |
| OP09 | opening | W | `f3e5` | `f3e5` | 0 |  | 196 |
| OP10 | opening | B | `c6d4` | `a7a6` | 41 |  | 276 |
| OP11 | opening | W | `f3e5` | `d2d4` | 399 |  | 262 |
| OP12 | opening | W | `f3e5` | `c2c3` | 330 |  | 403 |
| OP13 | opening | W | `e2e4` | `e2e4` | 0 |  | 266 |
| OP14 | opening | W | `c4c5` | `c1d2` | 89 |  | 241 |
| OP15 | opening | B | `b8c6` | `g8f6` | 7 |  | 213 |
| OP16 | opening | B | `d7d5` | `e7e6` | 38 |  | 180 |
| OP17 | opening | B | `e7e5` | `c7c6` | 91 |  | 238 |
| OP18 | opening | B | `c6d4` | `e5d4` | 27 |  | 323 |
| MG01 | middlegame | W | `b3d5` | `h2h3` | 71 |  | 227 |
| MG02 | middlegame | W | `d1d6` | `b3d2` | 751 |  | 461 |
| MG03 | middlegame | W | `h4f6` | `c4d5` | 8 |  | 656 |
| MG04 | middlegame | W | `f1d3` | `d1g4` | 55 |  | 264 |
| MG05 | middlegame | W | `f3e5` | `h2h3` | 605 |  | 608 |
| MG06 | middlegame | W | `f3e5` | `h2h3` | 617 |  | 398 |
| MG07 | middlegame | W | `f3e5` | `h4h5` | 58 |  | 447 |
| MG08 | middlegame | W | `d1d8` | `d1d8` | 0 |  | 558 |
| MG09 | middlegame | B | `f6e4` | `c8e6` | 202 |  | 247 |
| MG10 | middlegame | B | `f6e4` | `c8e6` | 506 |  | 634 |
| MG11 | middlegame | B | `e6d5` | `f6d5` | 32 |  | 597 |
| MG12 | middlegame | B | `f6e4` | `c5a7` | 535 |  | 606 |
| EG01 | endgame | W | `e3d3` | `e3f3` | 2 |  | 23 |
| EG02 | endgame | B | `e5d5` | `e5f5` | 68 |  | 23 |
| EG03 | endgame | W | `e3d3` | `e3d3` | 0 |  | 67 |
| EG04 | endgame | B | `e6f7` | `e6f5` | 89 |  | 89 |
| EG05 | endgame | W | `g2h1` | `a1h1` | 10 |  | 161 |
| EG06 | endgame | W | `h2g1` | `h2g3` | 12 |  | 43 |
| EG07 | endgame | B | `g7h7` | `g7g6` | 17 |  | 58 |
| EG08 | endgame | W | `f3g1` | `f3g1` | 0 |  | 101 |
| EG09 | endgame | B | `e6e5` | `e6e5` | 0 |  | 75 |
| EG10 | endgame | W | `g2h1` | `g2h1` | 0 |  | 166 |
| EG11 | endgame | B | `h1a1` | `h1a1` | 0 |  | 109 |
| EG12 | endgame | B | `e6f7` | `e6d5` | 15 |  | 40 |
| TC01 | tactical | W | `a1a4` | `a1a8` | - | missed_forced_mate | 45 |
| TC02 | tactical | B | `a8a5` | `a8a1` | - | missed_forced_mate | 41 |
| TC03 | tactical | B | `f8b4` | `g8f6` | - | engine_move_allows_forced_mate | 385 |
| TC04 | tactical | W | `e5f7` | `f2f4` | - | engine_move_allows_forced_mate | 92 |
| TC05 | tactical | W | `b1f5` | `b1b8` | - | missed_forced_mate | 69 |
| TC06 | tactical | B | `f6e4` | `f6e4` | 0 |  | 262 |
| DF01 | defensive | B | `g8h8` | `g7g5` | - | engine_move_allows_forced_mate | 46 |
| DF02 | defensive | W | `h2h3` | `g2g3` | -25 |  | 62 |
| DF03 | defensive | B | `d7d5` | `d8h4` | - | missed_forced_mate | 204 |
| DF04 | defensive | W | `e1g1` | `e1c1` | 82 |  | 166 |

---

POV convention: All evaluations are expressed from the perspective of the side to move in the ORIGINAL position (the player choosing the move). Positive centipawns are good for that player.

Regret: move_regret_cp = eval_after_stockfish_move - eval_after_engine_move, both produced by the same Stockfish configuration and both converted to the mover's POV. Positive means the engine gave up that many centipawns. Negative values are retained, not clamped.

