# Evaluation run - phase0_52

**2026-12-23T17:57:00+00:00** | commit `83d18476` (dirty) | Stockfish 19 Lite WASM depth 8, Threads=1, Hash=16MB

Positions: **52**


## Headline metrics

| Metric | Value | n |
|---|---:|---:|
| Legality rate | 100.0% | 52/52 |
| Top-1 agreement | 28.85% | 15/52 |
| Top-3 containment | 51.92% | 27/52 |
| Mean move regret | 25.19 cp | 48 |
| Median move regret | 15.5 cp | 48 |
| p95 move regret | 89 cp | 48 |
| Blunder rate (>300cp) | 0.0% | 0/48 |
| Engine latency p50 / p95 | 240.03 / 747.9 ms | 52 |
| Stockfish latency p50 / p95 | 9.39 / 25.71 ms | 52 |

> **Latency is host-dependent and is the one metric here that does NOT reproduce.** Repeated runs of identical code on the same machine in a single session produced median engine latencies between roughly 620ms and 1300ms depending on what else the host was doing. Quality metrics above reproduced exactly across runs; latency did not. Do not read a latency change between runs or phases as an engine change.


### Chance reference

A uniformly random legal move would agree with Stockfish's top move **5.91%** of the time and fall in its top 3 **17.72%** of the time on this suite (mean over positions of min(N, legal_moves)/legal_moves).


## Mate handling

Regret is defined for **48/52** positions. Mate scores are ordinals, not centipawns, so mate-involved positions are excluded from every centipawn aggregate and counted here instead.

| Mate status | Count |
|---|---:|
| `none` | 48 |
| `both_forced_mate_for_mover` | 4 |

## By category

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| defensive | 4 | 25.0% | 100.0% | 7.33 | -25 |
| endgame | 12 | 41.67% | 58.33% | 17.75 | 6.0 |
| middlegame | 12 | 8.33% | 25.0% | 31.5 | 28.5 |
| opening | 18 | 11.11% | 38.89% | 33.11 | 28.0 |
| tactical | 6 | 100.0% | 100.0% | 0.0 | 0 |

Small groups are descriptive only - no significance is implied.


## By side to move

| Group | n | Top-1 | Top-3 | Mean regret | Median regret |
|---|---:|---:|---:|---:|---:|
| black | 22 | 27.27% | 54.55% | 25.45 | 22.0 |
| white | 30 | 30.0% | 50.0% | 25.0 | 11.0 |

Small groups are descriptive only - no significance is implied.


## Rank correlation

Spearman rho between the engine's ranking and Stockfish's ranking of the **same** candidate moves (Stockfish's top 8), computed on ranks only so the engine's non-centipawn scale is irrelevant.

Mean **0.31**, median **0.35**, over 52 positions.


## Per-position results

| ID | Cat | STM | Engine | Stockfish | Regret cp | Mate status | ms |
|---|---|---|---|---|---:|---|---:|
| OP01 | opening | W | `d2d4` | `e2e4` | 2 |  | 259 |
| OP02 | opening | B | `e7e5` | `c7c5` | -15 |  | 183 |
| OP03 | opening | W | `d2d4` | `b1c3` | 9 |  | 407 |
| OP04 | opening | W | `d1g4` | `b1c3` | 78 |  | 190 |
| OP05 | opening | W | `d1h5` | `d2d4` | 63 |  | 256 |
| OP06 | opening | W | `d1g4` | `d2d4` | 85 |  | 219 |
| OP07 | opening | B | `c8g4` | `d5c4` | 125 |  | 251 |
| OP08 | opening | W | `c4d5` | `g1f3` | 23 |  | 250 |
| OP09 | opening | W | `f3e5` | `f3e5` | 0 |  | 214 |
| OP10 | opening | B | `c6d4` | `a7a6` | 41 |  | 289 |
| OP11 | opening | W | `d2d3` | `d2d4` | -37 |  | 276 |
| OP12 | opening | W | `c1g5` | `c2c3` | 29 |  | 398 |
| OP13 | opening | W | `e2e4` | `e2e4` | 0 |  | 239 |
| OP14 | opening | W | `c4c5` | `c1d2` | 89 |  | 268 |
| OP15 | opening | B | `b8c6` | `g8f6` | 7 |  | 250 |
| OP16 | opening | B | `d7d5` | `e7e6` | 38 |  | 184 |
| OP17 | opening | B | `d8d5` | `c7c6` | 32 |  | 241 |
| OP18 | opening | B | `c6d4` | `e5d4` | 27 |  | 330 |
| MG01 | middlegame | W | `b3d5` | `h2h3` | 71 |  | 229 |
| MG02 | middlegame | W | `e3c1` | `b3d2` | 47 |  | 748 |
| MG03 | middlegame | W | `h4f6` | `c4d5` | 8 |  | 363 |
| MG04 | middlegame | W | `f1d3` | `d1g4` | 55 |  | 502 |
| MG05 | middlegame | W | `c1g5` | `h2h3` | 16 |  | 753 |
| MG06 | middlegame | W | `h2h4` | `h2h3` | 23 |  | 499 |
| MG07 | middlegame | W | `f3e5` | `h4h5` | 58 |  | 564 |
| MG08 | middlegame | W | `d1d8` | `d1d8` | 0 |  | 489 |
| MG09 | middlegame | B | `c6a5` | `c8e6` | 11 |  | 268 |
| MG10 | middlegame | B | `b8c6` | `c8e6` | 28 |  | 815 |
| MG11 | middlegame | B | `e6d5` | `f6d5` | 32 |  | 773 |
| MG12 | middlegame | B | `c8g4` | `c5a7` | 29 |  | 645 |
| EG01 | endgame | W | `e3d3` | `e3f3` | 2 |  | 17 |
| EG02 | endgame | B | `e5d5` | `e5f5` | 68 |  | 20 |
| EG03 | endgame | W | `e3d3` | `e3d3` | 0 |  | 50 |
| EG04 | endgame | B | `e6f7` | `e6f5` | 89 |  | 75 |
| EG05 | endgame | W | `g2h1` | `a1h1` | 10 |  | 152 |
| EG06 | endgame | W | `h2g1` | `h2g3` | 12 |  | 36 |
| EG07 | endgame | B | `g7h7` | `g7g6` | 17 |  | 40 |
| EG08 | endgame | W | `f3g1` | `f3g1` | 0 |  | 67 |
| EG09 | endgame | B | `e6e5` | `e6e5` | 0 |  | 55 |
| EG10 | endgame | W | `g2h1` | `g2h1` | 0 |  | 102 |
| EG11 | endgame | B | `h1a1` | `h1a1` | 0 |  | 115 |
| EG12 | endgame | B | `e6f7` | `e6d5` | 15 |  | 36 |
| TC01 | tactical | W | `a1a8` | `a1a8` | - | both_forced_mate_for_mover | 41 |
| TC02 | tactical | B | `a8a1` | `a8a1` | - | both_forced_mate_for_mover | 44 |
| TC03 | tactical | B | `g8f6` | `g8f6` | 0 |  | 369 |
| TC04 | tactical | W | `f2f4` | `f2f4` | 0 |  | 78 |
| TC05 | tactical | W | `b1b8` | `b1b8` | - | both_forced_mate_for_mover | 61 |
| TC06 | tactical | B | `f6e4` | `f6e4` | 0 |  | 256 |
| DF01 | defensive | B | `f7f5` | `g7g5` | -35 |  | 46 |
| DF02 | defensive | W | `h2h3` | `g2g3` | -25 |  | 61 |
| DF03 | defensive | B | `d8h4` | `d8h4` | - | both_forced_mate_for_mover | 182 |
| DF04 | defensive | W | `e1g1` | `e1c1` | 82 |  | 277 |

---

POV convention: All evaluations are expressed from the perspective of the side to move in the ORIGINAL position (the player choosing the move). Positive centipawns are good for that player.

Regret: move_regret_cp = eval_after_stockfish_move - eval_after_engine_move, both produced by the same Stockfish configuration and both converted to the mover's POV. Positive means the engine gave up that many centipawns. Negative values are retained, not clamped.

