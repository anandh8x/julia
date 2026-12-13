# Julia 984 vs Julia 512

These are measurements from development builds with the released weights,
not ratings of the packaged Linux binaries. From the repository root run
`uv run scripts/verify_matches.py` to replay all 1,400 games, verify both
colors for each opening, and recompute the point estimates. The PGNs include
the starting FENs. The older `results/julia_*.pgn` files are separate 984-byte
experiments and are inputs to Q4 calibration; do not replace them.

## Same-engine comparison

One thread and 32 MB hash per engine, `3+0.03`. Results from Q4's perspective:

| PGN | Openings | Wins | Draws | Losses |
| --- | ---: | ---: | ---: | ---: |
| [Initial match](head-200.pgn) | 100 | 41 | 108 | 51 |
| [Follow-up](head-600.pgn) | 300 | 123 | 290 | 187 |
| Total | 400 | 164 | 398 | 238 |

The score was 45.375%. Convert score `p` to a rating difference with
`400 * log10(p / (1 - p))`. [Paired estimates](head.json) use each
color-reversed opening as one observation. Including four time forfeits
gives -32.23 Elo; excluding all three affected pairs gives -31.15 Elo.

## Stockfish 19 comparison

One thread and 32 MB hash per engine, `5+0.05`, `UCI_LimitStrength=true`.
Each anchor has 100 color-reversed opening pairs.

| PGN | Q4 wins | Draws | Q4 losses | Score |
| --- | ---: | ---: | ---: | ---: |
| [2900](sf2900.pgn) | 77 | 48 | 75 | 50.50% |
| [2950](sf2950.pgn) | 75 | 53 | 72 | 50.75% |
| [3000](sf3000.pgn) | 51 | 55 | 94 | 39.25% |

The [logistic fit](ladder.json) is 2927.66 on this limited-strength scale.
The recorded 95% interval (2904-2951) resamples pairs within anchors.
It is not a FIDE or CCRL rating or a match against unrestricted Stockfish.
The head-to-head and 2900 runs predate a principal-variation reporting
fix. Some printed analysis lines were invalid; the played moves in the
PGNs replay legally. The 2950 and 3000 logs had no such warnings.

## Puzzle comparison

The [984-byte](../984b/puzzles.json) and [Q4](puzzles.json) summaries are
from native builds, depth 12, eight single-threaded workers, 16 MB hash
each. Workers reuse engine state within their assigned puzzle sequence.
Use the same puzzle order, worker count and build settings for comparison.
Architecture and compiler settings can affect rounding and search choices.
See the [benchmark instructions](../../README.md#reproducing-benchmarks).

SHA-256 of the puzzle CSV: `099d54e681a07b9e82b4462aaf5436a6e833edc6f56b92ea7c2d2413f7efbe48`.

| Asset | SHA-256 |
| --- | --- |
| `julia_984b.jnet` | `b6d2e309049378a001aa85d6b226e48dc44bce9f9c587b6abc43ae2b6938573d` |
| `julia_512b.jnet` | `0ee1f520a121ad86a24aaf9824405b4bcc75cf3bae9ede160ef7c6a98126b86d` |
