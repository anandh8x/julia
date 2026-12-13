# Study Mode

Can White force mate even if Black plays a move the engine didn't expect?
Julia searches for one attacking move at each turn, then checks **every legal
defense**. The result is a tree, not just a principal variation. You can check
the tree without compiling Julia, trusting its evaluation or running Stockfish.

Run these commands from the repository root on `research/symbolic` with
[uv](https://docs.astral.sh/uv/) and, for generation, Rust with edition 2024 support.

```sh
uv run studies/verify.py
uv run studies/test_verify.py
(cd engine && cargo build --locked --release --features q4)
uv run studies/verify.py --engine engine/target/release/julia
```

The first command checks the bundled transcripts. The last regenerates
the proofs from the [positions and search bounds](cases.json), **without
reading any saved lines**. Add `--case h8` to either verifier command to
run just that position. The e5 search is substantially more expensive.

## Development positions

| Example | First move | Verified result | Terminal branches |
| --- | --- | --- | ---: |
| [Plaskett, h8 correction](h8.txt) | Nf6+ | Mate within 15 | 3,087 |
| [Plaskett, e5 correction](e5.txt) | Nf6+ | Mate within 15, extended search | 4,715 |
| [Kasparyan, 1935](kasparyan.txt) | Ne8 | Mate within 7 | 180 |
| [Rudolph](rudolph.txt) | Ba4+ | Non-loss via pawn walls or a cycle | 4 |
| [Elkies](elkies.txt) | Kc1 | Non-loss via a pawn wall | 1 |

These examples were used in development, not held out. The two corrections
of Gijs van Breukelen's study move the black knight from g5 to h8 or e5.
See [background on Plaskett's Puzzle](https://doi.org/10.3390/e24040550).
The [animation](plaskett-h8.gif) shows one branch, not an engine match.

## Try a different position

To generate a certificate, use a legal standard-chess FEN. For example:

```sh
fen='7n/3P3k/n2K3p/2p5/1b4N1/2p1p1P1/8/3B4 w - - 0 1'
printf 'position fen %s\nforcing 15 tree\nquit\n' "$fen" |
  engine/target/release/julia > engine/target/proof.txt
uv run studies/verify.py --fen "$fen" --moves 15 --file engine/target/proof.txt
```

`forcing N tree` is a synchronous diagnostic command. `N` counts attacking
moves (1 to 20), not plies. The default cap is 3 million search visits.
`extended` raises it to 10 million. `nodes=NUMBER` lowers the cap.
`hold` requests a non-loss certificate instead; verify with `--moves 0`.
These commands do not require the UCI option and are not intended for games.

For interactive UCI analysis, start the engine and send:

```text
uci
setoption name StudyMode value true
isready
position fen 7n/3P3k/n2K3p/2p5/1b4N1/2p1p1P1/8/3B4 w - - 0 1
go movetime 5000
```

Wait for `bestmove` before sending `quit`. `go movetime MS` targets mate
within 15. `go mate N` selects a different bound (1 to 20) with a 10-second
overall budget. The proof attempt uses at most 90% of the first 10 seconds
and 3 million visits. Below 100 ms it only checks for a saved continuation.
Only these standalone requests invoke the solver. Clock, node and ordinary
depth searches are unchanged. Use `ucinewgame` to clear the saved strategy.

`verified ... mating lines` indicates a new proof. A `mate ... lowerbound`
score gives a sufficient number of moves, not a shortest mate. A matching
history can reuse a verified continuation with zero search nodes. An
`unknown` result falls back to ordinary search; a subsequent ordinary
evaluation or PV is not a proof. The fortress probe is diagnostic only.

## What gets checked

- [Depth-first proof-number search](../engine/src/forcing.rs) tries forcing
  moves first, widens the attacker search when possible and replays every
  defense with game history before accepting a proof. The cache is separate
  from the UCI hash and can consume substantially more memory than `Hash`.
- [The Python checker](verify.py) rebuilds a tree using python-chess. It
  rejects missing defenses, illegal moves, claimable defensive draws and
  non-mating leaves. FENs do not encode earlier repetition history. Start
  from the same root; don't strip a played game's history to claim a win.
- [The non-loss probe](../engine/src/fortress.rs) looks for checks leading
  to static pawn walls, repeatable positions or terminal replies. For a wall,
  it overestimates enemy mobility and requires two safe king squares and
  immovable enemy pawns. The checker implements the same sufficient
  conditions independently. This is not a general fortress or draw solver.
- Search and replay are bounded. Failure, timeout or an incomplete tree means
  **unknown**, not that no mate or draw exists. No study FEN or solution is
  linked into the playing engine.

## Plaskett h8: timed comparison

Intel Core i5-12450HX, one thread per engine, `Hash=64`, no tablebases,
five seconds per search. Three fresh processes per build, rotating order.
Stockfish 19 ran with `UCI_LimitStrength=false` and `Skill Level=20`.
The specialized solver has its own working memory. This is an equal-time
test of one known study, not a memory-matched test or a playing-strength claim.

| Build | Choice in all three runs | White score | Median wall time |
| --- | --- | --- | ---: |
| Julia Symbolic Q4, Study Mode on | Nf6+ | Mate within 15 | 0.962 s |
| Julia v1.1.0 Q4 | d8=Q | -1.85 | 5.007 s |
| Stockfish 19 | Nxe3 | -3.17 | 5.006 s |

[Raw results and binary hashes](comparison.jsonl). A separate 60-second
Stockfish run finished on Nxe3 at -3.55. An [earlier prototype test](prototype.jsonl)
recorded a 0.947 s solver median and Kc6 at -3.25 for Stockfish in five seconds.
The [earlier 60-second trace](stockfish-depths.txt) shows time in seconds,
depth, White score in centipawns and first move. Stockfish considered Nf6+
early. Results can change with hardware, builds and time. The five-second
claim does not extend to e5.

```sh
uv run studies/compare.py engine/target/release/julia /path/to/stockfish \
  --baseline /path/to/v1.1.0-q4 --long
uv run studies/check_uci.py engine/target/release/julia /path/to/v1.1.0-q4
```

Omit `--baseline` in `compare.py` to use this build with Study Mode off.
For fixed-node regression checks, use the same model and compiler target
for both builds. `check_uci.py` also exercises cached play, fallback and clocks.

## Separate mate screen

The solver returned independently verified strategies on **100/100**
sampled positive mates from [Robert Nurnberg's MateZoo](https://github.com/robertnurnberg/matezoo).
These are game positions, not 100 composed studies. We supplied the published
mate bound, never the solution moves. There were 20 positions each for
mate in 3 through 7, sampled with seed `112512` after development. This
does not test shortest mates, negative cases or competitive Elo.

```sh
curl -fL https://raw.githubusercontent.com/robertnurnberg/matezoo/3555a4715ec66a591d24985426593d5f26405a17/fishmates_v1.epd.gz -o engine/target/fishmates.epd.gz
uv run studies/sample.py engine/target/release/julia engine/target/fishmates.epd.gz
```

Compare the per-group digests with [sample-results.txt](sample-results.txt).
The external dataset is not bundled. Its upstream license applies.
