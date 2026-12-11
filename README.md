# Julia

A Rust UCI chess engine powered by a **984-byte (`< 1 KB`)** neural evaluation model — with **no Piece-Square Tables** and **no hardcoded evaluation weights or piece values** in the engine.

Instead of storing a large network on disk, Julia stores a compact INT8 bottleneck and readout (`984 bytes` total in `engine/assets/julia_984b.jnet`) and procedurally synthesizes its fixed `32 × 128` hidden layer at startup (`< 3 ms`) from a 24-byte Mandelbrot boundary seed (inspired by procedural fractal weight synthesis). Paired with a custom AVX-VNNI / SSE4.1 alpha-beta search engine, Julia reaches **2921 ± 28 Elo (1T)** and **3100 ± 63 Elo (6T)** against Stockfish 19's `UCI_Elo` anchors and solves **95.8%** of DeepMind's 10,000-puzzle benchmark.

<p align="center">
  <img src="results/julia_vs_sf3100.gif" alt="Julia 1.0 checkmating Stockfish 19 at UCI_Elo 3100" width="840" />
  <br />
  <em>Julia 1.0 (Black, 984 B model) checkmating Stockfish 19 at its limited-strength 3100 Elo setting (5+0.05).</em>
</p>

---

## Results

| Metric | Julia 1.0 |
| --- | --- |
| Persistent evaluation model size (`julia_984b.jnet`) | **984 bytes** |
| Elo vs Stockfish 19 (`UCI_Elo`, fair 1T vs 1T, 600 games, `5+0.05`) | **2920.6 ± 28.1** |
| Elo vs Stockfish 19 (`UCI_Elo`, 1T @ 1M nodes / ~0.65s per move, 60 games) | **3070.4 ± 69.1** |
| Elo vs Stockfish 19 (`UCI_Elo`, 6T vs 1T, 120 games, `5+0.05`) | **3100.0 ± 62.6** |
| DeepMind puzzle set (10,000 Lichess puzzles, exact-sequence match, `depth 12`, 1T) | **95.78%** (9,578 / 10,000) |
| Throughput (`bench` depth 11, x86 AVX-VNNI) | **~1.69 MN/s (1T)** · **~7.64 MN/s (6T)** |

<p align="center">
  <img src="results/julia_benchmarks.png" alt="Chess Strength vs Model Size — Julia 1.0 (984 bytes) vs Standard Engines" width="840" />
</p>

### Scaling on 1 CPU core (`results/scaling_results.json`)

| Search budget / move (1T) | Approx. time / move | Stockfish 19 Anchor | Games | W – D – L | Score | Est. Elo |
| --- | ---: | --- | ---: | :---: | ---: | ---: |
| `10,000` nodes | ~6 ms | `UCI_Elo=2550` | 60 | 19 – 7 – 34 | 37.50% | **2461 ± 93** |
| `50,000` nodes | ~32 ms | `UCI_Elo=2750` | 60 | 21 – 18 – 21 | 50.00% | **2750 ± 80** |
| `250,000` nodes | ~0.16 s | `UCI_Elo=2900` | 60 | 25 – 15 – 20 | 54.17% | **2929 ± 79** |
| `1,000,000` nodes | ~0.65 s | `UCI_Elo=3000` | 60 | 29 – 14 – 17 | **60.00%** | **3070 ± 69** |

### Match breakdown vs Stockfish 19 (`5+0.05`, `openings/openings.epd`)

| Setup | Opponent | Games | W – D – L | Score | Elo Diff | PGN |
| --- | --- | ---: | :---: | ---: | ---: | --- |
| 1T vs 1T | SF19 `UCI_Elo=2900` | 200 | 80 – 50 – 70 | **52.50%** | +17.4 ± 42.0 | [`julia_1T_vs_sf2900_200g.pgn`](results/julia_1T_vs_sf2900_200g.pgn) |
| 1T vs 1T | SF19 `UCI_Elo=2950` | 200 | 60 – 52 – 88 | 43.00% | -49.0 ± 42.0 | [`julia_1T_vs_sf2950_200g.pgn`](results/julia_1T_vs_sf2950_200g.pgn) |
| 1T vs 1T | SF19 `UCI_Elo=3000` | 200 | 52 – 64 – 84 | 42.00% | -56.1 ± 40.3 | [`julia_1T_vs_sf3000_200g.pgn`](results/julia_1T_vs_sf3000_200g.pgn) |
| 6T vs 1T | SF19 `UCI_Elo=3050` | 40 | 15 – 12 – 13 | **52.50%** | +17.4 ± 93.5 | [`julia_6T_vs_sf3050_40g.pgn`](results/julia_6T_vs_sf3050_40g.pgn) |
| 6T vs 1T | SF19 `UCI_Elo=3100` | 40 | 12 – 17 – 11 | **51.25%** | +8.7 ± 84.3 | [`julia_6T_vs_sf3100_40g.pgn`](results/julia_6T_vs_sf3100_40g.pgn) |
| 6T vs 1T | SF19 `UCI_Elo=3150` | 40 | 13 – 11 – 16 | 46.25% | -26.1 ± 95.4 | [`julia_6T_vs_sf3150_40g.pgn`](results/julia_6T_vs_sf3150_40g.pgn) |

Aggregate Elo ratings are computed via Bradley-Terry logistic MLE over the Stockfish 19 anchor matches (`results/benchmark_results.json`).

### DeepMind 10,000-puzzle accuracy by rating (`depth 12`, 1T)

| Rating | 400–799 | 800–1199 | 1200–1599 | 1600–1999 | 2000–2399 | 2400–2799 | 2800+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Solved | **99.9%** | **99.7%** | **98.4%** | **96.4%** | **89.0%** | **68.7%** | **25.0%** |
| Count | 849 / 850 | 2877 / 2886 | 2446 / 2485 | 1854 / 1923 | 1221 / 1372 | 329 / 479 | 1 / 4 |

Scoring follows DeepMind's exact protocol: the engine must reproduce the full solution line, except that any legal move delivering immediate checkmate also counts. Raw results are in [`results/puzzle_results.json`](results/puzzle_results.json).

---

### How it compares

Different chess projects optimize for completely different constraints (model weight size vs executable size vs zero-search). Treat the table below as rough placement across paradigms, not a single apples-to-apples leaderboard:

| Engine / Model | Paradigm | Neural Weights / Binary | Reported Strength | DeepMind Puzzles | Notes |
| --- | --- | --- | --- | ---: | --- |
| **Julia 1.0 (1T)** | Alpha-beta + 984 B neural eval | **984 B** weights (~2.3 MB Rust bin) | **2921 ± 28** (5+0.05) · **3070** (0.65s/mv) | **95.8%** (d12) | 1 CPU core vs SF19 |
| **Julia 1.0 (6T)** | Lazy SMP (6T) + 984 B neural eval | **984 B** weights (~2.3 MB Rust bin) | **3100 ± 63** vs SF19 (1T) | — | 6T vs 1T SF19 |
| **Stockfish 19** | Alpha-beta + NNUE (SFNNv16) | ~94 MB weights | 3649 CCRL 40/15 | ~99%+ | ~95,000× larger weights |
| **Stockfish 16** | Alpha-beta + NNUE | ~40 MB weights | 3640 CCRL 40/15 | — | ~40,000× larger weights |
| **Berserk 13** | Alpha-beta + NNUE | 24 MB weights | 3616 CCRL 40/15 | — | ~24,000× larger weights |
| **Lc0 (BT4)** | GPU MCTS + Transformer | ~178 MB weights | ~3590 CCRL / TCEC | — | ~180,000× larger weights |
| **Stockfish 12** | Alpha-beta + first NNUE | ~20 MB weights | 3588 CCRL 40/15 | — | ~20,000× larger weights |
| **Koivisto 6.0** | Alpha-beta + NNUE | ~10 MB weights | 3473 CCRL 40/15 | — | ~10,000× larger weights |
| **Berserk 8.5** | Alpha-beta + NNUE | ~3 MB weights | 3374 CCRL 40/15 | — | ~3,000× larger weights |
| **4ku / Ice4** | Alpha-beta + PSTs | **< 4 KB** entire executable | ~3000–3100 CCRL | — | Executable-size constraint (uses PSTs) |
| **DeepMind Searchless (270M)** | Searchless Transformer (1 pass/move) | ~540 MB (270M params) | 2299 vs bots / 2895 vs humans | 95.4% | Zero search, raw squares |
| **DeepMind Searchless (9M)** | Searchless Transformer (1 pass/move) | ~18 MB (9M params) | 2054 vs bots | 88.9% | Zero search, raw squares |
| **Maia 1900** | Searchless ResNet (1 node) | 3.3 MB weights | ~1900 Lichess | — | Human-like move prediction |

---

## Footprint & Caveats

To keep the **984-byte** claim completely transparent:

| Component | Size | What it contains |
| --- | ---: | --- |
| **Persistent model (`julia_984b.jnet`)** | **984 bytes** | **100% of learned evaluation weights**: Mandelbrot seed, MG/EG material values, tempo biases, `f16` scales, bottleneck `U`, readout `W_out`, skip `W_skip` |
| **Runtime synthesized layer** | ~4 KB | `32 × 128` INT8 hidden matrix regenerated deterministically at startup (`< 3 ms`) from the 24 B seed |
| **Feature extractor** | Code only | 72 unweighted bitboard features in `engine/src/eval.rs` (no PSTs, no hardcoded weights) |
| **Compiled UCI binary** | ~2.3 MB | Full Rust search engine (bitboards, magic tables, AVX-VNNI kernels, TT, histories, Lazy SMP) |

**Caveats:**
- **Model size vs executable size:** Julia is a **sub-1KB neural evaluation model**, not a 1 KB executable.
- **Handcrafted features + search:** Unlike searchless transformers trained on raw 64-square tokens, Julia extracts 72 unweighted bitboard features (mobility, passed pawns, king shield, hanging pieces, etc.) and uses a full PVS alpha-beta search with runtime history and residual correction tables.
- **`UCI_Elo` calibration:** Stockfish 19's `UCI_Elo` scale is calibrated at 1 thread for Stockfish. The `2921 ± 28` figure is a fair **1T vs 1T** measurement (600 games); the `3100 ± 63` figure reflects **6T Lazy SMP vs 1T Stockfish** and is useful for multi-core scaling rather than equal-thread comparison.

---

## Quickstart

### Play against Julia in your browser

Requires [Rust](https://rustup.rs) (for the one-time release build of the engine) and [uv](https://docs.astral.sh/uv/):

```bash
uv run demo.py
```

This builds `engine/target/release/julia` automatically if needed and opens a local chess board at `http://127.0.0.1:8000` with live evaluation, principal variation, node count, think-time selector, and thread selector.

### Build & run tests (Rust)

```bash
cd engine
cargo test --release
cargo build --release
```

For a profile-guided (PGO) native build (requires `rustup component add llvm-tools`):

```bash
./scripts/build_pgo.sh
```

`cargo test --release` verifies:
- `julia_984b.jnet` is strictly `< 1,000` bytes (`984 B`),
- verified Rust/Python evaluator parity across 20 positions spanning opening, middlegame, and endgame (`engine/assets/parity_cases.json`),
- cached vs uncached evaluation equality,
- exact capture/quiet move-generation partitioning, `perft` + Zobrist hash consistency, SEE, and search smoke tests.

### Run as a UCI engine

```bash
./engine/target/release/julia
```

Standard UCI options are supported (`Hash`, `Threads`, plus search tuning options).

---

## Architecture

### 1. 984-Byte Model Layout (`julia_984b.jnet`)

Every byte of the flat binary file is allocated directly to weights (no header):

| Offset | Bytes | Field |
| --- | ---: | --- |
| `0..24` | 24 B | Mandelbrot boundary seed `(cx, cy, log10_z)` (`3 × f64`) |
| `24..38` | 14 B | Learned MG material (`1 × u8` pawn + `4 × i16` N/B/R/Q) & EG deltas (`5 × i8`) |
| `38..40` | 2 B | MG/EG tempo biases (`2 × i8`) |
| `40..50` | 10 B | Quantization scales (`5 × f16`) for `U`, `W_out` (MG/EG), `W_skip` (MG/EG) |
| `50..594` | 544 B | Bottleneck projection `U` (`8 × 67 × i8`) + bias `b_u` (`8 × i8`) |
| `594..850` | 256 B | Readout heads `W_out` (`2 × 128 × i8`) |
| `850..984` | 134 B | Linear skip heads `W_skip` (`2 × 67 × i8`) |
| **Total** | **984 B** | **Strictly `< 1,000 B` (`0.961 KiB`)** |

### 2. Forward Pass

1. **Zero-material-cancellation split:** Raw piece-count differences (`5` features) bypass `U` and `W_skip` and score directly through the learned MG/EG material vector, preventing the tiny network from distorting material balance.
2. **Bottleneck (`67 → 8`):** `z = fast_tanh(U · x_pos + b_u)` via 4-way unrolled AVX-VNNI `vpdpbusd` (with AVX2 and scalar fallbacks).
3. **Zero-byte quadratic/phase expansion (`8 → 32`):**
   `z_f = [z, p_sym · z, z ⊙ roll(z, 1), z ⊙ roll(z, 2)]` — 4× width in 4 AVX2 registers at zero parameter cost.
4. **Procedurally synthesized hidden layer (`32 → 128`):** `W_f` and `b_f` are generated once at startup from smooth escape-time values around a Period-3 Mandelbrot island boundary seed `(-1.7498, +0.00019)` sampled with a harmonic-tripod spiral.
5. **Tapered readout:** `eval = taper(phase / 24, mat + W_out · h + b_out + W_skip · x_pos)`.

### 3. Training & Distillation

- **Data curation (`scripts/build_clean_dataset.py`):** 4.34M deduplicated positions filtered through Rust legality checks, `!in_check`, and strict quiescence (`SEE < 50 cp`), removing high-material censoring bias.
- **Teacher → Student distillation (`scripts/train_julia.py`, `scripts/distill_gen2.py`, `scripts/build_gen3_ranking.py`):** A 2-model 500K-parameter MLP teacher ensemble is trained in WDL space (`0.5 WDL-MSE + 0.5 WDL-BCE`) and distilled into the 984-byte student with LSQ quantization-aware training (QAT), followed by on-policy Stockfish-19 distillation and a **Gen-3 pairwise sibling-move ranking hinge loss** over 49K quiescent roots (196K SF19 depth-12 quiet child moves, `+29.6 ± 10.9 Elo` SPRT pass in the exact same 984 bytes).

### 4. Search (`engine/src/search.rs`)

PVS alpha-beta with iterative deepening, aspiration windows, 4-bucket lockless TT, 4-stage move generation (TT → captures/ProbCut → killers/countermove → deferred quiets + bad captures), fractional-ply LMR (`1/1024` ply fixed-point), null-move pruning with verification, fail-soft blended RFP, capped singular extensions, threat-indexed quiet history (pawn/minor/rook hierarchy) with per-node prior-move eval-gain updates, 6-ply continuation history, 9-table gravity-bounded residual correction history, and persistent-state Lazy SMP with depth-filtered voting.

---

## Reproducing Benchmarks

Run the DeepMind 10,000-puzzle benchmark:

```bash
curl -L -o puzzles.csv https://storage.googleapis.com/searchless_chess/data/puzzles.csv
uv run --with python-chess scripts/eval_puzzles.py --puzzles puzzles.csv --engine engine/target/release/julia --depth 12 --workers 8
```

---

## Repository Layout

| Path | Contents |
| --- | --- |
| `demo.py` | Local browser UI (`uv run demo.py`) |
| `engine/src/` | Rust UCI chess engine (`eval.rs`, `search.rs`, `movegen.rs`, `board.rs`, `attacks.rs`, `see.rs`, `tt.rs`, `perft.rs`) |
| `engine/assets/julia_984b.jnet` | The 984-byte neural evaluation model |
| `engine/assets/parity_cases.json` | 20 Rust/Python parity verification positions |
| `scripts/` | Dataset filtering, teacher-student distillation, QAT export, SPSA tuning, and puzzle evaluation |
| `results/` | Match PGNs, Elo & scaling summaries (`benchmark_results.json`/`.csv`, `scaling_results.json`, `puzzle_results.json`), chart (`julia_benchmarks.png`), and match GIF (`julia_vs_sf3100.gif`) |
| `openings/openings.epd` | Balanced opening suite used in engine matches |

## Acknowledgements

- The startup Mandelbrot weight-synthesis layer is inspired by *Fractal Neural Synthesis (FNS)*.
- Puzzle evaluation follows the [DeepMind searchless chess](https://arxiv.org/abs/2402.04494) 10,000-puzzle Lichess benchmark protocol.

## License

MIT — see [`LICENSE`](LICENSE).
