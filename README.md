# Julia Symbolic

This research branch adds a mate solver and a limited pawn-wall detector to Julia v1.1.0. **Study Mode is off by default and is not in the [stable release](https://github.com/anandh8x/julia/tree/main).** The solver is separate from the neural model. It can prove a mate without calling the evaluator.

<p align="center">
  <img src="studies/plaskett-h8.gif" alt="Plaskett's Puzzle, h8 correction: White sacrifices a queen, Black promotes two pawns to knights, and White mates with Bxf7" width="840" />
  <br />
  <em>One line from the proof. White mates on move 12 here; other defenses last longer.</em>
</p>

Try the h8 correction of Plaskett's Puzzle. The first command checks a saved proof with python-chess, without building Julia. The next two regenerate it from the position alone.

```bash
git clone --branch research/symbolic https://github.com/anandh8x/julia.git julia-symbolic
cd julia-symbolic
uv run studies/verify.py --case h8
(cd engine && cargo build --release --locked --features q4)
uv run studies/verify.py --case h8 --engine engine/target/release/julia
```

Both checks should report `g4f6` (Nf6+), 3,087 mating lines and a longest line of 29 plies. This proves mate **within** 15 White moves, not that 15 is the shortest possible mate.

[Study guide, proof files and benchmarks](studies/README.md) · [Solver](engine/src/forcing.rs) · [Independent checker](studies/verify.py)

## Stable engine and models

Julia is a chess engine written in Rust. Its smallest neural model fits in **512 bytes**. Instead of storing a full hidden layer, Julia generates it at startup from a Mandelbrot seed.

[Download for Linux](https://github.com/anandh8x/julia/releases/latest) · [Play in your browser](#quickstart) · [Build from source](#build-from-source) · [How it works](#architecture)

<p align="center">
  <img src="results/julia_vs_sf3100.gif" alt="Julia plays Black and checkmates Stockfish 19 with its strength limited to 3100" width="840" />
  <br />
  <em>Julia 984 plays Black against Stockfish 19 set to 3100 Elo. Five seconds per side, plus 0.05 seconds per move.</em>
</p>

## Which build should I use?

Start with **Julia 984** for the strongest play. **Julia 512** uses the same search but packs two weights into each byte, cutting model storage by 47.97%. Both builds embed their model and work with any UCI chess interface.

| | Julia 984 | Julia 512 |
| --- | ---: | ---: |
| Neural model | [984 bytes](engine/assets/julia_984b.jnet) | [512 bytes](engine/assets/julia_512b.jnet) |
| Weight format | INT8 | Packed INT4 |
| [Head-to-head score](results/512b/head.json), 800 games | **54.63%** | 45.38% |
| Puzzles solved, depth 12 | [9,567 / 10,000](results/984b/puzzles.json) (95.67%) | [9,525 / 10,000](results/512b/puzzles.json) (95.25%) |
| Estimated Elo vs limited Stockfish 19, one thread | [2,921 ± 28](results/benchmark_results.json) | [2,928 ± 24](results/512b/ladder.json) |

The direct match is the better comparison. Julia 984 won 238 games, drew 398 and lost 164, a lead of about **32 Elo**. Draws count for half a point. The Stockfish estimates come from separate matches and their 95% confidence intervals overlap. [Games and test conditions](results/512b/README.md)

## Quickstart

**Chess GUI:** Download and extract the [Linux x86-64 archive](https://github.com/anandh8x/julia/releases/latest). In your GUI's UCI engine settings, select `julia-984-linux-x86_64` or `julia-512-linux-x86_64`. You don't need to load a model file.

**Browser:** Install [Rust](https://rustup.rs) and [uv](https://docs.astral.sh/uv/), then run:

```bash
git clone https://github.com/anandh8x/julia.git
cd julia
uv run demo.py
```

The demo opens [localhost:8000](http://127.0.0.1:8000). It reuses `engine/target/release/julia` if present, otherwise it builds Julia 984.

### Build from source

Run from the repository root with Rust 2024 edition support. Separate output directories let you keep both builds installed.

```bash
cargo build --release --locked --manifest-path engine/Cargo.toml --target-dir engine/target/984
cargo build --release --locked --manifest-path engine/Cargo.toml --target-dir engine/target/512 --features q4
```

To check the embedded model or play against the smaller build:

```bash
printf 'uci\nquit\n' | engine/target/512/release/julia
uv run demo.py --engine engine/target/512/release/julia
```

Look for `model=512B` in the UCI output. Both builds support `Hash` and `Threads`. For native SIMD builds, run Cargo from `engine/` to pick up `engine/.cargo/config.toml`. The downloadable binaries target baseline x86-64. Verify them with `sha256sum -c SHA256SUMS` inside the extracted directory.

## Benchmarks

The table above reports historical runs with these model weights, not new tests of the downloadable binaries. [Replay the matches](results/512b/README.md) or [run the puzzle benchmark](#reproducing-benchmarks).

<details>
<summary>Julia 1.0: original 984-byte results, scaling and engine comparisons</summary>

## Historical Julia 1.0 results (984 bytes)

| Metric | Julia 1.0 |
| --- | --- |
| Persistent evaluation model size (`julia_984b.jnet`) | **984 bytes** |
| Elo vs Stockfish 19 (`UCI_Elo`, fair 1T vs 1T, 600 games, `5+0.05`) | **2920.6 ± 28.1** |
| Elo vs Stockfish 19 (`UCI_Elo`, 1T @ 1M nodes / ~0.65s per move, 60 games) | **3070.4 ± 69.1** |
| Elo vs Stockfish 19 (`UCI_Elo`, 6T vs 1T, 120 games, `5+0.05`) | **3100.0 ± 62.6** |
| DeepMind puzzle set (10,000 Lichess puzzles, exact-sequence match, `depth 12`, 1T) | **95.78%** (9,578 / 10,000) |
| Throughput (`bench` depth 11, x86 AVX-VNNI) | **~1.69 MN/s (1T)** · **~7.64 MN/s (6T)** |

<p align="center">
  <img src="results/julia_benchmarks.png" alt="Chess strength vs model size: Julia 1.0 (984 bytes) vs standard engines" width="840" />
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

The engine must reproduce the full solution line, except that any legal move delivering immediate checkmate also counts. The historical summary is in [`results/puzzle_results.json`](results/puzzle_results.json).

---

### How it compares

Different chess projects optimize for completely different constraints (model weight size vs executable size vs zero-search). Treat the table below as rough placement across paradigms, not a single apples-to-apples leaderboard:

| Engine / Model | Paradigm | Neural Weights / Binary | Reported Strength | DeepMind Puzzles | Notes |
| --- | --- | --- | --- | ---: | --- |
| **Julia 1.0 (1T)** | Alpha-beta + 984 B neural eval | **984 B** weights (~2.3 MB Rust bin) | **2921 ± 28** (5+0.05) · **3070** (0.65s/mv) | **95.8%** (d12) | 1 CPU core vs SF19 |
| **Julia 1.0 (6T)** | Lazy SMP (6T) + 984 B neural eval | **984 B** weights (~2.3 MB Rust bin) | **3100 ± 63** vs SF19 (1T) | N/A | 6T vs 1T SF19 |
| **Stockfish 19** | Alpha-beta + NNUE (SFNNv16) | ~94 MB weights | 3649 CCRL 40/15 | ~99%+ | ~95,000× larger weights |
| **Stockfish 16** | Alpha-beta + NNUE | ~40 MB weights | 3640 CCRL 40/15 | N/A | ~40,000× larger weights |
| **Berserk 13** | Alpha-beta + NNUE | 24 MB weights | 3616 CCRL 40/15 | N/A | ~24,000× larger weights |
| **Lc0 (BT4)** | GPU MCTS + Transformer | ~178 MB weights | ~3590 CCRL / TCEC | N/A | ~180,000× larger weights |
| **Stockfish 12** | Alpha-beta + first NNUE | ~20 MB weights | 3588 CCRL 40/15 | N/A | ~20,000× larger weights |
| **Koivisto 6.0** | Alpha-beta + NNUE | ~10 MB weights | 3473 CCRL 40/15 | N/A | ~10,000× larger weights |
| **Berserk 8.5** | Alpha-beta + NNUE | ~3 MB weights | 3374 CCRL 40/15 | N/A | ~3,000× larger weights |
| **4ku / Ice4** | Alpha-beta + PSTs | **< 4 KB** entire executable | ~3000–3100 CCRL | N/A | Executable-size constraint (uses PSTs) |
| **DeepMind Searchless (270M)** | Searchless Transformer (1 pass/move) | ~540 MB (270M params) | 2299 vs bots / 2895 vs humans | 95.4% | Zero search, raw squares |
| **DeepMind Searchless (9M)** | Searchless Transformer (1 pass/move) | ~18 MB (9M params) | 2054 vs bots | 88.9% | Zero search, raw squares |
| **Maia 1900** | Searchless ResNet (1 node) | 3.3 MB weights | ~1900 Lichess | N/A | Human-like move prediction |

---

</details>

## What counts toward model size?

The model files contain the learned neural parameters. Both variants also use fixed algorithms and constants in the engine:

| Component | Size | What it contains |
| --- | ---: | --- |
| **Persistent model (`julia_984b.jnet`)** | **984 bytes** | **100% of learned evaluation weights**: Mandelbrot seed, MG/EG material values, tempo biases, `f16` scales, bottleneck `U`, readout `W_out`, skip `W_skip` |
| **Alternative model (`julia_512b.jnet`)** | **512 bytes** | Same architecture, compressed seed and packed weights; expands in memory |
| **Runtime synthesized layer** | 4 KiB matrix | `32 × 128` INT8 matrix regenerated from the seed (24 B or 15 B packed) |
| **Feature extractor** | Code and constants | 72 handcrafted features, fixed offsets and scales, including a hanging-piece feature using 1/3/5/9 |
| **Compiled UCI binary** | Build-dependent | Includes the selected model, move generator, evaluation code and search |

The byte counts exclude the executable and runtime memory. Julia has no traditional piece-square tables. The model learns material scores, while [feature extraction](engine/src/eval.rs) and [static exchange evaluation](engine/src/see.rs) also use fixed piece values.

### Build & run tests (Rust)

```bash
cargo test --release --locked --manifest-path engine/Cargo.toml
cargo test --release --locked --manifest-path engine/Cargo.toml --features q4
cargo build --release --locked --manifest-path engine/Cargo.toml
```

For a profile-guided (PGO) native build (requires `rustup component add llvm-tools`):

```bash
./scripts/build_pgo.sh
```

The two test runs verify:
- exact model sizes of 984 and 512 bytes,
- Rust/Python parity across 20 positions per model (feature differences below `1e-4`, score differences at most 3.5 cp),
- cached vs uncached evaluation equality,
- exact capture/quiet move-generation partitioning, `perft` + Zobrist hash consistency, SEE, and search smoke tests.

## Reproduce Julia 512

Q4 compresses the stored weights. At startup Julia unpacks them once and uses the same integer evaluator as Julia 984. For a native profile-guided Q4 build, use `./scripts/build_pgo.sh --features q4`.

**Reproduce the packed file** from the shipped 984-byte model with the training
dependencies and either compiled engine. No new labels, GPU or training run
are needed. Choose a new output path; the script refuses to overwrite files.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 uv run --extra train python scripts/compress_q4.py --engine engine/target/984/release/julia --out /tmp/julia-q4.jnet
cmp /tmp/julia-q4.jnet engine/assets/julia_512b.jnet
```

`scripts/q4_calibration.txt` indexes 23,138 positions in the tracked game
records, in calibration order. Each row is a PGN filename, one-based game
number and hexadecimal mask (bit zero selects the position after two plies,
bit one after four, etc.). This is offline data, not linked into the engine.
The compressor minimizes bottleneck activation error, then fits the tapered
output and skip weights jointly against the original model. Floating point
libraries may affect rounding. Expected SHA-256:
`0ee1f520a121ad86a24aaf9824405b4bcc75cf3bae9ede160ef7c6a98126b86d`.

| Byte range (inclusive) | Q4 representation |
|---|---|
| 0–14 | Little-endian `cx` f64 without its low byte (restore zero), `cy` and log zoom as f32 |
| 15–40 | Original material and tempo parameters, then five calibrated f16 scales |
| 41–308 | 536 bottleneck weights |
| 309–316 | Eight signed INT8 bottleneck biases |
| 317–444 | 256 hidden-output weights |
| 445–511 | 134 skip weights |

Weight pairs are signed two's-complement INT4, low nibble first. Multiply each
decoded value by 15 before applying the stored scales. No codebook or second
model is needed at runtime.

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
   `z_f = [z, p_sym · z, z ⊙ roll(z, 1), z ⊙ roll(z, 2)]` quadruples the width in four AVX2 registers without adding parameters.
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
uv run scripts/eval_puzzles.py --puzzles puzzles.csv --engine engine/target/512/release/julia --depth 12 --workers 8 --out engine/target/puzzles-local.json
```

---

## Repository Layout

| Path | Contents |
| --- | --- |
| `demo.py` | Local browser UI (`uv run demo.py`) |
| `engine/src/` | Rust UCI chess engine (`eval.rs`, `search.rs`, `movegen.rs`, `board.rs`, `attacks.rs`, `see.rs`, `tt.rs`, `perft.rs`) |
| `engine/assets/julia_984b.jnet` | The 984-byte neural evaluation model |
| `engine/assets/julia_512b.jnet` | The Q4 model, reproduced by `scripts/compress_q4.py` using `scripts/q4_calibration.txt` |
| `scripts/package_linux.sh` | `bash scripts/package_linux.sh NEW_OUTPUT_DIRECTORY` builds and tests both generic x86-64 Linux variants and writes a SHA-256 manifest |
| `engine/assets/parity_cases.json` | 20 Rust/Python parity verification positions |
| `scripts/` | Dataset filtering, teacher-student distillation, QAT export, SPSA tuning, and puzzle evaluation |
| `results/` | Match PGNs, Elo & scaling summaries (`benchmark_results.json`/`.csv`, `scaling_results.json`, `puzzle_results.json`), chart (`julia_benchmarks.png`), and match GIF (`julia_vs_sf3100.gif`) |
| `openings/openings.epd` | Balanced opening suite used in engine matches |

## Acknowledgements

- The startup Mandelbrot weight-synthesis layer is inspired by *Fractal Neural Synthesis (FNS)*.
- Puzzle evaluation follows the [DeepMind searchless chess](https://arxiv.org/abs/2402.04494) 10,000-puzzle Lichess benchmark protocol.

## License

MIT. See [`LICENSE`](LICENSE).
