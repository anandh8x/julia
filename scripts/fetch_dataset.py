#!/usr/bin/env python3
"""
Stream a deduplicated, quiescent Stockfish-evaluated subset from
Lichess/chess-position-evaluations (picking the best PV per unique FEN),
encode into compact sparse (piece*64 + sq) indices, and optionally extract
the 72 dense Julia features via `engine/target/release/julia dumpfeats`.

Example:
  uv run --with python-chess --with datasets --with numpy \
    scripts/fetch_dataset.py --n-samples 1500000 --min-depth 18 \
    --out data/lichess_quiescent_1500k.npz
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import chess
import numpy as np

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None


PIECE_ORDER = [
    (chess.PAWN, chess.WHITE),
    (chess.KNIGHT, chess.WHITE),
    (chess.BISHOP, chess.WHITE),
    (chess.ROOK, chess.WHITE),
    (chess.QUEEN, chess.WHITE),
    (chess.KING, chess.WHITE),
    (chess.PAWN, chess.BLACK),
    (chess.KNIGHT, chess.BLACK),
    (chess.BISHOP, chess.BLACK),
    (chess.ROOK, chess.BLACK),
    (chess.QUEEN, chess.BLACK),
    (chess.KING, chess.BLACK),
]

PHASE_WEIGHTS = {
    chess.KNIGHT: 1,
    chess.BISHOP: 1,
    chess.ROOK: 2,
    chess.QUEEN: 4,
}


def encode_board(board: chess.Board) -> tuple[np.ndarray, int, int]:
    feats = np.full(32, 65535, dtype=np.uint16)
    idx = 0
    phase = 0
    for piece_idx, (ptype, color) in enumerate(PIECE_ORDER):
        bb = board.pieces(ptype, color)
        base = piece_idx * 64
        pw = PHASE_WEIGHTS.get(ptype, 0)
        for sq in bb:
            if idx < 32:
                feats[idx] = base + sq
                idx += 1
            phase += pw
    return feats, (1 if board.turn == chess.WHITE else 0), min(24, phase)


def is_quiescent_sample(board: chess.Board, line: str | None) -> bool:
    if board.is_check() or not line:
        return False
    first_uci = line.split(" ", 1)[0].strip()
    if len(first_uci) < 4:
        return False
    try:
        mv = chess.Move.from_uci(first_uci)
    except ValueError:
        return False
    return (mv.promotion is None) and (not board.is_capture(mv))


def extract_dense_features(engine_bin: str, feats: np.ndarray, stm: np.ndarray) -> np.ndarray:
    n = len(stm)
    rec = np.empty((n, 65), dtype=np.uint8)
    rec[:, :64] = feats.astype("<u2").view(np.uint8).reshape(n, 64)
    rec[:, 64] = stm.astype(np.uint8)
    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.bin")
        out_p = os.path.join(td, "x_dense.bin")
        rec.tofile(in_p)
        r = subprocess.run([engine_bin, "dumpfeats", in_p, out_p], capture_output=True, text=True, check=True)
        print("  Rust:", r.stdout.strip(), flush=True)
        x_dense = np.fromfile(out_p, dtype="<f4").reshape(n, 72)
    return x_dense


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a quiescent Lichess position subset for Julia training.")
    parser.add_argument("--n-samples", type=int, default=1_500_000)
    parser.add_argument("--min-depth", type=int, default=18)
    parser.add_argument("--out", type=str, default="data/lichess_quiescent_1500k.npz")
    parser.add_argument("--engine", type=str, default="engine/target/release/julia")
    parser.add_argument("--no-features", action="store_true", help="Skip Rust 72-feature extraction (x_dense).")
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    t0 = time.perf_counter()

    print(
        f"Streaming Lichess/chess-position-evaluations "
        f"(unique FENs target={args.n_samples:,}, min_depth={args.min_depth})...",
        flush=True,
    )
    if load_dataset is None:
        raise SystemExit("Install the datasets package to stream positions from Hugging Face.")
    ds = load_dataset("Lichess/chess-position-evaluations", split="train", streaming=True)

    n = args.n_samples
    feats_arr = np.full((n, 32), 65535, dtype=np.uint16)
    stm_arr = np.zeros(n, dtype=np.uint8)
    phase_arr = np.zeros(n, dtype=np.uint8)
    cp_arr = np.zeros(n, dtype=np.int16)

    seen_fens: set[str] = set()
    count = 0
    scanned = 0

    for row in ds:
        scanned += 1
        fen = row["fen"]
        if fen in seen_fens:
            continue
        seen_fens.add(fen)

        cp = row.get("cp")
        mate = row.get("mate")
        depth = row.get("depth") or 0
        if mate is not None or cp is None or depth < args.min_depth:
            continue

        try:
            board = chess.Board(fen)
        except ValueError:
            continue

        if not is_quiescent_sample(board, row.get("line")):
            continue

        feats, stm, phase = encode_board(board)
        feats_arr[count] = feats
        stm_arr[count] = stm
        phase_arr[count] = phase
        cp_arr[count] = int(np.clip(cp, -4000, 4000))

        count += 1
        if count % 10_000 == 0:
            elapsed = time.perf_counter() - t0
            print(f"  collected {count:,}/{n:,} unique quiescent FENs (scanned {scanned:,}, {elapsed:.1f}s)", flush=True)
        if count >= n:
            break

    feats_arr = feats_arr[:count]
    stm_arr = stm_arr[:count]
    phase_arr = phase_arr[:count]
    cp_arr = cp_arr[:count]

    payload: dict[str, np.ndarray] = {
        "feats": feats_arr,
        "stm": stm_arr,
        "phase": phase_arr,
        "cp": cp_arr,
    }
    if not args.no_features and os.path.exists(args.engine):
        payload["x_dense"] = extract_dense_features(args.engine, feats_arr, stm_arr)
    elif not args.no_features:
        print(f"Note: {args.engine} not found; saving without x_dense (build engine first to include it).", flush=True)

    np.savez_compressed(args.out, **payload)
    elapsed = time.perf_counter() - t0
    print(f"Saved {count:,} unique samples to {args.out} in {elapsed:.1f}s (scanned {scanned:,})", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    raise SystemExit(main())
