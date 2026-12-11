#!/usr/bin/env python3
"""Build the Gen-3 pairwise move-ranking dataset for Julia 1.0 (JULIA_V2_PLAN.md Phase 4).

For each quiescent root position taken from Julia's own games:
  1. Ask Stockfish 19 for a MultiPV ranking and keep the top-4 *quiet* legal moves.
  2. Evaluate each resulting child position with Stockfish 19 (depth=12, Threads=1, Hash=16).
  3. Extract bit-exact 72 features for every child via the Rust `dumpfeats` CLI.

Output: data/gen3_ranking_sf19.npz
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import random
import subprocess
import sys
import tempfile
import time

import chess
import chess.engine
import chess.pgn
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from julia_common import PIECE_MAP  # noqa: E402

INV_PIECE_MAP = {v: k for k, v in enumerate(PIECE_MAP)}

DEFAULT_JULIA_BIN = os.environ.get("JULIA_BIN", "engine/target/release/julia")
DEFAULT_OUT_NPZ = os.environ.get("GEN3_OUT", "data/gen3_ranking_sf19.npz")

ROOT_PV_DEPTH = 8
CHILD_DEPTH = 12
TOP_K = 4
MPPV = 8  # over-request so that after dropping tactical moves we still have TOP_K quiet ones

DEFAULT_ROOT_PGNS = [
    ("results/julia_6T_vs_sf3050_40g.pgn", 2),
    ("results/julia_6T_vs_sf3100_40g.pgn", 2),
    ("results/julia_6T_vs_sf3150_40g.pgn", 2),
    ("results/julia_1T_vs_sf2900_200g.pgn", 2),
    ("results/julia_1T_vs_sf2950_200g.pgn", 2),
    ("results/julia_1T_vs_sf3000_200g.pgn", 2),
]


def board_to_record(b: chess.Board) -> tuple[np.ndarray, int, int]:
    feats = np.full(32, 768, dtype=np.uint16)
    idx = 0
    phase = 0
    ph_w = {chess.KNIGHT: 1, chess.BISHOP: 1, chess.ROOK: 2, chess.QUEEN: 4}
    for sq, pc in b.piece_map().items():
        if idx < 32:
            code = INV_PIECE_MAP[(pc.piece_type, pc.color)]
            feats[idx] = code * 64 + sq
            idx += 1
        phase += ph_w.get(pc.piece_type, 0)
    return feats, (1 if b.turn == chess.WHITE else 0), min(24, phase)


def write_records(bin_path: str, boards: list[chess.Board]) -> None:
    n = len(boards)
    rec = np.empty((n, 65), dtype=np.uint8)
    for i, b in enumerate(boards):
        ft, st, _ = board_to_record(b)
        rec[i, :64] = ft.astype("<u2").view(np.uint8).reshape(64)
        rec[i, 64] = st
    rec.tofile(bin_path)


def extract_root_fens(limit: int, root_pgns: list[tuple[str, int]]) -> list[str]:
    seen: set[str] = set()
    games: list[list[str]] = []
    total = 0
    for path, stride in root_pgns:
        if not os.path.exists(path):
            print(f"  (skip missing {path})", flush=True)
            continue
        n_before = total
        with open(path, "r", errors="ignore") as f:
            while True:
                g = chess.pgn.read_game(f)
                if g is None:
                    break
                b = g.board()
                ply = 0
                gfens: list[str] = []
                for mv in g.mainline_moves():
                    b.push(mv)
                    ply += 1
                    if ply < 10 or b.is_check() or b.is_game_over():
                        continue
                    if ply % stride != 0:
                        continue
                    epd = b.epd()
                    if epd in seen:
                        continue
                    seen.add(epd)
                    gfens.append(b.fen())
                if gfens:
                    games.append(gfens)
                    total += len(gfens)
        print(f"  {path}: +{total - n_before:,} roots", flush=True)
    rng = random.Random(20261209)
    rng.shuffle(games)
    fens: list[str] = []
    for gfens in games:
        fens.extend(gfens)
        if len(fens) >= limit * 3:
            break
    return fens[: limit * 3]


def filter_quiet_roots(fens: list[str], max_keep: int, engine_bin: str) -> list[str]:
    boards = [chess.Board(f) for f in fens]
    with tempfile.TemporaryDirectory() as td:
        in_p, m_p = os.path.join(td, "in.bin"), os.path.join(td, "mask.bin")
        write_records(in_p, boards)
        subprocess.run([engine_bin, "filterquiet", in_p, m_p], check=True, capture_output=True)
        mask = np.fromfile(m_p, dtype=np.uint8)
    keep = np.flatnonzero(mask == 2)
    print(f"Rust filterquiet kept {len(keep):,} / {len(fens):,} strictly quiescent roots", flush=True)
    return [fens[i] for i in keep[:max_keep]]


def score_white(sc: chess.engine.Score) -> float:
    if sc.is_mate():
        return 1500.0 if sc.mate() > 0 else -1500.0
    return float(sc.score())


def work_chunk(chunk: list[tuple[int, str]], sf_bin: str) -> list[tuple[int, str, list[tuple[str, float]]]]:
    """root_fen -> [(child_fen, sf_white_score_of_child), ...] for the top-K quiet moves."""
    eng = chess.engine.SimpleEngine.popen_uci(sf_bin)
    eng.configure({"Threads": 1, "Hash": 16})
    out = []
    try:
        for ri, fen in chunk:
            b = chess.Board(fen)
            try:
                infos = eng.analyse(b, chess.engine.Limit(depth=ROOT_PV_DEPTH), multipv=MPPV)
            except Exception:
                continue
            if isinstance(infos, dict):
                infos = [infos]
            quiet: list[chess.Move] = []
            for info in infos:
                pv = info.get("pv")
                if not pv:
                    continue
                mv = pv[0]
                if b.is_capture(mv) or mv.promotion is not None:
                    continue
                if mv not in quiet:
                    quiet.append(mv)
                if len(quiet) == TOP_K:
                    break
            if len(quiet) < TOP_K:
                continue
            kids = []
            for mv in quiet:
                b.push(mv)
                try:
                    info = eng.analyse(b, chess.engine.Limit(depth=CHILD_DEPTH))
                    kids.append((b.fen(), score_white(info["score"].white())))
                except Exception:
                    kids = []
                finally:
                    b.pop()
                if not kids:
                    break
            if len(kids) == TOP_K:
                out.append((ri, fen, kids))
    finally:
        eng.quit()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", type=int, default=50000)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--pilot", type=int, default=0, help="only process this many roots (throughput probe)")
    ap.add_argument("--stockfish", required=True, help="Stockfish binary used to label root and child positions")
    ap.add_argument("--julia-bin", default=DEFAULT_JULIA_BIN, help="Julia binary providing the filterquiet/dumpfeats CLIs")
    ap.add_argument("--out", default=DEFAULT_OUT_NPZ, help="output .npz path")
    ap.add_argument(
        "--pgn",
        action="append",
        default=None,
        metavar="PATH[:STRIDE]",
        help="root PGN to sample from, repeatable; replaces the tracked results/*.pgn defaults",
    )
    args = ap.parse_args()

    if args.pgn:
        root_pgns: list[tuple[str, int]] = []
        for spec in args.pgn:
            path, _, stride = spec.rpartition(":")
            if not path or not stride.isdigit():
                path, stride = spec, "3"
            root_pgns.append((path, int(stride)))
    else:
        root_pgns = DEFAULT_ROOT_PGNS

    t0 = time.perf_counter()
    if os.path.exists(args.out) and not args.pilot:
        print(f"{args.out} already exists; delete it to rebuild.", flush=True)
        return 0

    print("Extracting root positions from Julia's own games...", flush=True)
    raw = extract_root_fens(args.roots, root_pgns)
    print(f"Collected {len(raw):,} candidate roots", flush=True)
    roots = filter_quiet_roots(raw, args.roots if not args.pilot else args.pilot, args.julia_bin)
    print(f"Using {len(roots):,} quiescent roots", flush=True)

    indexed_roots = list(enumerate(roots))
    n_workers = args.workers
    chunks = [indexed_roots[i::n_workers] for i in range(n_workers)]
    print(f"Stockfish 19: root MultiPV={MPPV}@d{ROOT_PV_DEPTH}, children d{CHILD_DEPTH}, {n_workers} workers...", flush=True)

    results: list[tuple[int, str, list[tuple[str, float]]]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(work_chunk, ch, args.stockfish) for ch in chunks]
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            results.extend(fut.result())
            done += 1
            el = time.perf_counter() - t0
            print(f"  worker {done}/{n_workers} done | roots so far {len(results):,} | {el:.0f}s", flush=True)

    results.sort(key=lambda t: t[0])
    print(f"Labeled {len(results):,} roots ({len(results) * TOP_K:,} children) in {time.perf_counter()-t0:.0f}s", flush=True)
    if args.pilot:
        return 0

    child_boards: list[chess.Board] = []
    root_id: list[int] = []
    root_stm: list[int] = []
    rank: list[int] = []
    cp_white: list[float] = []
    for gi, (_, rfen, kids) in enumerate(results):
        rb = chess.Board(rfen)
        rst = 1 if rb.turn == chess.WHITE else 0
        for k, (cfen, sc) in enumerate(kids):
            child_boards.append(chess.Board(cfen))
            root_id.append(gi)
            root_stm.append(rst)
            rank.append(k)
            cp_white.append(sc)

    m = len(child_boards)
    print(f"Extracting bit-exact 72 features for {m:,} children via Rust dumpfeats...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        in_p, out_p = os.path.join(td, "in.bin"), os.path.join(td, "out.f32")
        write_records(in_p, child_boards)
        subprocess.run([args.julia_bin, "dumpfeats", in_p, out_p], check=True, capture_output=True)
        x_dense = np.fromfile(out_p, dtype="<f4").reshape(m, 72)

    stm = np.array([1 if b.turn == chess.WHITE else 0 for b in child_boards], dtype=np.int64)
    phase = np.array([board_to_record(b)[2] for b in child_boards], dtype=np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(
        args.out,
        x_dense=x_dense,
        stm=stm,
        phase=phase,
        cp_white=np.array(cp_white, dtype=np.float32),
        root_id=np.array(root_id, dtype=np.int64),
        root_stm=np.array(root_stm, dtype=np.int64),
        rank=np.array(rank, dtype=np.int64),
    )
    print(f"Saved {args.out}: {len(results):,} roots / {m:,} children in {time.perf_counter()-t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
