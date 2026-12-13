#!/usr/bin/env python3
"""
Evaluate Julia 1.0 on DeepMind's 10,000-puzzle Lichess benchmark.
Follows DeepMind's exact protocol:
  - Apply Moves[0] to the FEN, then Julia plays Moves[1], Moves[3], ...
  - Opponent replies with Moves[2], Moves[4], ...
  - Puzzle counts as solved if Julia reproduces the exact solution sequence,
    OR plays any legal move that delivers immediate checkmate.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import time
import chess
import chess.engine

BUCKETS = [
    (400, 799, "400-799"),
    (800, 1199, "800-1199"),
    (1200, 1599, "1200-1599"),
    (1600, 1999, "1600-1999"),
    (2000, 2399, "2000-2399"),
    (2400, 2799, "2400-2799"),
    (2800, 4000, "2800+"),
]


def eval_chunk(args: tuple[str, list[tuple[int, str, list[str]]], int, int]) -> tuple[str, list[tuple[int, bool]]]:
    engine_bin, items, depth, movetime_ms = args
    eng = chess.engine.SimpleEngine.popen_uci(engine_bin)
    eng.configure({"Threads": 1, "Hash": 16})
    lim = chess.engine.Limit(depth=depth) if depth > 0 else chess.engine.Limit(time=movetime_ms / 1000.0)
    out: list[tuple[int, bool]] = []
    try:
        for rating, fen, moves in items:
            b = chess.Board(fen)
            # In DeepMind's Lichess puzzle CSV, moves[0] is the setup/blunder move;
            # the solver plays moves[1], moves[3], moves[5], ...
            b.push(chess.Move.from_uci(moves[0]))
            solved = True
            for i in range(1, len(moves), 2):
                expected = moves[i]
                res = eng.play(b, lim)
                got = res.move.uci() if res.move else ""
                if got != expected:
                    # DeepMind rule: any checkmating move also counts as correct
                    if res.move and res.move in b.legal_moves:
                        b.push(res.move)
                        if b.is_checkmate():
                            break
                        b.pop()
                    solved = False
                    break
                b.push(chess.Move.from_uci(expected))
                if i + 1 < len(moves):
                    b.push(chess.Move.from_uci(moves[i + 1]))
            out.append((rating, solved))
        return eng.id["name"], out
    finally:
        eng.quit()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--puzzles", default="puzzles.csv")
    ap.add_argument("--engine", default="engine/target/release/julia")
    ap.add_argument("--depth", type=int, default=12, help="Fixed search depth (0 to use movetime)")
    ap.add_argument("--movetime", type=int, default=0, help="Movetime in ms when depth==0")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--out", default="results/puzzle_results.json")
    args = ap.parse_args()

    items: list[tuple[int, str, list[str]]] = []
    with open(args.puzzles, "r", newline="") as f:
        r = csv.DictReader(f)
        for row in r:
            items.append((int(row["Rating"]), row["FEN"], row["Moves"].strip().split()))
            if len(items) >= args.limit:
                break

    t0 = time.perf_counter()
    chunks = [items[i :: args.workers] for i in range(args.workers)]
    mode_str = f"depth={args.depth}" if args.depth > 0 else f"movetime={args.movetime}ms"
    print(f"Evaluating Julia on {len(items):,} DeepMind Lichess puzzles ({mode_str}, {args.workers} workers)...", flush=True)

    all_res: list[tuple[int, bool]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(eval_chunk, (args.engine, ch, args.depth, args.movetime)) for ch in chunks]
        for fut in futs:
            engine_name, results = fut.result()
            all_res.extend(results)

    elapsed = time.perf_counter() - t0
    tot = len(all_res)
    ok = sum(1 for _, s in all_res if s)
    by_bucket = {}
    for lo, hi, label in BUCKETS:
        sub = [s for rt, s in all_res if lo <= rt <= hi]
        if sub:
            by_bucket[label] = {
                "solved": sum(sub),
                "total": len(sub),
                "pct": round(100.0 * sum(sub) / len(sub), 2),
            }

    summary = {
        "benchmark": "DeepMind 10,000 Lichess Puzzles (exact-sequence match, any mate counts)",
        "engine": engine_name,
        "search_setting": mode_str,
        "threads": 1,
        "total_puzzles": tot,
        "solved": ok,
        "accuracy_pct": round(100.0 * ok / tot, 2),
        "elapsed_sec": round(elapsed, 1),
        "by_rating": by_bucket,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSolved: {ok:,} / {tot:,} ({summary['accuracy_pct']:.2f}%) in {elapsed:.1f}s")
    for label, d in by_bucket.items():
        print(f"  {label:10s}: {d['solved']:4d}/{d['total']:4d} ({d['pct']:5.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
