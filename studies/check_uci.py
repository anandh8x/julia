"""Check UCI integration against an unmodified v1.1.0 build of the same model."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import chess
import chess.engine

from verify import ROOT


def fixed(engine, board):
    info = engine.analyse(board, chess.engine.Limit(nodes=20000), game=object())
    assert info["nodes"] == 20000 or info["score"].relative.is_mate()
    board.variation_san(info["pv"])
    return info["pv"], info["score"], info["nodes"]


def check(candidate, baseline):
    cases = json.loads((ROOT / "cases.json").read_text())
    boards = [chess.Board(case["fen"]) for case in cases.values()]
    boards += [
        chess.Board(r["fen"])
        for r in json.loads(
            (ROOT.parent / "engine/assets/parity_cases.json").read_text()
        )
    ]
    with ExitStack() as stack:
        julia, stable = [
            stack.enter_context(
                chess.engine.SimpleEngine.popen_uci(str(path.resolve()))
            )
            for path in (candidate, baseline)
        ]
        assert julia.options["StudyMode"].default is False
        for b in boards:
            assert fixed(julia, b) == fixed(stable, b)
        print(f"{len(boards)} default fixed-node searches matched the baseline")
        julia.configure({"StudyMode": True})
        board = chess.Board(cases["h8"]["fen"])
        assert fixed(julia, board) == fixed(stable, board)
        game = object()
        info = julia.analyse(board, chess.engine.Limit(mate=15), game=game)
        assert info["score"].relative.mate() == 15 and info["lowerbound"]
        assert info["pv"][0].uci() == "g4f6"
        branch = next(
            line.split()[3:]
            for line in (ROOT / "h8.txt").read_text().splitlines()
            if "c2c1n" in line and "e2e1n" in line
        )
        for ply, token in enumerate(branch):
            if not ply % 2:
                result = julia.analyse(board, chess.engine.Limit(time=0.05), game=game)
                assert result["nodes"] == 0 and result["pv"][0].uci() == token
            board.push_uci(token)
        assert board.is_checkmate()
        fallback = julia.play(
            chess.Board(), chess.engine.Limit(time=0.15), game=object()
        )
        assert fallback.move in chess.Board().legal_moves
        clock = chess.engine.Limit(white_clock=2, black_clock=2)
        assert julia.play(chess.Board(), clock).move in chess.Board().legal_moves
        print(
            "Study mode: fixed nodes, mate bound, continuation, fallback and game clock passed"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    check(args.candidate, args.baseline)
