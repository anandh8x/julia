"""Compare cold UCI searches. A mate score is not itself a certificate."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import chess
import chess.engine


def trial(binary, mode, fen, seconds):
    board = chess.Board(fen)
    with chess.engine.SimpleEngine.popen_uci(str(binary.resolve())) as engine:
        settings = {"Threads": 1, "Hash": 64}
        if mode == "sf19":
            settings.update({"UCI_LimitStrength": False, "Skill Level": 20})
        elif mode == "study":
            settings["StudyMode"] = True
        elif "StudyMode" in engine.options:
            settings["StudyMode"] = False
        engine.configure(settings)
        engine.ping()
        start = time.monotonic()
        result = engine.play(
            board, chess.engine.Limit(time=seconds), info=chess.engine.INFO_ALL
        )
        elapsed = time.monotonic() - start
        info = result.info
        assert result.move in board.legal_moves
        return dict(
            mode=mode,
            engine=engine.id["name"],
            settings=settings,
            sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
            fen=fen,
            seconds=seconds,
            elapsed=round(elapsed, 3),
            move=board.san(result.move),
            white=str(info["score"].white()),
            nodes=info["nodes"],
            pv=board.variation_san(info["pv"]),
            message=info.get("string"),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("julia", type=Path)
    parser.add_argument("stockfish", type=Path)
    parser.add_argument(
        "--baseline", type=Path, help="Defaults to the same build with StudyMode off"
    )
    parser.add_argument(
        "--long", action="store_true", help="Also search 60 seconds with Stockfish"
    )
    args = parser.parse_args()
    fen = json.loads(Path(__file__).with_name("cases.json").read_text())["h8"]["fen"]
    runs = [
        (args.julia, "study"),
        (args.stockfish, "sf19"),
        (args.baseline or args.julia, "base"),
    ]
    for i in range(3):
        for binary, mode in runs[i:] + runs[:i]:
            print(
                json.dumps(dict(trial=i + 1, **trial(binary, mode, fen, 5))), flush=True
            )
    if args.long:
        print(json.dumps(trial(args.stockfish, "sf19", fen, 60)))
