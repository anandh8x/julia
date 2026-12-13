"""Replay published Q4 matches and recompute color-paired scores."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import chess.pgn

RESULTS = Path(__file__).resolve().parents[1] / "results" / "512b"


def replay(paths, opponent, clock):
    pairs = defaultdict(dict)
    forfeits = set()
    counts = Counter()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            while (game := chess.pgn.read_game(stream)) is not None:
                h = game.headers
                assert not game.errors and {h["White"], h["Black"]} == {"Julia512", opponent}
                assert h["TimeControl"] == clock
                b = game.board()
                key = b.epd()
                assert h["White"] not in pairs[key], (path, h["Round"])
                for move in game.mainline_moves():
                    assert move in b.legal_moves, (path, h["Round"], move)
                    b.push(move)
                assert len(b.move_stack) == int(h["PlyCount"])
                if h["Termination"] == "time forfeit":
                    assert h["Result"] != "1/2-1/2"
                    forfeits.add(key)
                    counts["timeouts"] += 1
                else:
                    assert h["Termination"] == "normal"
                    if b.is_game_over():
                        assert b.result() == h["Result"]
                points = {"1-0": 1, "1/2-1/2": 0.5, "0-1": 0}[h["Result"]]
                score = points if h["White"] == "Julia512" else 1 - points
                pairs[key][h["White"]] = score
                counts[score] += 1
    assert all(len(p) == 2 for p in pairs.values())
    scores = [sum(p.values()) / 2 for p in pairs.values()]
    clean = [sum(p.values()) / 2 for key, p in pairs.items() if key not in forfeits]
    print(f"{opponent}: {len(scores)} pairs, Q4 {counts[1]}-{counts[.5]}-{counts[0]}, "
          f"{counts['timeouts']} time forfeits")
    return scores, clean


def main():
    if not __debug__:
        raise SystemExit("Run without -O: verification requires assertions")
    scores, clean = replay(sorted(RESULTS.glob("head-*.pgn")), "Main984", "3+0.03")
    head = json.loads((RESULTS / "head.json").read_text())
    for name, values in [("all", scores), ("normal", clean)]:
        p = sum(values) / len(values)
        assert len(values) * 2 == head[name]["games"] and p == head[name]["score"]
        assert math.isclose(400 * math.log10(p / (1 - p)), head[name]["elo"])
    ladder = json.loads((RESULTS / "ladder.json").read_text())
    anchors = ladder["anchors"]
    measured = []
    for anchor in anchors:
        values, _ = replay([RESULTS / f"sf{anchor}.pgn"], f"SF19-{anchor}", "5+0.05")
        assert len(values) == 100
        measured.append(sum(values) / len(values))
    assert measured == ladder["scores"]
    # Equal game counts at each anchor: match expected and observed total points.
    lo, hi = 0.0, 5000.0
    for _ in range(64):
        mid = (lo + hi) / 2
        if sum(1 / (1 + 10 ** ((a - mid) / 400)) for a in anchors) < sum(measured):
            lo = mid
        else:
            hi = mid
    assert abs(mid - ladder["estimated_anchor_elo"]) < 0.01
    print(f"Q4 vs default: {head['all']['elo']:+.2f} Elo; limited-strength anchor fit: {mid:.2f}")


if __name__ == "__main__":
    main()
