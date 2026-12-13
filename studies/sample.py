"""Reproduce the 100-position screen from a local fishmates_v1.epd.gz."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import random

from verify import run, verify


def sample(stream):
    rng = random.Random(112512)
    seen = Counter()
    groups = defaultdict(list)
    for line in stream:
        position, _, info = line.partition(" bm #")
        bound = info.partition(";")[0]
        if bound not in {"3", "4", "5", "6", "7"}:
            continue
        moves = int(bound)
        seen[moves] += 1
        slot = rng.randrange(seen[moves])
        group = groups[moves]
        fen = position + " 0 1"
        if len(group) < 20:
            group.append(fen)
        elif slot < 20:
            group[slot] = fen
    assert len({fen for group in groups.values() for fen in group}) == 100
    return groups


def screen(engine, groups):
    for moves, group in sorted(groups.items()):
        results = Counter()
        for fen in group:
            # Never pass the source's solution moves to the solver.
            transcript = run(engine, fen, f"forcing {moves} tree")
            if transcript.startswith("info string forcing unknown nodes "):
                status = "unknown"
            else:
                verify(fen, moves, transcript)
                status = "verified"
            results[status] += 1
            print(moves, fen, status)
        digest = hashlib.sha256("\n".join(group).encode()).hexdigest()
        print(
            f"#{moves}: {results['verified']}/{len(group)} verified; sample sha256 {digest}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine")
    parser.add_argument("source")
    args = parser.parse_args()
    with gzip.open(args.source, "rt") as stream:
        screen(args.engine, sample(stream))
