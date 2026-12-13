"""Independent checker for Julia mate and non-loss certificates."""

import argparse
import json
from pathlib import Path
import subprocess

import chess

ROOT = Path(__file__).parent
if not __debug__:
    raise SystemExit("Certificate verification requires Python assertions; remove -O.")


def validate_wall(board, us):
    # Compute a conservative union of attacks by each enemy piece on a
    # pawn-only board, independently of Julia's bitboard implementation.
    assert not board.castling_rights and board.ep_square is None
    fixed = chess.Board.empty()
    for sq in chess.scan_forward(board.pawns):
        fixed.set_piece_at(sq, board.piece_at(sq))
    fixed.turn = not us
    own = board.pieces_mask(chess.PAWN, us)
    assert not list(fixed.generate_pseudo_legal_moves())
    danger = 0
    for sq in chess.scan_forward(board.occupied_co[not us]):
        pc = board.piece_at(sq)
        if pc.piece_type == chess.PAWN:
            attacks = fixed.attacks_mask(sq)
            assert not attacks & board.occupied_co[us]
            danger |= attacks
            continue
        frontier = [sq]
        visited = set()
        while frontier:
            pos = frontier.pop()
            if pos in visited:
                continue
            visited.add(pos)
            fixed.set_piece_at(pos, pc)
            attacked = fixed.attacks_mask(pos)
            danger |= attacked | chess.BB_SQUARES[pos]
            fixed.remove_piece_at(pos)
            for target in chess.scan_forward(attacked):
                if pc.piece_type == chess.KING and fixed.is_attacked_by(us, target):
                    continue
                assert not chess.BB_SQUARES[target] & own
                if not fixed.piece_at(target):
                    frontier.append(target)
    k = board.king(us)
    assert not danger & chess.BB_SQUARES[k]
    assert chess.BB_KING_ATTACKS[k] & ~(danger | board.occupied)


def verify(fen, moves, transcript):
    board = chess.Board(fen)
    assert board.is_valid() and 0 <= moves <= 20
    us = board.turn
    prefix = "info string leaf " if moves else "info string proof "
    tree = {}
    leaves = 0
    for line in transcript.splitlines():
        if not line.startswith(prefix):
            continue
        tokens = line[len(prefix) :].split()
        end = "mate" if moves else tokens.pop()
        assert 1 <= len(tokens) <= (2 * moves - 1 if moves else 13)
        node = tree
        for token in tokens:
            assert "end" not in node
            node = node.setdefault(token, {})
        assert not node, "Duplicate or truncated branch"
        node["end"] = end
        leaves += 1
    assert leaves, "No proof in transcript"

    def walk(node, path):
        if "end" in node:
            reason = node["end"]
            if moves:
                assert board.turn != us and board.is_checkmate(), board.fen()
            elif reason == "wall":
                assert board.turn != us
                validate_wall(board, us)
            elif reason == "cycle":
                assert board.epd() in path
            else:
                assert (
                    reason == "terminal"
                    and board.turn != us
                    and not any(board.legal_moves)
                )
            return len(path)
        assert not board.is_game_over(claim_draw=bool(moves and board.turn != us))
        if board.turn == us:
            assert len(node) == 1, "Expected a single strategy move"
        else:
            assert set(node) == {m.uci() for m in board.legal_moves}, board.fen()
        next_path = path + [board.epd()]
        longest = 0
        for token, child in node.items():
            move = board.parse_uci(token)
            assert move in board.legal_moves
            board.push(move)
            longest = max(longest, walk(child, next_path))
            board.pop()
        return longest

    return {"move": next(iter(tree)), "leaves": leaves, "plies": walk(tree, [])}


def run(engine, fen, command):
    return subprocess.run(
        [engine],
        input=f"position fen {fen}\n{command}\nquit\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    ).stdout


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", help="Regenerate instead of reading saved proofs")
    parser.add_argument("--case", help="Check one named example")
    parser.add_argument("--fen", help="Check an arbitrary root with --moves and --file")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--moves", type=int, help="Attacker moves; 0 means a hold")
    args = parser.parse_args()
    if args.fen or args.file or args.moves is not None:
        if (
            not args.fen
            or not args.file
            or args.moves is None
            or args.case
            or args.engine
        ):
            parser.error(
                "Use --fen, --file and --moves together, without --case or --engine"
            )
        print(verify(args.fen, args.moves, args.file.read_text()))
    else:
        cases = json.loads((ROOT / "cases.json").read_text())
        if args.case and args.case not in cases:
            parser.error("Unknown case")
        for name in [args.case] if args.case else cases:
            case = cases[name]
            text = (
                run(args.engine, case["fen"], case["command"])
                if args.engine
                else (ROOT / f"{name}.txt").read_text()
            )
            print(name, verify(case["fen"], case["moves"], text), flush=True)
