"""Calibrate the 512-byte Julia Q4 model against a 984-byte Julia evaluator."""
import argparse
import hashlib
import struct
from pathlib import Path

import chess.pgn
import numpy as np

from fetch_dataset import encode_board, extract_dense_features
from train_julia import eval_exact_984b, quantized_inputs, readout_inputs

LEVELS = np.arange(-8, 8) * 15
MODE = "pz_r1_r2"


def replay_calibration(engine):
    """Recover the exact filtered rows in calibration order without Stockfish or an NPZ."""
    manifest = Path(__file__).with_name("q4_calibration.txt")
    selection = {}
    for line in manifest.read_text().splitlines():
        name, number, mask = line.split()
        selection[name, int(number)] = int(mask, 16)
    rows = {}
    for name in sorted({key[0] for key in selection}):
        with (manifest.parent.parent / "results" / name).open(encoding="utf-8") as f:
            number = 0
            while (game := chess.pgn.read_game(f)) is not None:
                number += 1
                key = name, number
                if key not in selection:
                    continue
                if game.errors:
                    raise ValueError(f"Invalid calibration game: {key}")
                board = game.board()
                rows[key] = []
                for ply, move in enumerate(game.mainline_moves(), 1):
                    board.push(move)
                    if ply % 2 == 0 and selection[key] & (1 << (ply // 2 - 1)):
                        rows[key].append(encode_board(board))
    records = [row for key in selection for row in rows[key]]
    if len(records) != 23138:
        raise ValueError("Incomplete Q4 calibration set")
    feats, stm, phase = map(np.array, zip(*records))
    return extract_dense_features(engine, feats, stm), stm, phase


def nearest(values):
    return LEVELS[np.argmin(np.abs(np.asarray(values)[..., None] - LEVELS), axis=-1)]


def pack(weights):
    # Two signed nibbles, first weight in the low half of each byte.
    codes = (weights.ravel() // 15) & 15
    return (codes[::2] | (codes[1::2] << 4)).astype("u1").tobytes()


def fit_bottleneck(source, x):
    # Include the full-precision bias in the same least-squares problem as U.
    design = np.column_stack([quantized_inputs(x), np.full(len(x), 128.0)])
    gram = design.T @ design / len(x)
    original_scale = struct.unpack_from("<e", source, 40)[0]
    u = np.frombuffer(source[50:586], "i1").reshape(8, 67)
    bias = np.frombuffer(source[586:594], "i1")
    original = np.column_stack([u, bias]).astype(float) * original_scale
    best_error = np.inf
    for factor in np.linspace(0.65, 1.3, 34):
        scale = float(np.float16(original_scale * factor))
        target = original / scale
        code = nearest(target)
        code[:, -1] = np.clip(np.rint(target[:, -1]), -127, 127)
        for _ in range(5):
            for j in range(68):
                if gram[j, j] == 0:
                    continue
                ideal = code[:, j] - (code - target) @ gram[:, j] / gram[j, j]
                code[:, j] = np.clip(np.rint(ideal), -127, 127) if j == 67 else nearest(ideal)
        delta = code * scale - original
        error = ((delta @ gram) * delta).sum()
        if error < best_error:
            best_error = error
            best = scale, code[:, :-1].copy(), code[:, -1].astype("i1").tobytes()
    return best


def fit_readout(source, expanded, x, stm, phase):
    # Refit both tapered heads jointly to compensate for the new bottleneck.
    q, h, p = readout_inputs(expanded, x, phase, MODE)
    p = p[:, None]
    design = np.column_stack([h * p / 127, h * (1 - p) / 127, q * p / 32, q * (1 - p) / 32])
    target = eval_exact_984b(source, x, stm, phase, MODE)
    baseline = eval_exact_984b(expanded, x, stm, phase, MODE)
    residual = (target - baseline) * np.where(stm == 1, 1.0, -1.0)
    gram = design.T @ design / len(x)
    rhs = design.T @ residual / len(x)
    scales = np.repeat(np.frombuffer(source[42:50], "<f2").astype(float), [128, 128, 67, 67])
    code = nearest(np.frombuffer(source[594:], "i1").astype(float))
    rng = np.random.default_rng(42)
    for _ in range(24):
        for j in rng.permutation(len(code)):
            if gram[j, j] == 0:
                continue
            ideal = code[j] + (rhs[j] - gram[j] @ (code * scales)) / (gram[j, j] * scales[j])
            code[j] = nearest(ideal)
        for a, b in [(0, 128), (128, 256), (256, 323), (323, 390)]:
            c, g = code[a:b], gram[a:b]
            denom = c @ g[:, a:b] @ c
            if denom > 0:
                correction = c @ (rhs[a:b] - g @ (code * scales)) / denom
                scales[a:b] = np.float16(scales[a] + correction)
        if not np.isfinite(scales).all() or (scales <= 0).any():
            raise ValueError("Invalid scale; use a more diverse calibration set")
    return scales[[0, 128, 256, 323]].astype("<f2").tobytes(), code


def compress(source, x, stm, phase):
    if len(source) != 984 or x.shape != (len(stm), 72) or phase.shape != stm.shape or not len(x):
        raise ValueError("Expected a 984-byte model and aligned, nonempty calibration arrays")
    if not np.isfinite(x).all() or not np.isin(stm, [0, 1]).all() or not np.isin(phase, np.arange(25)).all():
        raise ValueError("Invalid calibration features, side or phase")
    scale, u, bias = fit_bottleneck(source, x)
    # Fit on the seed as decoded at startup, not the original f64 triple.
    yz = struct.pack("<ff", *struct.unpack_from("<dd", source, 8))
    seed = b"\0" + source[1:8] + struct.pack("<dd", *struct.unpack("<ff", yz))
    header = source[24:40] + struct.pack("<e", scale)
    expanded = seed + header + source[42:50] + u.astype("i1").tobytes() + bias + bytes(390)
    scales, readout = fit_readout(source, expanded, x, stm, phase)
    packed = source[1:8] + yz + header + scales + pack(u) + bias + pack(readout)
    assert len(packed) == 512
    return packed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, help="Override bundled PGNs with an NPZ containing x_dense, stm, phase")
    parser.add_argument("--engine", default="engine/target/release/julia", help="Rust dumpfeats executable")
    parser.add_argument("--model", type=Path, default=Path("engine/assets/julia_984b.jnet"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.calibration:
        with np.load(args.calibration) as data:
            arrays = data["x_dense"], data["stm"], data["phase"]
    else:
        arrays = replay_calibration(args.engine)
    blob = compress(args.model.read_bytes(), *arrays)
    with args.out.open("xb") as output:
        output.write(blob)
    print(f"{hashlib.sha256(blob).hexdigest()}  {args.out}")
