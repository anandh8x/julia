#!/usr/bin/env python3
"""Shared fractal synthesis, board mapping, and feature normalization utilities for Julia 1.0."""
from __future__ import annotations

import math
import chess
import numpy as np

GOLDEN_ANGLE = math.pi * (3.0 - math.sqrt(5.0))
BAILOUT_R = 256.0

PIECE_MAP = [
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

INV_PIECE_MAP = {v: k for k, v in enumerate(PIECE_MAP)}

# Exact match to FEAT_OFFSET & FEAT_SCALE in engine/src/eval.rs
FEAT_OFFSET = np.array([
    0.0, 8.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 1.0,
    0.5, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0,
    1.5, 1.5, 0.0, 0.5,
    2.0, 2.0, 0.0, 0.0,
    0.3, 0.3, 0.5, 0.5, 0.0,
    0.0, 0.0, 0.0, 0.0,
    25.0, 25.0,
    4.0, 4.0,
    0.0, 0.0, 0.0, 0.0, 0.5, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0,
], dtype=np.float32)

FEAT_SCALE = np.array([
    2.0, 4.0, 1.0, 1.5, 1.0, 1.5, 1.0, 1.5, 1.0, 1.0,
    0.3, 0.5,
    1.0, 1.5, 1.0, 1.0,
    1.5, 1.5, 1.0, 4.0,
    1.0, 1.0, 0.5,
    1.0, 1.0, 1.5, 1.5,
    3.0, 3.0, 1.5, 1.5,
    0.3, 0.3, 0.35, 0.35, 1.5,
    4.0, 6.0, 8.0, 12.0,
    12.0, 12.0,
    5.0, 5.0,
    1.0, 3.0, 1.5, 1.5, 1.5, 1.0,
    1.5, 1.5, 1.0, 0.5,
    0.8, 1.5, 1.0, 0.5,
    0.5, 0.5, 0.5, 1.5,
    0.5, 0.3,
    2.0, 1.0, 4.0, 1.5,
    0.5, 2.0, 1.5, 0.5,
], dtype=np.float32)


def escape_field_points(C: np.ndarray, max_iter: int = 70, bailout_r: float = BAILOUT_R) -> np.ndarray:
    shape = C.shape
    c_flat = C.ravel().astype(np.complex128)
    z = np.zeros_like(c_flat)
    n_esc = np.full(c_flat.shape, -1, dtype=np.int32)
    esc_abs = np.zeros(c_flat.shape, dtype=np.float64)
    active = np.ones(c_flat.shape, dtype=bool)
    r2 = bailout_r * bailout_r

    for it in range(1, max_iter + 1):
        if not np.any(active):
            break
        act_idx = np.flatnonzero(active)
        z_act = z[act_idx]
        z_new = z_act * z_act + c_flat[act_idx]
        abs2 = z_new.real * z_new.real + z_new.imag * z_new.imag
        esc = abs2 > r2
        if np.any(esc):
            esc_idx = act_idx[esc]
            n_esc[esc_idx] = it
            esc_abs[esc_idx] = np.sqrt(abs2[esc])
            active[esc_idx] = False
        keep_idx = act_idx[~esc]
        z[keep_idx] = z_new[~esc]

    bounded = n_esc < 0
    smooth_nu = np.ones(c_flat.shape, dtype=np.float64)
    esc_mask = ~bounded
    if np.any(esc_mask):
        log2_abs = np.log2(np.maximum(esc_abs[esc_mask], 2.0))
        nu = n_esc[esc_mask].astype(np.float64) + 1.0 - np.log2(np.maximum(log2_abs, 1.0 + 1e-12))
        smooth_nu[esc_mask] = np.clip(nu / float(max_iter), 0.0, 1.0 - 1e-6)
    return smooth_nu.reshape(shape)


def synthesize_fractal_weights(
    cx: float,
    cy: float,
    log10_z: float,
    d_in: int,
    h_out: int,
    aperture: str = "harmonic_tripod",
    max_iter: int = 70,
    gamma: float = 2.0,
    eff_fan_in: float = 32.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Procedurally synthesize (d_in, h_out) W and (h_out,) b from a 24-byte Mandelbrot boundary seed."""
    _ = aperture
    M = (d_in + 1) * h_out
    scale = 10.0 ** (-log10_z)
    taus = np.array([0.60, 1.00, 1.60], dtype=np.float64)
    k = np.arange(M, dtype=np.int64)
    t = k % 3
    j_k = (k // 3).astype(np.float64)
    M_tier = float(max(1, math.ceil(M / 3.0)))
    r = (scale / taus[t]) * np.sqrt((j_k + 0.5) / M_tier)
    theta = j_k * GOLDEN_ANGLE + t * (2.0 * math.pi / 3.0)
    C = (cx + r * np.cos(theta)) + 1j * (cy + r * np.sin(theta))

    nu = escape_field_points(C, max_iter=max_iter)
    u_norm = (nu - float(np.mean(nu))) / (float(np.std(nu)) + 1e-8)

    W = u_norm[: d_in * h_out].reshape(d_in, h_out, order="C") * (gamma / math.sqrt(eff_fan_in))
    b = u_norm[d_in * h_out : M] * 0.25
    return W.astype(np.float32), b.astype(np.float32)
