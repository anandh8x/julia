#!/usr/bin/env python3
"""
Oracle Teacher MLP -> 984-Byte (< 1 KB) Julia Neural Evaluator Distillation.
  - K_BOT = 8, K_EFF = 32 (8 AVX-VNNI quads, 4 KB L1d footprint), H_HIDDEN = 128 (4 exact blocks)
  - Zero-byte 4-vector AVX2 expansion: zf[32] = [z(8), p_sym*z(8), z*roll(z,1)(8), z*roll(z,2)(8)]
  - Stage A: Train 500K-param Oracle Teacher MLP on 4.34M uncensored clean positions
  - Stage B: Distill smooth teacher + ground-truth WDL into 984-byte Julia Student with QAT
  - Exports: engine/assets/julia_984b.jnet (984 bytes) & engine/assets/parity_cases.json
"""
from __future__ import annotations

import json
import math
import os
import struct
import sys
import time
import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from julia_common import (
    FEAT_OFFSET as OFFSET_V50,
    FEAT_SCALE as SCALE_V50,
    PIECE_MAP,
    synthesize_fractal_weights,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

D_IN = 72
POS_COLS = np.array([i for i in range(D_IN) if i not in (0, 2, 4, 6, 8)], dtype=np.int64)
D_POS = len(POS_COLS)  # 67
K_BOT = 8
K_EFF = 32  # 8 AVX-VNNI quads!
H_HIDDEN = 128  # 4 clean 32-neuron AVX2 blocks!
SYNTH_GAMMA = 2.0
X_Q_SCALE = 32.0
Z_Q_SCALE = 127.0
CHAMP_SEED = (-1.7498179685836253, 0.00019115592660581105, 2.2900128666707675)


def fast_tanh_t(x: torch.Tensor) -> torch.Tensor:
    xc = torch.clamp(x, -3.0, 3.0)
    x2 = xc * xc
    return xc * (27.0 + x2) / (27.0 + 9.0 * x2)


def fast_tanh_np(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -3.0, 3.0)
    x2 = xc * xc
    return xc * (27.0 + x2) / (27.0 + 9.0 * x2)


def lsq_quant(x: torch.Tensor, scale: torch.Tensor, qmax: int = 127) -> torch.Tensor:
    s = scale.abs().clamp(min=1e-5)
    g = 1.0 / math.sqrt((x.numel() / s.numel()) * qmax)
    s_g = s * g + (s - s * g).detach()
    y = torch.clamp(x / s_g, -qmax, qmax)
    y_q = y + (torch.round(y) - y).detach()
    return y_q * s_g


def f16_round_ste(s: torch.Tensor) -> torch.Tensor:
    s16 = s.to(torch.float16).to(torch.float32)
    return s + (s16 - s).detach()


class OracleTeacherMLP(nn.Module):
    """500K-param Zero-PST Teacher MLP (same 67 positional features + learned material) for smooth distillation."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(D_POS + 2, 384),
            nn.SiLU(),
            nn.Linear(384, 384),
            nn.SiLU(),
            nn.Linear(384, 128),
            nn.SiLU(),
            nn.Linear(128, 2),
        )
        self.mat_mg = nn.Parameter(torch.tensor([95.0, 315.0, 330.0, 505.0, 950.0]))
        self.mat_delta = nn.Parameter(torch.tensor([20.0, -10.0, 0.0, 25.0, 30.0]))

    def clamp_material(self):
        with torch.no_grad():
            lo_mg = torch.tensor([85.0, 285.0, 305.0, 475.0, 900.0], device=self.mat_mg.device)
            hi_mg = torch.tensor([130.0, 360.0, 385.0, 580.0, 1100.0], device=self.mat_mg.device)
            self.mat_mg.clamp_(lo_mg, hi_mg)
            self.mat_delta.clamp_(-60.0, 80.0)

    def forward(self, x_raw10, x_pos_norm, stm, phase):
        p_diffs = x_raw10[:, 0:10:2]
        p = phase / 24.0
        p_sym = (2.0 * p - 1.0).unsqueeze(-1)
        q_sym = torch.where(x_raw10[:, 9] > 0.5, 1.0, -1.0).unsqueeze(-1)
        inp = torch.cat([torch.clamp(x_pos_norm, -4.0, 4.0), p_sym, q_sym], dim=-1)
        out = self.net(inp) * 100.0
        mat_eg = self.mat_mg + self.mat_delta
        base_stm = p * (p_diffs @ self.mat_mg) + (1.0 - p) * (p_diffs @ mat_eg)
        res_stm = p * out[:, 0] + (1.0 - p) * out[:, 1]
        score_stm = base_stm + res_stm
        return torch.where(stm == 1, score_stm, -score_stm)


class JuliaNet984B(nn.Module):
    """984-byte (< 1 KB) K_EFF=32, H_HIDDEN=128 Julia Student."""
    def __init__(self, seed: tuple[float, float, float] = CHAMP_SEED, mode: str = "pz_r1_r2"):
        super().__init__()
        self.seed = seed
        self.mode = mode
        Wf, bf = synthesize_fractal_weights(*seed, K_EFF, H_HIDDEN, aperture="harmonic_tripod", gamma=SYNTH_GAMMA, eff_fan_in=float(K_EFF))
        wf_scale = 127.0 / max(abs(float(Wf.min())), abs(float(Wf.max())))
        Wf_q = np.clip(np.round(Wf.astype(np.float64) * wf_scale), -127, 127) / wf_scale
        bf_q = np.round(bf.astype(np.float64) * wf_scale * Z_Q_SCALE) / (wf_scale * Z_Q_SCALE)
        self.register_buffer("W_f", torch.from_numpy(Wf))
        self.register_buffer("b_f", torch.from_numpy(bf))
        self.register_buffer("W_f_q", torch.from_numpy(Wf_q.astype(np.float32)))
        self.register_buffer("b_f_q", torch.from_numpy(bf_q.astype(np.float32)))

        self.U = nn.Parameter(torch.randn(K_BOT, D_POS) * 0.12)
        self.b_u = nn.Parameter(torch.zeros(K_BOT))
        self.w_out = nn.Parameter(torch.zeros(2, H_HIDDEN))
        self.b_out = nn.Parameter(torch.zeros(2))
        self.w_skip = nn.Parameter(torch.zeros(2, D_POS))
        self.mat_mg = nn.Parameter(torch.tensor([95.0, 315.0, 330.0, 505.0, 950.0]))
        self.mat_delta = nn.Parameter(torch.tensor([20.0, -10.0, 0.0, 25.0, 30.0]))

        self.s_u = nn.Parameter(torch.tensor(0.5 / 127.0))
        self.s_wo = nn.Parameter(torch.full((2, 1), 60.0 / 127.0))
        self.s_sk = nn.Parameter(torch.full((2, 1), 40.0 / 127.0))

    def clamp_material(self):
        with torch.no_grad():
            lo_mg = torch.tensor([85.0, 285.0, 305.0, 475.0, 900.0], device=self.mat_mg.device)
            hi_mg = torch.tensor([130.0, 360.0, 385.0, 580.0, 1100.0], device=self.mat_mg.device)
            self.mat_mg.clamp_(lo_mg, hi_mg)
            self.mat_delta.clamp_(-60.0, 80.0)

    def init_lsq_scales(self):
        with torch.no_grad():
            su_w = torch.quantile(self.U.abs().reshape(-1), 0.998).clamp(min=0.05) / 127.0
            su_b = self.b_u.abs().max().clamp(min=0.05) / (4.0 * 127.0)
            self.s_u.copy_(torch.maximum(su_w, su_b))
            self.s_wo.copy_(torch.quantile(self.w_out.abs(), 0.998, dim=-1, keepdim=True).clamp(min=1.0) / 127.0)
            self.s_sk.copy_(torch.quantile(self.w_skip.abs(), 0.998, dim=-1, keepdim=True).clamp(min=1.0) / 127.0)

    def _expand_z(self, z: torch.Tensor, p_sym: torch.Tensor, q_sym: torch.Tensor) -> torch.Tensor:
        r1 = torch.roll(z, 1, dims=-1)
        r2 = torch.roll(z, 2, dims=-1)
        if self.mode == "pz_r1_r2":
            return torch.cat([z, z * p_sym, z * r1, z * r2], dim=-1)
        elif self.mode == "pz_qz_r1":
            return torch.cat([z, z * p_sym, z * q_sym, z * r1], dim=-1)
        elif self.mode == "pz_r1_qr2":
            return torch.cat([z, z * p_sym, z * r1, (z * r2) * q_sym], dim=-1)
        raise ValueError(self.mode)

    def forward(self, x_raw10, x_pos_norm, stm, phase, qat: bool = False):
        p_diffs = x_raw10[:, 0:10:2]
        p = phase / 24.0
        p_sym = (2.0 * p - 1.0).unsqueeze(-1)
        q_sym = torch.where(x_raw10[:, 9] > 0.5, 1.0, -1.0).unsqueeze(-1)

        if qat:
            xu_q = torch.clamp(torch.round(x_pos_norm * X_Q_SCALE), -127.0, 127.0) / X_Q_SCALE
            xu = x_pos_norm + (xu_q - x_pos_norm).detach()
            su = f16_round_ste(self.s_u.abs().clamp(min=1e-4))
            Uq = lsq_quant(self.U, su, 127)
            buq = lsq_quant(self.b_u, su * 4.0, 127)
            z = fast_tanh_t(F.linear(xu, Uq, buq))
            zq = torch.clamp(torch.round(z * Z_Q_SCALE), -127.0, 127.0) / Z_Q_SCALE
            z = z + (zq - z).detach()
        else:
            xu = torch.clamp(x_pos_norm, -3.96875, 3.96875)
            z = fast_tanh_t(F.linear(xu, self.U, self.b_u))

        zf = self._expand_z(z, p_sym, q_sym)
        if qat:
            zfq = torch.clamp(torch.round(zf * Z_Q_SCALE), -127.0, 127.0) / Z_Q_SCALE
            zf = zf + (zfq - zf).detach()

        if qat:
            h = fast_tanh_t(F.linear(zf, self.W_f_q.T, self.b_f_q))
        else:
            h = fast_tanh_t(F.linear(zf, self.W_f.T, self.b_f))

        if qat:
            hq = torch.clamp(torch.round(h * 127.0), -127.0, 127.0) / 127.0
            h = h + (hq - h).detach()
            swo = f16_round_ste(self.s_wo.abs().clamp(min=1e-3))
            ssk = f16_round_ste(self.s_sk.abs().clamp(min=1e-3))
            woq = lsq_quant(self.w_out, swo, 127)
            boq = self.b_out + (torch.clamp(torch.round(self.b_out), -127.0, 127.0) - self.b_out).detach()
            wsq = lsq_quant(self.w_skip, ssk, 127)
            mat_mg = self.mat_mg + (torch.round(self.mat_mg) - self.mat_mg).detach()
            mat_d = self.mat_delta + (torch.clamp(torch.round(self.mat_delta), -127.0, 127.0) - self.mat_delta).detach()
        else:
            woq, boq, wsq = self.w_out, self.b_out, self.w_skip
            mat_mg, mat_d = self.mat_mg, torch.clamp(self.mat_delta, -127.0, 127.0)

        out_h = F.linear(h, woq, boq)
        out_s = F.linear(xu, wsq)
        mat_eg = mat_mg + mat_d
        base_stm = p * (p_diffs @ mat_mg) + (1.0 - p) * (p_diffs @ mat_eg)
        skip_stm = p * out_s[:, 0] + (1.0 - p) * out_s[:, 1]
        hid_stm = p * out_h[:, 0] + (1.0 - p) * out_h[:, 1]
        score_stm = base_stm + skip_stm + hid_stm
        return torch.where(stm == 1, score_stm, -score_stm)

    def export_blob(self) -> tuple[bytes, dict]:
        with torch.no_grad():
            su_f16 = np.float16(float(self.s_u.abs().clamp(min=1e-4).item()))
            su = float(su_f16)
            swo_f16 = np.array([float(self.s_wo[0].abs().clamp(min=1e-3).item()), float(self.s_wo[1].abs().clamp(min=1e-3).item())], dtype=np.float16)
            ssk_f16 = np.array([float(self.s_sk[0].abs().clamp(min=1e-3).item()), float(self.s_sk[1].abs().clamp(min=1e-3).item())], dtype=np.float16)

            u_i8 = np.clip(np.round(self.U.cpu().numpy() / su), -127, 127).astype(np.int8)
            bu_i8 = np.clip(np.round(self.b_u.cpu().numpy() / (4.0 * su)), -127, 127).astype(np.int8)
            wo_i8 = np.stack([
                np.clip(np.round(self.w_out[0].cpu().numpy() / float(swo_f16[0])), -127, 127).astype(np.int8),
                np.clip(np.round(self.w_out[1].cpu().numpy() / float(swo_f16[1])), -127, 127).astype(np.int8),
            ])
            bo_i8 = np.clip(np.round(self.b_out.cpu().numpy()), -127, 127).astype(np.int8)
            sk_i8 = np.stack([
                np.clip(np.round(self.w_skip[0].cpu().numpy() / float(ssk_f16[0])), -127, 127).astype(np.int8),
                np.clip(np.round(self.w_skip[1].cpu().numpy() / float(ssk_f16[1])), -127, 127).astype(np.int8),
            ])
            mg = np.round(self.mat_mg.cpu().numpy()).astype(np.int32)
            mg_p = int(np.clip(mg[0], 0, 255))
            mg_nb_rq = np.clip(mg[1:], -32767, 32767).astype(np.int16)
            mat_d = np.clip(np.round(self.mat_delta.cpu().numpy()), -127, 127).astype(np.int8)

            blob = bytearray()
            blob.extend(struct.pack("<ddd", *self.seed))                      # 24B
            blob.extend(struct.pack("<B", mg_p))                              # 1B
            blob.extend(mg_nb_rq.astype("<i2").tobytes())                     # 8B
            blob.extend(mat_d.tobytes())                                      # 5B
            blob.extend(bo_i8.tobytes())                                      # 2B
            blob.extend(np.array([su_f16, swo_f16[0], swo_f16[1], ssk_f16[0], ssk_f16[1]], dtype="<f2").tobytes())  # 10B
            blob.extend(u_i8.tobytes())                                       # 536B
            blob.extend(bu_i8.tobytes())                                      # 8B
            blob.extend(wo_i8.tobytes())                                      # 256B
            blob.extend(sk_i8.tobytes())                                      # 134B
            assert len(blob) == 984, f"Expected 984B, got {len(blob)}B"
            return bytes(blob), {
                "mat_mg": [mg_p, *mg_nb_rq.tolist()],
                "mat_eg": (np.array([mg_p, *mg_nb_rq.tolist()]) + mat_d).tolist(),
                "tempo": bo_i8.tolist(),
                "mode": self.mode,
            }


def quantized_inputs(x_raw: np.ndarray) -> np.ndarray:
    x_norm = (x_raw[:, POS_COLS] - OFFSET_V50[POS_COLS]) / SCALE_V50[POS_COLS]
    return np.clip(np.rint(x_norm * X_Q_SCALE), -127.0, 127.0).astype(np.int32)


def readout_inputs(blob: bytes, x_raw: np.ndarray, phase: np.ndarray, mode: str):
    """Return the integer skip and hidden activations and the middlegame fraction."""
    assert len(blob) == 984
    seed = struct.unpack("<ddd", blob[0:24])
    s_u = struct.unpack_from("<e", blob, 40)[0]
    u_i8 = np.frombuffer(blob[50:586], dtype=np.int8).reshape(K_BOT, D_POS).astype(np.int32)
    bu_i8 = np.frombuffer(blob[586:594], dtype=np.int8).astype(np.int32)

    Wf, bf = synthesize_fractal_weights(*seed, K_EFF, H_HIDDEN, aperture="harmonic_tripod", gamma=SYNTH_GAMMA, eff_fan_in=float(K_EFF))
    wf_scale = 127.0 / max(abs(float(Wf.min())), abs(float(Wf.max())))
    Wf_i8 = np.clip(np.round(Wf.astype(np.float64) * wf_scale), -127, 127).astype(np.int32)
    bf_i32 = np.round(bf.astype(np.float64) * wf_scale * Z_Q_SCALE).astype(np.int32)

    xq = quantized_inputs(x_raw)
    z_pre = (xq @ u_i8.T + bu_i8[None, :] * 128).astype(np.float32) * (s_u / X_Q_SCALE)
    zq = np.clip(np.rint(fast_tanh_np(z_pre) * Z_Q_SCALE), -127.0, 127.0).astype(np.float32) / Z_Q_SCALE

    p = phase.astype(np.float32) / 24.0
    p_sym = (2.0 * p - 1.0)[:, None]
    q_sym = np.where(x_raw[:, 9] > 0.5, 1.0, -1.0).astype(np.float32)[:, None]
    r1 = np.roll(zq, 1, axis=1)
    r2 = np.roll(zq, 2, axis=1)
    if mode == "pz_r1_r2":
        zf = np.concatenate([zq, zq * p_sym, zq * r1, zq * r2], axis=1)
    elif mode == "pz_qz_r1":
        zf = np.concatenate([zq, zq * p_sym, zq * q_sym, zq * r1], axis=1)
    elif mode == "pz_r1_qr2":
        zf = np.concatenate([zq, zq * p_sym, zq * r1, (zq * r2) * q_sym], axis=1)

    zf_i8 = np.clip(np.rint(zf * Z_Q_SCALE), -127.0, 127.0).astype(np.int32)
    pre_f32 = (zf_i8 @ Wf_i8 + bf_i32[None, :]).astype(np.float32) / (wf_scale * Z_Q_SCALE)
    hq = np.clip(np.rint(fast_tanh_np(pre_f32) * 127.0), -127.0, 127.0).astype(np.int32)
    return xq, hq, p


def eval_exact_984b(blob: bytes, x_raw: np.ndarray, stm: np.ndarray, phase: np.ndarray, mode: str) -> np.ndarray:
    xq, hq, p = readout_inputs(blob, x_raw, phase, mode)
    mat_mg = np.array([blob[24], *np.frombuffer(blob[25:33], dtype="<i2")], dtype=np.float32)
    mat_eg = mat_mg + np.frombuffer(blob[33:38], dtype=np.int8).astype(np.float32)
    b_out = np.frombuffer(blob[38:40], dtype=np.int8).astype(np.float32)
    s_wo_mg, s_wo_eg, s_sk_mg, s_sk_eg = struct.unpack_from("<4e", blob, 42)
    wo_i8 = np.frombuffer(blob[594:850], dtype=np.int8).reshape(2, H_HIDDEN).astype(np.int32)
    sk_i8 = np.frombuffer(blob[850:984], dtype=np.int8).reshape(2, D_POS).astype(np.int32)

    hid_mg = b_out[0] + (hq @ wo_i8[0]).astype(np.float32) * (s_wo_mg / 127.0)
    hid_eg = b_out[1] + (hq @ wo_i8[1]).astype(np.float32) * (s_wo_eg / 127.0)
    sk_mg = (xq @ sk_i8[0]).astype(np.float32) * (s_sk_mg / X_Q_SCALE)
    sk_eg = (xq @ sk_i8[1]).astype(np.float32) * (s_sk_eg / X_Q_SCALE)
    p_diffs = x_raw[:, 0:10:2]
    mg = p_diffs @ mat_mg + hid_mg + sk_mg
    eg = p_diffs @ mat_eg + hid_eg + sk_eg
    score_stm = p * mg + (1.0 - p) * eg
    return np.where(stm == 1, score_stm, -score_stm)


def main() -> int:
    t0 = time.perf_counter()
    print(f"Loading data/clean_quiescent_all.npz on {DEVICE}...", flush=True)
    z = np.load("data/clean_quiescent_all.npz")
    x_raw_all = z["x_dense"].astype(np.float32)
    stm_all = z["stm"].astype(np.int64)
    ph_all = z["phase"].astype(np.float32)
    cp_all = z["cp"].astype(np.float32)
    src_all = z["src"].astype(np.uint8)
    val_feats = z["val_feats"]

    N_VAL = 100_000
    tr_slice = slice(N_VAL, len(cp_all))
    x_tr_raw = x_raw_all[tr_slice]
    src_tr_np = src_all[tr_slice]
    mat_tr = np.abs(x_tr_raw[:, 0] * 100 + x_tr_raw[:, 2] * 315 + x_tr_raw[:, 4] * 330 + x_tr_raw[:, 6] * 505 + x_tr_raw[:, 8] * 950)
    tr_idx = N_VAL + np.flatnonzero((src_tr_np <= 3) | (mat_tr <= 220.0))
    N_TR = len(tr_idx)

    x_raw10_tr = torch.from_numpy(x_raw_all[tr_idx, :10])
    x_pos_tr_fp16 = torch.empty((N_TR, D_POS), dtype=torch.float16)
    off_p = OFFSET_V50[POS_COLS][None, :]
    scl_p = SCALE_V50[POS_COLS][None, :]
    for i in range(0, N_TR, 500_000):
        j = min(N_TR, i + 500_000)
        x_pos_tr_fp16[i:j] = torch.from_numpy(((x_raw_all[tr_idx[i:j]][:, POS_COLS] - off_p) / scl_p).astype(np.float16))

    stm_tr = torch.from_numpy(stm_all[tr_idx])
    ph_tr = torch.from_numpy(ph_all[tr_idx])
    cp_tr = torch.from_numpy(cp_all[tr_idx])
    src_tr = torch.from_numpy(src_all[tr_idx])
    tp_tr = torch.sigmoid(cp_tr / 400.0)
    w_tr = torch.where(src_tr <= 3, 4.0, 1.0) * torch.where(cp_tr.abs() < 350.0, 1.25, 1.0)

    x_raw10_va = torch.from_numpy(x_raw_all[:N_VAL, :10])
    x_pos_va = torch.from_numpy(((x_raw_all[:N_VAL][:, POS_COLS] - off_p) / scl_p).astype(np.float32))
    stm_va = torch.from_numpy(stm_all[:N_VAL])
    ph_va = torch.from_numpy(ph_all[:N_VAL])
    cp_va = torch.from_numpy(cp_all[:N_VAL])
    eng_va_mask = src_all[:N_VAL] <= 2

    # Stage A: Train 500K-param Zero-PST Oracle Teacher MLP
    print(f"\n=== Stage A: Training 500K-param Zero-PST Oracle Teacher MLP on {N_TR:,} boards ===", flush=True)
    torch.manual_seed(42)
    teacher = OracleTeacherMLP().to(DEVICE)
    t_opt = torch.optim.AdamW([
        {"params": teacher.net.parameters(), "lr": 3e-3},
        {"params": [teacher.mat_mg, teacher.mat_delta], "lr": 0.6},
    ], weight_decay=1e-4)
    t_epochs = 16
    t_sched = torch.optim.lr_scheduler.CosineAnnealingLR(t_opt, T_max=t_epochs, eta_min=1e-4)
    tA = time.perf_counter()
    for ep in range(t_epochs):
        teacher.train()
        perm = torch.randperm(N_TR)
        for i in range(0, N_TR, 16384):
            idx = perm[i : i + 16384]
            xr = x_raw10_tr[idx].to(DEVICE, non_blocking=True)
            xp = x_pos_tr_fp16[idx].to(DEVICE, non_blocking=True).float()
            st = stm_tr[idx].to(DEVICE, non_blocking=True)
            ph = ph_tr[idx].to(DEVICE, non_blocking=True)
            tp = tp_tr[idx].to(DEVICE, non_blocking=True)
            wb = w_tr[idx].to(DEVICE, non_blocking=True)
            pred = teacher(xr, xp, st, ph)
            p_wdl = torch.sigmoid(pred / 400.0)
            loss = (wb * (0.5 * ((p_wdl - tp) ** 2) * 16.0 + 0.5 * F.binary_cross_entropy(p_wdl.clamp(1e-6, 1.0 - 1e-6), tp, reduction="none"))).mean()
            t_opt.zero_grad(set_to_none=True)
            loss.backward()
            t_opt.step()
            teacher.clamp_material()
        t_sched.step()
    teacher.eval()
    with torch.no_grad():
        pvs = []
        for i in range(0, N_VAL, 16384):
            j = min(N_VAL, i + 16384)
            pvs.append(teacher(x_raw10_va[i:j].to(DEVICE), x_pos_va[i:j].to(DEVICE), stm_va[i:j].to(DEVICE), ph_va[i:j].to(DEVICE)).cpu())
        pv = torch.cat(pvs)
        t_wdl = float(torch.sqrt(torch.mean((torch.sigmoid(pv / 400.0) - torch.sigmoid(cp_va / 400.0)) ** 2)).item())
        t_eng = float(torch.sqrt(torch.mean((torch.sigmoid(pv[eng_va_mask] / 400.0) - torch.sigmoid(cp_va[eng_va_mask] / 400.0)) ** 2)).item())
        tp_teacher = torch.empty(N_TR, dtype=torch.float32)
        for i in range(0, N_TR, 32768):
            j = min(N_TR, i + 32768)
            tp_teacher[i:j] = torch.sigmoid(
                teacher(x_raw10_tr[i:j].to(DEVICE), x_pos_tr_fp16[i:j].to(DEVICE).float(), stm_tr[i:j].to(DEVICE), ph_tr[i:j].to(DEVICE)) / 400.0
            ).cpu()
    print(f"Oracle Teacher ready [{time.perf_counter()-tA:.1f}s]: val_WDL={t_wdl:.5f} eng_WDL={t_eng:.5f}", flush=True)
    del teacher
    torch.cuda.empty_cache()

    tp_distill = 0.55 * tp_teacher + 0.45 * tp_tr

    print("\n=== Stage B: Distilling Oracle Teacher -> 984-Byte (K_EFF=32, H=128) Julia Student ===", flush=True)
    best_comb = 999.0
    best_blob, best_meta = None, None
    cp_v = cp_all[:N_VAL]
    wdl_t = 1.0 / (1.0 + np.exp(-cp_v / 400.0))

    for mode in ["pz_r1_r2"]:
        torch.manual_seed(2026)
        model = JuliaNet984B(CHAMP_SEED, mode=mode).to(DEVICE)
        epochs = 44
        qat_start = 20
        opt = torch.optim.AdamW([
            {"params": [model.U, model.b_u], "lr": 1.2e-2},
            {"params": [model.w_out, model.b_out, model.w_skip], "lr": 8.0e-2},
            {"params": [model.mat_mg, model.mat_delta], "lr": 0.6},
            {"params": [model.s_u], "lr": 1.5e-4, "weight_decay": 0.0},
            {"params": [model.s_wo, model.s_sk], "lr": 3e-3, "weight_decay": 0.0},
        ], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        tB = time.perf_counter()
        for ep in range(epochs):
            if ep == qat_start:
                model.init_lsq_scales()
            model.train()
            use_qat = ep >= qat_start
            perm = torch.randperm(N_TR)
            for i in range(0, N_TR, 16384):
                idx = perm[i : i + 16384]
                xr = x_raw10_tr[idx].to(DEVICE, non_blocking=True)
                xp = x_pos_tr_fp16[idx].to(DEVICE, non_blocking=True).float()
                st = stm_tr[idx].to(DEVICE, non_blocking=True)
                ph = ph_tr[idx].to(DEVICE, non_blocking=True)
                t_b = tp_distill[idx].to(DEVICE, non_blocking=True)
                wb = w_tr[idx].to(DEVICE, non_blocking=True)
                pred = model(xr, xp, st, ph, qat=use_qat)
                p_wdl = torch.sigmoid(pred / 400.0)
                loss = (wb * (0.5 * ((p_wdl - t_b) ** 2) * 16.0 + 0.5 * F.binary_cross_entropy(p_wdl.clamp(1e-6, 1.0 - 1e-6), t_b, reduction="none"))).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                model.clamp_material()
            sched.step()

        blob, meta = model.export_blob()
        pred_sim = eval_exact_984b(blob, x_raw_all[:N_VAL], stm_all[:N_VAL], ph_all[:N_VAL], mode)
        wdl_p = 1.0 / (1.0 + np.exp(-np.clip(pred_sim, -3000.0, 3000.0) / 400.0))
        wdl_sim = float(np.sqrt(np.mean((wdl_p - wdl_t) ** 2)))
        wdl_eng = float(np.sqrt(np.mean((wdl_p[eng_va_mask] - wdl_t[eng_va_mask]) ** 2)))
        r_all = float(np.sqrt(np.mean((pred_sim - cp_v) ** 2)))
        r_eng = float(np.sqrt(np.mean((pred_sim[eng_va_mask] - cp_v[eng_va_mask]) ** 2)))
        m3 = np.abs(cp_v) < 300.0
        r_300 = float(np.sqrt(np.mean((pred_sim[m3] - cp_v[m3]) ** 2)))
        s_300 = float(np.mean((pred_sim[m3] > 0) == (cp_v[m3] > 0)) * 100.0)
        print(
            f"  Mode {mode:10s} (984B) [{time.perf_counter()-tB:4.1f}s]: WDL={wdl_sim:.5f} (eng={wdl_eng:.5f}) | "
            f"RMSE={r_all:.2f} (eng={r_eng:.2f}) | <300={r_300:.2f} ({s_300:.2f}%) | "
            f"MatMG={meta['mat_mg']} EG={meta['mat_eg']} tempo={meta['tempo']}",
            flush=True,
        )
        comb = 0.5 * wdl_sim + 0.5 * wdl_eng
        if comb < best_comb:
            best_comb = comb
            best_blob = blob
            best_meta = meta

    out_model = "engine/assets/julia_984b.jnet"
    with open(out_model, "wb") as f:
        f.write(best_blob)
    print(f"\nSaved Julia 1.0 984-byte (< 1 KB) Zero-PST model (mode={best_meta['mode']}) to {out_model}")

    # Export 20 parity cases
    parity = []
    picks = []
    for lo, hi, cnt in [(18, 25, 7), (8, 18, 7), (0, 8, 6)]:
        picks.extend(np.where((ph_all[:N_VAL] >= lo) & (ph_all[:N_VAL] < hi))[0][:cnt].tolist())
    for idx in picks:
        b = chess.Board.empty()
        for v in val_feats[idx]:
            if v >= 768:
                continue
            pt, col = PIECE_MAP[int(v // 64)]
            b.set_piece_at(int(v % 64), chess.Piece(pt, col))
        b.turn = chess.WHITE if stm_all[idx] == 1 else chess.BLACK
        sc_w = float(eval_exact_984b(best_blob, x_raw_all[idx : idx + 1], stm_all[idx : idx + 1], ph_all[idx : idx + 1], best_meta["mode"])[0])
        sc_stm = sc_w if stm_all[idx] == 1 else -sc_w
        parity.append({"fen": b.fen(), "stm_cp": round(sc_stm, 3), "x_raw": [float(v) for v in x_raw_all[idx]]})
    with open("engine/assets/parity_cases.json", "w") as f:
        json.dump(parity, f, indent=2)
    print(f"Done in {time.perf_counter()-t0:.1f}s total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
