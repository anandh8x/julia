#!/usr/bin/env python3
"""
Gen-2 On-Policy Self-Play & Stockfish-Match Distillation for Julia 1.0 (984 B):
  1) Extracts quiescent positions (via Rust `filterquiet`) from Julia's own games.
  2) Labels unique on-policy quiescent positions using Stockfish 19 (depth 10)
     across parallel CPU workers and extracts exact 72 features via Rust `dumpfeats`.
  3) Trains a 2-Model Oracle Teacher Ensemble on 4.34M clean + Gen-2 on-policy data (12x weight).
  4) Distills into the 984-byte Julia Student (3 restarts) and exports
     engine/assets/julia_984b.jnet + engine/assets/parity_cases.json.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
import time
import chess
import chess.engine
import chess.pgn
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
from train_julia import (
    CHAMP_SEED,
    D_IN,
    D_POS,
    SYNTH_GAMMA,
    H_HIDDEN,
    K_BOT,
    K_EFF,
    POS_COLS,
    X_Q_SCALE,
    Z_Q_SCALE,
    JuliaNet984B,
    OracleTeacherMLP,
    eval_exact_984b,
)

ENGINE_BIN = "engine/target/release/julia"
SF_BIN = os.environ.get("STOCKFISH_BIN", "stockfish")
GEN2_CACHE = "data/gen2_onpolicy_sf19.npz"

INV_PIECE_MAP = {v: k for k, v in enumerate(PIECE_MAP)}


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        free_b, _ = torch.cuda.mem_get_info()
        if free_b >= 150_000_000:
            return torch.device("cuda")
    torch.set_num_threads(min(12, os.cpu_count() or 8))
    return torch.device("cpu")


DEVICE = pick_device()

# --- Phase 4: optional Gen-3 move-ranking loss (set RANK_LAMBDA>0 to enable) ----------
# The architecture is unchanged: only the loss gains a listwise term over sibling moves
# from the same root, so RANK_LAMBDA=0 reproduces the shipped recipe exactly.
GEN3_NPZ = os.environ.get("GEN3_NPZ", "data/gen3_ranking_sf19.npz")
RANK_LAMBDA = float(os.environ.get("RANK_LAMBDA", "0.0"))
RANK_SCALE = float(os.environ.get("RANK_SCALE", "100.0"))  # cp per unit of normalised gap
RANK_MAX_GAP = float(os.environ.get("RANK_MAX_GAP", "400.0"))  # cap on Stockfish's target gap
RANK_BATCH = int(os.environ.get("RANK_BATCH", "1024"))
RANK_MIN_SPREAD = float(os.environ.get("RANK_MIN_SPREAD", "25.0"))
RANK_HOLDOUT = int(os.environ.get("RANK_HOLDOUT", "4000"))
RANK_TOP_K = 4


def load_gen3_ranking() -> dict | None:
    """Root-grouped child positions labelled by Stockfish 19 (depth 12), or None if disabled."""
    if RANK_LAMBDA <= 0.0 or not os.path.exists(GEN3_NPZ):
        return None
    z = np.load(GEN3_NPZ)
    x_dense = z["x_dense"].astype(np.float32)
    stm = z["stm"].astype(np.int64)
    phase = z["phase"].astype(np.float32)
    cp_white = z["cp_white"].astype(np.float32)
    root_stm = z["root_stm"].astype(np.int64)
    root_id = z["root_id"].astype(np.int64)

    order = np.argsort(root_id, kind="stable")
    rid = root_id[order]
    groups, start = [], 0
    for i in range(1, len(rid) + 1):
        if i == len(rid) or rid[i] != rid[start]:
            if i - start == RANK_TOP_K:
                groups.append(order[start:i])
            start = i
    if not groups:
        return None
    groups = np.array(groups, dtype=np.int64)

    # Both Stockfish's cp_white and the student's output are WHITE-perspective, so the same
    # sign converts each to the root side-to-move's perspective.
    rst = root_stm[groups[:, 0]]
    sign = np.where(rst == 1, 1.0, -1.0).astype(np.float32)
    u = cp_white[groups] * sign[:, None]
    keep = (u.max(1) - u.min(1)) >= RANK_MIN_SPREAD
    groups, u, sign = groups[keep], u[keep], sign[keep]

    off_p = OFFSET_V50[POS_COLS][None, :]
    scl_p = SCALE_V50[POS_COLS][None, :]
    xpos = ((x_dense[:, POS_COLS] - off_p) / scl_p).astype(np.float32)

    # Hold out the tail roots so RankAgree is measured on data the student never trains on.
    n_va = min(RANK_HOLDOUT, len(groups) // 5)
    groups_tr, groups_va = groups[: len(groups) - n_va], groups[len(groups) - n_va :]
    u_tr, u_va = u[: len(u) - n_va], u[len(u) - n_va :]
    sign_tr, sign_va = sign[: len(sign) - n_va], sign[len(sign) - n_va :]
    print(
        f"Gen-3 ranking: {len(groups_tr):,} train + {len(groups_va):,} held-out roots "
        f"x {RANK_TOP_K} children (spread >= {RANK_MIN_SPREAD} cp)",
        flush=True,
    )
    return {
        "x_raw10": torch.from_numpy(x_dense[:, :10]),
        "x_pos": torch.from_numpy(xpos),
        "stm": torch.from_numpy(stm),
        "phase": torch.from_numpy(phase),
        "groups": torch.from_numpy(groups_tr),
        "u": torch.from_numpy(u_tr),
        "sign": torch.from_numpy(sign_tr),
        "groups_va": torch.from_numpy(groups_va),
        "u_va": torch.from_numpy(u_va),
        "sign_va": torch.from_numpy(sign_va),
    }


def rank_loss(model, rk: dict, gidx: torch.Tensor, use_qat: bool) -> torch.Tensor:
    """Pairwise hinge ranking loss over sibling moves from the same root.

    For every sibling pair, require the student's score gap to reach at least Stockfish's
    gap (capped at RANK_MAX_GAP), scaled so a fully satisfied pair costs 0 and a pair the
    student ranks backwards costs up to 1. A hinge is used rather than softplus so the
    push stays constant until the margin is met instead of decaying while the student is
    still confidently wrong.
    """
    g = rk["groups"][gidx].reshape(-1)
    out = model(rk["x_raw10"][g].to(DEVICE), rk["x_pos"][g].to(DEVICE), rk["stm"][g].to(DEVICE), rk["phase"][g].to(DEVICE), qat=use_qat)
    s = out.reshape(-1, RANK_TOP_K) * rk["sign"][gidx].to(DEVICE)[:, None]
    u = rk["u"][gidx].to(DEVICE)
    cap = RANK_MAX_GAP / RANK_SCALE

    terms = []
    for i in range(RANK_TOP_K):
        for j in range(i + 1, RANK_TOP_K):
            du = u[:, i] - u[:, j]
            sign = torch.sign(du)
            margin = torch.clamp(du.abs(), max=RANK_MAX_GAP) / RANK_SCALE
            sgap = sign * (s[:, i] - s[:, j]) / RANK_SCALE
            terms.append(F.relu(margin - sgap) / cap)
    return torch.stack(terms, dim=1).mean()


@torch.no_grad()
def rank_agreement(model, rk: dict, n_eval: int = 8192) -> float:
    """Fraction of held-out sibling pairs whose student ordering matches Stockfish's."""
    groups, u_all, sign_all = rk["groups_va"], rk["u_va"], rk["sign_va"]
    n = min(n_eval, groups.shape[0])
    gidx = torch.arange(n)
    g = groups[gidx].reshape(-1)
    out = model(rk["x_raw10"][g].to(DEVICE), rk["x_pos"][g].to(DEVICE), rk["stm"][g].to(DEVICE), rk["phase"][g].to(DEVICE), qat=True)
    s = (out.reshape(-1, RANK_TOP_K) * sign_all[gidx].to(DEVICE)[:, None]).cpu().numpy()
    u = u_all[gidx].numpy()
    ok = tot = 0
    for i in range(RANK_TOP_K):
        for j in range(i + 1, RANK_TOP_K):
            du = u[:, i] - u[:, j]
            ds = s[:, i] - s[:, j]
            m = np.abs(du) >= RANK_MIN_SPREAD
            tot += int(m.sum())
            ok += int((np.sign(du[m]) == np.sign(ds[m])).sum())
    return ok / max(tot, 1)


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


def extract_fens_from_pgns() -> list[tuple[str, int]]:
    pgn_files = [
        ("results/julia_6T_vs_sf3050_40g.pgn", 1),
        ("results/julia_6T_vs_sf3100_40g.pgn", 1),
        ("results/julia_6T_vs_sf3150_40g.pgn", 1),
        ("results/julia_1T_vs_sf2900_100g.pgn", 1),
        ("results/julia_1T_vs_sf2950_100g.pgn", 1),
    ]
    seen_epd = set()
    sf_fens = []
    sp_fens = []
    for path, is_sf in pgn_files:
        if not os.path.exists(path):
            continue
        with open(path, "r", errors="ignore") as f:
            while True:
                g = chess.pgn.read_game(f)
                if g is None:
                    break
                b = g.board()
                ply = 0
                for mv in g.mainline_moves():
                    b.push(mv)
                    ply += 1
                    if ply < 8 or b.is_check() or b.is_game_over():
                        continue
                    # Keep every 2nd ply from SF19 games, every 3rd ply from selfplay to maximize diversity
                    if (is_sf and (ply % 2 == 0)) or (not is_sf and (ply % 3 == 0)):
                        epd = b.epd()
                        if epd not in seen_epd:
                            seen_epd.add(epd)
                            if is_sf:
                                sf_fens.append((b.fen(), 1))
                            else:
                                sp_fens.append((b.fen(), 0))
    rng = random.Random(20261206)
    rng.shuffle(sf_fens)
    rng.shuffle(sp_fens)
    print(f"Parsed unique non-check on-policy positions: SF19-games={len(sf_fens):,}, Selfplay={len(sp_fens):,}", flush=True)
    return sf_fens + sp_fens


def filter_quiet_fens(fens_with_tag: list[tuple[str, int]], max_keep: int = 24000) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    n = len(fens_with_tag)
    feats = np.empty((n, 32), dtype=np.uint16)
    stm = np.empty(n, dtype=np.uint8)
    phase = np.empty(n, dtype=np.uint8)
    for i, (fen, _) in enumerate(fens_with_tag):
        b = chess.Board(fen)
        ft, st, ph = board_to_record(b)
        feats[i] = ft
        stm[i] = st
        phase[i] = ph

    rec = np.empty((n, 65), dtype=np.uint8)
    rec[:, :64] = feats.astype("<u2").view(np.uint8).reshape(n, 64)
    rec[:, 64] = stm
    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.bin")
        m_p = os.path.join(td, "mask.bin")
        rec.tofile(in_p)
        subprocess.run([ENGINE_BIN, "filterquiet", in_p, m_p], check=True, capture_output=True)
        mask = np.fromfile(m_p, dtype=np.uint8)

    keep_idx = np.flatnonzero(mask == 2)
    print(f"Rust filterquiet kept {len(keep_idx):,} / {n:,} strictly quiescent on-policy boards", flush=True)
    if len(keep_idx) > max_keep:
        # Preserve ALL SF19-game boards first, then fill with selfplay
        sf_keep = [i for i in keep_idx if fens_with_tag[i][1] == 1]
        sp_keep = [i for i in keep_idx if fens_with_tag[i][1] == 0]
        take_sf = sf_keep[:max_keep]
        take_sp = sp_keep[: max(0, max_keep - len(take_sf))]
        keep_idx = np.array(take_sf + take_sp, dtype=np.int64)
    sel_fens = [fens_with_tag[i][0] for i in keep_idx]
    return sel_fens, feats[keep_idx], stm[keep_idx], phase[keep_idx]


def label_chunk_sf19(chunk_fens: list[str], depth: int = 10) -> list[float]:
    eng = chess.engine.SimpleEngine.popen_uci(SF_BIN)
    eng.configure({"Threads": 1, "Hash": 16})
    out = []
    lim = chess.engine.Limit(depth=depth)
    try:
        for fen in chunk_fens:
            b = chess.Board(fen)
            info = eng.analyse(b, lim)
            sc = info["score"].white()
            if sc.is_mate():
                val = 1500.0 if sc.mate() > 0 else -1500.0
            else:
                val = float(sc.score())
            out.append(val)
    finally:
        eng.quit()
    return out


def build_gen2_onpolicy() -> dict[str, np.ndarray]:
    if os.path.exists(GEN2_CACHE):
        print(f"Loading cached Gen-2 on-policy dataset {GEN2_CACHE}...", flush=True)
        z = np.load(GEN2_CACHE)
        return {k: z[k] for k in z.files}

    t0 = time.perf_counter()
    raw_fens = extract_fens_from_pgns()
    sel_fens, feats, stm, phase = filter_quiet_fens(raw_fens, max_keep=24000)

    n = len(sel_fens)
    n_workers = 10
    chunks = [sel_fens[i::n_workers] for i in range(n_workers)]
    print(f"Labeling {n:,} quiescent on-policy boards with Stockfish 19 (depth=10) on {n_workers} workers...", flush=True)
    cp_all = np.empty(n, dtype=np.float32)
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        futs = [(idx, ex.submit(label_chunk_sf19, ch, 10)) for idx, ch in enumerate(chunks)]
        for idx, fut in futs:
            vals = fut.result()
            cp_all[idx::n_workers] = vals

    valid = np.abs(cp_all) <= 1200.0
    feats = feats[valid]
    stm = stm[valid]
    phase = phase[valid]
    cp_all = cp_all[valid]

    # Extract bit-exact 72 features via Rust dumpfeats
    m = len(cp_all)
    rec = np.empty((m, 65), dtype=np.uint8)
    rec[:, :64] = feats.astype("<u2").view(np.uint8).reshape(m, 64)
    rec[:, 64] = stm
    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.bin")
        out_p = os.path.join(td, "out.f32")
        rec.tofile(in_p)
        subprocess.run([ENGINE_BIN, "dumpfeats", in_p, out_p], check=True, capture_output=True)
        x_dense = np.fromfile(out_p, dtype=np.float32).reshape(m, 72)

    np.savez(GEN2_CACHE, x_dense=x_dense, stm=stm, phase=phase, cp=cp_all, feats=feats)
    print(f"Saved {m:,} Gen-2 on-policy SF19-labeled boards to {GEN2_CACHE} in {time.perf_counter()-t0:.1f}s", flush=True)
    return {"x_dense": x_dense, "stm": stm, "phase": phase, "cp": cp_all, "feats": feats}


def main() -> int:
    t0 = time.perf_counter()
    if RANK_LAMBDA > 0.0 and not os.path.exists(GEN3_NPZ):
        raise SystemExit(f"RANK_LAMBDA={RANK_LAMBDA} but Gen-3 ranking data {GEN3_NPZ} does not exist")
    g2 = build_gen2_onpolicy()

    print(f"\nLoading base data/clean_quiescent_all.npz + Gen-2 on-policy ({len(g2['cp']):,} boards) on {DEVICE}...", flush=True)
    z = np.load("data/clean_quiescent_all.npz")
    x_raw_all = z["x_dense"].astype(np.float32)
    stm_all = z["stm"].astype(np.int64)
    ph_all = z["phase"].astype(np.float32)
    cp_all = z["cp"].astype(np.float32)
    src_all = z["src"].astype(np.uint8)
    val_feats = z["val_feats"]

    # Hold out 3,000 Gen-2 on-policy boards for on-policy validation; add rest to training with 10x weight!
    g2_n = len(g2["cp"])
    g2_val_n = min(3000, g2_n // 6)
    g2_tr_n = g2_n - g2_val_n
    g2_x_va = g2["x_dense"][:g2_val_n].astype(np.float32)
    g2_stm_va = g2["stm"][:g2_val_n].astype(np.int64)
    g2_ph_va = g2["phase"][:g2_val_n].astype(np.float32)
    g2_cp_va = g2["cp"][:g2_val_n].astype(np.float32)

    N_VAL = 100_000
    tr_slice = slice(N_VAL, len(cp_all))
    x_tr_raw = x_raw_all[tr_slice]
    src_tr_np = src_all[tr_slice]
    mat_tr = np.abs(x_tr_raw[:, 0] * 100 + x_tr_raw[:, 2] * 315 + x_tr_raw[:, 4] * 330 + x_tr_raw[:, 6] * 505 + x_tr_raw[:, 8] * 950)
    tr_idx = N_VAL + np.flatnonzero((src_tr_np <= 3) | (mat_tr <= 220.0))
    N_BASE_TR = len(tr_idx)
    N_TR = N_BASE_TR + g2_tr_n

    off_p = OFFSET_V50[POS_COLS][None, :]
    scl_p = SCALE_V50[POS_COLS][None, :]

    x_raw10_tr = torch.empty((N_TR, 10), dtype=torch.float32)
    x_raw10_tr[:N_BASE_TR] = torch.from_numpy(x_raw_all[tr_idx, :10])
    x_raw10_tr[N_BASE_TR:] = torch.from_numpy(g2["x_dense"][g2_val_n:, :10].astype(np.float32))

    x_pos_tr_fp16 = torch.empty((N_TR, D_POS), dtype=torch.float16)
    for i in range(0, N_BASE_TR, 500_000):
        j = min(N_BASE_TR, i + 500_000)
        x_pos_tr_fp16[i:j] = torch.from_numpy(((x_raw_all[tr_idx[i:j]][:, POS_COLS] - off_p) / scl_p).astype(np.float16))
    x_pos_tr_fp16[N_BASE_TR:] = torch.from_numpy(((g2["x_dense"][g2_val_n:][:, POS_COLS] - off_p) / scl_p).astype(np.float16))

    stm_tr = torch.cat([torch.from_numpy(stm_all[tr_idx]), torch.from_numpy(g2["stm"][g2_val_n:].astype(np.int64))])
    ph_tr = torch.cat([torch.from_numpy(ph_all[tr_idx]), torch.from_numpy(g2["phase"][g2_val_n:].astype(np.float32))])
    cp_tr = torch.cat([torch.from_numpy(cp_all[tr_idx]), torch.from_numpy(g2["cp"][g2_val_n:].astype(np.float32))])
    src_tr = torch.cat([torch.from_numpy(src_all[tr_idx]), torch.full((g2_tr_n,), 9, dtype=torch.uint8)])

    tp_tr = torch.sigmoid(cp_tr / 400.0)
    # Weighting: Gen-2 on-policy = 12x, older engine SF19 = 4x, GM/Lichess = 1x
    base_w = torch.where(src_tr == 9, 12.0, torch.where(src_tr <= 3, 4.0, 1.0))
    w_tr = base_w * torch.where(cp_tr.abs() < 350.0, 1.25, 1.0)

    x_raw10_va = torch.from_numpy(x_raw_all[:N_VAL, :10])
    x_pos_va = torch.from_numpy(((x_raw_all[:N_VAL][:, POS_COLS] - off_p) / scl_p).astype(np.float32))
    stm_va = torch.from_numpy(stm_all[:N_VAL])
    ph_va = torch.from_numpy(ph_all[:N_VAL])
    cp_va = torch.from_numpy(cp_all[:N_VAL])
    eng_va_mask = src_all[:N_VAL] <= 2

    # Check current Gen-1 model error on Gen-2 on-policy holdout!
    old_blob = open("engine/assets/julia_984b.jnet", "rb").read()
    old_g2_pred = eval_exact_984b(old_blob, g2_x_va, g2_stm_va, g2_ph_va, "pz_r1_r2")
    g2_wdl_t = 1.0 / (1.0 + np.exp(-g2_cp_va / 400.0))
    old_g2_wdl = float(np.sqrt(np.mean((1.0 / (1.0 + np.exp(-np.clip(old_g2_pred, -3000, 3000) / 400.0)) - g2_wdl_t) ** 2)))
    old_g2_rmse = float(np.sqrt(np.mean((old_g2_pred - g2_cp_va) ** 2)))
    print(f"Baseline Gen-1 984B on Gen-2 On-Policy holdout: WDL={old_g2_wdl:.5f} | RMSE={old_g2_rmse:.2f} cp", flush=True)

    # Stage A: 2-Model Zero-PST Oracle Teacher Ensemble
    print(f"\n=== Stage A: Training 2-Model Zero-PST Oracle Teacher Ensemble on {N_TR:,} boards ===", flush=True)
    tp_teacher_sum = torch.zeros(N_TR, dtype=torch.float32)
    pv_ens = torch.zeros(N_VAL, dtype=torch.float32)
    for t_idx in range(2):
        torch.manual_seed(100 + t_idx * 77)
        teacher = OracleTeacherMLP().to(DEVICE)
        t_opt = torch.optim.AdamW([
            {"params": teacher.net.parameters(), "lr": 3e-3},
            {"params": [teacher.mat_mg, teacher.mat_delta], "lr": 0.6},
        ], weight_decay=1e-4)
        t_epochs = 14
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
            pv_ens += 0.5 * pv
            for i in range(0, N_TR, 32768):
                j = min(N_TR, i + 32768)
                tp_teacher_sum[i:j] += 0.5 * torch.sigmoid(
                    teacher(x_raw10_tr[i:j].to(DEVICE), x_pos_tr_fp16[i:j].to(DEVICE).float(), stm_tr[i:j].to(DEVICE), ph_tr[i:j].to(DEVICE)) / 400.0
                ).cpu()
        t_wdl = float(torch.sqrt(torch.mean((torch.sigmoid(pv / 400.0) - torch.sigmoid(cp_va / 400.0)) ** 2)).item())
        t_eng = float(torch.sqrt(torch.mean((torch.sigmoid(pv[eng_va_mask] / 400.0) - torch.sigmoid(cp_va[eng_va_mask] / 400.0)) ** 2)).item())
        print(f"  Teacher {t_idx+1}/2 [{time.perf_counter()-tA:.1f}s]: val_WDL={t_wdl:.5f} eng_WDL={t_eng:.5f}", flush=True)
        del teacher
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()

    ens_wdl = float(torch.sqrt(torch.mean((torch.sigmoid(pv_ens / 400.0) - torch.sigmoid(cp_va / 400.0)) ** 2)).item())
    ens_eng = float(torch.sqrt(torch.mean((torch.sigmoid(pv_ens[eng_va_mask] / 400.0) - torch.sigmoid(cp_va[eng_va_mask] / 400.0)) ** 2)).item())
    print(f"Oracle Teacher Ensemble: val_WDL={ens_wdl:.5f} eng_WDL={ens_eng:.5f}", flush=True)

    # Smooth distilled targets: 65% Ensemble Teacher + 35% Ground Truth (slightly smoother for 984B student)
    tp_distill = 0.65 * tp_teacher_sum + 0.35 * tp_tr

    # Stage B: Train 3 restarts of 984B Student
    print(f"\n=== Stage B: Gen-2 Distilling -> 984-Byte Julia Student (3 restarts) ===", flush=True)
    best_comb = 999.0
    best_blob, best_meta = None, None
    cp_v = cp_all[:N_VAL]
    wdl_t = 1.0 / (1.0 + np.exp(-cp_v / 400.0))

    for restart in range(3):
        torch.manual_seed(7777 + restart * 313)
        model = JuliaNet984B(CHAMP_SEED, mode="pz_r1_r2").to(DEVICE)
        epochs = 44
        qat_start = 22
        opt = torch.optim.AdamW([
            {"params": [model.U, model.b_u], "lr": 1.2e-2},
            {"params": [model.w_out, model.b_out, model.w_skip], "lr": 8.0e-2},
            {"params": [model.mat_mg, model.mat_delta], "lr": 0.6},
            {"params": [model.s_u], "lr": 1.5e-4, "weight_decay": 0.0},
            {"params": [model.s_wo, model.s_sk], "lr": 3e-3, "weight_decay": 0.0},
        ], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

        tB = time.perf_counter()
        rk = load_gen3_ranking()
        if RANK_LAMBDA > 0.0 and rk is None:
            raise SystemExit(f"RANK_LAMBDA={RANK_LAMBDA} but no usable Gen-3 ranking data at {GEN3_NPZ}")
        n_rank = 0 if rk is None else rk["groups"].shape[0]
        rank_perm = torch.randperm(n_rank) if n_rank > RANK_BATCH else torch.arange(n_rank)
        rank_ptr = 0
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
                if rk is not None:
                    gidx = rank_perm[rank_ptr : rank_ptr + RANK_BATCH]
                    rank_ptr = (rank_ptr + RANK_BATCH) % max(1, n_rank - RANK_BATCH)
                    loss = loss + RANK_LAMBDA * rank_loss(model, rk, gidx, use_qat)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                model.clamp_material()
            sched.step()

        blob, meta = model.export_blob()
        pred_sim = eval_exact_984b(blob, x_raw_all[:N_VAL], stm_all[:N_VAL], ph_all[:N_VAL], "pz_r1_r2")
        wdl_p = 1.0 / (1.0 + np.exp(-np.clip(pred_sim, -3000.0, 3000.0) / 400.0))
        wdl_sim = float(np.sqrt(np.mean((wdl_p - wdl_t) ** 2)))
        wdl_eng = float(np.sqrt(np.mean((wdl_p[eng_va_mask] - wdl_t[eng_va_mask]) ** 2)))

        g2_pred = eval_exact_984b(blob, g2_x_va, g2_stm_va, g2_ph_va, "pz_r1_r2")
        g2_wdl = float(np.sqrt(np.mean((1.0 / (1.0 + np.exp(-np.clip(g2_pred, -3000, 3000) / 400.0)) - g2_wdl_t) ** 2)))
        g2_rmse = float(np.sqrt(np.mean((g2_pred - g2_cp_va) ** 2)))
        rank_str = f" | RankAgree={rank_agreement(model, rk):.4f}" if rk is not None else ""
        print(
            f"  [Restart {restart+1}/3] Gen2-984B [{time.perf_counter()-tB:4.1f}s]: "
            f"WDL={wdl_sim:.5f} eng={wdl_eng:.5f} | OnPolicy_WDL={g2_wdl:.5f} (RMSE={g2_rmse:.2f} vs old {old_g2_rmse:.2f}){rank_str} | "
            f"MatMG={meta['mat_mg']} EG={meta['mat_eg']} tempo={meta['tempo']}",
            flush=True,
        )
        comb = 0.25 * wdl_sim + 0.35 * wdl_eng + 0.40 * g2_wdl
        if comb < best_comb:
            best_comb = comb
            best_blob = blob
            best_meta = meta

    out_model = os.environ.get("JULIA_OUT", "engine/assets/julia_984b.jnet")
    with open(out_model, "wb") as f:
        f.write(best_blob)
    print(f"\nSaved {out_model} (RANK_LAMBDA={RANK_LAMBDA})")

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
        sc_w = float(eval_exact_984b(best_blob, x_raw_all[idx : idx + 1], stm_all[idx : idx + 1], ph_all[idx : idx + 1], "pz_r1_r2")[0])
        sc_stm = sc_w if stm_all[idx] == 1 else -sc_w
        parity.append({"fen": b.fen(), "stm_cp": round(sc_stm, 3), "x_raw": [float(v) for v in x_raw_all[idx]]})
    with open("engine/assets/parity_cases.json", "w") as f:
        json.dump(parity, f, indent=2)
    print(f"Done in {time.perf_counter()-t0:.1f}s total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
