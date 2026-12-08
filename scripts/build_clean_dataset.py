#!/usr/bin/env python3
"""
Build a strictly quiescent, deduplicated, verified multi-million training dataset
for Julia 1.0 (984-byte neural model).

Filters every dataset through Rust `julia filterquiet` (exact king/pawn legality,
neither side in check, legal moves exist, NO capture or promotion with SEE >= 50 cp),
deduplicates board+stm positions (preferring SF19 labels), and saves:
  data/clean_quiescent_sf19.npz
"""
from __future__ import annotations

import os
import subprocess
import tempfile
import time
import numpy as np

ENGINE_BIN = "engine/target/release/julia"


def run_rust_filter(feats: np.ndarray, stm: np.ndarray) -> np.ndarray:
    """Return uint8 mask: 2 = valid, non-check, legal, no capture/promo with SEE >= 50."""
    n = len(stm)
    # Pack 65-byte records vectorized: 32 * u16 (64B) + 1 * u8 (1B)
    rec = np.empty((n, 65), dtype=np.uint8)
    rec[:, :64] = feats.astype("<u2").view(np.uint8).reshape(n, 64)
    rec[:, 64] = stm.astype(np.uint8)
    with tempfile.TemporaryDirectory() as td:
        in_p = os.path.join(td, "in.bin")
        out_p = os.path.join(td, "out.bin")
        rec.tofile(in_p)
        r = subprocess.run([ENGINE_BIN, "filterquiet", in_p, out_p], capture_output=True, text=True, check=True)
        print("  Rust:", r.stdout.strip(), flush=True)
        mask = np.fromfile(out_p, dtype=np.uint8)
    return mask


def hash_boards(feats: np.ndarray, stm: np.ndarray) -> np.ndarray:
    """Fast 64-bit deterministic hash per (sorted piece tokens, stm) for deduplication."""
    # Sort tokens per row so identical boards hash identically regardless of piece order
    f_sorted = np.sort(feats.astype(np.uint64), axis=1)
    h = stm.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    mul = np.uint64(0xBF58476D1CE4E5B9)
    for j in range(32):
        h = (h ^ f_sorted[:, j]) * mul
        h ^= h >> np.uint64(31)
    return h


def main() -> int:
    t0 = time.perf_counter()
    sources = [
        # Ordered by priority (highest-quality SF19 selfplay/game positions first)
        ("sf19_v121", "data/sf19_distilled_v121_20k.npz", None, 0),
        ("sf19_v10", "data/sf19_distilled_v10.npz", None, 1),
        ("sf19_v70", "data/sf19_distilled_v70.npz", None, 2),
        ("sf19_openings", "data/sf19_distilled_openings.npz", None, 3),
        ("lichess_1500k", "data/lichess_quiescent_1500k.npz", "data/dense_features_v50_1500k.npz", 4),
        ("sf19_deep5m", "data/sf19_distilled_deep5m.npz", None, 5),
    ]

    all_x, all_stm, all_ph, all_cp, all_src, all_feats = [], [], [], [], [], []
    seen_hashes: set[int] = set()

    for name, path, x_path, src_id in sources:
        if not os.path.exists(path):
            continue
        print(f"\nLoading {name} ({path})...", flush=True)
        z = np.load(path)
        feats = z["feats"]
        stm = z["stm"].astype(np.uint8)
        phase = z["phase"].astype(np.uint8)
        cp = z["cp"].astype(np.float32)
        if x_path is not None and os.path.exists(x_path):
            xd = np.load(x_path)["x_dense"].astype(np.float32)
        else:
            xd = z["x_dense"].astype(np.float32)

        mask = run_rust_filter(feats, stm)
        keep = (mask == 2) & (np.abs(cp) <= 1200.0) & np.isfinite(cp)
        idx = np.flatnonzero(keep)

        # Compute board hashes and deduplicate
        f_k = feats[idx]
        s_k = stm[idx]
        h_k = hash_boards(f_k, s_k)

        # Unique within this source first
        _, uniq_pos = np.unique(h_k, return_index=True)
        uniq_pos.sort()
        idx = idx[uniq_pos]
        h_k = h_k[uniq_pos]

        if seen_hashes:
            not_seen = np.array([int(hv) not in seen_hashes for hv in h_k], dtype=bool)
            idx = idx[not_seen]
            h_k = h_k[not_seen]
        seen_hashes.update(int(hv) for hv in h_k)

        x_k = xd[idx]
        stm_k = stm[idx]
        ph_k = phase[idx]
        cp_k = cp[idx]

        # Check material correlation on kept rows
        mat_stm = x_k[:, 0] * 100 + x_k[:, 2] * 300 + x_k[:, 4] * 320 + x_k[:, 6] * 500 + x_k[:, 8] * 900
        mat_w = np.where(stm_k == 1, mat_stm, -mat_stm)
        corr = float(np.corrcoef(cp_k, mat_w)[0, 1]) if len(cp_k) > 10 else 0.0
        print(
            f"  Kept {len(idx):,} / {len(cp):,} ({100.0*len(idx)/len(cp):.1f}%) unique quiet | "
            f"corr(cp,mat_w)={corr:+.3f}, |cp|<300: {(np.abs(cp_k)<300).mean()*100:.1f}%",
            flush=True,
        )

        all_x.append(x_k)
        all_stm.append(stm_k)
        all_ph.append(ph_k)
        all_cp.append(cp_k)
        all_src.append(np.full(len(idx), src_id, dtype=np.uint8))
        # Save feats only for first 5000 of each source for parity/inspection? Wait: keeping full feats is small (~80MB) or keep 10k val feats.
        all_feats.append(feats[idx])

    x_all = np.concatenate(all_x, axis=0)
    stm_all = np.concatenate(all_stm, axis=0)
    ph_all = np.concatenate(all_ph, axis=0)
    cp_all = np.concatenate(all_cp, axis=0)
    src_all = np.concatenate(all_src, axis=0)
    feats_all = np.concatenate(all_feats, axis=0)

    # Shuffle deterministically and split 100k clean validation set (stratified across sources)
    rng = np.random.default_rng(20261206)
    perm = rng.permutation(len(cp_all))
    x_all = x_all[perm]
    stm_all = stm_all[perm]
    ph_all = ph_all[perm]
    cp_all = cp_all[perm]
    src_all = src_all[perm]
    # Keep feats only for the first 100k (validation set) to save disk/load time!
    val_feats = feats_all[perm[:100_000]]

    out_path = "data/clean_quiescent_all.npz"
    print(f"\nSaving {len(cp_all):,} clean quiescent positions to {out_path}...", flush=True)
    np.savez(
        out_path,
        x_dense=x_all,
        stm=stm_all,
        phase=ph_all,
        cp=cp_all,
        src=src_all,
        val_feats=val_feats,
    )
    print(f"Done in {time.perf_counter()-t0:.1f}s ({os.path.getsize(out_path)/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
