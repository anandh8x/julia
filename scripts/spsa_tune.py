#!/usr/bin/env python3
"""Fast SPSA hyperparameter tuner for Julia 1.0 SearchParams using fastchess."""

import json
import math
import os
import random
import re
import subprocess
import time

FASTCHESS = os.environ.get("FASTCHESS_BIN", "fastchess")
ENGINE = "engine/target/release/julia"
OPENINGS = "openings/openings.epd"
OUT_JSON = "results/spsa_best.json"

PARAMS = [
    {"name": "RFP",       "val": 75.0,   "min": 45,   "max": 120,  "c": 8.0},
    {"name": "RFPImp",    "val": 20.0,   "min": 0,    "max": 50,   "c": 5.0},
    {"name": "Razor",     "val": 240.0,  "min": 140,  "max": 360,  "c": 24.0},
    {"name": "ProbCut",   "val": 200.0,  "min": 120,  "max": 300,  "c": 20.0},
    {"name": "Futility",  "val": 115.0,  "min": 70,   "max": 180,  "c": 12.0},
    {"name": "SEEQ",      "val": 40.0,   "min": 20,   "max": 80,   "c": 6.0},
    {"name": "SEEC",      "val": 90.0,   "min": 50,   "max": 150,  "c": 10.0},
    {"name": "HistPrune", "val": 4096.0, "min": 2000, "max": 7000, "c": 500.0},
    {"name": "LMRDiv",    "val": 225.0,  "min": 160,  "max": 300,  "c": 15.0},
    {"name": "CorrDiv",   "val": 256.0,  "min": 128,  "max": 512,  "c": 32.0},
]

SCORE_RE = re.compile(
    r"Games:\s*\d+,\s*Wins:\s*(\d+),\s*Losses:\s*(\d+),\s*Draws:\s*(\d+),\s*Points:\s*[0-9.]+\s*\(([0-9.]+)\s*%\)"
)


def clamp_round(val: float, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(val))))


def run_match(opts_a: dict, opts_b: dict, name_a="Plus", name_b="Minus", rounds=20, tc="1.2+0.015"):
    cmd = [FASTCHESS, "-engine", f"cmd={ENGINE}", f"name={name_a}", "option.Hash=16", "option.Threads=1"]
    for k, v in opts_a.items():
        cmd.append(f"option.{k}={v}")
    cmd += ["-engine", f"cmd={ENGINE}", f"name={name_b}", "option.Hash=16", "option.Threads=1"]
    for k, v in opts_b.items():
        cmd.append(f"option.{k}={v}")
    cmd += [
        "-each", f"tc={tc}",
        "-rounds", str(rounds),
        "-repeat",
        "-concurrency", "10",
        "-openings", f"file={OPENINGS}", "format=epd", "order=random",
        "-resign", "movecount=3", "score=600",
        "-draw", "movenumber=40", "movecount=8", "score=15",
        "-recover",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    text = res.stdout + "\n" + res.stderr
    matches = SCORE_RE.findall(text)
    if not matches:
        raise RuntimeError(f"Could not parse fastchess score:\n{text[-800:]}")
    w, l, d, pct_str = matches[-1]
    w, l, d = int(w), int(l), int(d)
    return w, l, d, float(pct_str) / 100.0


def main():
    rng = random.Random(20261206)
    n_iters = 25
    t_start = time.time()

    print(f"Starting fast SPSA tuning ({n_iters} iters x 40 games at 1.2+0.015, c=10)", flush=True)
    for k in range(n_iters):
        iter_t0 = time.time()
        ck_scale = 1.0 / ((k + 1) ** 0.101)
        ak_scale = 0.45 / (((k + 1 + 4) / 5.0) ** 0.602)

        deltas = [rng.choice((-1, 1)) for _ in PARAMS]
        plus_opts = {}
        minus_opts = {}
        for p, dlt in zip(PARAMS, deltas):
            step_c = p["c"] * ck_scale
            plus_opts[p["name"]] = clamp_round(p["val"] + dlt * step_c, p["min"], p["max"])
            minus_opts[p["name"]] = clamp_round(p["val"] - dlt * step_c, p["min"], p["max"])

        w, l, d, pct = run_match(plus_opts, minus_opts, "Plus", "Minus", rounds=20, tc="1.2+0.015")
        tot = max(1, w + l + d)
        grad = (w - l) / float(tot)  # [-1, +1]

        for p, dlt in zip(PARAMS, deltas):
            new_val = p["val"] + ak_scale * p["c"] * (grad / dlt)
            p["val"] = max(float(p["min"]), min(float(p["max"]), new_val))

        cur_rounded = {p["name"]: clamp_round(p["val"], p["min"], p["max"]) for p in PARAMS}
        elapsed = time.time() - iter_t0
        print(
            f"iter {k+1:2d}/{n_iters}: Plus vs Minus +{w} -{l} ={d} ({pct*100:.1f}%) "
            f"grad={grad:+.3f} ({elapsed:.1f}s) | {cur_rounded}",
            flush=True,
        )

    tuned = {p["name"]: clamp_round(p["val"], p["min"], p["max"]) for p in PARAMS}
    baseline = {
        "RFP": 75, "RFPImp": 20, "Razor": 240, "ProbCut": 200, "Futility": 115,
        "SEEQ": 40, "SEEC": 90, "HistPrune": 4096, "LMRDiv": 225, "CorrDiv": 256,
    }

    print("\nValidating Tuned vs Baseline (100 games at 2+0.02)...", flush=True)
    w, l, d, pct = run_match(tuned, baseline, "Tuned", "Baseline", rounds=50, tc="2+0.02")
    print(f"Validation Tuned vs Baseline: +{w} -{l} ={d} ({pct*100:.2f}%)", flush=True)

    summary = {
        "tuned": tuned,
        "baseline": baseline,
        "validation_wld_pct": [w, l, d, pct],
        "accepted": pct > 0.505,
        "elapsed_sec": round(time.time() - t_start, 1),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved SPSA result to {OUT_JSON} (accepted={summary['accepted']})", flush=True)


if __name__ == "__main__":
    main()
