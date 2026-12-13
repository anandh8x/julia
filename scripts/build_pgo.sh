#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${ROOT_DIR}/engine/Cargo.toml"

PROFDATA_BIN="$(command -v llvm-profdata || true)"
if [[ -z "${PROFDATA_BIN}" ]]; then
    SYSROOT="$(rustc --print sysroot)"
    PROFDATA_BIN="$(find "${SYSROOT}" -name llvm-profdata 2>/dev/null | head -n 1 || true)"
fi
if [[ -z "${PROFDATA_BIN}" ]]; then
    echo "error: llvm-profdata not found. Install it with: rustup component add llvm-tools" >&2
    exit 1
fi

TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/julia-pgo.XXXXXX")"
trap 'rm -rf "${TMP_DIR}"' EXIT

echo "[1/3] Building instrumented Julia binary..."
RUSTFLAGS="-C target-cpu=native -C profile-generate=${TMP_DIR}/profdata" \
    cargo build --release --manifest-path "${MANIFEST}" --target-dir "${TMP_DIR}/target_gen" "$@"

echo "[2/3] Collecting profile across opening, middlegame, and endgame searches..."
python3 - "${TMP_DIR}/target_gen/release/julia" <<'PY'
import subprocess, sys

fens = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2QK2R w KQ - 2 8",
    "2r2rk1/1bqn1ppp/p3pn2/1p6/3NP3/1BN1BP2/PPPQ2PP/2KR3R w - - 0 14",
    "6k1/5ppp/4p3/3pP3/3P4/2r2P2/5P1P/3R2K1 w - - 0 32",
    "r2q1rk1/pp2ppbp/2np1np1/8/3NP3/2N1BP2/PPPQ2PP/R3KB1R w KQ - 3 9",
]

p = subprocess.Popen([sys.argv[1]], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
def send(cmd: str) -> None:
    p.stdin.write(cmd + "\n")
    p.stdin.flush()

send("uci")
while p.stdout.readline().strip() != "uciok":
    pass
for fen in fens:
    send("ucinewgame")
    send("isready")
    while p.stdout.readline().strip() != "readyok":
        pass
    send(f"position fen {fen}")
    send("go depth 12")
    while not p.stdout.readline().startswith("bestmove "):
        pass
send("bench")
print(" ", p.stdout.readline().strip())
send("quit")
p.wait()
PY

"${PROFDATA_BIN}" merge -o "${TMP_DIR}/merged.profdata" "${TMP_DIR}/profdata"/*.profraw

echo "[3/3] Building PGO-optimized Julia binary..."
RUSTFLAGS="-C target-cpu=native -C profile-use=${TMP_DIR}/merged.profdata" \
    cargo build --release --manifest-path "${MANIFEST}" "$@"

echo "Done: ${ROOT_DIR}/engine/target/release/julia"
