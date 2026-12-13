#!/usr/bin/env bash
set -euo pipefail

[[ $(uname -sm) == "Linux x86_64" ]] || { echo 'Requires Linux x86_64' >&2; exit 1; }
root=$(cd "$(dirname "$0")/.." && pwd)
out=${1:?Usage: bash scripts/package_linux.sh NEW_OUTPUT_DIRECTORY}
mkdir -- "$out"
out=$(cd "$out" && pwd)
cd "$root/engine"
# Do not inherit the development machine's SIMD or PGO settings.
unset CARGO_ENCODED_RUSTFLAGS
export RUSTFLAGS='-C target-cpu=x86-64'
export CARGO_TARGET_DIR="$root/engine/target/packages"
for bytes in 984 512; do
    flags=()
    if [[ $bytes == 512 ]]; then flags=(--features q4); fi
    cargo test --release --locked --offline "${flags[@]}"
    cargo build --release --locked --offline "${flags[@]}"
    exe="$out/julia-$bytes-linux-x86_64"
    cp "$CARGO_TARGET_DIR/release/julia" "$exe"
    cp "assets/julia_${bytes}b.jnet" "$out/"
    info=$(printf 'uci\nisready\nquit\n' | "$exe")
    [[ "$info" == *"model=${bytes}B"* && "$info" == *readyok* ]]
done
cp "$root/LICENSE" "$out/"
cd "$out"
sha256sum LICENSE julia-*-linux-x86_64 julia_*b.jnet > SHA256SUMS
sha256sum --check SHA256SUMS
