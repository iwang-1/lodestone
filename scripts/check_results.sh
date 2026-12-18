#!/bin/sh
# Re-run the benchmarks and fail if recall, file sizes or the committed figures no longer reproduce.
# Timings are not compared.
set -eu
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
# Recall rows of the first recorded run: knob and recall, in the order the benchmark prints them.
recall() { awk -F'|' '/^## run/{r++} r<=1 && /^\| *[0-9]+ /{print $2, $3}' "$1"; }

cargo run -q --locked --release --bin lodestone-bench >"$tmp/bench.txt"
recall benchmarks/raw/bench_50k_128d_apple_m3max_neon.txt >"$tmp/want"
recall "$tmp/bench.txt" | diff "$tmp/want" -

cargo run -q --locked --release --example compact | diff benchmarks/raw/compact_50k_arm64.txt -
cargo run -q --locked --release --example search_trace | diff docs/search-trace.svg -

python3 scripts/plot.py
git diff --exit-code docs/benchmark.svg
rm -rf "$tmp"
echo "committed results reproduce"
