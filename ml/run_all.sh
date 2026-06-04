#!/usr/bin/env bash
# Run all three benchmarks (Python, Rust, Go) and print the unified comparison.
# Each benchmark writes ml/results/<lang>.json; compare.py merges them.
set -euo pipefail

# Make cargo/go discoverable in common install locations.
export PATH="$HOME/.cargo/bin:/usr/local/go/bin:$PATH"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-ml/.venv/bin/python}"

echo ">>> Python"
"$PY" ml/benchmark.py

echo ">>> Rust"
cargo run --quiet --release --bin ml_benchmark

echo ">>> Go"
( cd ml/go && go run . )

echo ">>> Feature engineering (raw datasets)"
"$PY" ml/feature_engineer.py

echo ">>> Unified comparison"
"$PY" ml/compare.py
