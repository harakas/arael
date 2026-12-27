#!/bin/bash
# The runs behind the tables in README.md, written to output.<date>.txt.
cd "$(dirname "$0")"
BENCH=pgo-bench
source ../run_env.sh

(cd factrs32 && cargo build --release -j 4)
build

run PGO_ONLY=garage ROUNDS=16
run PGO_ONLY=sphere ROUNDS=16
run PGO_ONLY=3500 ROUNDS=16
run PGO_ONLY=city ROUNDS=16
