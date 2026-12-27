#!/bin/bash
# The runs behind the tables in README.md, written to output.<date>.txt.
cd "$(dirname "$0")"
BENCH=plane-bench
source ../run_env.sh
keep_freed_memory

build

run PLANE_POSES=60 ROUNDS=64
run PLANE_POSES=120 ROUNDS=64
run PLANE_POSES=300 ROUNDS=32
run PLANE_POSES=900 ROUNDS=16
