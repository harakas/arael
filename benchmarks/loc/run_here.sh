#!/bin/bash
# The runs behind the Apple M4 Pro tables in README.md, written to
# output.<date>.txt.
cd "$(dirname "$0")"
BENCH=loc-bench
source ../run_env.sh
keep_freed_memory

build

run LOC_POSES=60 ARAEL_LAMBDA0=1e-5 ROUNDS=128
run LOC_POSES=300 ARAEL_LAMBDA0=1e-5 ROUNDS=16
