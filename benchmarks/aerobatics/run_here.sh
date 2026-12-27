#!/bin/bash
# The run behind the table in README.md, written to output.<date>.txt.
cd "$(dirname "$0")"
BENCH=aerobatics-bench
source ../run_env.sh

build

run ROUNDS=20
