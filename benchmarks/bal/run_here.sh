#!/bin/bash
# The runs behind the tables in README.md, written to output.<date>.txt.
# Needs the four datasets (README.md, "Running"), Ladybug-1723 cleaned:
#   ./clean_bal.py datasets/problem-1723-156502-pre.txt \
#       --write datasets/problem-1723-156502-clean.txt
cd "$(dirname "$0")"
BENCH=bal-bench
source ../run_env.sh

build

run BAL_ONLY=49 ROUNDS=8
run BAL_ONLY=138 ROUNDS=4
run BAL_ONLY=372 ROUNDS=4
run BAL_ONLY=1723-clean ROUNDS=1
