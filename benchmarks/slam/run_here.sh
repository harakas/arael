#!/bin/bash
# The runs behind the Apple M4 Pro tables in README.md, written to
# output.<date>.txt.
cd "$(dirname "$0")"
BENCH=slam-bench
source ../run_env.sh

build

run SLAM_POSES=60 ARAEL_LAMBDA0=3e-7 ROUNDS=16
run SLAM_POSES=120 ARAEL_LAMBDA0=3e-7 ROUNDS=16
run SLAM_POSES=300 ARAEL_LAMBDA0=3e-7 ROUNDS=8
run SLAM_POSES=900 ARAEL_LAMBDA0=3e-7 ROUNDS=4
run SLAM_TRAJECTORY=loop SLAM_POSES=600 ARAEL_LAMBDA0=2e-7 ROUNDS=4
run SLAM_TRAJECTORY=eight SLAM_POSES=1200 ARAEL_LAMBDA0=2e-7 ROUNDS=4
