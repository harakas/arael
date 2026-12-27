#!/bin/bash
# The runs behind the Apple M4 Pro tables in README.md, written to
# output.<date>.txt. The optional small-city preset needs about 20 GB of
# memory and is left out.
cd "$(dirname "$0")"
BENCH=ba-synth-bench
source ../run_env.sh

build

run BA_PRESET=dslr ROUNDS=3
run BA_PRESET=rig4 ROUNDS=3
run BA_PRESET=stereo-pinhole ROUNDS=3
run BA_PRESET=stereo-fisheye ROUNDS=3
run BA_PRESET=dslr-fisheye ROUNDS=3
