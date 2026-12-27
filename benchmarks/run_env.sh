# Sourced by each benchmark's run_here.sh: the environment every system runs
# under, and the steps the scripts share. See README.md, "Running the tables".

set -euo pipefail

# Thread caps have to be there before a process loads its libraries: OpenBLAS
# sizes its pool when it is loaded, before main() can set them.
export RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
       MKL_NUM_THREADS=1 TBB_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
       NUMEXPR_NUM_THREADS=1

# glibc's own malloc settings, whatever the calling shell has set.
unset GLIBC_TUNABLES

# keep_freed_memory: every system runs with a malloc that keeps freed memory
# in the process. See README.md, "Malloc".
keep_freed_memory() {
    export GLIBC_TUNABLES="glibc.malloc.arena_max=1:glibc.malloc.trim_threshold=67108864:glibc.malloc.top_pad=8388608:glibc.malloc.mmap_threshold=8388608"
}

export GTSAM_PYTHON="${GTSAM_PYTHON:-/usr/bin/python3}"

# The output of this run: output.<date>.txt, with a letter when it exists.
OUT="output.$(date +%Y%m%d).txt"
for letter in b c d e f g h i j k; do
    [ -e "$OUT" ] || break
    OUT="output.$(date +%Y%m%d)$letter.txt"
done
[ ! -e "$OUT" ] || { echo "$OUT exists" >&2; exit 1; }

# Build the C++ runners and the benchmark, so that neither is older than its
# source. SYMFORCE_DIR names a built SymForce checkout, for a new cpp/build.
build() {
    if [ -d cpp ]; then
        [ -f cpp/build/CMakeCache.txt ] ||
            cmake -B cpp/build cpp ${SYMFORCE_DIR:+-DSYMFORCE_DIR="$SYMFORCE_DIR"}
        cmake --build cpp/build -j 4
    fi
    cargo build --release -j 4
}

# run VAR=value... : one run of the benchmark, appended to $OUT.
run() {
    [ ! -e "$OUT" ] || sleep 20
    env "$@" "./target/release/$BENCH" 2>&1 | tee -a "$OUT"
}
