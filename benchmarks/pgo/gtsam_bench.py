# GTSAM runner for the 2D pose-graph benchmark.
#
# Reads a g2o file with gtsam.readG2o (which honors the information
# matrices natively), adds the same unit-weight gauge prior on pose 0 as
# the other runners, optimizes with LM or GN, and emits JSON on stdout:
#   { "solve_ms", "first_iter_ms", "iterations", "poses_file" }
# The final poses are dumped as "x y theta" lines for validation by the
# Rust harness. Timing wraps only optimize() -- a C++ call; Python
# overhead outside it is excluded.
#
# usage: gtsam_bench.py <file.g2o> <lm|gn|isam2> <poses_out> <info|unit>
# "unit" replaces the file's information matrices with identity, matching
# the unweighted benchmark configuration. It does so by feeding readG2o a
# copy of the file with identity info blocks -- NOT by building the graph
# with a Python add() loop: an identical graph built that way optimizes
# ~2x slower than readG2o's native C++ build on some gtsam builds (Debian
# 4.2.0), which would misreport gtsam. The two give bit-identical results.

import json
import os
import sys
import time

import gtsam


# Kept in step with src/probe.rs.
PROBE_SUBROUNDS = 2


def probe(make_opt, max_iterations):
    """Fastest of PROBE_SUBROUNDS runs of a capped solve, plus its iteration
    count. A discarded warmup runs first: the first solve in a process pays
    cold allocator and cache costs the later ones do not, and timing the one-
    and two-iteration probes as they come would charge that cost to the
    one-iteration probe alone and inflate the difference between them -- which
    is exactly the complete iteration the harness reads off as t(2) - t(1)."""
    make_opt(max_iterations).optimize()  # warmup, discarded
    best = float("inf")
    iterations = 0
    for _ in range(PROBE_SUBROUNDS):
        opt = make_opt(max_iterations)
        t0 = time.perf_counter()
        opt.optimize()
        best = min(best, (time.perf_counter() - t0) * 1e3)
        iterations = opt.iterations()
    return best, iterations


def protocol(solve_ms, first_iter_ms, iterations, two_ms, two_iterations, iters):
    """The benchmark's stdout protocol line. GTSAM counts an LM iteration only
    once a step is accepted (its lambda retries live inside iterate()), so
    two_iterations >= 2 means the second step really was accepted and the
    difference is a complete iteration rather than a retry. `iters` is the
    full solve's iterations as (ms, clean) pairs, from timed_solve()."""
    cpus = "?"
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("Cpus_allowed_list"):
                cpus = line.split()[1]
    peak_mb = 0.0
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmHWM:"):
                peak_mb = float(line.split()[1]) / 1024.0
    out = {
        "solve_ms": solve_ms,
        "first_iter_ms": first_iter_ms,
        "iterations": iterations,
        "peak_mb": peak_mb,
        "cpus_allowed": cpus,
    }
    if two_iterations >= 2:
        out["second_run_ms"] = two_ms
        out["second_accepted"] = two_iterations
    if iters:
        out["iter_ms"] = [round(ms, 4) for ms, _ in iters]
        out["iter_clean"] = [1 if clean else 0 for _, clean in iters]
    return json.dumps(out)


def make_optimizer(kind, graph, initial, max_iterations, hook=None):
    """The optimizer, with `hook(iteration, old_error, new_error)` called
    after each of its iterations when given."""
    if kind == "lm":
        params = gtsam.LevenbergMarquardtParams()
    else:
        params = gtsam.GaussNewtonParams()
    if hook is not None:
        params.iterationHook = hook
    # Same criterion class as the other systems: stop when a step improves
    # the (half-)cost by less than 1e-5 absolute or 1e-5 relative. These
    # are also GTSAM's own defaults.
    params.setRelativeErrorTol(1e-5)
    params.setAbsoluteErrorTol(1e-5)
    params.setMaxIterations(max_iterations)
    if kind == "lm":
        lam = os.environ.get("GTSAM_LAMBDA0")
        if lam is not None:
            params.setlambdaInitial(float(lam))
        return gtsam.LevenbergMarquardtOptimizer(graph, initial, params)
    return gtsam.GaussNewtonOptimizer(graph, initial, params)


def timed_solve(kind, graph, initial):
    """The full solve, every iteration timed from GTSAM's iteration hook:
    (solve_ms, optimizer, result, iters), `iters` a list of (ms, clean) from
    the solve's start to the end of the first iteration, then iteration to
    iteration.

    Clean is one accepted step. GTSAM keeps its damping retries inside an
    iteration and the wrapper does not expose their count, but LM divides its
    damping after a step it accepts at the first trial, so an iteration that
    did not leave the damping lower retried. Gauss-Newton has no retries."""
    marks = []
    holder = []

    def hook(iteration, old_error, new_error):
        marks.append((time.perf_counter(), holder[0].lambda_() if kind == "lm" else None))

    opt = make_optimizer(kind, graph, initial, 100, hook)
    holder.append(opt)
    damping = opt.lambda_() if kind == "lm" else None
    t0 = time.perf_counter()
    result = opt.optimize()
    solve_ms = (time.perf_counter() - t0) * 1e3
    iters = []
    last = t0
    for at, after in marks:
        iters.append(((at - last) * 1e3, kind != "lm" or after < damping))
        last, damping = at, after
    return solve_ms, opt, result, iters


def parse_g2o(g2o_file, unit):
    poses = {}
    edges = []
    with open(g2o_file) as f:
        for line in f:
            t = line.split()
            if not t:
                continue
            if t[0] == "VERTEX_SE2":
                poses[int(t[1])] = gtsam.Pose2(float(t[2]), float(t[3]), float(t[4]))
            elif t[0] == "EDGE_SE2":
                a, b = int(t[1]), int(t[2])
                delta = gtsam.Pose2(float(t[3]), float(t[4]), float(t[5]))
                if unit:
                    noise = gtsam.noiseModel.Unit.Create(3)
                else:
                    i11, i33 = float(t[6]), float(t[11])
                    noise = gtsam.noiseModel.Diagonal.Precisions([i11, i11, i33])
                edges.append((a, b, delta, noise))
    return poses, edges


def run_isam2(g2o_file, poses_out, unit):
    """Incremental solve, the way GTSAM's own city10000 example drives it:
    one pose per update, initialized by composing the previous estimate
    with the odometry measurement; loop closures join at their later
    endpoint. Timed portion: the update() calls and the final estimate."""
    poses, edges = parse_g2o(g2o_file, unit)
    edges_by_step = {}
    for (a, b, delta, noise) in edges:
        edges_by_step.setdefault(max(a, b), []).append((a, b, delta, noise))
    n = len(poses)

    isam = gtsam.ISAM2(gtsam.ISAM2Params())
    total = 0.0
    first_ms = None
    for k in range(n):
        new_factors = gtsam.NonlinearFactorGraph()
        new_vals = gtsam.Values()
        odo = None
        for (a, b, delta, noise) in edges_by_step.get(k, []):
            new_factors.add(gtsam.BetweenFactorPose2(a, b, delta, noise))
            if {a, b} == {k - 1, k}:
                odo = (a, b, delta)
        if k == 0:
            prior = gtsam.noiseModel.Diagonal.Sigmas([1.0, 1.0, 1.0])
            new_factors.add(gtsam.PriorFactorPose2(0, poses[0], prior))
            new_vals.insert(0, poses[0])
        else:
            if odo is not None:
                a, b, delta = odo
                prev = isam.calculateEstimatePose2(k - 1)
                guess = prev.compose(delta) if a == k - 1 else prev.compose(delta.inverse())
            else:
                guess = poses[k]
            new_vals.insert(k, guess)
        t0 = time.perf_counter()
        isam.update(new_factors, new_vals)
        dt = time.perf_counter() - t0
        total += dt
        if first_ms is None:
            first_ms = dt * 1e3
    t0 = time.perf_counter()
    result = isam.calculateEstimate()
    total += time.perf_counter() - t0

    with open(poses_out, "w") as f:
        for i in range(n):
            p = result.atPose2(i)
            f.write(f"{p.x()} {p.y()} {p.theta()}\n")
    return total * 1e3, first_ms, n


def is_3d(g2o_file):
    with open(g2o_file) as f:
        for line in f:
            if line.startswith("VERTEX_SE3:QUAT"):
                return True
            if line.startswith("VERTEX_SE2"):
                return False
    return False


def run_3d(g2o_file, kind, poses_out):
    """Batch 3D solve. GTSAM's native BetweenFactorPose3 minimizes the
    full SE3 log-map objective (its documented deviation from the
    benchmark's canonical residual, second-order small at noise-level
    residuals); readG2o honors the files' information matrices,
    permuting them to GTSAM's rotation-first tangent order. The gauge
    prior is the same unit-weight prior on pose 0 as every runner."""
    graph, initial = gtsam.readG2o(g2o_file, True)
    prior = gtsam.noiseModel.Diagonal.Sigmas([1.0] * 6)
    graph.add(gtsam.PriorFactorPose3(0, initial.atPose3(0), prior))

    make_opt = lambda n: make_optimizer(kind, graph, initial, n)
    first_iter_ms, _ = probe(make_opt, 1)
    two_ms, two_iterations = probe(make_opt, 2)

    solve_ms, opt, result, iters = timed_solve(kind, graph, initial)
    iterations = opt.iterations()

    with open(poses_out, "w") as f:
        for i in range(initial.size()):
            p = result.atPose3(i)
            t = p.translation()
            q = p.rotation().toQuaternion()
            f.write(f"{t[0]} {t[1]} {t[2]} {q.x()} {q.y()} {q.z()} {q.w()}\n")

    print(protocol(solve_ms, first_iter_ms, iterations, two_ms, two_iterations, iters))


def readg2o_unit_2d(g2o_file):
    """Unit-information 2D graph via GTSAM's native reader: write a copy of
    the file with every EDGE_SE2 information block set to identity, then
    readG2o it. Building the same graph with a Python graph.add() loop
    optimizes ~2x slower on the Debian gtsam build (a native-vs-wrapped
    factor-storage effect, independent of ordering and weights), so the
    unweighted path stays on the same fast native path as the weighted one.
    Bit-identical result to the manual build (verified to ~1e-12)."""
    import tempfile
    tmp = tempfile.NamedTemporaryFile("w", suffix=".g2o", delete=False)
    try:
        with open(g2o_file) as f:
            for line in f:
                t = line.split()
                if t and t[0] == "EDGE_SE2":
                    tmp.write(" ".join(t[:6] + ["1", "0", "0", "1", "0", "1"]) + "\n")
                else:
                    tmp.write(line)
        tmp.close()
        return gtsam.readG2o(tmp.name, False)
    finally:
        os.unlink(tmp.name)


def main():
    g2o_file, kind, poses_out = sys.argv[1], sys.argv[2], sys.argv[3]
    unit = len(sys.argv) > 4 and sys.argv[4] == "unit"
    if is_3d(g2o_file):
        run_3d(g2o_file, kind, poses_out)
        return
    if kind == "isam2":
        solve_ms, first_iter_ms, iterations = run_isam2(g2o_file, poses_out, unit)
        cpus = "?"
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("Cpus_allowed_list"):
                    cpus = line.split()[1]
        print(json.dumps({
            "solve_ms": solve_ms,
            "first_iter_ms": first_iter_ms,
            "iterations": iterations,
            "cpus_allowed": cpus,
        }))
        return
    if unit:
        graph, initial = readg2o_unit_2d(g2o_file)
    else:
        graph, initial = gtsam.readG2o(g2o_file, False)
    prior = gtsam.noiseModel.Diagonal.Sigmas([1.0, 1.0, 1.0])
    graph.add(gtsam.PriorFactorPose2(0, initial.atPose2(0), prior))

    make_opt = lambda n: make_optimizer(kind, graph, initial, n)
    first_iter_ms, _ = probe(make_opt, 1)
    two_ms, two_iterations = probe(make_opt, 2)

    solve_ms, opt, result, iters = timed_solve(kind, graph, initial)
    iterations = opt.iterations()

    with open(poses_out, "w") as f:
        for i in range(initial.size()):
            p = result.atPose2(i)
            f.write(f"{p.x()} {p.y()} {p.theta()}\n")

    print(protocol(solve_ms, first_iter_ms, iterations, two_ms, two_iterations, iters))


if __name__ == "__main__":
    main()
