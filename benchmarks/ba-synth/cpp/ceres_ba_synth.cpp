// Ceres runner for the synthetic bundle adjustment benchmark. Every
// observation is an AutoDiffCostFunction of the frame's rotation (a unit
// quaternion, QuaternionManifold) and translation, the point, and the
// camera's intrinsics block [fx, fy, cx, cy, extras], templated on the
// camera model so the block has the model's size, as COLMAP builds it. The
// camera's pose in the rig is constant data of the functor. The principal
// point is held (SubsetManifold), frame 0 is constant and frame 1 holds one
// translation coordinate (the gauge). The points are eliminated first.
// Protocol:
//   ceres_ba_synth <problem.bin> <solution_out> [dense_schur|sparse_schur|
//                  iterative_schur|sparse_normal_cholesky][_cuda]
// prints the shared benchmark protocol line (../../cpp/bench.h); the file
// formats are in ../src/io.rs.

#include "../../cpp/bench.h"
#include "../../cpp/bench_ceres.h"

#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

struct Camera {
    uint32_t model = 0;
    double params[12];
    uint32_t refined = 0;
    double rig_r[9];  // camera-from-rig, row-major
    double rig_t[3];
};

struct Frame {
    std::vector<uint32_t> cameras;
    double q[4];  // rig-from-world (w, x, y, z)
    double t[3];
};

struct Obs {
    uint32_t frame, camera, point;
    double u, v;
};

struct Problem {
    std::vector<Camera> cameras;
    std::vector<Frame> frames;
    std::vector<double> points;  // 3 per point
    std::vector<Obs> obs;
    uint32_t held_axis = 0, loss = 0;
    double k2 = 1.0;
};

template <typename V>
static void get(FILE* f, V* v, size_t n = 1) {
    if (fread(v, sizeof(V), n, f) != n) {
        fprintf(stderr, "truncated problem file\n");
        exit(1);
    }
}

static Problem load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    char magic[8];
    get(f, magic, 8);
    if (memcmp(magic, "BASYNTH1", 8) != 0) { fprintf(stderr, "%s: not a problem file\n", path); exit(1); }
    uint32_t nc, nf, np, no;
    Problem p;
    get(f, &nc); get(f, &nf); get(f, &np); get(f, &no); get(f, &p.held_axis); get(f, &p.loss);
    get(f, &p.k2);
    p.cameras.resize(nc);
    for (Camera& c : p.cameras) {
        get(f, &c.model);
        get(f, c.params, 12);
        get(f, &c.refined);
        double q[4];
        get(f, q, 4);
        get(f, c.rig_t, 3);
        // ceres::QuaternionToRotation writes the row-major matrix
        ceres::QuaternionToRotation(q, c.rig_r);
    }
    p.frames.resize(nf);
    for (Frame& fr : p.frames) {
        uint32_t n;
        get(f, &n);
        fr.cameras.resize(n);
        get(f, fr.cameras.data(), n);
        get(f, fr.q, 4);
        get(f, fr.t, 3);
    }
    p.points.resize(3 * size_t(np));
    get(f, p.points.data(), p.points.size());
    p.obs.resize(no);
    for (Obs& o : p.obs) {
        get(f, &o.frame); get(f, &o.camera); get(f, &o.point); get(f, &o.u); get(f, &o.v);
    }
    fclose(f);
    return p;
}

static void save(const char* path, const Problem& p) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", path); exit(1); }
    fwrite("BASOLUT1", 1, 8, f);
    uint32_t n[3] = {uint32_t(p.frames.size()), uint32_t(p.cameras.size()), uint32_t(p.points.size() / 3)};
    fwrite(n, 4, 3, f);
    for (const Frame& fr : p.frames) { fwrite(fr.q, 8, 4, f); fwrite(fr.t, 8, 3, f); }
    for (const Camera& c : p.cameras) fwrite(c.params, 8, 12, f);
    fwrite(p.points.data(), 8, p.points.size(), f);
    fclose(f);
}

// The parameters of a camera model: fx, fy, cx, cy and its extras.
static int model_size(uint32_t model) {
    switch (model) {
        case 0: return 4;   // pinhole
        case 1: return 8;   // OpenCV: k1, k2, p1, p2
        case 2: return 8;   // OpenCV fisheye: k1..k4
        case 3: return 12;  // thin-prism fisheye: k1, k2, p1, p2, k3, k4, sx1, sy1
    }
    fprintf(stderr, "unknown camera model %u\n", model);
    exit(1);
}

template <typename T>
static void fisheye_normal(const T& u, const T& v, T* m) {
    const T r = ceres::sqrt(u * u + v * v);
    const T s = r > T(std::numeric_limits<double>::epsilon()) ? ceres::atan(r) / r : T(1.0);
    m[0] = u * s;
    m[1] = v * s;
}

template <int MODEL>
struct Reprojection {
    Reprojection(double u, double v, const Camera& c) : u(u), v(v) {
        memcpy(r, c.rig_r, sizeof r);
        memcpy(t, c.rig_t, sizeof t);
    }

    template <typename T>
    bool operator()(const T* q, const T* ft, const T* x, const T* k, T* res) const {
        T pr[3];
        ceres::UnitQuaternionRotatePoint(q, x, pr);
        pr[0] += ft[0];
        pr[1] += ft[1];
        pr[2] += ft[2];
        T pc[3];
        for (int i = 0; i < 3; i++) pc[i] = r[3 * i] * pr[0] + r[3 * i + 1] * pr[1] + r[3 * i + 2] * pr[2] + t[i];
        const T n0 = pc[0] / pc[2];
        const T n1 = pc[1] / pc[2];
        T d0, d1;
        if constexpr (MODEL == 0) {
            d0 = n0;
            d1 = n1;
        } else if constexpr (MODEL == 1) {
            const T u2 = n0 * n0, v2 = n1 * n1, uv = n0 * n1, r2 = u2 + v2;
            const T radial = k[4] * r2 + k[5] * r2 * r2;
            d0 = n0 + n0 * radial + 2.0 * k[6] * uv + k[7] * (r2 + 2.0 * u2);
            d1 = n1 + n1 * radial + 2.0 * k[7] * uv + k[6] * (r2 + 2.0 * v2);
        } else if constexpr (MODEL == 2) {
            T m[2];
            fisheye_normal(n0, n1, m);
            const T t2 = m[0] * m[0] + m[1] * m[1];
            const T s = 1.0 + t2 * (k[4] + t2 * (k[5] + t2 * (k[6] + t2 * k[7])));
            d0 = m[0] * s;
            d1 = m[1] * s;
        } else {
            T m[2];
            fisheye_normal(n0, n1, m);
            const T u2 = m[0] * m[0], v2 = m[1] * m[1], uv = m[0] * m[1], r2 = u2 + v2;
            const T radial = r2 * (k[4] + r2 * (k[5] + r2 * (k[8] + r2 * k[9])));
            d0 = m[0] + m[0] * radial + 2.0 * k[6] * uv + k[7] * (r2 + 2.0 * u2) + k[10] * r2;
            d1 = m[1] + m[1] * radial + 2.0 * k[7] * uv + k[6] * (r2 + 2.0 * v2) + k[11] * r2;
        }
        res[0] = k[0] * d0 + k[2] - u;
        res[1] = k[1] * d1 + k[3] - v;
        return true;
    }

    double u, v;
    double r[9], t[3];
};

template <int MODEL, int N>
static ceres::CostFunction* cost(const Obs& o, const Camera& c) {
    return new ceres::AutoDiffCostFunction<Reprojection<MODEL>, 2, 4, 3, 3, N>(new Reprojection<MODEL>(o.u, o.v, c));
}

static ceres::LossFunction* loss_of(const Problem& p) {
    const double a = std::sqrt(p.k2);
    switch (p.loss) {
        case 0: return nullptr;
        case 1: return new ceres::CauchyLoss(a);
        case 2: return new ceres::SoftLOneLoss(a);
        case 3: return new ceres::HuberLoss(a);
    }
    fprintf(stderr, "unknown loss %u\n", p.loss);
    exit(1);
}

static bench::Result solve(Problem p, ceres::LinearSolverType linsolver, bool cuda, int max_iters,
                           Problem* out) {
    ceres::Problem::Options popts;
    // One loss for every block, deleted once by the options' owner below.
    popts.loss_function_ownership = ceres::DO_NOT_TAKE_OWNERSHIP;
    ceres::Problem problem(popts);
    ceres::LossFunction* loss = loss_of(p);
    for (const Obs& o : p.obs) {
        const Camera& c = p.cameras[o.camera];
        Frame& fr = p.frames[o.frame];
        ceres::CostFunction* cf = nullptr;
        switch (c.model) {
            case 0: cf = cost<0, 4>(o, c); break;
            case 1: cf = cost<1, 8>(o, c); break;
            case 2: cf = cost<2, 8>(o, c); break;
            default: cf = cost<3, 12>(o, c); break;
        }
        problem.AddResidualBlock(cf, loss, fr.q, fr.t, &p.points[3 * size_t(o.point)],
                                 p.cameras[o.camera].params);
    }
    for (size_t f = 0; f < p.frames.size(); f++) {
        Frame& fr = p.frames[f];
        if (!problem.HasParameterBlock(fr.q)) continue;
        if (f == 0) {
            problem.SetParameterBlockConstant(fr.q);
            problem.SetParameterBlockConstant(fr.t);
        } else {
            problem.SetManifold(fr.q, new ceres::QuaternionManifold);
            if (f == 1) problem.SetManifold(fr.t, new ceres::SubsetManifold(3, {int(p.held_axis)}));
        }
    }
    for (Camera& c : p.cameras) {
        if (!problem.HasParameterBlock(c.params)) continue;
        const int n = model_size(c.model);
        std::vector<int> held;
        for (int i = 0; i < n; i++)
            if (!(c.refined & (1u << i))) held.push_back(i);
        if (int(held.size()) == n) problem.SetParameterBlockConstant(c.params);
        else if (!held.empty()) problem.SetManifold(c.params, new ceres::SubsetManifold(n, held));
    }

    ceres::Solver::Options options;
    options.linear_solver_type = linsolver;
    options.max_num_iterations = max_iters;
    // The points first: the Schur solvers eliminate them.
    auto* ordering = new ceres::ParameterBlockOrdering;
    for (size_t i = 0; i < p.points.size() / 3; i++)
        if (problem.HasParameterBlock(&p.points[3 * i])) ordering->AddElementToGroup(&p.points[3 * i], 0);
    for (Frame& fr : p.frames) {
        if (!problem.HasParameterBlock(fr.q)) continue;
        ordering->AddElementToGroup(fr.q, 1);
        ordering->AddElementToGroup(fr.t, 1);
    }
    for (Camera& c : p.cameras)
        if (problem.HasParameterBlock(c.params)) ordering->AddElementToGroup(c.params, 1);
    options.linear_solver_ordering.reset(ordering);
    // The benchmark's thread budget, resolved by the harness and inherited
    // through the environment.
    options.num_threads = 1;
    if (const char* t = getenv("BENCH_THREADS")) {
        const int n = atoi(t);
        if (n > 0) options.num_threads = n;
    }
    // The termination class of the other benchmarks.
    options.function_tolerance = 1e-5;
    if (const char* r = getenv("CERES_RADIUS0")) options.initial_trust_region_radius = atof(r);
    if (cuda) options.sparse_linear_algebra_library_type = ceres::CUDA_SPARSE;
    bench::check_options(options);

    ceres::Solver::Summary summary;
    bench::CeresIterations iterations(&options);
    ceres::Solve(options, &problem, &summary);
    if (getenv("CERES_REPORT")) fprintf(stderr, "%s\n", summary.FullReport().c_str());
    delete loss;
    if (out) *out = p;
    // Linear solves are the attempts; the unsuccessful ones did not reduce
    // the cost (as ceres_bal.cpp counts them).
    const int accepted = summary.num_linear_solves - summary.num_unsuccessful_steps;
    bench::Result result{summary.total_time_in_seconds * 1e3, accepted,
                         accepted + summary.num_unsuccessful_steps,
                         // Ceres's cost is half the benchmark's
                         2.0 * summary.initial_cost};
    result.iters = iterations.take();
    return result;
}

int main(int argc, char** argv) {
    if (bench::startup(argc, argv)) return 0;
    if (argc < 3) { fprintf(stderr, "usage: %s <problem.bin> <solution_out> [linsolver]\n", argv[0]); return 1; }
    const Problem p = load(argv[1]);
    ceres::LinearSolverType linsolver = ceres::SPARSE_SCHUR;
    bool cuda = false;
    if (argc > 3) {
        std::string s = argv[3];
        cuda = bench::strip_cuda(&s);
        if (s == "dense_schur") linsolver = ceres::DENSE_SCHUR;
        else if (s == "iterative_schur") linsolver = ceres::ITERATIVE_SCHUR;
        else if (s == "sparse_normal_cholesky") linsolver = ceres::SPARSE_NORMAL_CHOLESKY;
        else if (s != "sparse_schur") { fprintf(stderr, "unknown linsolver %s\n", s.c_str()); return 1; }
    }
    Problem solved;
    bench::report(
        [&](int n) { return solve(p, linsolver, cuda, n, nullptr); },
        [&]() { return solve(p, linsolver, cuda, bench::full_iters(100), &solved); });
    save(argv[2], solved);
    return 0;
}
