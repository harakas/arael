// cuNLS runner for the BAL benchmark: the whole solve on an NVIDIA GPU, in
// f32. The residual is ceres_bal.cpp's, the Snavely reprojection error over a
// 9-parameter camera and a 3-parameter point, differentiated in the kernel.
// Protocol:
//   cunls_bal <problem.txt> <params_out> [schur|sparse]
// schur eliminates the points (cuNLS's SchurComplement), sparse factorizes the
// whole system. Prints the shared protocol line (../../cpp/bench.h);
// params_out carries one camera per line (9 values), then one point per line
// (3 values).

#include "../../cpp/bench_cunls.h"

#include <fstream>

struct Snavely {
    float ox, oy;

    template <typename T>
    __host__ __device__ void operator()(const T* camera, const T* point, T* r) const {
        using namespace bench;
        // The rotation by the angle-axis vector camera[0..3].
        const T theta2 = camera[0] * camera[0] + camera[1] * camera[1] + camera[2] * camera[2];
        const T cross[3] = {camera[1] * point[2] - camera[2] * point[1],
                            camera[2] * point[0] - camera[0] * point[2],
                            camera[0] * point[1] - camera[1] * point[0]};
        T p[3];
        if (value(theta2) > 1e-14f) {
            const T theta = sqrt(theta2), c = cos(theta), s = sin(theta) / theta;
            const T along = (camera[0] * point[0] + camera[1] * point[1] + camera[2] * point[2]) *
                            ((1.0f - c) / theta2);
            for (int i = 0; i < 3; i++) p[i] = point[i] * c + cross[i] * s + camera[i] * along;
        } else {
            for (int i = 0; i < 3; i++) p[i] = point[i] + cross[i];
        }
        for (int i = 0; i < 3; i++) p[i] = p[i] + camera[3 + i];
        const T xp = -p[0] / p[2], yp = -p[1] / p[2];
        const T r2 = xp * xp + yp * yp;
        const T scale = camera[6] * (1.0f + r2 * (camera[7] + camera[8] * r2));
        r[0] = scale * xp - ox;
        r[1] = scale * yp - oy;
    }
};

struct Bal {
    int n_cams = 0, n_points = 0, n_obs = 0;
    std::vector<int> cam_idx, point_idx;
    std::vector<Snavely> factors;
    std::vector<float> cameras;  // 9 per camera
    std::vector<float> points;   // 3 per point
};

static Bal load(const char* path) {
    FILE* f = fopen(path, "r");
    if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    Bal b;
    if (fscanf(f, "%d %d %d", &b.n_cams, &b.n_points, &b.n_obs) != 3) exit(1);
    b.cam_idx.resize(b.n_obs);
    b.point_idx.resize(b.n_obs);
    b.factors.resize(b.n_obs);
    for (int i = 0; i < b.n_obs; i++) {
        if (fscanf(f, "%d %d %f %f", &b.cam_idx[i], &b.point_idx[i], &b.factors[i].ox, &b.factors[i].oy) != 4) exit(1);
    }
    b.cameras.resize(9 * b.n_cams);
    for (float& v : b.cameras) if (fscanf(f, "%f", &v) != 1) exit(1);
    b.points.resize(3 * b.n_points);
    for (float& v : b.points) if (fscanf(f, "%f", &v) != 1) exit(1);
    fclose(f);
    return b;
}

static bench::Result solve(const Bal& b, bool schur, int max_iters,
                           std::vector<float>* cams_out, std::vector<float>* points_out) {
    cunls::dvector<float> cam_data(b.cameras), point_data(b.points);
    cunls::VectorStateBatch<9> cameras(cam_data.data(), b.n_cams);
    cunls::VectorStateBatch<3> points(point_data.data(), b.n_points);
    cameras.SetNumActiveStates(b.n_cams);
    points.SetNumActiveStates(b.n_points);

    bench::CunlsIterations iterations;
    bench::AutoDiffFactors<Snavely, 2, 9, 3> observations(b.factors);
    observations.clock = &iterations;
    std::vector<float*> states(2 * b.n_obs);
    for (int i = 0; i < b.n_obs; i++) {
        states[2 * i] = cameras.StateDevicePtr(b.cam_idx[i]);
        states[2 * i + 1] = points.StateDevicePtr(b.point_idx[i]);
    }
    cunls::Problem problem;
    problem.AddStateBatch(&cameras);
    problem.AddStateBatch(&points);
    problem.AddFactorBatch(&observations, states);
    if (schur) problem.SetEliminatedStateBatches({&points});

    const bench::Result result = bench::cunls_solve(bench::cunls_options(max_iters, schur, 1e-4f), problem, iterations);
    if (cams_out) {
        cams_out->resize(b.cameras.size());
        cam_data.CopyToHost(cams_out->data(), cams_out->size());
        points_out->resize(b.points.size());
        point_data.CopyToHost(points_out->data(), points_out->size());
    }
    return result;
}

int main(int argc, char** argv) {
    if (bench::cunls_startup(argc, argv)) return 0;
    if (argc < 3) { fprintf(stderr, "usage: %s <problem.txt> <params_out> [schur|sparse]\n", argv[0]); return 1; }
    const Bal b = load(argv[1]);
    const bool schur = bench::cunls_schur(argc > 3 ? argv[3] : "schur");

    std::vector<float> cams, points;
    bench::report(
        [&](int n) { return solve(b, schur, n, nullptr, nullptr); },
        [&]() { return solve(b, schur, bench::full_iters(100), &cams, &points); });

    std::ofstream out(argv[2]);
    out.precision(9);
    for (int i = 0; i < b.n_cams; i++)
        for (int k = 0; k < 9; k++) out << cams[9 * i + k] << (k == 8 ? "\n" : " ");
    for (int i = 0; i < b.n_points; i++)
        for (int k = 0; k < 3; k++) out << points[3 * i + k] << (k == 2 ? "\n" : " ");
    return 0;
}
