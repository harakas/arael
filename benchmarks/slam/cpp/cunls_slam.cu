// cuNLS runner for the heterogeneous SLAM benchmark: the whole solve on an
// NVIDIA GPU, in f32. Reads the scene the Rust harness exports and builds
// ceres_slam.cpp's six factor types, differentiated in the kernels. A pose is
// the plain 6-vector [x, y, z, roll, pitch, yaw], a landmark a 3-vector.
//   cunls_slam <scene.txt> <solution_out> [schur|sparse]
// schur eliminates the landmarks (cuNLS's SchurComplement), sparse factorizes
// the whole system. Prints the shared protocol line (../../cpp/bench.h);
// solution_out carries one pose per line (6 values), then one landmark per
// line (3 values).

#include "../../cpp/bench_cunls.h"

#include <fstream>

// m = Rz(ea[2]) Ry(ea[1]) Rx(ea[0]), row-major.
template <typename T>
__host__ __device__ void euler_to_rot(const T* ea, T* m) {
    using namespace bench;
    const T sx = sin(ea[0]), cx = cos(ea[0]);
    const T sy = sin(ea[1]), cy = cos(ea[1]);
    const T sz = sin(ea[2]), cz = cos(ea[2]);
    m[0] = cy * cz; m[1] = cz * sx * sy - cx * sz; m[2] = cx * cz * sy + sx * sz;
    m[3] = cy * sz; m[4] = cx * cz + sx * sy * sz; m[5] = cx * sy * sz - cz * sx;
    m[6] = -sy;     m[7] = cy * sx;                m[8] = cx * cy;
}

// out = m^T v for a row-major m.
template <typename M, typename T>
__host__ __device__ void transpose_mul(const M* m, const T* v, T* out) {
    for (int i = 0; i < 3; i++) out[i] = v[0] * m[i] + v[1] * m[3 + i] + v[2] * m[6 + i];
}

struct Gps {
    float pos[3], cov_r[9], isigma[3];
    template <typename T> __host__ __device__ void operator()(const T* p, T* r) const {
        const T raw[3] = {p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]};
        transpose_mul(cov_r, raw, r);
        for (int i = 0; i < 3; i++) r[i] = r[i] * isigma[i];
    }
};
struct Drift {
    float prior[6], pos_isigma, ea_isigma;
    template <typename T> __host__ __device__ void operator()(const T* p, T* r) const {
        for (int i = 0; i < 6; i++) r[i] = (p[i] - prior[i]) * (i < 3 ? pos_isigma : ea_isigma);
    }
};
struct Tilt {
    float roll, pitch, isigma;
    template <typename T> __host__ __device__ void operator()(const T* p, T* r) const {
        r[0] = (p[3] - roll) * isigma;
        r[1] = (p[4] - pitch) * isigma;
    }
};
struct LmDrift {
    float prior[3], isigma;
    template <typename T> __host__ __device__ void operator()(const T* p, T* r) const {
        for (int i = 0; i < 3; i++) r[i] = (p[i] - prior[i]) * isigma;
    }
};
struct Bearing {
    float mf2r[9], camera_pos[3], isigma[2];
    template <typename T> __host__ __device__ void operator()(const T* lm, const T* pose, T* r) const {
        using namespace bench;
        T mr2w[9], lm_r[3], r_f[3];
        euler_to_rot(pose + 3, mr2w);
        const T d[3] = {lm[0] - pose[0], lm[1] - pose[1], lm[2] - pose[2]};
        transpose_mul(mr2w, d, lm_r);
        const T r_r[3] = {lm_r[0] - camera_pos[0], lm_r[1] - camera_pos[1], lm_r[2] - camera_pos[2]};
        transpose_mul(mf2r, r_r, r_f);
        r[0] = atan2(r_f[1], r_f[0]) * isigma[0];
        r[1] = atan2(r_f[2], r_f[0]) * isigma[1];
    }
};
struct Odo {
    // rot_dea: the measured rotation, euler_to_rot of its euler angles.
    float dpos[3], rot_dea[9], pos_cov_r[9], pos_isigma[3], ea_cov_r[9], ea_isigma[3];
    template <typename T> __host__ __device__ void operator()(const T* prev, const T* cur, T* r) const {
        using namespace bench;
        T rot_prev[9], rot_cur[9], pos_err[3], ea_err[3];
        euler_to_rot(prev + 3, rot_prev);
        euler_to_rot(cur + 3, rot_cur);
        const T d[3] = {cur[0] - prev[0], cur[1] - prev[1], cur[2] - prev[2]};
        transpose_mul(rot_prev, d, pos_err);
        for (int i = 0; i < 3; i++) pos_err[i] = pos_err[i] - dpos[i];
        transpose_mul(pos_cov_r, pos_err, r);
        // error = (rot_prev rot_dea)^T rot_cur; only five of its elements
        // enter the angles: column 0 and the last row.
        T expected[9];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                expected[3 * i + j] = rot_prev[3 * i] * rot_dea[j] + rot_prev[3 * i + 1] * rot_dea[3 + j] +
                                      rot_prev[3 * i + 2] * rot_dea[6 + j];
        const auto error = [&](int i, int j) {
            return expected[i] * rot_cur[j] + expected[3 + i] * rot_cur[3 + j] + expected[6 + i] * rot_cur[6 + j];
        };
        ea_err[0] = atan2(error(2, 1), error(2, 2));
        ea_err[1] = -asin(error(2, 0));
        ea_err[2] = atan2(error(1, 0), error(0, 0));
        transpose_mul(ea_cov_r, ea_err, r + 3);
        for (int i = 0; i < 3; i++) {
            r[i] = r[i] * pos_isigma[i];
            r[3 + i] = r[3 + i] * ea_isigma[i];
        }
    }
};

struct Scene {
    int n_poses = 0, n_landmarks = 0;
    std::vector<float> poses, landmarks;  // the start: 6 per pose, 3 per landmark
    std::vector<Gps> gps;
    std::vector<Drift> drift;
    std::vector<Tilt> tilt;
    std::vector<LmDrift> lm_drift;
    std::vector<Bearing> bearings;
    std::vector<int> bearing_pose, bearing_lm;
    std::vector<Odo> odo;
    std::vector<int> odo_prev, odo_cur;
};

static void rd(std::ifstream& f, float* d, int n) { for (int i = 0; i < n; i++) f >> d[i]; }

static Scene load(const char* path) {
    std::ifstream f(path);
    Scene s;
    int n_bearings = 0, n_odo = 0;
    f >> s.n_poses >> s.n_landmarks >> n_bearings >> n_odo;
    float drift_pos, drift_ea, drift_lm, tilt, scale;
    f >> drift_pos >> drift_ea >> drift_lm >> tilt >> scale;
    for (int i = 0; i < s.n_poses; i++) {
        Drift d;
        Gps g;
        Tilt t;
        rd(f, d.prior, 6);
        d.pos_isigma = drift_pos;
        d.ea_isigma = drift_ea;
        rd(f, g.pos, 3);
        rd(f, g.cov_r, 9);
        rd(f, g.isigma, 3);
        f >> t.roll >> t.pitch;
        t.isigma = tilt;
        s.poses.insert(s.poses.end(), d.prior, d.prior + 6);
        s.drift.push_back(d);
        s.gps.push_back(g);
        s.tilt.push_back(t);
    }
    for (int i = 0; i < s.n_landmarks; i++) {
        LmDrift d;
        rd(f, d.prior, 3);
        d.isigma = drift_lm;
        s.landmarks.insert(s.landmarks.end(), d.prior, d.prior + 3);
        s.lm_drift.push_back(d);
    }
    for (int i = 0; i < n_bearings; i++) {
        Bearing b;
        int pose, lm;
        f >> pose >> lm;
        rd(f, b.mf2r, 9);
        rd(f, b.camera_pos, 3);
        rd(f, b.isigma, 2);
        for (float& v : b.isigma) v *= scale;
        s.bearing_pose.push_back(pose);
        s.bearing_lm.push_back(lm);
        s.bearings.push_back(b);
    }
    for (int i = 0; i < n_odo; i++) {
        Odo o;
        int prev, cur;
        float dea[3];
        f >> prev >> cur;
        rd(f, o.dpos, 3);
        rd(f, dea, 3);
        euler_to_rot(dea, o.rot_dea);
        rd(f, o.pos_cov_r, 9);
        rd(f, o.pos_isigma, 3);
        rd(f, o.ea_cov_r, 9);
        rd(f, o.ea_isigma, 3);
        s.odo_prev.push_back(prev);
        s.odo_cur.push_back(cur);
        s.odo.push_back(o);
    }
    if (!f) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    return s;
}

static bench::Result solve(const Scene& s, bool schur, int max_iters,
                           std::vector<float>* poses_out, std::vector<float>* lms_out) {
    cunls::dvector<float> pose_data(s.poses), lm_data(s.landmarks);
    cunls::VectorStateBatch<6> poses(pose_data.data(), s.n_poses);
    cunls::VectorStateBatch<3> landmarks(lm_data.data(), s.n_landmarks);
    poses.SetNumActiveStates(s.n_poses);
    landmarks.SetNumActiveStates(s.n_landmarks);

    std::vector<float*> each_pose, each_lm, seen, pairs;
    for (int i = 0; i < s.n_poses; i++) each_pose.push_back(poses.StateDevicePtr(i));
    for (int i = 0; i < s.n_landmarks; i++) each_lm.push_back(landmarks.StateDevicePtr(i));
    for (size_t i = 0; i < s.bearings.size(); i++) {
        seen.push_back(landmarks.StateDevicePtr(s.bearing_lm[i]));
        seen.push_back(poses.StateDevicePtr(s.bearing_pose[i]));
    }
    for (size_t i = 0; i < s.odo.size(); i++) {
        pairs.push_back(poses.StateDevicePtr(s.odo_prev[i]));
        pairs.push_back(poses.StateDevicePtr(s.odo_cur[i]));
    }

    bench::CunlsIterations iterations;
    bench::AutoDiffFactors<Bearing, 2, 3, 6> bearings(s.bearings);
    bench::AutoDiffFactors<Gps, 3, 6> gps(s.gps);
    bench::AutoDiffFactors<Drift, 6, 6> drift(s.drift);
    bench::AutoDiffFactors<Tilt, 2, 6> tilt(s.tilt);
    bench::AutoDiffFactors<LmDrift, 3, 3> lm_drift(s.lm_drift);
    bench::AutoDiffFactors<Odo, 6, 6, 6> odo(s.odo);
    bearings.clock = &iterations;

    cunls::Problem problem;
    problem.AddStateBatch(&poses);
    problem.AddStateBatch(&landmarks);
    problem.AddFactorBatch(&bearings, seen);
    problem.AddFactorBatch(&gps, each_pose);
    problem.AddFactorBatch(&drift, each_pose);
    problem.AddFactorBatch(&tilt, each_pose);
    problem.AddFactorBatch(&lm_drift, each_lm);
    problem.AddFactorBatch(&odo, pairs);
    if (schur) problem.SetEliminatedStateBatches({&landmarks});

    const bench::Result result = bench::cunls_solve(bench::cunls_options(max_iters, schur, 1e-7f), problem, iterations);
    if (poses_out) {
        poses_out->resize(s.poses.size());
        pose_data.CopyToHost(poses_out->data(), poses_out->size());
        lms_out->resize(s.landmarks.size());
        lm_data.CopyToHost(lms_out->data(), lms_out->size());
    }
    return result;
}

int main(int argc, char** argv) {
    if (bench::cunls_startup(argc, argv)) return 0;
    if (argc < 3) { fprintf(stderr, "usage: %s <scene.txt> <solution_out> [schur|sparse]\n", argv[0]); return 1; }
    const Scene s = load(argv[1]);
    const bool schur = bench::cunls_schur(argc > 3 ? argv[3] : "schur");

    std::vector<float> poses, lms;
    bench::report(
        [&](int n) { return solve(s, schur, n, nullptr, nullptr); },
        [&]() { return solve(s, schur, bench::full_iters(200), &poses, &lms); });

    std::ofstream out(argv[2]);
    out.precision(9);
    for (int i = 0; i < s.n_poses; i++)
        for (int k = 0; k < 6; k++) out << poses[6 * i + k] << (k == 5 ? "\n" : " ");
    for (int i = 0; i < s.n_landmarks; i++)
        for (int k = 0; k < 3; k++) out << lms[3 * i + k] << (k == 2 ? "\n" : " ");
    return 0;
}
