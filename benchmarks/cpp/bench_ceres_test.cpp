// The solver and library in a CUDA row must agree even on a CPU-only build.
#include "bench_ceres.h"

int main() {
    ceres::Solver::Summary s;
    s.termination_type = ceres::NO_CONVERGENCE;  // a capped probe
    s.num_linear_solves = 1;
    s.sparse_linear_algebra_library_type = ceres::CUDA_SPARSE;
    for (auto type : {ceres::DENSE_SCHUR, ceres::ITERATIVE_SCHUR}) {
        s.linear_solver_type_used = s.linear_solver_type_given = type;
        if (bench::sparse_direct(type) || bench::used_cuda_sparse(s)) return 1;
    }
    for (auto type : {ceres::SPARSE_SCHUR, ceres::SPARSE_NORMAL_CHOLESKY}) {
        s.linear_solver_type_used = s.linear_solver_type_given = type;
        if (!bench::used_cuda_sparse(s)) return 2;
    }
    s.linear_solver_type_used = ceres::SPARSE_SCHUR;
    if (bench::used_cuda_sparse(s)) return 3;
    s.linear_solver_type_given = s.linear_solver_type_used;
    s.sparse_linear_algebra_library_type = ceres::SUITE_SPARSE;
    if (bench::used_cuda_sparse(s)) return 4;
    s.sparse_linear_algebra_library_type = ceres::CUDA_SPARSE;
    s.num_linear_solves = 0;
    if (bench::used_cuda_sparse(s)) return 5;
    s.num_linear_solves = 1;
    s.termination_type = ceres::FAILURE;
    if (bench::used_cuda_sparse(s)) return 6;
}
