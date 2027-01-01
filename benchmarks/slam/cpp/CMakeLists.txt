cmake_minimum_required(VERSION 3.16)
project(slam_bench_cpp CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Ceres REQUIRED)
add_executable(ceres_slam ceres_slam.cpp)
target_link_libraries(ceres_slam Ceres::ceres)
# RPATH, not RUNPATH: a Ceres found elsewhere (-DCeres_DIR) stays the one
# loaded when LD_LIBRARY_PATH lists the system's (the CUDA runs set it).
target_link_options(ceres_slam PRIVATE "LINKER:--disable-new-dtags")

include(CTest)
if(BUILD_TESTING)
    add_executable(bench_ceres_test ../../cpp/bench_ceres_test.cpp)
    target_link_libraries(bench_ceres_test Ceres::ceres)
    add_test(NAME ceres_cuda_rows COMMAND bench_ceres_test)
endif()

# g2o runner: custom vertices + six custom edges with analytic Jacobians.
# Skipped without g2o, so the other runners build on a machine that lacks it.
find_package(Eigen3 REQUIRED)
find_library(G2O_CORE g2o_core)
find_library(G2O_STUFF g2o_stuff)
find_library(G2O_SOLVER_CHOLMOD g2o_solver_cholmod)
find_library(CHOLMOD cholmod)
if(G2O_CORE AND G2O_STUFF AND G2O_SOLVER_CHOLMOD AND CHOLMOD)
    add_executable(g2o_slam g2o_slam.cpp)
    target_include_directories(g2o_slam PRIVATE /usr/include/suitesparse)
    target_link_libraries(g2o_slam
        ${G2O_CORE} ${G2O_STUFF} ${G2O_SOLVER_CHOLMOD} ${CHOLMOD} Eigen3::Eigen)
else()
    message(STATUS "g2o not found; skipping g2o_slam (apt install libg2o-dev libsuitesparse-dev)")
endif()

# GTSAM runner: custom NoiseModelFactorN factors with analytic Jacobians.
# The Ubuntu libgtsam-dev CMake config is broken (its exports reference a
# non-shipped libCppUnitLite.a), so link libgtsam directly instead of
# find_package(GTSAM).
find_library(GTSAM_LIB gtsam)
find_library(TBB_LIB tbb)
if(GTSAM_LIB)
    add_executable(gtsam_slam gtsam_slam.cpp)
    target_link_libraries(gtsam_slam ${GTSAM_LIB} ${TBB_LIB} Eigen3::Eigen)
else()
    message(STATUS "GTSAM not found; skipping gtsam_slam (apt install libgtsam-dev)")
endif()

# SymForce runner: requires a built symforce source checkout, pointed to
# by -DSYMFORCE_DIR=... (or env SYMFORCE_DIR). The generated factor
# headers come from ../symforce_gen.py (committed under symforce_gen/).
if(NOT SYMFORCE_DIR AND DEFINED ENV{SYMFORCE_DIR})
    set(SYMFORCE_DIR $ENV{SYMFORCE_DIR})
endif()
if(SYMFORCE_DIR)
    file(GLOB SYMFORCE_BUILD_TEMP ${SYMFORCE_DIR}/build/temp.*)
    find_library(SYMFORCE_OPT symforce_opt PATHS ${SYMFORCE_BUILD_TEMP} NO_DEFAULT_PATH)
    find_library(SYMFORCE_GEN symforce_gen PATHS ${SYMFORCE_BUILD_TEMP} NO_DEFAULT_PATH)
    find_library(SYMFORCE_CHOLESKY symforce_cholesky PATHS ${SYMFORCE_BUILD_TEMP} NO_DEFAULT_PATH)
    add_executable(symforce_slam symforce_slam.cpp)
    target_include_directories(symforce_slam PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${SYMFORCE_DIR}
        ${SYMFORCE_DIR}/gen/cpp
        ${SYMFORCE_BUILD_TEMP}/lcmtypes/cpp
        ${SYMFORCE_DIR}/third_party/skymarshal/include
        ${SYMFORCE_DIR}/third_party/eigen_lcm/lcmtypes/eigen_lcm_lcm/cpp
        ${SYMFORCE_BUILD_TEMP}/_deps/metis-src/include
        ${SYMFORCE_BUILD_TEMP}/_deps/spdlog-src/include
        ${SYMFORCE_BUILD_TEMP}/_deps/fmtlib-src/include
        /usr/include/eigen3)
    target_link_libraries(symforce_slam ${SYMFORCE_OPT} ${SYMFORCE_GEN} ${SYMFORCE_CHOLESKY})
    set_target_properties(symforce_slam PROPERTIES
        BUILD_RPATH ${SYMFORCE_BUILD_TEMP})
endif()

# cuNLS runner, on an NVIDIA GPU: -Dcunls_DIR names cuNLS's CMake package
# (README.md, "cuNLS"). Skipped without it. The version is in the library's
# file name only.
find_package(cunls QUIET)
if(cunls_FOUND)
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    get_target_property(CUNLS_LIB cunls::cunls IMPORTED_LOCATION_RELEASE)
    get_filename_component(CUNLS_LIB ${CUNLS_LIB} REALPATH)
    string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" CUNLS_VERSION ${CUNLS_LIB})
    add_executable(cunls_slam cunls_slam.cu)
    target_compile_definitions(cunls_slam PRIVATE CUNLS_VERSION="${CUNLS_VERSION}")
    target_link_libraries(cunls_slam cunls::cunls)
    if(BUILD_TESTING)
        add_executable(bench_cunls_test ../../cpp/bench_cunls_test.cu)
        target_compile_definitions(bench_cunls_test PRIVATE CUNLS_VERSION="${CUNLS_VERSION}")
        target_link_libraries(bench_cunls_test cunls::cunls)
        add_test(NAME cunls_jets_and_clock COMMAND bench_cunls_test)
    endif()
else()
    message(STATUS "cuNLS not found; skipping cunls_slam (-Dcunls_DIR)")
endif()
