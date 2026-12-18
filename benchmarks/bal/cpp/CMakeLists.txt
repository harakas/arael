cmake_minimum_required(VERSION 3.16)
project(bal_bench_cpp CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Ceres REQUIRED)
add_executable(ceres_bal ceres_bal.cpp)
target_link_libraries(ceres_bal Ceres::ceres)
# RPATH, not RUNPATH: a Ceres found elsewhere (-DCeres_DIR) stays the one
# loaded when LD_LIBRARY_PATH lists the system's (the CUDA runs set it).
target_link_options(ceres_bal PRIVATE "LINKER:--disable-new-dtags")

# Ubuntu's g2o package ships no cmake config; link the libraries directly.
# Skipped without g2o, so the Ceres runner builds on a machine that lacks it.
find_package(Eigen3 REQUIRED)
find_library(G2O_CORE g2o_core)
find_library(G2O_STUFF g2o_stuff)
find_library(G2O_SOLVER_CHOLMOD g2o_solver_cholmod)
find_library(CHOLMOD cholmod)
if(G2O_CORE AND G2O_STUFF AND G2O_SOLVER_CHOLMOD AND CHOLMOD)
    add_executable(g2o_bal g2o_bal.cpp)
    target_include_directories(g2o_bal PRIVATE /usr/include/suitesparse)
    target_link_libraries(g2o_bal
        ${G2O_CORE} ${G2O_STUFF} ${G2O_SOLVER_CHOLMOD} ${CHOLMOD} Eigen3::Eigen)
else()
    message(STATUS "g2o not found; skipping g2o_bal (apt install libg2o-dev libsuitesparse-dev)")
endif()
