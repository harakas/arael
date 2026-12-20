cmake_minimum_required(VERSION 3.16)
project(ba_synth_bench_cpp CXX)
set(CMAKE_CXX_STANDARD 17)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Ceres REQUIRED)
add_executable(ceres_ba_synth ceres_ba_synth.cpp)
target_link_libraries(ceres_ba_synth Ceres::ceres)
# RPATH, not RUNPATH: a Ceres found elsewhere (-DCeres_DIR) stays the one
# loaded when LD_LIBRARY_PATH lists the system's (the CUDA runs set it).
# The option is the GNU linker's; Apple's linker has no RUNPATH.
if(NOT APPLE)
    target_link_options(ceres_ba_synth PRIVATE "LINKER:--disable-new-dtags")
endif()
