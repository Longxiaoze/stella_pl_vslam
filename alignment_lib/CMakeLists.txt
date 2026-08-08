cmake_minimum_required(VERSION 3.16)
project(alignment_lib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_library(alignment_lib STATIC src/alignment.cpp)

target_include_directories(alignment_lib PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(alignment_lib PUBLIC Eigen3::Eigen)
target_compile_features(alignment_lib PUBLIC cxx_std_17)
