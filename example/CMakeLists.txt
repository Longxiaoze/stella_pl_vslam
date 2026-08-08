# Minimal build definition for the EuRoC LSD-PnL reproduction used by run.sh.

set(filesystem_INCLUDE_DIR ${PROJECT_SOURCE_DIR}/3rd/filesystem/include)
set(popl_INCLUDE_DIR ${PROJECT_SOURCE_DIR}/3rd/popl/include)

find_package(fbow REQUIRED)
find_package(Ceres REQUIRED)

if(NOT TARGET alignment_lib)
    add_subdirectory(${PROJECT_SOURCE_DIR}/alignment_lib
                     ${PROJECT_BINARY_DIR}/alignment_lib_build)
endif()

add_executable(run_euroc_slam_with_line
               run_euroc_slam_with_line.cc
               util/euroc_util.cc)

set_target_properties(run_euroc_slam_with_line PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_DEBUG "${PROJECT_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${PROJECT_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${PROJECT_BINARY_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${PROJECT_BINARY_DIR}")

target_link_libraries(run_euroc_slam_with_line
    PRIVATE
    ${PROJECT_NAME}
    alignment_lib
    opencv_imgcodecs
    opencv_video
    opencv_videoio
    opencv_line_descriptor
    Ceres::ceres
    fbow::fbow)

target_include_directories(run_euroc_slam_with_line
    PRIVATE
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/3rd/popl/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/3rd/filesystem/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/3rd/spdlog/include>)

if(USE_PANGOLIN_VIEWER)
    if(NOT TARGET pangolin_viewer)
        message(FATAL_ERROR "The in-tree src/pangolin_viewer target is unavailable")
    endif()
    target_compile_definitions(run_euroc_slam_with_line
        PRIVATE USE_PANGOLIN_VIEWER)
    target_link_libraries(run_euroc_slam_with_line
        PRIVATE pangolin_viewer)
endif()
