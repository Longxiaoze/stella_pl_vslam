cmake_minimum_required(VERSION 3.12)  # 稍升版本更稳（CMP00xx策略也更全）
project(stella_vslam LANGUAGES CXX C)

# ---- C++ 标准 ----
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ---- CMake 策略 ----
if(POLICY CMP0042)
  cmake_policy(SET CMP0042 NEW)
endif()
if(POLICY CMP0072)
  cmake_policy(SET CMP0072 NEW)
endif()
if(POLICY CMP0074)
  # OLD 以兼容你已有 FindXXX.cmake 的包路径旧行为
  cmake_policy(SET CMP0074 OLD)
endif()

# 额外模块路径
list(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake)

# ---- Build Type ----
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE "Release")
  set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS "Debug" "Release")
endif()
message(STATUS "Build type: ${CMAKE_BUILD_TYPE}")

option(BUILD_SHARED_LIBS "Build stella_vslam as a shared library" ON)

# ---- Reproduction target ----
option(BUILD_EXAMPLES "Build the EuRoC LSD-PnL reproduction executable" OFF)
option(USE_PANGOLIN_VIEWER "Build the EuRoC runner with PangolinViewer" ON)

# 选择 BoW 实现（DBoW2 或 FBoW），供 src/ 里使用
set(BOW_FRAMEWORK "FBoW" CACHE STRING "DBoW2 or FBoW")
set_property(CACHE BOW_FRAMEWORK PROPERTY STRINGS "DBoW2" "FBoW")
message(STATUS "Bag of Words framework: ${BOW_FRAMEWORK}")
find_package(fbow QUIET)
if(NOT fbow_FOUND)
    # 假设第三方放在 3rd/FBoW
    add_subdirectory(3rd/FBoW) # 里面应导出 target: fbow 或 fbow::fbow
endif()
# 是否启用 ArUco（启用后将强制寻找 opencv_aruco）
option(USE_ARUCO "Enable ArUco marker support (requires OpenCV contrib 'aruco')" ON)

# ---- ccache ----
set(USE_CCACHE ON CACHE BOOL "Use ccache to accelerate build")
find_program(CCACHE_EXE ccache)
if(USE_CCACHE AND CCACHE_EXE AND NOT MSVC)
  set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE "${CCACHE_EXE}")
  set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK "${CCACHE_EXE}")
  message(STATUS "ccache: Enabled")
else()
  set(USE_CCACHE OFF)
  message(STATUS "ccache: Disabled")
endif()

# ---- Sanitizer ----
set(USE_SANITIZER OFF CACHE BOOL "Enable Address/Memory sanitizer (set env ASAN_OPTIONS=detect_leaks=1)")
if(USE_SANITIZER AND NOT MSVC)
  add_compile_options(-fno-omit-frame-pointer -fsanitize=address)
  set(CMAKE_EXE_LINKER_FLAGS     "${CMAKE_EXE_LINKER_FLAGS} -fno-omit-frame-pointer -fsanitize=address")
  set(CMAKE_STATIC_LINKER_FLAGS  "${CMAKE_STATIC_LINKER_FLAGS} -fno-omit-frame-pointer -fsanitize=address")
  set(CMAKE_SHARED_LINKER_FLAGS  "${CMAKE_SHARED_LINKER_FLAGS} -fno-omit-frame-pointer -fsanitize=address")
  message(STATUS "Address/Memory sanitizer: ENABLED")
else()
  message(STATUS "Address/Memory sanitizer: DISABLED")
endif()

# ---- 编译器选项 ----
if(MSVC)
  add_compile_options(/W4 $<$<CONFIG:Debug>:/MTd>;$<$<CONFIG:Release>:/MT> /source-charset:utf-8 /execution-charset:utf-8
                      /wd4251 /wd4244 /wd4305 /wd4267 /wd4127 /bigobj)
  add_compile_options("$<$<CONFIG:Debug>:/Zo>;$<$<CONFIG:Release>:/O2>;$<$<CONFIG:None>:/O2>")
  add_link_options(/NODEFAULTLIB:library)
else()
  add_compile_options(-Wall -Wextra)
  add_compile_options("$<$<CONFIG:Debug>:-Og>" "$<$<CONFIG:Release>:-O3>" "$<$<CONFIG:None>:-O3>")
endif()

set(BUILD_WITH_MARCH_NATIVE OFF CACHE BOOL "Enable -march/-mtune native")
if(BUILD_WITH_MARCH_NATIVE AND NOT MSVC)
  add_compile_options(-mtune=native -march=native)
  message(STATUS "Architecture-aware optimization: ENABLED")
else()
  message(STATUS "Architecture-aware optimization: DISABLED")
endif()

# ===========================
# 依赖
# ===========================
find_package(Threads REQUIRED)

# OpenMP（src/里可能也会用到）
find_package(OpenMP REQUIRED)
if(NOT TARGET OpenMP::OpenMP_CXX)
  add_library(OpenMP::OpenMP_CXX IMPORTED INTERFACE)
  set_property(TARGET OpenMP::OpenMP_CXX PROPERTY INTERFACE_LINK_LIBRARIES ${OpenMP_CXX_FLAGS} Threads::Threads)
endif()

find_package(Eigen3 3.3 REQUIRED)
find_package(yaml-cpp REQUIRED)

# ---- OpenCV with/without aruco（顶层把范围收紧，src 会复用）----
set(_opencv_components core imgcodecs video videoio features2d calib3d highgui)
if(USE_ARUCO)
  list(APPEND _opencv_components aruco)
endif()

# 先尝试 OpenCV 4，再回落 OpenCV 3（满足你原本 3.3.1+ 的要求）
find_package(OpenCV 4 QUIET COMPONENTS ${_opencv_components})
if(NOT OpenCV_FOUND)
  find_package(OpenCV 3.3.1 QUIET COMPONENTS ${_opencv_components})
endif()

if(NOT OpenCV_FOUND)
  message(FATAL_ERROR "OpenCV (>=3.3.1) not found with requested components: ${_opencv_components}")
endif()

# 如启用 USE_ARUCO，但组件里没有 aruco，则报错（避免后面链接期崩）
if(USE_ARUCO)
  list(FIND OpenCV_LIB_COMPONENTS "aruco" _aruco_idx)
  if(_aruco_idx EQUAL -1)
    message(FATAL_ERROR "USE_ARUCO=ON but OpenCV 'aruco' component is missing. Please build OpenCV with opencv_contrib.")
  endif()
  message(STATUS "aruco: ENABLED (OpenCV=${OpenCV_VERSION})")
else()
  message(STATUS "aruco: DISABLED")
endif()

message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV libs: ${OpenCV_LIBS}")

# 把 USE_ARUCO 作为缓存变量传下去，供 src/ CMakeLists 或代码条件编译使用
set(USE_ARUCO ${USE_ARUCO} CACHE BOOL "Enable aruco" FORCE)

# ===========================
# 安装/导出配置
# ===========================
include(CMakePackageConfigHelpers)

set(STELLA_VSLAM_GENERATED_DIR  ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(STELLA_VSLAM_VERSION_CONFIG ${STELLA_VSLAM_GENERATED_DIR}/${PROJECT_NAME}ConfigVersion.cmake)
set(STELLA_VSLAM_PROJECT_CONFIG ${STELLA_VSLAM_GENERATED_DIR}/${PROJECT_NAME}Config.cmake)
set(STELLA_VSLAM_TARGETS_EXPORT_NAME ${PROJECT_NAME}Targets)
set(STELLA_VSLAM_CONFIG_INSTALL_DIR  lib/cmake/${PROJECT_NAME})
set(STELLA_VSLAM_NAMESPACE           "${PROJECT_NAME}::")
set(STELLA_VSLAM_VERSION             0.3.11)

write_basic_package_version_file(
  ${STELLA_VSLAM_VERSION_CONFIG}
  VERSION      ${STELLA_VSLAM_VERSION}
  COMPATIBILITY SameMajorVersion
)

configure_file(${PROJECT_SOURCE_DIR}/cmake/Config.cmake.in
               ${STELLA_VSLAM_PROJECT_CONFIG} @ONLY)

install(FILES ${STELLA_VSLAM_VERSION_CONFIG} ${STELLA_VSLAM_PROJECT_CONFIG}
        DESTINATION ${STELLA_VSLAM_CONFIG_INSTALL_DIR})

install(EXPORT ${STELLA_VSLAM_TARGETS_EXPORT_NAME}
        NAMESPACE  ${STELLA_VSLAM_NAMESPACE}
        DESTINATION ${STELLA_VSLAM_CONFIG_INSTALL_DIR})

# 安装路径（库/头）
set(RUNTIME_DESTINATION bin)
set(LIBRARY_DESTINATION lib)
set(ARCHIVE_DESTINATION lib)
set(INCLUDES_DESTINATION include)

# ===========================
# 子目录
# ===========================
add_subdirectory(src)

if(BUILD_EXAMPLES)
  add_subdirectory(example)
endif()
