#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_ROOT="${BUILD_ROOT:-${REPO_DIR}/build}"
DEPS_ROOT="${BUILD_ROOT}/deps"
MAIN_BUILD_DIR="${BUILD_ROOT}/main"
CERES_ROOT="${DEPS_ROOT}/ceres"
CERES_PREFIX="${CERES_ROOT}/usr"
FBOW_BUILD_DIR="${DEPS_ROOT}/fbow-build"
FBOW_PREFIX="${DEPS_ROOT}/fbow/usr"
G2O_SOURCE_DIR="${DEPS_ROOT}/g2o-src"
G2O_BUILD_DIR="${DEPS_ROOT}/g2o-build"
G2O_PREFIX="${DEPS_ROOT}/g2o/usr"
G2O_COMMIT="ed40a5bb028566fd56a78fd7b04921b613492d6f"
PANGOLIN_SOURCE_DIR="${DEPS_ROOT}/pangolin-src"
PANGOLIN_BUILD_DIR="${DEPS_ROOT}/pangolin-build"
PANGOLIN_PREFIX="${DEPS_ROOT}/pangolin/usr"
PANGOLIN_COMMIT="eab3d3449a33a042b1ee7225e1b8b593b1b21e3e"
BUILD_JOBS="${BUILD_JOBS:-4}"
PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"

required_commands=(cmake g++ git dpkg-deb apt-get)
for command_name in "${required_commands[@]}"; do
    if ! command -v "${command_name}" >/dev/null 2>&1; then
        echo "Missing required command: ${command_name}" >&2
        exit 2
    fi
done

required_packages=(
    build-essential
    pkg-config
    cmake
    git
    libatlas-base-dev
    libsuitesparse-dev
    libeigen3-dev
    libyaml-cpp-dev
    libopencv-dev
    libsqlite3-dev
    libgoogle-glog-dev
    libgflags-dev
    libglew-dev
    libgl1-mesa-dev
    python3-venv
    python3-pip
)
missing_packages=()
for package_name in "${required_packages[@]}"; do
    if ! dpkg-query -W -f='${Status}' "${package_name}" 2>/dev/null | grep -q 'ok installed'; then
        missing_packages+=("${package_name}")
    fi
done
if (( ${#missing_packages[@]} > 0 )); then
    echo "Install the missing Ubuntu packages first:" >&2
    printf '  sudo apt install' >&2
    printf ' %q' "${missing_packages[@]}" >&2
    printf '\n' >&2
    exit 2
fi

unset PYTHONPATH
export PYTHONNOUSERSITE=1
if [[ ! -x "${REPO_DIR}/.venv/bin/python" ]] || \
   ! "${REPO_DIR}/.venv/bin/python" -m pip --version >/dev/null 2>&1; then
    # Ubuntu can provide the venv module without ensurepip.  Bootstrap pip from
    # the apt-managed system copy, then upgrade the copy inside the venv.
    "${PYTHON_BIN}" -m venv --without-pip --clear "${REPO_DIR}/.venv"
    PYTHONPATH=/usr/lib/python3/dist-packages \
        "${REPO_DIR}/.venv/bin/python" -m pip install --upgrade pip
fi
"${REPO_DIR}/.venv/bin/python" -m pip install --upgrade pip
"${REPO_DIR}/.venv/bin/python" -m pip install -r "${REPO_DIR}/requirements.txt"

mkdir -p "${DEPS_ROOT}"

if [[ ! -f "${CERES_PREFIX}/lib/cmake/Ceres/CeresConfig.cmake" ]]; then
    CERES_DOWNLOAD_DIR="${CERES_ROOT}/packages"
    mkdir -p "${CERES_DOWNLOAD_DIR}"
    pushd "${CERES_DOWNLOAD_DIR}" >/dev/null
    apt-get download libceres-dev libceres2
    for package_file in ./*.deb; do
        dpkg-deb --extract "${package_file}" "${CERES_ROOT}"
    done
    popd >/dev/null
fi

if [[ ! -f "${FBOW_PREFIX}/share/cmake/fbow/fbowConfig.cmake" ]]; then
    cmake -S "${REPO_DIR}/3rd/FBoW" -B "${FBOW_BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${FBOW_PREFIX}" \
        -DBUILD_SHARED_LIBS=ON \
        -DBUILD_TESTS=OFF \
        -DBUILD_UTILS=OFF \
        -DUSE_OWN_EIGEN3=OFF
    cmake --build "${FBOW_BUILD_DIR}" --target install -j"${BUILD_JOBS}"
fi

if [[ ! -d "${G2O_SOURCE_DIR}/.git" ]]; then
    git clone https://github.com/RainerKuemmerle/g2o.git "${G2O_SOURCE_DIR}"
fi
git -C "${G2O_SOURCE_DIR}" checkout --detach "${G2O_COMMIT}"
if [[ ! -f "${G2O_PREFIX}/lib/cmake/g2o/g2oConfig.cmake" ]]; then
    cmake -S "${G2O_SOURCE_DIR}" -B "${G2O_BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${G2O_PREFIX}" \
        -DBUILD_SHARED_LIBS=ON \
        -DBUILD_UNITTESTS=OFF \
        -DG2O_USE_CHOLMOD=OFF \
        -DG2O_USE_CSPARSE=ON \
        -DG2O_USE_OPENGL=OFF \
        -DG2O_USE_OPENMP=OFF \
        -DG2O_BUILD_APPS=OFF \
        -DG2O_BUILD_EXAMPLES=OFF \
        -DG2O_BUILD_LINKED_APPS=OFF
    cmake --build "${G2O_BUILD_DIR}" --target install -j"${BUILD_JOBS}"
fi

if [[ ! -d "${PANGOLIN_SOURCE_DIR}/.git" ]]; then
    git clone https://github.com/stevenlovegrove/Pangolin.git "${PANGOLIN_SOURCE_DIR}"
fi
git -C "${PANGOLIN_SOURCE_DIR}" checkout --detach "${PANGOLIN_COMMIT}"
if [[ ! -f "${PANGOLIN_PREFIX}/lib/cmake/Pangolin/PangolinConfig.cmake" ]]; then
    cmake -S "${PANGOLIN_SOURCE_DIR}" -B "${PANGOLIN_BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX="${PANGOLIN_PREFIX}" \
        -DBUILD_EXAMPLES=OFF \
        -DBUILD_PANGOLIN_DEPTHSENSE=OFF \
        -DBUILD_PANGOLIN_FFMPEG=OFF \
        -DBUILD_PANGOLIN_LIBDC1394=OFF \
        -DBUILD_PANGOLIN_LIBJPEG=OFF \
        -DBUILD_PANGOLIN_LIBOPENEXR=OFF \
        -DBUILD_PANGOLIN_LIBPNG=OFF \
        -DBUILD_PANGOLIN_LIBTIFF=OFF \
        -DBUILD_PANGOLIN_LIBUVC=OFF \
        -DBUILD_PANGOLIN_LZ4=OFF \
        -DBUILD_PANGOLIN_OPENNI=OFF \
        -DBUILD_PANGOLIN_OPENNI2=OFF \
        -DBUILD_PANGOLIN_PLEORA=OFF \
        -DBUILD_PANGOLIN_PYTHON=OFF \
        -DBUILD_PANGOLIN_TELICAM=OFF \
        -DBUILD_PANGOLIN_UVC_MEDIAFOUNDATION=OFF \
        -DBUILD_PANGOLIN_V4L=OFF \
        -DBUILD_PANGOLIN_ZSTD=OFF
    cmake --build "${PANGOLIN_BUILD_DIR}" --target install -j"${BUILD_JOBS}"
fi

RUNTIME_RPATH="${CERES_PREFIX}/lib;${FBOW_PREFIX}/lib;${G2O_PREFIX}/lib;${PANGOLIN_PREFIX}/lib"
cmake -S "${REPO_DIR}" -B "${MAIN_BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DBUILD_EXAMPLES=ON \
    -DUSE_ARUCO=OFF \
    -DUSE_PANGOLIN_VIEWER=ON \
    -DCeres_DIR="${CERES_PREFIX}/lib/cmake/Ceres" \
    -Dfbow_DIR="${FBOW_PREFIX}/share/cmake/fbow" \
    -Dg2o_DIR="${G2O_PREFIX}/lib/cmake/g2o" \
    -DPangolin_DIR="${PANGOLIN_PREFIX}/lib/cmake/Pangolin" \
    -DCMAKE_BUILD_RPATH="${RUNTIME_RPATH}"
cmake --build "${MAIN_BUILD_DIR}" --target run_euroc_slam_with_line -j"${BUILD_JOBS}"

echo "Python environment: ${REPO_DIR}/.venv"
echo "C++ build and local dependencies: ${BUILD_ROOT}"
echo "Executable: ${MAIN_BUILD_DIR}/run_euroc_slam_with_line"
