#!/bin/bash
set -e

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
BUILD_DIR="${DIR}/build"
INSTALL_DIR="${DIR}"

BUILD_TYPE="${1:-Release}"
BUILD_TESTS="${2:-OFF}"

echo "=== Building infer_router C++ extension ==="
echo "Build type: ${BUILD_TYPE}"
echo "Build tests: ${BUILD_TESTS}"
echo "Source dir: ${DIR}"
echo "Build dir: ${BUILD_DIR}"

mkdir -p "${BUILD_DIR}"

cmake -S "${DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
    -DBUILD_TESTING="${BUILD_TESTS}" \
    -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}"

cmake --build "${BUILD_DIR}" -j$(nproc)

if [ "${BUILD_TESTS}" = "ON" ]; then
    echo ""
    echo "=== Running tests ==="
    cd "${BUILD_DIR}"
    ctest --output-on-failure
fi

echo ""
echo "=== Build completed ==="
echo "Shared library: ${BUILD_DIR}/libinfer_router.so"
echo ""
echo "To install to ${INSTALL_DIR}, run:"
echo "  cmake --install ${BUILD_DIR}"
