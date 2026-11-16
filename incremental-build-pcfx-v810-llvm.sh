#!/usr/bin/env bash
# Incremental build of the PC-FX V810 LLVM toolchain.
# Reuses the existing build directory: only changed files are recompiled,
# relinked, and installed. Refuses to run if the build tree is missing;
# use build-pcfx-v810-llvm.sh for the initial full build.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUTPUT_DIR="${SCRIPT_DIR}/pcfx-v810-llvm"
BUILD_DIR="${OUTPUT_DIR}/build"
INSTALL_DIR="${OUTPUT_DIR}/install"
JOBS="${JOBS:-$(nproc)}"

for tool in cmake ninja; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    printf 'Required build tool not found: %s\n' "${tool}" >&2
    exit 1
  fi
done

if [[ ! -f "${BUILD_DIR}/build.ninja" || ! -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
  printf 'No configured build directory found at:\n  %s\n' "${BUILD_DIR}" >&2
  printf 'Run the full build first: %s\n' "${SCRIPT_DIR}/build-pcfx-v810-llvm.sh" >&2
  exit 1
fi

CACHED_SOURCE_DIR="$(sed -n 's/^CMAKE_HOME_DIRECTORY:INTERNAL=//p' "${BUILD_DIR}/CMakeCache.txt")"
if [[ -n "${CACHED_SOURCE_DIR}" && "${CACHED_SOURCE_DIR}" != "${SCRIPT_DIR}/llvm" ]]; then
  printf 'Build directory was configured for a different source tree:\n' >&2
  printf '  expected: %s\n  actual:   %s\n' "${SCRIPT_DIR}/llvm" "${CACHED_SOURCE_DIR}" >&2
  printf 'Run the full build to reconfigure: %s\n' "${SCRIPT_DIR}/build-pcfx-v810-llvm.sh" >&2
  exit 1
fi

printf 'Incremental build using existing tree:\n  %s\n\n' "${BUILD_DIR}"
cmake --build "${BUILD_DIR}" --target install --parallel "${JOBS}"

printf '\nPC-FX V810 LLVM toolchain updated at:\n%s\n' "${INSTALL_DIR}"
