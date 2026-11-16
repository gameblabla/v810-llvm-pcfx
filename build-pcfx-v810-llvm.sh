#!/usr/bin/env bash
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

cmake -S "${SCRIPT_DIR}/llvm" -B "${BUILD_DIR}" -G Ninja \
  -DLLVM_DEFAULT_TARGET_TRIPLE="v810-unknown-vb" \
  -DLLVM_ENABLE_DUMP=ON \
  -DLLVM_ENABLE_PROJECTS="clang;lld;lldb" \
  -DLLVM_ENABLE_RUNTIMES="compiler-rt" \
  -DLLVM_RUNTIME_TARGETS="v810-unknown-vb;v830-unknown-generic" \
  -DLLVM_BUILTIN_TARGETS="v810-unknown-vb;v830-unknown-generic" \
  -DBUILTINS_v810-unknown-vb_COMPILER_RT_BAREMETAL_BUILD=ON \
  -DBUILTINS_v810-unknown-vb_COMPILER_RT_BUILD_BUILTINS=ON \
  -DBUILTINS_v810-unknown-vb_COMPILER_RT_BUILD_CRT=OFF \
  -DBUILTINS_v810-unknown-vb_COMPILER_RT_INCLUDE_TESTS=OFF \
  -DBUILTINS_v830-unknown-generic_COMPILER_RT_BAREMETAL_BUILD=ON \
  -DBUILTINS_v830-unknown-generic_COMPILER_RT_BUILD_BUILTINS=ON \
  -DBUILTINS_v830-unknown-generic_COMPILER_RT_BUILD_CRT=OFF \
  -DBUILTINS_v830-unknown-generic_COMPILER_RT_INCLUDE_TESTS=OFF \
  -DLLVM_INCLUDE_TESTS=ON \
  -DCLANG_INCLUDE_TESTS=ON \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
  -DLLVM_INSTALL_UTILS=ON \
  -DLLVM_TARGETS_TO_BUILD="V810"

cmake --build "${BUILD_DIR}" --target install --parallel "${JOBS}"

printf '\nPC-FX V810 LLVM toolchain installed to:\n%s\n' "${INSTALL_DIR}"
