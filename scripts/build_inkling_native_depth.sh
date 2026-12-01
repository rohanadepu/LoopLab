#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 PINNED_LLAMA_CPP_SOURCE BUILD_DIRECTORY" >&2
  exit 2
fi

repo="$(cd "$(dirname "$0")/.." && pwd)"
source_dir="$(cd "$1" && pwd)"
mkdir -p "$2"
build_dir="$(cd "$2" && pwd)"
patch="$repo/native/inkling-context-depth.patch"
revision=f5e6915c28f10330885fcb9243a93ae98d3115ab
cmake_bin="${LOOPLAB_CMAKE:-cmake}"

if [[ -e "$source_dir/.git" ]] && [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$revision" ]]; then
  echo "Use a dedicated llama.cpp checkout at b12651 ($revision)." >&2
  exit 2
fi
if ! (cd "$source_dir" && git apply --reverse --check "$patch" 2>/dev/null); then
  (cd "$source_dir" && git apply --check "$patch" && git apply "$patch")
fi

"$cmake_bin" -S "$source_dir" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF \
  -DLLAMA_BUILD_APP=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=OFF
"$cmake_bin" --build "$build_dir" --parallel "${LOOPLAB_BUILD_JOBS:-6}" --target llama

lib_dir="$build_dir/bin"
c++ -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror \
  -I "$source_dir/include" -I "$source_dir/src" -I "$source_dir/ggml/include" \
  "$repo/native/inkling_depth.cpp" -L "$lib_dir" -Wl,-rpath,"$lib_dir" \
  -lllama -lggml-base -o "$build_dir/inkling-depth"
echo "$build_dir/inkling-depth"
