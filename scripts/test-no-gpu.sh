#!/bin/sh
# Build the workspace and run every test on Linux, without a GPU or the CUDA toolkit.
# Extra arguments go to `cargo test`.
#
# The CUDA kernels are replaced by empty objects, so this checks the Rust code only. On macOS:
#   docker run --rm -v "$PWD:/src" -w /src rust:1.100.1-slim-bookworm scripts/test-no-gpu.sh
set -eu
cd "$(dirname "$0")/.."

# A separate target folder, so a real build never picks up the empty kernels.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/no-gpu}"
stub="$CARGO_TARGET_DIR/cuda-stub"
mkdir -p "$stub/bin" "$stub/lib64"
cp scripts/stub-nvcc.sh "$stub/bin/nvcc"
chmod +x "$stub/bin/nvcc"
for lib in cudart cublas stdc++; do
    echo | cc -shared -x c - -o "$stub/lib64/lib$lib.so"
done

export CUDA_HOME="$stub"
export RUSTFLAGS="${RUSTFLAGS:-} -C link-arg=-Wl,--unresolved-symbols=ignore-all"
export LD_LIBRARY_PATH="$stub/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec cargo test --workspace --locked "$@"
