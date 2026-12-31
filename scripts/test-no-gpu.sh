#!/bin/sh
# Build the workspace and run every test on Linux, without a GPU or the CUDA toolkit.
# Extra arguments go to `cargo test`.
#
# The CUDA kernels are replaced by stand-ins, so this checks the Rust code only. On macOS:
#   docker run --rm -v "$PWD:/src" -w /src rust:1.100.1-slim-bookworm scripts/test-no-gpu.sh
set -eu
cd "$(dirname "$0")/.."

# A separate target folder, so a real build never picks up the empty kernels.
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/no-gpu}"
stub="$CARGO_TARGET_DIR/cuda-stub"
mkdir -p "$stub/bin" "$stub/lib64"
cp scripts/stub-nvcc.sh "$stub/bin/nvcc"
chmod +x "$stub/bin/nvcc"
for lib in cublas stdc++; do
    echo | cc -shared -x c - -o "$stub/lib64/lib$lib.so"
done
# The Rust code still refers to every kernel function, and some systems look them all up at start.
# So define each one. A test that really calls one stops with its name. Only pinned memory works: it is ordinary memory.
{
    echo '#include <stdio.h>'
    echo '#include <stdlib.h>'
    echo 'int glimmer_cuda_host_alloc_pinned(void **p, size_t n) { *p = calloc(n, 1); return *p == NULL; }'
    echo 'int glimmer_cuda_host_free_pinned(void *p) { free(p); return 0; }'
    sed -n -e '/glimmer_cuda_host_.*_pinned/d' -e 's/^ *pub fn \(glimmer_[A-Za-z0-9_]*\).*/int \1(void) { fputs("\1 needs a GPU\\n", stderr); abort(); }/p' \
        crates/glimmer-cuda/src/ffi.rs
} | cc -shared -fPIC -x c - -o "$stub/lib64/libcudart.so"

export CUDA_HOME="$stub"
export LD_LIBRARY_PATH="$stub/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec cargo test --workspace --locked "$@"
