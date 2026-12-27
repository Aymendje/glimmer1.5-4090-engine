FROM nvidia/cuda:13.5.0-devel-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    PATH="/root/.cargo/bin:/usr/local/cuda/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        curl \
        pkg-config \
    && rm -rf /var/lib/apt/lists/* \
    && curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
       | sh -s -- -y --default-toolchain stable --profile minimal

WORKDIR /src
COPY Cargo.toml README.md ./
COPY crates ./crates

# Run unit tests across glimmer-core, glimmer-runtime, and glimmer-server, then build sm_89 release binaries.
RUN LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}" \
    cargo test -p glimmer-core -p glimmer-runtime -p glimmer-server \
    && cargo build --release --bin glimmer-bench --bin glimmer-cli --bin glimmer-server

FROM nvidia/cuda:13.5.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        ffmpeg \
        poppler-utils \
        unzip \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/glimmer-server /usr/local/bin/glimmer-server
COPY --from=builder /src/target/release/glimmer-cli /usr/local/bin/glimmer-cli
COPY --from=builder /src/target/release/glimmer-bench /usr/local/bin/glimmer-bench

# TODO(security): Container runs as UID 0 by default for compatibility with host bind-mounted
# /slots snapshot directories; deployments may override with `user: "1000:1000"` once /slots is chowned.
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/glimmer-server"]
CMD ["--model-dir", "/models", "--host", "0.0.0.0", "--port", "8080", "--max-ctx", "1048576", "--ubatch", "1024"]
