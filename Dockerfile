FROM nvidia/cuda:13.5.0-devel-ubuntu24.04 AS builder

ARG RUST_VERSION=1.100.1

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
       | sh -s -- -y --default-toolchain "${RUST_VERSION}" --profile minimal

WORKDIR /src
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates

# Run every test (none needs a GPU), then build the sm_89 release binaries.
RUN LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}" \
    cargo test --locked --workspace \
    && cargo build --locked --release --bin glimmer-bench --bin glimmer-cli --bin glimmer-server

FROM nvidia/cuda:13.5.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        ffmpeg \
        poppler-utils \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /src/target/release/glimmer-server /usr/local/bin/glimmer-server
COPY --from=builder /src/target/release/glimmer-cli /usr/local/bin/glimmer-cli
COPY --from=builder /src/target/release/glimmer-bench /usr/local/bin/glimmer-bench

COPY scripts/docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
COPY LICENSE THIRD_PARTY_NOTICES.txt /usr/share/doc/glimmer/

# The entrypoint starts as root only to make /slots writable, then runs the server as UID 1000.
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["--model-dir", "/models", "--host", "0.0.0.0", "--port", "8080", "--max-ctx", "1048576", "--ubatch", "1024"]
