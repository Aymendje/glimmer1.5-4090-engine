#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA_CHECK(expr)                                                                        \
    do {                                                                                        \
        cudaError_t _err = (expr);                                                              \
        if (_err != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                  \
                         cudaGetErrorString(_err));                                             \
            cudaGetLastError(); /* reported here, so don't report it again at the next sync */  \
            return -1;                                                                          \
        }                                                                                       \
    } while (0)

#define CUBLAS_CHECK(expr)                                                                      \
    do {                                                                                        \
        cublasStatus_t _st = (expr);                                                            \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                                     \
            std::fprintf(stderr, "cuBLAS error %s:%d: status=%d\n", __FILE__, __LINE__,         \
                         static_cast<int>(_st));                                                \
            return -2;                                                                          \
        }                                                                                       \
    } while (0)

// Vocabulary ID of each row of the output matrix. With a draft shortlist the matrix is stored as `hot`
// ordinary tokens, then the special ones (IDs from `special`), then the rest from row `cold` on. Equal
// scores are ranked by ID, so every ranking step has to use the ID and not the row.
struct GlimmerVocabOrder {
    int hot;
    int cold;
    int special;
#ifdef __CUDACC__
    __device__ __forceinline__ uint32_t id(int row) const {
        if (row < hot) return static_cast<uint32_t>(row);
        return static_cast<uint32_t>(row < cold ? row + (special - hot) : row - (cold - hot));
    }
#endif
};

extern "C" {

struct GlimmerDeviceInfo {
    char name[128];
    int sm_major;
    int sm_minor;
    int sm_count;
    int l2_bytes;
    int shared_mem_per_sm;
    uint64_t total_vram_bytes;
};

struct GlimmerBwResult {
    double gddr_copy_gb_s;
    double pcie_h2d_gb_s;
    double pcie_d2h_gb_s;
    double kv_1m_park_ms;
    double kv_1m_restore_ms;
};

struct GlimmerGemmResult {
    int m;
    int n;
    int k;
    double median_us;
    double p95_us;
    double eff_gb_s;
    double eff_tflops;
    double max_abs_err;
    double rel_l2_err;
};

struct GlimmerFusedOpsResult {
    int batch;
    double unfused_eager_us;
    double fused_eager_us;
    double fused_graph_us;
    double max_abs_err;
};

struct GlimmerFlashDecodeResult {
    int ctx_len;
    double single_layer_us;
    double all_13_layers_ms;
    double eff_gb_s;
    double max_abs_err;
    double rel_l2_err;
};

struct GlimmerExl3Result {
    int m;
    int n;
    int k;
    int k2;
    double median_us;
    double p95_us;
    double eff_gb_s;
    double eff_tflops;
    double max_abs_err;
    double rel_l2_err;
};

} // extern "C"

/// Exact `q4_0` block (32 values in 18 bytes: 1 fp16 scale + 16 packed bytes).
struct __attribute__((packed)) Q4_0Block {
    __half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q4_0Block) == 18, "Q4_0Block must be 18 bytes");

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

/// Angle of rotary pair `i` (0..63) at token `pos`, reduced to [0, 2*pi).
/// A float holds the angle itself to only 0.008 rad at 131K tokens and 0.06 rad near 1M. Counting whole
/// turns in double precision and dropping them keeps the result exact to float precision at any position.
/// `step` is `rope_base^(-1/64)`, from `rope_step`.
__host__ __device__ __forceinline__ float rope_angle(int pos, int i, double step) {
    double freq = 1.0;
    for (double p = step; i != 0; i >>= 1, p *= p) {
        if (i & 1) freq *= p;
    }
    double turns = static_cast<double>(pos) * freq * 0.15915494309189535; // 1 / (2*pi)
    return static_cast<float>((turns - floor(turns)) * 6.283185307179586);
}

inline double rope_step(float rope_base) {
    return std::pow(static_cast<double>(rope_base), -1.0 / 64.0);
}

/// 100 MiB L2 cache flusher (> AD102's 72 MiB L2) so single-matrix timings reflect true cold-DRAM latency.
struct L2Flusher {
    void* buf = nullptr;
    size_t bytes = 100ULL * 1024 * 1024;

    int init() {
        CUDA_CHECK(cudaMalloc(&buf, bytes));
        return 0;
    }
    void flush(cudaStream_t stream) {
        if (buf) cudaMemsetAsync(buf, 0, bytes, stream);
    }
    void destroy() {
        if (buf) {
            cudaFree(buf);
            buf = nullptr;
        }
    }
};

/// Measure median and p95 latency (in microseconds) using CUDA Events.
/// When `flusher != nullptr`, flushes L2 outside the timed window before every iteration (true cold-DRAM timing).
template <typename Fn>
static int bench_cuda_us(cudaStream_t stream, int warmup, int iters, Fn&& fn,
                         double& out_median_us, double& out_p95_us,
                         L2Flusher* flusher = nullptr) {
    for (int i = 0; i < warmup; ++i) {
        if (flusher) flusher->flush(stream);
        fn();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    std::vector<float> times_ms;
    times_ms.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        if (flusher) flusher->flush(stream);
        CUDA_CHECK(cudaEventRecord(ev_start, stream));
        fn();
        CUDA_CHECK(cudaEventRecord(ev_stop, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        times_ms.push_back(ms);
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    std::sort(times_ms.begin(), times_ms.end());
    out_median_us = static_cast<double>(times_ms[iters / 2]) * 1000.0;
    int p95_idx = std::min(iters - 1, static_cast<int>(iters * 0.95));
    out_p95_us = static_cast<double>(times_ms[p95_idx]) * 1000.0;
    return 0;
}
