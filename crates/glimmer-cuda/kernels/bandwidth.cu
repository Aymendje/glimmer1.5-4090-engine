#include "common.cuh"
#include <cstring>

namespace {

__global__ void copy_uint4_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = src[i];
    }
}

} // namespace

extern "C" int glimmer_get_device_info(int device_id, GlimmerDeviceInfo* out) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    std::memset(out, 0, sizeof(*out));
    std::strncpy(out->name, prop.name, sizeof(out->name) - 1);
    out->sm_major = prop.major;
    out->sm_minor = prop.minor;
    out->sm_count = prop.multiProcessorCount;
    out->l2_bytes = prop.l2CacheSize;
    out->shared_mem_per_sm = static_cast<int>(prop.sharedMemPerMultiprocessor);
    out->total_vram_bytes = static_cast<uint64_t>(prop.totalGlobalMem);
    return 0;
}

extern "C" int glimmer_bench_bandwidth(GlimmerBwResult* out) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // 1. GDDR6X sustained copy bandwidth on 256 MiB buffers (3.5x larger than Ada's 72 MB L2).
    const size_t copy_bytes = 256ULL * 1024 * 1024;
    const size_t n_u4 = copy_bytes / sizeof(uint4);
    uint4 *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, copy_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, copy_bytes));
    CUDA_CHECK(cudaMemsetAsync(d_a, 0x5A, copy_bytes, stream));
    CUDA_CHECK(cudaMemsetAsync(d_b, 0x00, copy_bytes, stream));

    double med_us = 0.0, p95_us = 0.0;
    int rc = bench_cuda_us(
        stream, 10, 40,
        [&]() { copy_uint4_kernel<<<1024, 256, 0, stream>>>(d_a, d_b, n_u4); },
        med_us, p95_us);
    if (rc != 0) return rc;
    // Copy touches read + write = 2 * copy_bytes.
    out->gddr_copy_gb_s = (2.0 * static_cast<double>(copy_bytes)) / (med_us * 1e-6) / 1e9;

    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));

    // 2. PCIe 4.0 x16 pinned DDR4 <-> VRAM DMA bandwidth (512 MiB).
    const size_t dma_bytes = 512ULL * 1024 * 1024;
    void *h_pinned = nullptr, *d_dma = nullptr;
    CUDA_CHECK(cudaHostAlloc(&h_pinned, dma_bytes, cudaHostAllocDefault));
    CUDA_CHECK(cudaMalloc(&d_dma, dma_bytes));
    std::memset(h_pinned, 0x3C, dma_bytes);

    double h2d_us = 0.0, d2h_us = 0.0;
    rc = bench_cuda_us(
        stream, 4, 15,
        [&]() { cudaMemcpyAsync(d_dma, h_pinned, dma_bytes, cudaMemcpyHostToDevice, stream); },
        h2d_us, p95_us);
    if (rc != 0) return rc;

    rc = bench_cuda_us(
        stream, 4, 15,
        [&]() { cudaMemcpyAsync(h_pinned, d_dma, dma_bytes, cudaMemcpyDeviceToHost, stream); },
        d2h_us, p95_us);
    if (rc != 0) return rc;

    out->pcie_h2d_gb_s = static_cast<double>(dma_bytes) / (h2d_us * 1e-6) / 1e9;
    out->pcie_d2h_gb_s = static_cast<double>(dma_bytes) / (d2h_us * 1e-6) / 1e9;

    // Glimmer 1.5 global q4_0 KV at 1,048,576 tokens = 3.65625 GiB (3,925,868,544 bytes).
    const double kv_1m_bytes = 3744.0 * 1048576.0;
    out->kv_1m_park_ms = (kv_1m_bytes / (out->pcie_d2h_gb_s * 1e9)) * 1000.0;
    out->kv_1m_restore_ms = (kv_1m_bytes / (out->pcie_h2d_gb_s * 1e9)) * 1000.0;

    CUDA_CHECK(cudaFree(d_dma));
    CUDA_CHECK(cudaFreeHost(h_pinned));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
