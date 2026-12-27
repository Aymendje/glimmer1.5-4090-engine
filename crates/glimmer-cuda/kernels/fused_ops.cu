#include "common.cuh"

namespace {

__global__ void init_f16_buf(__half* p, size_t n, uint32_t seed) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u + seed;
        float v = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        p[i] = __float2half(v);
    }
}

__global__ void residual_add_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                                    __half* __restrict__ out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = __float2half(__half2float(a[i]) + __half2float(b[i]));
    }
}

__global__ void rmsnorm_kernel(const __half* __restrict__ x, const __half* __restrict__ w,
                               __half* __restrict__ out, int D, float eps) {
    int row = blockIdx.x;
    const __half* xr = x + static_cast<size_t>(row) * D;
    __half* orow = out + static_cast<size_t>(row) * D;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = __half2float(xr[i]);
        sum_sq += v * v;
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        orow[i] = __float2half(__half2float(xr[i]) * inv * __half2float(w[i]));
    }
}

__global__ void fused_residual_rmsnorm_kernel(
    __half* __restrict__ residual,
    const __half* __restrict__ delta,
    const __half* __restrict__ w,
    __half* __restrict__ norm_out,
    int D, float eps
) {
    int row = blockIdx.x;
    __half* res_r = residual + static_cast<size_t>(row) * D;
    const __half* del_r = delta + static_cast<size_t>(row) * D;
    __half* out_r = norm_out + static_cast<size_t>(row) * D;

    // Vectorized half2 pass: add residual+delta in place AND accumulate sum-of-squares in one read!
    int D2 = D >> 1;
    __half2* res2 = reinterpret_cast<__half2*>(res_r);
    const __half2* del2 = reinterpret_cast<const __half2*>(del_r);
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < D2; i += blockDim.x) {
        float2 a = __half22float2(res2[i]);
        float2 b = __half22float2(del2[i]);
        float r0 = a.x + b.x, r1 = a.y + b.y;
        res2[i] = __floats2half2_rn(r0, r1);
        sum_sq = fmaf(r0, r0, sum_sq);
        sum_sq = fmaf(r1, r1, sum_sq);
    }
    sum_sq = warp_reduce_sum(sum_sq);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(D) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    const __half2* w2 = reinterpret_cast<const __half2*>(w);
    __half2* out2 = reinterpret_cast<__half2*>(out_r);
    for (int i = threadIdx.x; i < D2; i += blockDim.x) {
        float2 r = __half22float2(res2[i]);
        float2 ww = __half22float2(w2[i]);
        out2[i] = __floats2half2_rn(r.x * inv * ww.x, r.y * inv * ww.y);
    }
}

__global__ void silu_kernel(const __half* __restrict__ g, __half* __restrict__ tmp, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = __half2float(g[i]);
        tmp[i] = __float2half(v / (1.0f + expf(-v)));
    }
}

__global__ void mul_kernel(const __half* __restrict__ a, const __half* __restrict__ b, __half* __restrict__ out, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        out[i] = __float2half(__half2float(a[i]) * __half2float(b[i]));
    }
}

__global__ void fused_swiglu_h2_kernel(
    const __half2* __restrict__ gate,
    const __half2* __restrict__ up,
    __half2* __restrict__ out,
    int N2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N2) {
        float2 g = __half22float2(gate[i]);
        float2 u = __half22float2(up[i]);
        float o0 = (g.x / (1.0f + expf(-g.x))) * u.x;
        float o1 = (g.y / (1.0f + expf(-g.y))) * u.y;
        out[i] = __floats2half2_rn(o0, o1);
    }
}

} // namespace

extern "C" int glimmer_bench_fused_ops(int batch, GlimmerFusedOpsResult* out) {
    constexpr int LAYERS = 52;
    constexpr int D = 6656;
    constexpr int FF = 19968;
    constexpr float EPS = 1e-6f;

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const size_t bd = static_cast<size_t>(batch) * D;
    const size_t bff = static_cast<size_t>(batch) * FF;

    __half *d_res = nullptr, *d_res2 = nullptr, *d_delta = nullptr, *d_w = nullptr;
    __half *d_norm = nullptr, *d_norm_ref = nullptr;
    __half *d_gate = nullptr, *d_up = nullptr, *d_tmp = nullptr, *d_ff_out = nullptr;

    CUDA_CHECK(cudaMalloc(&d_res, bd * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_res2, bd * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_delta, bd * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_w, D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_norm, bd * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_norm_ref, bd * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gate, bff * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_up, bff * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_tmp, bff * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ff_out, bff * sizeof(__half)));

    init_f16_buf<<<(bd + 255) / 256, 256, 0, stream>>>(d_res, bd, 11);
    init_f16_buf<<<(bd + 255) / 256, 256, 0, stream>>>(d_delta, bd, 23);
    init_f16_buf<<<(D + 255) / 256, 256, 0, stream>>>(d_w, D, 37);
    init_f16_buf<<<(bff + 255) / 256, 256, 0, stream>>>(d_gate, bff, 41);
    init_f16_buf<<<(bff + 255) / 256, 256, 0, stream>>>(d_up, bff, 59);
    CUDA_CHECK(cudaMemcpyAsync(d_res2, d_res, bd * sizeof(__half), cudaMemcpyDeviceToDevice, stream));

    // Parity check: 1 step of unfused residual+rmsnorm vs fused_residual_rmsnorm.
    residual_add_kernel<<<(bd + 255) / 256, 256, 0, stream>>>(d_res, d_delta, d_res, static_cast<int>(bd));
    rmsnorm_kernel<<<batch, 256, 0, stream>>>(d_res, d_w, d_norm_ref, D, EPS);
    fused_residual_rmsnorm_kernel<<<batch, 256, 0, stream>>>(d_res2, d_delta, d_w, d_norm, D, EPS);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__half> h_ref(bd), h_got(bd);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_norm_ref, bd * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_norm, bd * sizeof(__half), cudaMemcpyDeviceToHost));
    double max_abs = 0.0;
    for (size_t i = 0; i < bd; ++i) {
        double d = std::abs(static_cast<double>(__half2float(h_ref[i])) - static_cast<double>(__half2float(h_got[i])));
        if (d > max_abs) max_abs = d;
    }

    auto run_unfused = [&]() {
        for (int l = 0; l < LAYERS; ++l) {
            residual_add_kernel<<<(bd + 255) / 256, 256, 0, stream>>>(d_res, d_delta, d_res, static_cast<int>(bd));
            rmsnorm_kernel<<<batch, 256, 0, stream>>>(d_res, d_w, d_norm, D, EPS);
            residual_add_kernel<<<(bd + 255) / 256, 256, 0, stream>>>(d_res, d_delta, d_res, static_cast<int>(bd));
            rmsnorm_kernel<<<batch, 256, 0, stream>>>(d_res, d_w, d_norm, D, EPS);
            silu_kernel<<<(bff + 255) / 256, 256, 0, stream>>>(d_gate, d_tmp, static_cast<int>(bff));
            mul_kernel<<<(bff + 255) / 256, 256, 0, stream>>>(d_tmp, d_up, d_ff_out, static_cast<int>(bff));
        }
    };

    auto run_fused = [&]() {
        for (int l = 0; l < LAYERS; ++l) {
            fused_residual_rmsnorm_kernel<<<batch, 256, 0, stream>>>(d_res2, d_delta, d_w, d_norm, D, EPS);
            fused_residual_rmsnorm_kernel<<<batch, 256, 0, stream>>>(d_res2, d_delta, d_w, d_norm, D, EPS);
            fused_swiglu_h2_kernel<<<(bff / 2 + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const __half2*>(d_gate),
                reinterpret_cast<const __half2*>(d_up),
                reinterpret_cast<__half2*>(d_ff_out),
                static_cast<int>(bff / 2));
        }
    };

    double unfused_us = 0.0, fused_us = 0.0, graph_us = 0.0, p95 = 0.0;
    int rc = bench_cuda_us(stream, 8, 40, run_unfused, unfused_us, p95);
    if (rc != 0) return rc;
    rc = bench_cuda_us(stream, 8, 40, run_fused, fused_us, p95);
    if (rc != 0) return rc;

    // Capture all 52 layers of fused ops into a single CUDA Graph.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    run_fused();
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    rc = bench_cuda_us(
        stream, 8, 40,
        [&]() { cudaGraphLaunch(exec, stream); },
        graph_us, p95);
    if (rc != 0) return rc;

    out->batch = batch;
    out->unfused_eager_us = unfused_us;
    out->fused_eager_us = fused_us;
    out->fused_graph_us = graph_us;
    out->max_abs_err = max_abs;

    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaFree(d_res));
    CUDA_CHECK(cudaFree(d_res2));
    CUDA_CHECK(cudaFree(d_delta));
    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_norm));
    CUDA_CHECK(cudaFree(d_norm_ref));
    CUDA_CHECK(cudaFree(d_gate));
    CUDA_CHECK(cudaFree(d_up));
    CUDA_CHECK(cudaFree(d_tmp));
    CUDA_CHECK(cudaFree(d_ff_out));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
