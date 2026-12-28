#include "common.cuh"

namespace {

__global__ void rt_rmsnorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w, // nullable (unweighted RMSNorm for embd_norm!)
    float* __restrict__ out,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * dim;
    float* yr = out + static_cast<size_t>(row) * dim;

    int dim4 = dim >> 2;
    const float4* xr4 = reinterpret_cast<const float4*>(xr);
    float4* yr4 = reinterpret_cast<float4*>(yr);

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
        float4 v = xr4[i];
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    __shared__ float smem[8];
    float wsum = warp_reduce_sum(sum_sq);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = wsum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    if (w != nullptr) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            float4 v = xr4[i];
            float4 ww = __ldg(w4 + i);
            yr4[i] = make_float4(
                v.x * inv_rms * ww.x,
                v.y * inv_rms * ww.y,
                v.z * inv_rms * ww.z,
                v.w * inv_rms * ww.w
            );
        }
    } else {
        for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
            float4 v = xr4[i];
            yr4[i] = make_float4(v.x * inv_rms, v.y * inv_rms, v.z * inv_rms, v.w * inv_rms);
        }
    }
}

__global__ void rt_postnorm_res_add_f32_kernel(
    const float* __restrict__ branch,
    const float* __restrict__ w,
    const float* residual, // may be the same buffer as `out`
    float* out,
    int dim,
    float eps
) {
    int row = blockIdx.x;
    int dim4 = dim >> 2;
    const float4* br4 = reinterpret_cast<const float4*>(branch + static_cast<size_t>(row) * dim);
    const float4* rr4 = reinterpret_cast<const float4*>(residual + static_cast<size_t>(row) * dim);
    const float4* w4  = reinterpret_cast<const float4*>(w);
    float4* yr4       = reinterpret_cast<float4*>(out + static_cast<size_t>(row) * dim);

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
        float4 v = br4[i];
        sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
    }
    __shared__ float smem[8];
    float wsum = warp_reduce_sum(sum_sq);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = wsum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
        float4 b = br4[i];
        float4 ww = __ldg(w4 + i);
        float4 r = rr4[i];
        yr4[i] = make_float4(
            fmaf(b.x * inv_rms, ww.x, r.x),
            fmaf(b.y * inv_rms, ww.y, r.y),
            fmaf(b.z * inv_rms, ww.z, r.z),
            fmaf(b.w * inv_rms, ww.w, r.w)
        );
    }
}

// Fused post-norm + low-rank ABL projection (y = norm(branch) - s * Q (Q^T norm(branch))) + residual add!
// Single fused 2-pass kernel -> zero extra memory bandwidth or cuBLAS calls!
// Q is row-major [dim, k_stride] where active rank kk <= 8.
__global__ void rt_postnorm_abl_res_add_f32_kernel(
    const float* __restrict__ branch,
    const float* __restrict__ w,
    const float* residual, // may be the same buffer as `out`
    const float* __restrict__ Q,
    float* out,
    int dim,
    int kk,
    int k_stride,
    float abl_scale,
    float eps
) {
    int row = blockIdx.x;
    const float* br = branch + static_cast<size_t>(row) * dim;
    const float* rr = residual + static_cast<size_t>(row) * dim;
    float* yr = out + static_cast<size_t>(row) * dim;

    float sum_sq = 0.0f;
    float dot[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = br[i];
        sum_sq = fmaf(v, v, sum_sq);
        float vw = v * __ldg(w + i);
        const float* qi = Q + static_cast<size_t>(i) * k_stride;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < kk) {
                dot[j] = fmaf(vw, __ldg(qi + j), dot[j]);
            }
        }
    }

    __shared__ float smem_sq[8];
    __shared__ float smem_dot[8][8];
    __shared__ float coeff[8];

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_warps = blockDim.x >> 5;

    float wsum = warp_reduce_sum(sum_sq);
    if (lane == 0) smem_sq[wid] = wsum;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j < kk) {
            float wd = warp_reduce_sum(dot[j]);
            if (lane == 0) smem_dot[j][wid] = wd;
        }
    }
    __syncthreads();

    if (wid == 0) {
        float v = (lane < n_warps) ? smem_sq[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem_sq[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_rms = smem_sq[0];

    if (wid == 0) {
        for (int j = 0; j < kk; ++j) {
            float v = (lane < n_warps) ? smem_dot[j][lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) coeff[j] = abl_scale * inv_rms * v;
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float y = br[i] * inv_rms * __ldg(w + i);
        const float* qi = Q + static_cast<size_t>(i) * k_stride;
        float proj = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < kk) {
                proj = fmaf(coeff[j], __ldg(qi + j), proj);
            }
        }
        yr[i] = (y - proj) + rr[i];
    }
}

// Single-block dot product for ABL2 GATE refusal probe on the last prompt token:
// out_scores[gate_idx] = dot(x[last_row], w_gate) + bias
__global__ void rt_abl_gate_dot_f32_kernel(
    const float* __restrict__ x_last,
    const float* __restrict__ w_gate,
    float* __restrict__ out_scores,
    int gate_idx,
    int dim,
    float bias
) {
    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        sum = fmaf(x_last[i], __ldg(w_gate + i), sum);
    }
    __shared__ float smem[8];
    float wsum = warp_reduce_sum(sum);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = wsum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) out_scores[gate_idx] = v + bias;
    }
}

// Per-head QK-RMSNorm (D=128) + LLAMA_ROPE_TYPE_NORM (adjacent pairs (2i, 2i+1)) in one kernel!
// Grid: dim3(32 + 2 = 34 heads, seq_len), Block: 64 threads (1 thread per pair (2i, 2i+1)!)
__global__ void rt_qk_norm_rope_f32_kernel(
    float* __restrict__ Q,          // [seq_len, 32, 128]
    float* __restrict__ K,          // [seq_len, 2, 128]
    const float* __restrict__ q_w,  // [128]
    const float* __restrict__ k_w,  // [128]
    int start_pos,
    const int* __restrict__ d_pos,         // nullable; if non-null, overrides start_pos (CUDA Graph friendly!)
    const int* __restrict__ d_tree_depths, // nullable; if non-null, per-row depth offset for DDTree verify!
    int apply_rope,
    double rope_step_f64,
    float eps
) {
    int h = blockIdx.x; // 0..31 -> Q, 32..33 -> K
    int t = blockIdx.y;
    int pair = threadIdx.x; // 0..63

    float* vec = (h < 32)
        ? (Q + (static_cast<size_t>(t) * 32 + h) * 128)
        : (K + (static_cast<size_t>(t) * 2 + (h - 32)) * 128);
    const float* w = (h < 32) ? q_w : k_w;

    float v0 = vec[pair * 2];
    float v1 = vec[pair * 2 + 1];
    float sq = v0 * v0 + v1 * v1;

    // Reduce across 64 threads (2 warps)
    __shared__ float smem[2];
    float wsum = warp_reduce_sum(sq);
    int wid = pair >> 5;
    int lane = pair & 31;
    if (lane == 0) smem[wid] = wsum;
    __syncthreads();
    float inv_rms = rsqrtf((smem[0] + smem[1]) / 128.0f + eps);

    v0 = v0 * inv_rms * __ldg(w + pair * 2);
    v1 = v1 * inv_rms * __ldg(w + pair * 2 + 1);

    if (apply_rope) {
        int dt = (d_tree_depths != nullptr) ? d_tree_depths[t] : t;
        int pos = (d_pos != nullptr) ? (*d_pos + dt) : (start_pos + dt);
        float angle = rope_angle(pos, pair, rope_step_f64);
        float c, s;
        __sincosf(angle, &s, &c);
        float r0 = v0 * c - v1 * s;
        float r1 = v0 * s + v1 * c;
        v0 = r0;
        v1 = r1;
    }

    vec[pair * 2]     = v0;
    vec[pair * 2 + 1] = v1;
}

// Batched QK-Norm + optional NORM-RoPE for B independent sequences with per-row d_positions[b]!
__global__ void rt_qk_norm_rope_batched_f32_kernel(
    float* __restrict__ Q,          // [B, 32, 128]
    float* __restrict__ K,          // [B, 2, 128]
    const float* __restrict__ q_w,  // [128]
    const float* __restrict__ k_w,  // [128]
    const int* __restrict__ d_positions, // [B]
    int apply_rope,
    double rope_step_f64,
    float eps
) {
    int h = blockIdx.x; // 0..31 -> Q, 32..33 -> K
    int b = blockIdx.y; // 0..B-1
    int pair = threadIdx.x; // 0..63
    int pos = d_positions[b];
    if (pos < 0) return;

    float* vec = (h < 32)
        ? (Q + (static_cast<size_t>(b) * 32 + h) * 128)
        : (K + (static_cast<size_t>(b) * 2 + (h - 32)) * 128);
    const float* w = (h < 32) ? q_w : k_w;

    float v0 = vec[pair * 2];
    float v1 = vec[pair * 2 + 1];
    float sq = v0 * v0 + v1 * v1;

    __shared__ float smem[2];
    float wsum = warp_reduce_sum(sq);
    int wid = pair >> 5;
    int lane = pair & 31;
    if (lane == 0) smem[wid] = wsum;
    __syncthreads();
    float inv_rms = rsqrtf((smem[0] + smem[1]) / 128.0f + eps);

    v0 = v0 * inv_rms * __ldg(w + pair * 2);
    v1 = v1 * inv_rms * __ldg(w + pair * 2 + 1);

    if (apply_rope) {
        float angle = rope_angle(pos, pair, rope_step_f64);
        float c, s;
        __sincosf(angle, &s, &c);
        float r0 = v0 * c - v1 * s;
        float r1 = v0 * s + v1 * c;
        v0 = r0;
        v1 = r1;
    }

    vec[pair * 2]     = v0;
    vec[pair * 2 + 1] = v1;
}

__global__ void rt_sigmoid_mul_f32_kernel(
    const float* __restrict__ attn_out,
    const float* __restrict__ gate,
    float* __restrict__ out,
    size_t n
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float sig = 1.0f / (1.0f + expf(-g));
        out[i] = attn_out[i] * sig;
    }
}

__global__ void rt_swiglu_f32_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    size_t n
) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float silu = g / (1.0f + expf(-g));
        out[i] = silu * up[i];
    }
}

__global__ void rt_logit_softcap_kernel(
    float* __restrict__ logits,
    int vocab_size,
    float scale,
    float softcap
) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int base = i4 << 2;
    if (base + 3 < vocab_size) {
        float4 v = reinterpret_cast<const float4*>(logits)[i4];
        v.x *= scale; v.y *= scale; v.z *= scale; v.w *= scale;
        if (softcap > 0.0f) {
            float inv = 1.0f / softcap;
            v.x = softcap * tanhf(v.x * inv);
            v.y = softcap * tanhf(v.y * inv);
            v.z = softcap * tanhf(v.z * inv);
            v.w = softcap * tanhf(v.w * inv);
        }
        reinterpret_cast<float4*>(logits)[i4] = v;
    } else {
        for (int i = base; i < vocab_size; ++i) {
            float v = logits[i] * scale;
            if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
            logits[i] = v;
        }
    }
}

__global__ void rt_argmax_f32_kernel(
    const float* __restrict__ logits,
    int vocab_size,
    GlimmerVocabOrder order,
    uint32_t* __restrict__ out_id
) {
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = logits[i];
        if (v >= best_v) {
            int id = static_cast<int>(order.id(i));
            if (v > best_v || id < best_i) {
                best_v = v;
                best_i = id;
            }
        }
    }
    __shared__ float s_v[8];
    __shared__ int s_i[8];
    // Warp reduce max with index
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_xor_sync(0xffffffffu, best_v, off);
        int pi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (pv > best_v || (pv == best_v && pi < best_i)) {
            best_v = pv;
            best_i = pi;
        }
    }
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_v[lane] : -1e30f;
        int idx = (lane < 8) ? s_i[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float pv = __shfl_xor_sync(0xffffffffu, v, off);
            int pi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (pv > v || (pv == v && pi < idx)) {
                v = pv;
                idx = pi;
            }
        }
        if (lane == 0) *out_id = static_cast<uint32_t>(idx);
    }
}

// Apply repetition / frequency / presence penalties directly to [M, vocab_size] logits on GPU!
// Grid: dim3(M), Block: 256 threads iterating over the n_pen unique generated token IDs (<3 us!).
__global__ void rt_apply_penalties_f32_kernel(
    float* __restrict__ logits,
    const uint32_t* __restrict__ pen_ids,
    const uint32_t* __restrict__ pen_counts,
    int n_pen,
    int vocab_size,
    float presence_penalty,
    float frequency_penalty,
    float repetition_penalty
) {
    int m = blockIdx.x;
    float* row = logits + static_cast<size_t>(m) * vocab_size;
    for (int i = threadIdx.x; i < n_pen; i += blockDim.x) {
        uint32_t tok = pen_ids[i];
        if (tok < static_cast<uint32_t>(vocab_size)) {
            uint32_t cnt = pen_counts[i];
            float v = row[tok];
            if (repetition_penalty != 1.0f && repetition_penalty > 0.0f) {
                v = (v > 0.0f) ? (v / repetition_penalty) : (v * repetition_penalty);
            }
            v -= presence_penalty + frequency_penalty * static_cast<float>(cnt);
            row[tok] = v;
        }
    }
}

} // namespace

extern "C" {

int glimmer_cuda_malloc(void** ptr, size_t bytes) {
    CUDA_CHECK(cudaMalloc(ptr, bytes));
    return 0;
}

int glimmer_cuda_free(void* ptr) {
    if (ptr) CUDA_CHECK(cudaFree(ptr));
    return 0;
}

int glimmer_cuda_mem_free(size_t* bytes) {
    size_t total = 0;
    CUDA_CHECK(cudaMemGetInfo(bytes, &total));
    return 0;
}

int glimmer_cuda_host_alloc_pinned(void** ptr, size_t bytes) {
    CUDA_CHECK(cudaHostAlloc(ptr, bytes, cudaHostAllocDefault));
    return 0;
}

int glimmer_cuda_host_free_pinned(void* ptr) {
    if (ptr) CUDA_CHECK(cudaFreeHost(ptr));
    return 0;
}

int glimmer_cuda_memcpy_h2d(void* dst, const void* src, size_t bytes, void* stream) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
    return 0;
}

int glimmer_cuda_memcpy_d2h(void* dst, const void* src, size_t bytes, void* stream) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, static_cast<cudaStream_t>(stream)));
    return 0;
}

int glimmer_cuda_memcpy_d2d(void* dst, const void* src, size_t bytes, void* stream) {
    CUDA_CHECK(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, static_cast<cudaStream_t>(stream)));
    return 0;
}

int glimmer_cuda_memset_zero(void* dst, size_t bytes, void* stream) {
    CUDA_CHECK(cudaMemsetAsync(dst, 0, bytes, static_cast<cudaStream_t>(stream)));
    return 0;
}

int glimmer_cuda_stream_create(void** out_stream) {
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    *out_stream = s;
    return 0;
}

/// `kernel<<<...>>>(...)` returns nothing, so a launch that fails (bad grid, out of resources) is silent
/// until someone asks. Every step ends in a sync, which makes this the place to ask.
static int check_launches() {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess && err != cudaErrorNotReady) {
        std::fprintf(stderr, "CUDA kernel launch failed: %s\n", cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

int glimmer_cuda_stream_sync(void* stream) {
    CUDA_CHECK(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
    return check_launches();
}

int glimmer_cuda_stream_destroy(void* stream) {
    if (stream) CUDA_CHECK(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
    return 0;
}

int glimmer_cuda_event_create(void** out_event) {
    cudaEvent_t ev = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    *out_event = ev;
    return 0;
}

int glimmer_cuda_timing_event_create(void** out_event) {
    cudaEvent_t ev = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev));
    *out_event = ev;
    return 0;
}

int glimmer_cuda_elapsed_ms(void* start, void* end, float* ms) {
    CUDA_CHECK(cudaEventElapsedTime(ms, static_cast<cudaEvent_t>(start), static_cast<cudaEvent_t>(end)));
    return 0;
}

int glimmer_cuda_event_record(void* event, void* stream) {
    CUDA_CHECK(cudaEventRecord(static_cast<cudaEvent_t>(event), static_cast<cudaStream_t>(stream)));
    return 0;
}

int glimmer_cuda_stream_wait_event(void* stream, void* event) {
    CUDA_CHECK(cudaStreamWaitEvent(static_cast<cudaStream_t>(stream), static_cast<cudaEvent_t>(event), 0));
    return 0;
}

int glimmer_cuda_event_sync(void* event) {
    CUDA_CHECK(cudaEventSynchronize(static_cast<cudaEvent_t>(event)));
    return 0;
}

int glimmer_cuda_event_destroy(void* event) {
    if (event) CUDA_CHECK(cudaEventDestroy(static_cast<cudaEvent_t>(event)));
    return 0;
}

int glimmer_cublas_create(void** out_handle, void* stream) {
    cublasHandle_t h = nullptr;
    CUBLAS_CHECK(cublasCreate(&h));
    CUBLAS_CHECK(cublasSetStream(h, static_cast<cudaStream_t>(stream)));
    *out_handle = h;
    return 0;
}

int glimmer_cublas_destroy(void* handle) {
    if (handle) CUBLAS_CHECK(cublasDestroy(static_cast<cublasHandle_t>(handle)));
    return 0;
}

int glimmer_graph_begin_capture(void* stream) {
    CUDA_CHECK(cudaStreamBeginCapture(static_cast<cudaStream_t>(stream), cudaStreamCaptureModeGlobal));
    return 0;
}

int glimmer_graph_end_capture(void* stream, void** out_exec) {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(static_cast<cudaStream_t>(stream), &graph));
    cudaError_t err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph); // not needed once instantiated, and leaked if instantiation failed
    CUDA_CHECK(err);
    *out_exec = exec;
    return check_launches();
}

int glimmer_graph_launch(void* exec, void* stream) {
    CUDA_CHECK(cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream)));
    return 0;
}

int glimmer_graph_destroy(void* exec) {
    if (exec) CUDA_CHECK(cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec)));
    return 0;
}

int glimmer_rt_rmsnorm(
    void* stream, const float* x, const float* w, float* out, int rows, int dim, float eps
) {
    rt_rmsnorm_f32_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, w, out, dim, eps);
    return 0;
}

int glimmer_rt_postnorm_res_add(
    void* stream, const float* branch, const float* w, const float* residual, float* out,
    int rows, int dim, float eps
) {
    rt_postnorm_res_add_f32_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        branch, w, residual, out, dim, eps);
    return 0;
}

int glimmer_rt_postnorm_abl_res_add(
    void* stream, const float* branch, const float* w, const float* residual, const float* Q,
    float* out, int rows, int dim, int kk, int k_stride, float abl_scale, float eps
) {
    rt_postnorm_abl_res_add_f32_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        branch, w, residual, Q, out, dim, kk, k_stride, abl_scale, eps);
    return 0;
}

int glimmer_rt_abl_gate_dot(
    void* stream, const float* x_last, const float* w_gate, float* out_scores,
    int gate_idx, int dim, float bias
) {
    rt_abl_gate_dot_f32_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x_last, w_gate, out_scores, gate_idx, dim, bias);
    return 0;
}

int glimmer_rt_qk_norm_rope(
    void* stream, float* Q, float* K, const float* q_w, const float* k_w,
    int start_pos, const int* d_pos, int seq_len, int apply_rope, float rope_base, float eps
) {
    dim3 g(34, seq_len);
    rt_qk_norm_rope_f32_kernel<<<g, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        Q, K, q_w, k_w, start_pos, d_pos, nullptr, apply_rope, rope_step(rope_base), eps);
    return 0;
}

int glimmer_rt_qk_norm_rope_tree(
    void* stream, float* Q, float* K, const float* q_w, const float* k_w,
    int start_pos, const int* d_pos, const int* d_tree_depths, int seq_len, int apply_rope, float rope_base, float eps
) {
    dim3 g(34, seq_len);
    rt_qk_norm_rope_f32_kernel<<<g, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        Q, K, q_w, k_w, start_pos, d_pos, d_tree_depths, apply_rope, rope_step(rope_base), eps);
    return 0;
}

int glimmer_rt_qk_norm_rope_batched(
    void* stream, float* Q, float* K, const float* q_w, const float* k_w,
    const int* d_positions, int batch, int apply_rope, float rope_base, float eps
) {
    dim3 g(34, batch);
    rt_qk_norm_rope_batched_f32_kernel<<<g, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        Q, K, q_w, k_w, d_positions, apply_rope, rope_step(rope_base), eps);
    return 0;
}

int glimmer_rt_sigmoid_mul(
    void* stream, const float* attn_out, const float* gate, float* out, size_t n
) {
    rt_sigmoid_mul_f32_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        attn_out, gate, out, n);
    return 0;
}

int glimmer_rt_swiglu(
    void* stream, const float* gate, const float* up, float* out, size_t n
) {
    rt_swiglu_f32_kernel<<<(n + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        gate, up, out, n);
    return 0;
}

int glimmer_rt_logit_softcap_argmax(
    void* stream, float* logits, int vocab_size, float scale, float softcap,
    GlimmerVocabOrder order, uint32_t* d_argmax_out
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    int n4 = (vocab_size + 3) / 4;
    rt_logit_softcap_kernel<<<(n4 + 255) / 256, 256, 0, s>>>(logits, vocab_size, scale, softcap);
    if (d_argmax_out != nullptr) {
        rt_argmax_f32_kernel<<<1, 256, 0, s>>>(logits, vocab_size, order, d_argmax_out);
    }
    return 0;
}

int glimmer_rt_apply_penalties(
    void* stream, float* logits, const uint32_t* pen_ids, const uint32_t* pen_counts,
    int n_pen, int m, int vocab_size,
    float presence_penalty, float frequency_penalty, float repetition_penalty
) {
    if (n_pen <= 0) return 0;
    rt_apply_penalties_f32_kernel<<<m, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, pen_ids, pen_counts, n_pen, vocab_size,
        presence_penalty, frequency_penalty, repetition_penalty);
    return 0;
}

} // extern "C"
