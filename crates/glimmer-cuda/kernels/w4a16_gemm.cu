#include "common.cuh"

namespace {

// Deterministic synthetic initializer (avoids cuRAND dependency and ensures repeatable parity checks).
__global__ void init_w4_kernel(uint32_t* w_packed, __half* scales, int N, int K) {
    int total_u32 = N * (K / 8);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_u32) {
        uint32_t h = static_cast<uint32_t>(idx) * 2654435761u + 0x9e3779b9u;
        uint32_t packed = 0;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint32_t nib = ((h >> (b * 4)) & 0xFu);
            if (nib == 0) nib = 1;
            if (nib == 15) nib = 14;
            packed |= (nib << (b * 4));
        }
        w_packed[idx] = packed;
    }
    int total_sc = N * (K / 128);
    if (idx < total_sc) {
        uint32_t h = static_cast<uint32_t>(idx) * 2246822519u;
        float s = 0.005f + 0.015f * (static_cast<float>(h & 0xFFu) / 255.0f);
        scales[idx] = __float2half(s);
    }
}

__global__ void init_x_kernel(__half* x, int M, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * K;
    if (idx < total) {
        uint32_t h = static_cast<uint32_t>(idx) * 3266489917u + 17u;
        float v = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        x[idx] = __float2half(v);
    }
}

// Exact FP32 reference oracle: Y[m, n] = sum_k X[m, k] * (q(n, k) * scale(n, k/128)).
__global__ void w4a16_ref_f32_kernel(
    const __half* __restrict__ X,
    const uint32_t* __restrict__ W,
    const __half* __restrict__ S,
    float* __restrict__ Y,
    int M, int N, int K
) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (m >= M || n >= N) return;
    const __half* x_row = X + static_cast<size_t>(m) * K;
    const uint32_t* w_row = W + static_cast<size_t>(n) * (K / 8);
    const __half* s_row = S + static_cast<size_t>(n) * (K / 128);
    float acc = 0.0f;
    for (int g = 0; g < K / 128; ++g) {
        float sc = __half2float(s_row[g]);
        const uint32_t* wg = w_row + g * 16;
        const __half* xg = x_row + g * 128;
        for (int j = 0; j < 16; ++j) {
            uint32_t p = wg[j];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                int q = static_cast<int>((p >> (b * 4)) & 0xFu) - 8;
                acc += __half2float(xg[j * 8 + b]) * (static_cast<float>(q) * sc);
            }
        }
    }
    Y[static_cast<size_t>(m) * N + n] = acc;
}

// -----------------------------------------------------------------------------
// Kernel 1: sm_89 W4A16 (group-128) Decode GEMV (M = 1) with optional Split-K
// -----------------------------------------------------------------------------
__global__ void w4a16_gemv_sm89_kernel(
    const __half* __restrict__ X,
    const uint32_t* __restrict__ W,
    const __half* __restrict__ S,
    float* __restrict__ Y,
    int N, int K, int k_splits
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    int ks_id = blockIdx.y;
    int k_steps = K / 256;
    int chunk = (k_steps + k_splits - 1) / k_splits;
    int step_start = ks_id * chunk;
    int step_end = min(k_steps, step_start + chunk);

    const uint32_t* w_row = W + static_cast<size_t>(n) * (K / 8);
    const __half* s_row = S + static_cast<size_t>(n) * (K / 128);

    float acc = 0.0f;
    for (int step = step_start; step < step_end; ++step) {
        int g = step * 2 + (lane >> 4);
        float sc = __half2float(__ldg(s_row + g));
        uint32_t packed = __ldg(w_row + step * 32 + lane);
        uint4 x_u4 = __ldg(reinterpret_cast<const uint4*>(X + step * 256 + lane * 8));
        const __half2* x2 = reinterpret_cast<const __half2*>(&x_u4);

        float local_sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t byte_val = (packed >> (i * 8)) & 0xFFu;
            int q0 = static_cast<int>(byte_val & 0xFu) - 8;
            int q1 = static_cast<int>(byte_val >> 4) - 8;
            float2 xf = __half22float2(x2[i]);
            local_sum = fmaf(xf.x, static_cast<float>(q0), local_sum);
            local_sum = fmaf(xf.y, static_cast<float>(q1), local_sum);
        }
        acc = fmaf(local_sum, sc, acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (k_splits == 1) Y[n] = acc;
        else atomicAdd(&Y[n], acc);
    }
}

// -----------------------------------------------------------------------------
// Kernel 2: sm_89 Fused In-Register W4A16 Tensor Core GEMM (mma.sync.aligned.m16n8k16)
// Supports:
//   - BM=16 (DFlash 2 verify) with Split-K (blockIdx.z) for small/medium N
//   - BM=64 (Prefill) with both FP32-accum (165 TFLOPS) and FP16-accum (330 TFLOPS!)
// -----------------------------------------------------------------------------
__device__ __forceinline__ uint32_t unpack_2nib_to_h2(uint32_t two_nibs, __half2 sc2) {
    int q0 = static_cast<int>(two_nibs & 0xFu) - 8;
    int q1 = static_cast<int>((two_nibs >> 4) & 0xFu) - 8;
    __half2 h = __floats2half2_rn(static_cast<float>(q0), static_cast<float>(q1));
    h = __hmul2(h, sc2);
    uint32_t out;
    memcpy(&out, &h, sizeof(out));
    return out;
}

template <int BM, bool FP16_ACC>
__global__ void w4a16_tc_gemm_sm89_kernel(
    const __half* __restrict__ X,
    const uint32_t* __restrict__ W,
    const __half* __restrict__ S,
    float* __restrict__ Y,
    int M, int N, int K, int k_splits
) {
    constexpr int BN = 64;
    constexpr int BK = 128;

    __shared__ __align__(16) __half smem_X[BM][BK + 8];
    __shared__ __align__(16) uint32_t smem_W[BN][BK / 8 + 2];
    __shared__ __half smem_S[BN];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tid_in_grp = lane & 3;

    int m_block = blockIdx.y * BM;
    int n_block = blockIdx.x * BN;
    int ks_id = blockIdx.z;

    constexpr int N_TILES = (BM == 16) ? 1 : 4;
    int warp_m = (BM == 16) ? 0 : (warp_id >> 1);
    int warp_n = (BM == 16) ? warp_id : (warp_id & 1);

    float acc_f32[N_TILES][4];
    uint32_t acc_f16[N_TILES][2];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        acc_f32[nt][0] = 0.0f; acc_f32[nt][1] = 0.0f; acc_f32[nt][2] = 0.0f; acc_f32[nt][3] = 0.0f;
        acc_f16[nt][0] = 0u; acc_f16[nt][1] = 0u;
    }

    int num_groups = K / BK;
    int g_chunk = (num_groups + k_splits - 1) / k_splits;
    int g_start = ks_id * g_chunk;
    int g_end = min(num_groups, g_start + g_chunk);

    for (int g = g_start; g < g_end; ++g) {
        int k_base = g * BK;

        constexpr int X_VEC_TOTAL = BM * (BK / 8);
        #pragma unroll
        for (int idx = tid; idx < X_VEC_TOTAL; idx += 256) {
            int rm = idx >> 4;
            int ck = (idx & 15) << 3;
            int gm = m_block + rm;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (gm < M) {
                v = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm) * K + k_base + ck));
            }
            *reinterpret_cast<uint4*>(&smem_X[rm][ck]) = v;
        }

        #pragma unroll
        for (int idx = tid; idx < BN * 16; idx += 256) {
            int rn = idx >> 4;
            int cw = idx & 15;
            int gn = n_block + rn;
            smem_W[rn][cw] = (gn < N) ? __ldg(W + static_cast<size_t>(gn) * (K / 8) + g * 16 + cw) : 0x88888888u;
        }

        if (tid < BN) {
            int gn = n_block + tid;
            smem_S[tid] = (gn < N) ? __ldg(S + static_cast<size_t>(gn) * num_groups + g) : __float2half(0.0f);
        }

        __syncthreads();

        int m_row0 = warp_m * 16 + group_id;
        int m_row1 = m_row0 + 8;

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            int k0 = ks * 16 + tid_in_grp * 2;
            int k1 = k0 + 8;

            uint32_t a0, a1, a2, a3;
            memcpy(&a0, &smem_X[m_row0][k0], 4);
            memcpy(&a1, &smem_X[m_row1][k0], 4);
            memcpy(&a2, &smem_X[m_row0][k1], 4);
            memcpy(&a3, &smem_X[m_row1][k1], 4);

            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                int n_local = warp_n * (N_TILES * 8) + nt * 8 + group_id;
                __half2 sc2 = __half2half2(smem_S[n_local]);

                uint32_t w_lo = smem_W[n_local][ks * 2];
                uint32_t w_hi = smem_W[n_local][ks * 2 + 1];
                uint32_t b0 = unpack_2nib_to_h2(w_lo >> (tid_in_grp * 8), sc2);
                uint32_t b1 = unpack_2nib_to_h2(w_hi >> (tid_in_grp * 8), sc2);

                if constexpr (FP16_ACC) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
                        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                        : "+r"(acc_f16[nt][0]), "+r"(acc_f16[nt][1])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                } else {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc_f32[nt][0]), "+f"(acc_f32[nt][1]), "+f"(acc_f32[nt][2]), "+f"(acc_f32[nt][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
        }

        __syncthreads();
    }

    int out_m0 = m_block + warp_m * 16 + group_id;
    int out_m1 = out_m0 + 8;
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        int out_n = n_block + warp_n * (N_TILES * 8) + nt * 8 + tid_in_grp * 2;
        if (out_n + 1 < N) {
            float c0, c1, c2, c3;
            if constexpr (FP16_ACC) {
                __half2 h01, h23;
                memcpy(&h01, &acc_f16[nt][0], 4);
                memcpy(&h23, &acc_f16[nt][1], 4);
                float2 f01 = __half22float2(h01);
                float2 f23 = __half22float2(h23);
                c0 = f01.x; c1 = f01.y; c2 = f23.x; c3 = f23.y;
            } else {
                c0 = acc_f32[nt][0]; c1 = acc_f32[nt][1]; c2 = acc_f32[nt][2]; c3 = acc_f32[nt][3];
            }
            if (k_splits == 1) {
                if (out_m0 < M) {
                    Y[static_cast<size_t>(out_m0) * N + out_n]     = c0;
                    Y[static_cast<size_t>(out_m0) * N + out_n + 1] = c1;
                }
                if (out_m1 < M) {
                    Y[static_cast<size_t>(out_m1) * N + out_n]     = c2;
                    Y[static_cast<size_t>(out_m1) * N + out_n + 1] = c3;
                }
            } else {
                if (out_m0 < M) {
                    atomicAdd(&Y[static_cast<size_t>(out_m0) * N + out_n],     c0);
                    atomicAdd(&Y[static_cast<size_t>(out_m0) * N + out_n + 1], c1);
                }
                if (out_m1 < M) {
                    atomicAdd(&Y[static_cast<size_t>(out_m1) * N + out_n],     c2);
                    atomicAdd(&Y[static_cast<size_t>(out_m1) * N + out_n + 1], c3);
                }
            }
        }
    }
}

// Two-pass FP16 dequant kernel
__global__ void dequant_w4_to_f16_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ S,
    __half* __restrict__ W_hat,
    int N, int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_u32 = N * (K / 8);
    if (idx >= total_u32) return;
    int u32_per_row = K / 8;
    int n = idx / u32_per_row;
    int w_col = idx - n * u32_per_row;
    int g = w_col >> 4;
    __half2 sc2 = __half2half2(__ldg(S + static_cast<size_t>(n) * (K / 128) + g));
    uint32_t p = __ldg(W + idx);

    __half2 out4[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t b = (p >> (i * 8)) & 0xFFu;
        int q0 = static_cast<int>(b & 0xFu) - 8;
        int q1 = static_cast<int>(b >> 4) - 8;
        out4[i] = __hmul2(__floats2half2_rn(static_cast<float>(q0), static_cast<float>(q1)), sc2);
    }
    *reinterpret_cast<uint4*>(W_hat + static_cast<size_t>(idx) * 8) = *reinterpret_cast<const uint4*>(out4);
}

// -----------------------------------------------------------------------------
// Two-Pass W4A8 INT8 Tensor Core Prefill (660 TOPS on RTX 4090!)
// 1. Find per-row max group scale sw[n] and unpack W_int4 + group-128 scales -> W_int8[N, K]
// 2. Dynamic per-token quant X_f16[M, K] -> X_int8[M, K] + sx[M]
// 3. cublasGemmEx(CUDA_R_8I, CUDA_R_8I -> CUDA_R_32I, CUBLAS_COMPUTE_32I)
// 4. Rescale C_i32[M, N] -> Y_f32[M, N]
// -----------------------------------------------------------------------------
__global__ void dequant_w4_to_i8_kernel(
    const uint32_t* __restrict__ W,
    const __half* __restrict__ S,
    int8_t* __restrict__ W_i8,
    float* __restrict__ sw_out,
    int N, int K
) {
    int n = blockIdx.x;
    if (n >= N) return;
    int num_groups = K / 128;
    const __half* s_row = S + static_cast<size_t>(n) * num_groups;

    // 1. Cooperative max over num_groups (K/128 <= 156)
    float local_max = 0.0f;
    for (int g = threadIdx.x; g < num_groups; g += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__half2float(__ldg(s_row + g))));
    }
    __shared__ float smem_max[8];
    float wmax = warp_reduce_max(local_max);
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem_max[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem_max[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            smem_max[0] = v;
            sw_out[n] = v * (8.0f / 127.0f);
        }
    }
    __syncthreads();
    float inv_max = (smem_max[0] > 0.0f) ? (127.0f / (8.0f * smem_max[0])) : 0.0f;

    // 2. Unpack 8 nibbles per u32 -> 8 int8 (uint2 store)
    int u32_per_row = K / 8;
    const uint32_t* w_row = W + static_cast<size_t>(n) * u32_per_row;
    int8_t* dst_row = W_i8 + static_cast<size_t>(n) * K;
    for (int c = threadIdx.x; c < u32_per_row; c += blockDim.x) {
        int g = c >> 4;
        float sc_ratio = __half2float(__ldg(s_row + g)) * inv_max;
        uint32_t p = __ldg(w_row + c);
        int8_t out8[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            int q = static_cast<int>((p >> (b * 4)) & 0xFu) - 8;
            int iv = __float2int_rn(static_cast<float>(q) * sc_ratio);
            out8[b] = static_cast<int8_t>(max(-127, min(127, iv)));
        }
        *reinterpret_cast<uint2*>(dst_row + c * 8) = *reinterpret_cast<const uint2*>(out8);
    }
}

__global__ void quant_x_f16_to_i8_kernel(
    const __half* __restrict__ X,
    int8_t* __restrict__ X_i8,
    float* __restrict__ sx_out,
    int M, int K
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const __half* x_row = X + static_cast<size_t>(m) * K;
    float local_max = 0.0f;
    int vec_len = K / 8;
    for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(x_row + i * 8));
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }
    __shared__ float smem_max[8];
    float wmax = warp_reduce_max(local_max);
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) smem_max[warp_id] = wmax;
    __syncthreads();
    if (warp_id == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem_max[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) {
            smem_max[0] = v;
            sx_out[m] = v / 127.0f;
        }
    }
    __syncthreads();
    float inv_sc = (smem_max[0] > 0.0f) ? (127.0f / smem_max[0]) : 0.0f;

    int8_t* dst_row = X_i8 + static_cast<size_t>(m) * K;
    for (int i = threadIdx.x; i < vec_len; i += blockDim.x) {
        uint4 v = __ldg(reinterpret_cast<const uint4*>(x_row + i * 8));
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        int8_t out8[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __half22float2(h2[j]);
            out8[j * 2 + 0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.x * inv_sc))));
            out8[j * 2 + 1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.y * inv_sc))));
        }
        *reinterpret_cast<uint2*>(dst_row + i * 8) = *reinterpret_cast<const uint2*>(out8);
    }
}

__global__ void rescale_i32_to_f32_kernel(
    const int32_t* __restrict__ C_i32,
    const float* __restrict__ sx,
    const float* __restrict__ sw,
    float* __restrict__ Y,
    int M, int N
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * N;
    if (idx >= total) return;
    int m = static_cast<int>(idx / N);
    int n = static_cast<int>(idx - static_cast<size_t>(m) * N);
    Y[idx] = static_cast<float>(C_i32[idx]) * (__ldg(sx + m) * __ldg(sw + n));
}

void compute_parity(const std::vector<float>& ref, const std::vector<float>& got,
                    double& max_abs, double& rel_l2) {
    max_abs = 0.0;
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = std::abs(static_cast<double>(ref[i]) - static_cast<double>(got[i]));
        if (d > max_abs) max_abs = d;
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    rel_l2 = (den > 0.0) ? std::sqrt(num / den) : 0.0;
}

} // namespace

// mode: 0 = fused w4a16 (GEMV for M=1, TC m16n8k16 FP32-acc for M>1)
//       1 = two-pass dequant W_hat -> cuBLAS FP16 (FP32 accum)
//       2 = two-pass dequant W_hat -> cuBLAS FP16 (FP16 accum)
//       3 = fused w4a16 TC m16n8k16 FP16-accum (330 TFLOPS)
//       4 = two-pass W4->INT8 + dynamic X->INT8 -> cuBLAS INT8 (660 TOPS) + rescale
extern "C" int glimmer_bench_w4a16(int M, int N, int K, int mode, GlimmerGemmResult* out) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const size_t x_bytes = static_cast<size_t>(M) * K * sizeof(__half);
    const size_t w_bytes = static_cast<size_t>(N) * (K / 8) * sizeof(uint32_t);
    const size_t s_bytes = static_cast<size_t>(N) * (K / 128) * sizeof(__half);
    const size_t y_bytes = static_cast<size_t>(M) * N * sizeof(float);

    __half *d_X = nullptr, *d_S = nullptr, *d_What = nullptr, *d_Y16 = nullptr;
    uint32_t *d_W = nullptr;
    float *d_Y = nullptr, *d_Yref = nullptr, *d_sx = nullptr, *d_sw = nullptr;
    int8_t *d_Wi8 = nullptr, *d_Xi8 = nullptr;
    int32_t *d_Ci32 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, x_bytes));
    CUDA_CHECK(cudaMalloc(&d_W, w_bytes));
    CUDA_CHECK(cudaMalloc(&d_S, s_bytes));
    CUDA_CHECK(cudaMalloc(&d_Y, y_bytes));
    CUDA_CHECK(cudaMalloc(&d_Yref, y_bytes));

    int w_u32 = N * (K / 8);
    init_w4_kernel<<<(w_u32 + 255) / 256, 256, 0, stream>>>(d_W, d_S, N, K);
    init_x_kernel<<<(M * K + 255) / 256, 256, 0, stream>>>(d_X, M, K);

    int check_m = std::min(M, 16);
    dim3 ref_grid((N + 255) / 256, check_m);
    w4a16_ref_f32_kernel<<<ref_grid, 256, 0, stream>>>(d_X, d_W, d_S, d_Yref, check_m, N, K);

    cublasHandle_t handle = nullptr;
    if (mode == 1 || mode == 2 || mode == 4) {
        CUBLAS_CHECK(cublasCreate(&handle));
        CUBLAS_CHECK(cublasSetStream(handle, stream));
    }
    if (mode == 1 || mode == 2) {
        CUDA_CHECK(cudaMalloc(&d_What, static_cast<size_t>(N) * K * sizeof(__half)));
        if (mode == 2) CUDA_CHECK(cudaMalloc(&d_Y16, static_cast<size_t>(M) * N * sizeof(__half)));
    } else if (mode == 4) {
        CUDA_CHECK(cudaMalloc(&d_Wi8, static_cast<size_t>(N) * K * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_Xi8, static_cast<size_t>(M) * K * sizeof(int8_t)));
        CUDA_CHECK(cudaMalloc(&d_sx, static_cast<size_t>(M) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sw, static_cast<size_t>(N) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_Ci32, static_cast<size_t>(M) * N * sizeof(int32_t)));
    }

    auto launch = [&]() {
        if (mode == 0 || mode == 3) {
            bool fp16_acc = (mode == 3);
            if (M == 1) {
                int n_blocks = (N + 3) / 4;
                int k_splits = (n_blocks < 128) ? 4 : 1;
                if (k_splits > 1) cudaMemsetAsync(d_Y, 0, y_bytes, stream);
                dim3 g(n_blocks, k_splits);
                w4a16_gemv_sm89_kernel<<<g, 128, 0, stream>>>(d_X, d_W, d_S, d_Y, N, K, k_splits);
            } else if (M <= 16) {
                int n_blocks = (N + 63) / 64;
                int k_splits = (N <= 8704) ? 4 : 1;
                if (k_splits > 1) cudaMemsetAsync(d_Y, 0, y_bytes, stream);
                dim3 g(n_blocks, 1, k_splits);
                if (fp16_acc) w4a16_tc_gemm_sm89_kernel<16, true><<<g, 256, 0, stream>>>(d_X, d_W, d_S, d_Y, M, N, K, k_splits);
                else          w4a16_tc_gemm_sm89_kernel<16, false><<<g, 256, 0, stream>>>(d_X, d_W, d_S, d_Y, M, N, K, k_splits);
            } else {
                dim3 g((N + 63) / 64, (M + 63) / 64, 1);
                if (fp16_acc) w4a16_tc_gemm_sm89_kernel<64, true><<<g, 256, 0, stream>>>(d_X, d_W, d_S, d_Y, M, N, K, 1);
                else          w4a16_tc_gemm_sm89_kernel<64, false><<<g, 256, 0, stream>>>(d_X, d_W, d_S, d_Y, M, N, K, 1);
            }
        } else if (mode == 1 || mode == 2) {
            dequant_w4_to_f16_kernel<<<(w_u32 + 255) / 256, 256, 0, stream>>>(d_W, d_S, d_What, N, K);
            if (mode == 1) {
                float alpha = 1.0f, beta = 0.0f;
                cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, M, K,
                             &alpha, d_What, CUDA_R_16F, K,
                             d_X, CUDA_R_16F, K,
                             &beta, d_Y, CUDA_R_32F, N,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            } else {
                __half alpha = __float2half(1.0f), beta = __float2half(0.0f);
                cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, M, K,
                             &alpha, d_What, CUDA_R_16F, K,
                             d_X, CUDA_R_16F, K,
                             &beta, d_Y16, CUDA_R_16F, N,
                             CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            }
        } else if (mode == 4) {
            dequant_w4_to_i8_kernel<<<N, 256, 0, stream>>>(d_W, d_S, d_Wi8, d_sw, N, K);
            quant_x_f16_to_i8_kernel<<<M, 256, 0, stream>>>(d_X, d_Xi8, d_sx, M, K);
            int32_t alpha = 1, beta = 0;
            cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                         N, M, K,
                         &alpha, d_Wi8, CUDA_R_8I, K,
                         d_Xi8, CUDA_R_8I, K,
                         &beta, d_Ci32, CUDA_R_32I, N,
                         CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            size_t total_out = static_cast<size_t>(M) * N;
            rescale_i32_to_f32_kernel<<<(total_out + 255) / 256, 256, 0, stream>>>(d_Ci32, d_sx, d_sw, d_Y, M, N);
        }
    };

    // Parity check.
    launch();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_ref(static_cast<size_t>(check_m) * N);
    std::vector<float> h_got(static_cast<size_t>(check_m) * N);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_Yref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    if (mode == 2) {
        std::vector<__half> h_got16(h_got.size());
        CUDA_CHECK(cudaMemcpy(h_got16.data(), d_Y16, h_got16.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_got.size(); ++i) h_got[i] = __half2float(h_got16[i]);
    } else {
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_Y, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    double max_abs = 0.0, rel_l2 = 0.0;
    compute_parity(h_ref, h_got, max_abs, rel_l2);

    // Cold-DRAM L2 flush for M <= 16 (prevents AD102's 72 MiB L2 from hiding GDDR6X latency!).
    L2Flusher flusher;
    bool use_flush = (M <= 16);
    if (use_flush && flusher.init() != 0) return -1;

    int iters = (M >= 256) ? 20 : 35;
    double med_us = 0.0, p95_us = 0.0;
    int rc = bench_cuda_us(stream, 6, iters, launch, med_us, p95_us, use_flush ? &flusher : nullptr);
    flusher.destroy();
    if (rc != 0) return rc;

    const double total_bytes = static_cast<double>(w_bytes + s_bytes + x_bytes + y_bytes);
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);

    out->m = M;
    out->n = N;
    out->k = K;
    out->median_us = med_us;
    out->p95_us = p95_us;
    out->eff_gb_s = total_bytes / (med_us * 1e-6) / 1e9;
    out->eff_tflops = flops / (med_us * 1e-6) / 1e12;
    out->max_abs_err = max_abs;
    out->rel_l2_err = rel_l2;

    if (handle) CUBLAS_CHECK(cublasDestroy(handle));
    if (d_What) CUDA_CHECK(cudaFree(d_What));
    if (d_Y16) CUDA_CHECK(cudaFree(d_Y16));
    if (d_Wi8) CUDA_CHECK(cudaFree(d_Wi8));
    if (d_Xi8) CUDA_CHECK(cudaFree(d_Xi8));
    if (d_sx) CUDA_CHECK(cudaFree(d_sx));
    if (d_sw) CUDA_CHECK(cudaFree(d_sw));
    if (d_Ci32) CUDA_CHECK(cudaFree(d_Ci32));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_S));
    CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_Yref));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
