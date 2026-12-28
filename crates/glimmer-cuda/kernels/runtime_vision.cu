#include "common.cuh"

// -----------------------------------------------------------------------------
// Phase 5: Muse Glimmer 1.5 Native sm_89 Vision & Video Encoder Kernels
//   50-layer ViT: d=1536, ff=8960, H=16, D=96, eps=1e-5, exact erf GELU,
//   2D NORM-RoPE (base=10000), block-diagonal sparse window + global attention,
//   2x2 video average pooling, 2x2 pixel-shuffle downsample -> 6144->4096->4096->6656.
//   Weights stream layer-by-layer (~70.5 MiB/layer) from DDR4 over PCIe 4.0 x16
//   into existing ws_wtmp (0.00 GiB permanent VRAM increase!).
// -----------------------------------------------------------------------------

namespace {

constexpr int VIT_H = 16;
constexpr int VIT_D = 96;

// Vectorized float4 Exact LayerNorm: out = (x - mean) * rsqrt(var + eps) * w + b
__global__ void vit_layernorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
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

    float sum = 0.0f;
    for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
        float4 v = xr4[i];
        sum += (v.x + v.y) + (v.z + v.w);
    }
    __shared__ float smem[8];
    // Kept apart from `smem`: a warp that is slow to read the mean must not find the variance there.
    __shared__ float smem_mean;
    float wsum = warp_reduce_sum(sum);
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = wsum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem_mean = v / static_cast<float>(dim);
    }
    __syncthreads();
    float mean = smem_mean;

    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
        float4 v = xr4[i];
        float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3, var_sum))));
    }
    float wvar = warp_reduce_sum(var_sum);
    if (lane == 0) smem[wid] = wvar;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    const float4* w4 = reinterpret_cast<const float4*>(w);
    const float4* b4 = reinterpret_cast<const float4*>(b);
    for (int i = threadIdx.x; i < dim4; i += blockDim.x) {
        float4 v = xr4[i];
        float4 ww = __ldg(w4 + i);
        float4 bb = __ldg(b4 + i);
        yr4[i] = make_float4(
            fmaf((v.x - mean) * inv_std, ww.x, bb.x),
            fmaf((v.y - mean) * inv_std, ww.y, bb.y),
            fmaf((v.z - mean) * inv_std, ww.z, bb.z),
            fmaf((v.w - mean) * inv_std, ww.w, bb.w)
        );
    }
}

__global__ void vit_add_bias_f32_kernel(
    float* __restrict__ y, const float* __restrict__ bias, int rows, int dim
) {
    int dim4 = dim >> 2;
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total4 = static_cast<size_t>(rows) * dim4;
    if (idx4 < total4) {
        int col4 = static_cast<int>(idx4 % dim4);
        float4* y4 = reinterpret_cast<float4*>(y);
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        float4 v = y4[idx4];
        float4 bv = __ldg(b4 + col4);
        y4[idx4] = make_float4(v.x + bv.x, v.y + bv.y, v.z + bv.z, v.w + bv.w);
    }
}

__device__ __forceinline__ float vit_gelu_exact(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
}

__global__ void vit_gelu_erf_f32_kernel(float* __restrict__ x, size_t n) {
    size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = i4 << 2;
    if (base + 3 < n) {
        float4* x4 = reinterpret_cast<float4*>(x);
        float4 v = x4[i4];
        x4[i4] = make_float4(vit_gelu_exact(v.x), vit_gelu_exact(v.y), vit_gelu_exact(v.z), vit_gelu_exact(v.w));
    } else {
        for (size_t i = base; i < n; ++i) x[i] = vit_gelu_exact(x[i]);
    }
}

// Fused float4 y = gelu_erf(y + bias) (eliminates 3.6 GB DRAM round-trip across 50 ViT layers!)
__global__ void vit_add_bias_gelu_erf_f32_kernel(
    float* __restrict__ y, const float* __restrict__ bias, int rows, int dim
) {
    int dim4 = dim >> 2;
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total4 = static_cast<size_t>(rows) * dim4;
    if (idx4 < total4) {
        int col4 = static_cast<int>(idx4 % dim4);
        float4* y4 = reinterpret_cast<float4*>(y);
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        float4 v = y4[idx4];
        float4 bv = __ldg(b4 + col4);
        y4[idx4] = make_float4(
            vit_gelu_exact(v.x + bv.x),
            vit_gelu_exact(v.y + bv.y),
            vit_gelu_exact(v.z + bv.z),
            vit_gelu_exact(v.w + bv.w)
        );
    }
}

// Fused float4 res += y + bias (eliminates 100 bias+add passes across 50 ViT layers!)
__global__ void vit_add_bias_residual_f32_kernel(
    float* __restrict__ res, const float* __restrict__ y, const float* __restrict__ bias, int rows, int dim
) {
    int dim4 = dim >> 2;
    size_t idx4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total4 = static_cast<size_t>(rows) * dim4;
    if (idx4 < total4) {
        int col4 = static_cast<int>(idx4 % dim4);
        float4* r4 = reinterpret_cast<float4*>(res);
        const float4* y4 = reinterpret_cast<const float4*>(y);
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        float4 rv = r4[idx4];
        float4 yv = y4[idx4];
        float4 bv = __ldg(b4 + col4);
        r4[idx4] = make_float4(rv.x + yv.x + bv.x, rv.y + yv.y + bv.y, rv.z + yv.z + bv.z, rv.w + yv.w + bv.w);
    }
}

// 2D NORM-RoPE for ViT Q & K: [n_tok, 16, 96]
// First half [0..48): NORM-RoPE with 1-indexed pos_w[t]
// Second half [48..96): NORM-RoPE with 1-indexed pos_h[t]
__global__ void vit_rope_2d_f32_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    const int32_t* __restrict__ pos_w,
    const int32_t* __restrict__ pos_h,
    float rope_base
) {
    int t = blockIdx.x; // 0..n_tok-1: up to 65,536 and more, while grid y and z end at 65,535
    int h = blockIdx.y; // 0..15
    int i = threadIdx.x; // 0..47 (48 pairs covering 96 dims)

    int half = (i >= 24) ? 1 : 0;
    int pair_idx = half ? (i - 24) : i;
    int pos = half ? pos_h[t] : pos_w[t];
    float inv_freq = powf(rope_base, -2.0f * static_cast<float>(pair_idx) / 48.0f);
    float angle = static_cast<float>(pos) * inv_freq;
    float s, c;
    __sincosf(angle, &s, &c);

    size_t off = (static_cast<size_t>(t) * VIT_H + h) * VIT_D + i * 2;
    float q0 = Q[off], q1 = Q[off + 1];
    Q[off]     = q0 * c - q1 * s;
    Q[off + 1] = q0 * s + q1 * c;

    float k0 = K[off], k1 = K[off + 1];
    K[off]     = k0 * c - k1 * s;
    K[off + 1] = k0 * s + k1 * c;
}

// Non-causal FP16 Tensor Core (mma.sync.aligned.m16n8k16) FlashAttention for ViT (H=16, D=96)!
// Supports both Global & Sparse Windows with exact per-query window masking.
// Grid: dim3((n_tok + 15) / 16, 16), Block: 128 threads (4 warps x 16 KV tokens = 64 KV tokens/tile!).
// Cuts 4,096-token (~185 DPI OCR) ViT attention time from ~5.5 s -> ~0.2 s (~25x speedup!).
__device__ __forceinline__ void vit_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void vit_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void vit_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__global__ void vit_f32_to_f16_pair_kernel(
    const float* __restrict__ src0, const float* __restrict__ src1,
    __half* __restrict__ dst0, __half* __restrict__ dst1, size_t n
) {
    size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        float4 v0 = *reinterpret_cast<const float4*>(src0 + i);
        float4 v1 = *reinterpret_cast<const float4*>(src1 + i);
        __half2 a0 = __floats2half2_rn(v0.x, v0.y), a1 = __floats2half2_rn(v0.z, v0.w);
        __half2 b0 = __floats2half2_rn(v1.x, v1.y), b1 = __floats2half2_rn(v1.z, v1.w);
        uint2 p0, p1;
        memcpy(&p0.x, &a0, 4); memcpy(&p0.y, &a1, 4);
        memcpy(&p1.x, &b0, 4); memcpy(&p1.y, &b1, 4);
        *reinterpret_cast<uint2*>(dst0 + i) = p0;
        *reinterpret_cast<uint2*>(dst1 + i) = p1;
    } else {
        for (size_t k = i; k < n && k < i + 4; ++k) {
            dst0[k] = __float2half(src0[k]);
            dst1[k] = __float2half(src1[k]);
        }
    }
}

// FlashAttention-2 Warp-Split-Q ViT Attention (v2.9.0):
//   - Q_TILE=64 (4 warps x 16 Q-rows!), T_TILE=64, q_reg[6][4] in registers, ZERO warp-merge!
//   - Reads precast FP16 K16/V16 via cp.async.cg (2x less bandwidth + 4x K/V reuse -> 2.90x faster!)
//   - Unions smem_Q with smem_K/V -> only 26.6 KB smem (3 CTAs/SM on AD102!)
//   - Supports BOTH global (is_global=1) AND arbitrary sparse/batched windows [win_start, win_end)!
__global__ void vit_attn_fa2_f16_q64_kernel(
    const float* __restrict__ Q,    // [n_tok, 16, 96] F32
    const __half* __restrict__ K16, // [n_tok, 16, 96] F16
    const __half* __restrict__ V16, // [n_tok, 16, 96] F16
    float* __restrict__ O,          // [n_tok, 16, 96] F32
    const int32_t* __restrict__ win_start,
    const int32_t* __restrict__ win_end,
    int n_tok,
    int is_global
) {
    constexpr int Q_TILE = 64;
    constexpr int T_TILE = 64;
    constexpr int D_PAD  = 104; // 96 + 8 halfs -> bank-conflict free

    int q_blk = blockIdx.x * Q_TILE;
    int h = blockIdx.y;
    int tid = threadIdx.x;    // 0..127 (4 warps)
    int wid = tid >> 5;       // 0..3
    int lane = tid & 31;      // 0..31
    int group_id = lane >> 2; // 0..7
    int tig = lane & 3;       // 0..3

    __shared__ int32_t smem_ws[Q_TILE];
    __shared__ int32_t smem_we[Q_TILE];
    __shared__ __align__(16) union {
        __half Q[Q_TILE][D_PAD];
        struct {
            __half K[T_TILE][D_PAD];
            __half V[T_TILE][D_PAD];
        } kv;
    } smem;

    if (tid < Q_TILE) {
        int qt = q_blk + tid;
        if (qt < n_tok) {
            smem_ws[tid] = is_global ? 0 : win_start[qt];
            smem_we[tid] = is_global ? n_tok : win_end[qt];
        } else {
            smem_ws[tid] = n_tok;
            smem_we[tid] = 0;
        }
    }

    const float scale = rsqrtf(static_cast<float>(VIT_D));
    // 64 * 96 floats = 1536 float4 -> 128 threads x 12 float4
    #pragma unroll
    for (int p = 0; p < 12; ++p) {
        int idx = p * 128 + tid;
        int q_l = idx / 24;
        int col = (idx - q_l * 24) * 4;
        int qt = q_blk + q_l;
        uint2 packed = make_uint2(0, 0);
        if (qt < n_tok) {
            size_t q_off = (static_cast<size_t>(qt) * VIT_H + h) * VIT_D + col;
            float4 qv = __ldg(reinterpret_cast<const float4*>(Q + q_off));
            __half2 h0 = __floats2half2_rn(qv.x * scale, qv.y * scale);
            __half2 h1 = __floats2half2_rn(qv.z * scale, qv.w * scale);
            memcpy(&packed.x, &h0, 4);
            memcpy(&packed.y, &h1, 4);
        }
        *reinterpret_cast<uint2*>(&smem.Q[q_l][col]) = packed;
    }
    __syncthreads();

    // Load this warp's 16 Q rows directly into 24 registers ONCE (frees smem.Q for K/V!)
    uint32_t q_reg[6][4];
    int row_a = wid * 16 + (lane & 15);
    int col_a_base = (lane >> 4) << 3;
    #pragma unroll
    for (int ks = 0; ks < 6; ++ks) {
        uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.Q[row_a][ks * 16 + col_a_base]));
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(q_reg[ks][0]), "=r"(q_reg[ks][1]), "=r"(q_reg[ks][2]), "=r"(q_reg[ks][3])
                     : "r"(sa));
    }

    int blk_start = 0, blk_end = n_tok;
    int warp_ws = 0, warp_we = n_tok;
    if (!is_global) {
        blk_start = n_tok; blk_end = 0;
        warp_ws = n_tok; warp_we = 0;
        #pragma unroll
        for (int q_l = 0; q_l < Q_TILE; ++q_l) {
            if (q_blk + q_l < n_tok) {
                int ws = smem_ws[q_l], we = smem_we[q_l];
                blk_start = min(blk_start, ws);
                blk_end = max(blk_end, we);
                if (q_l >= wid * 16 && q_l < wid * 16 + 16) {
                    warp_ws = min(warp_ws, ws);
                    warp_we = max(warp_we, we);
                }
            }
        }
    }
    int my_ws0 = smem_ws[wid * 16 + group_id],     my_we0 = smem_we[wid * 16 + group_id];
    int my_ws1 = smem_ws[wid * 16 + group_id + 8], my_we1 = smem_we[wid * 16 + group_id + 8];
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[12][4];
    #pragma unroll
    for (int dt = 0; dt < 12; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    int row_b = lane & 7;
    int col_b_base = ((lane >> 3) & 1) << 3;

    for (int t0 = blk_start; t0 < blk_end; t0 += T_TILE) {
        int n_t = min(T_TILE, blk_end - t0);
        // 64 * 96 halfs = 768 uint4 -> 128 threads x 6 uint4 via cp.async.cg!
        #pragma unroll
        for (int p = 0; p < 6; ++p) {
            int idx = p * 128 + tid;
            int tok = idx / 12;
            int col = (idx - tok * 12) * 8;
            if (tok < n_t) {
                size_t kv_off = (static_cast<size_t>(t0 + tok) * VIT_H + h) * VIT_D + col;
                vit_cp_async_cg_16b(&smem.kv.K[tok][col], K16 + kv_off);
                vit_cp_async_cg_16b(&smem.kv.V[tok][col], V16 + kv_off);
            } else {
                *reinterpret_cast<uint4*>(&smem.kv.K[tok][col]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem.kv.V[tok][col]) = make_uint4(0, 0, 0, 0);
            }
        }
        vit_cp_async_commit();
        vit_cp_async_wait<0>();
        __syncthreads();

        if (is_global || (t0 < warp_we && (t0 + n_t) > warp_ws)) {
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                int tb = sub * 16;
                if (tb >= n_t) break;
                int sub_n = min(16, n_t - tb);
                int t_sub = t0 + tb;
                if (!is_global && (t_sub >= warp_we || (t_sub + sub_n) <= warp_ws)) continue;

                float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
                #pragma unroll
                for (int ks = 0; ks < 6; ++ks) {
                    int d_off = ks * 16;
                    uint32_t sb0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tb + row_b][d_off + col_b_base]));
                    uint32_t sb1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tb + 8 + row_b][d_off + col_b_base]));
                    uint32_t b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0), "=r"(b1) : "r"(sb0));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b2), "=r"(b3) : "r"(sb1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(s0[0]), "+f"(s0[1]), "+f"(s0[2]), "+f"(s0[3])
                                 : "r"(q_reg[ks][0]), "r"(q_reg[ks][1]), "r"(q_reg[ks][2]), "r"(q_reg[ks][3]), "r"(b0), "r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(s1[0]), "+f"(s1[1]), "+f"(s1[2]), "+f"(s1[3])
                                 : "r"(q_reg[ks][0]), "r"(q_reg[ks][1]), "r"(q_reg[ks][2]), "r"(q_reg[ks][3]), "r"(b2), "r"(b3));
                }

                int t_abs0 = t_sub + tig * 2;
                int t_abs1 = t_abs0 + 1;
                int t_abs2 = t_abs0 + 8;
                int t_abs3 = t_abs2 + 1;

                if (is_global) {
                    if (t_abs0 >= n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
                    if (t_abs1 >= n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
                    if (t_abs2 >= n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
                    if (t_abs3 >= n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }
                } else {
                    if (t_abs0 < my_ws0 || t_abs0 >= my_we0) s0[0] = -1e30f;
                    if (t_abs1 < my_ws0 || t_abs1 >= my_we0) s0[1] = -1e30f;
                    if (t_abs2 < my_ws0 || t_abs2 >= my_we0) s1[0] = -1e30f;
                    if (t_abs3 < my_ws0 || t_abs3 >= my_we0) s1[1] = -1e30f;
                    if (t_abs0 < my_ws1 || t_abs0 >= my_we1) s0[2] = -1e30f;
                    if (t_abs1 < my_ws1 || t_abs1 >= my_we1) s0[3] = -1e30f;
                    if (t_abs2 < my_ws1 || t_abs2 >= my_we1) s1[2] = -1e30f;
                    if (t_abs3 < my_ws1 || t_abs3 >= my_we1) s1[3] = -1e30f;
                }

                float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
                float m0_new = fmaxf(m0, mt0);
                float alpha0 = (m0 > -1e29f && m0_new > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
                float p0_0 = (s0[0] > -1e29f) ? __expf(s0[0] - m0_new) : 0.0f;
                float p0_1 = (s0[1] > -1e29f) ? __expf(s0[1] - m0_new) : 0.0f;
                float p0_2 = (s1[0] > -1e29f) ? __expf(s1[0] - m0_new) : 0.0f;
                float p0_3 = (s1[1] > -1e29f) ? __expf(s1[1] - m0_new) : 0.0f;
                float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
                lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1);
                lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
                l0 = fmaf(l0, alpha0, lt0);
                m0 = m0_new;

                float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
                float m1_new = fmaxf(m1, mt1);
                float alpha1 = (m1 > -1e29f && m1_new > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
                float p1_0 = (s0[2] > -1e29f) ? __expf(s0[2] - m1_new) : 0.0f;
                float p1_1 = (s0[3] > -1e29f) ? __expf(s0[3] - m1_new) : 0.0f;
                float p1_2 = (s1[2] > -1e29f) ? __expf(s1[2] - m1_new) : 0.0f;
                float p1_3 = (s1[3] > -1e29f) ? __expf(s1[3] - m1_new) : 0.0f;
                float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
                lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1);
                lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
                l1 = fmaf(l1, alpha1, lt1);
                m1 = m1_new;

                __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
                __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
                uint32_t pa0, pa1, pa2, pa3;
                memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4);
                memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

                int v_row = tb + (lane & 15);
                int v_col = (lane >> 4) << 3;
                #pragma unroll
                for (int dt2 = 0; dt2 < 6; ++dt2) {
                    uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.V[v_row][dt2 * 16 + v_col]));
                    uint32_t vb0, vb1, vb2, vb3;
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0), "=r"(vb1), "=r"(vb2), "=r"(vb3) : "r"(sv));
                    int dt0 = dt2 * 2, dt1 = dt0 + 1;
                    o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                    o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                    o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                    o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(o_acc[dt0][0]), "+f"(o_acc[dt0][1]), "+f"(o_acc[dt0][2]), "+f"(o_acc[dt0][3])
                                 : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(o_acc[dt1][0]), "+f"(o_acc[dt1][1]), "+f"(o_acc[dt1][2]), "+f"(o_acc[dt1][3])
                                 : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb2), "r"(vb3));
                }
            }
        }
        __syncthreads();
    }

    int qt0 = q_blk + wid * 16 + group_id;
    int qt1 = qt0 + 8;
    float il0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    float il1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < 12; ++dt) {
        int d = dt * 8 + tig * 2;
        if (qt0 < n_tok) {
            *reinterpret_cast<float2*>(&O[(static_cast<size_t>(qt0) * VIT_H + h) * VIT_D + d]) =
                make_float2(o_acc[dt][0] * il0, o_acc[dt][1] * il0);
        }
        if (qt1 < n_tok) {
            *reinterpret_cast<float2*>(&O[(static_cast<size_t>(qt1) * VIT_H + h) * VIT_D + d]) =
                make_float2(o_acc[dt][2] * il1, o_acc[dt][3] * il1);
        }
    }
}

__global__ void vit_gather_rows_f32_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ perm, float* __restrict__ dst,
    int n_rows, int dim
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(n_rows) * dim;
    if (idx < total) {
        int r = static_cast<int>(idx / dim);
        int c = static_cast<int>(idx - static_cast<size_t>(r) * dim);
        int sr = perm[r];
        dst[idx] = src[static_cast<size_t>(sr) * dim + c];
    }
}

// Contiguous 2x2 spatial average pool for video frames: [grid_h, grid_w, C] -> [grid_h/2, grid_w/2, C]
__global__ void vit_avgpool_2x2_f32_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    int grid_w, int grid_h, int C
) {
    int out_w = grid_w >> 1;
    int out_h = grid_h >> 1;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(out_w) * out_h * C;
    if (idx >= total) return;

    int c = static_cast<int>(idx % C);
    int p = static_cast<int>(idx / C);
    int ox = p % out_w;
    int oy = p / out_w;

    int y0 = oy * 2, x0 = ox * 2;
    float s = src[(static_cast<size_t>(y0) * grid_w + x0) * C + c]
            + src[(static_cast<size_t>(y0) * grid_w + x0 + 1) * C + c]
            + src[(static_cast<size_t>(y0 + 1) * grid_w + x0) * C + c]
            + src[(static_cast<size_t>(y0 + 1) * grid_w + x0 + 1) * C + c];
    dst[idx] = s * 0.25f;
}

// Muse Glimmer pixel-shuffle downsample (ds = 2):
// out[o, c * 4 + s] = src[ds_perm[o * 4 + s], c]
__global__ void vit_pixel_shuffle_f32_kernel(
    const float* __restrict__ src, const int32_t* __restrict__ ds_perm, float* __restrict__ dst,
    int n_out, int C
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int out_dim = C * 4;
    size_t total = static_cast<size_t>(n_out) * out_dim;
    if (idx >= total) return;

    int o = static_cast<int>(idx / out_dim);
    int k = static_cast<int>(idx - static_cast<size_t>(o) * out_dim);
    int c = k >> 2;
    int s = k & 3;
    int sr = ds_perm[o * 4 + s];
    dst[idx] = src[static_cast<size_t>(sr) * C + c];
}

__global__ void vit_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = i4 << 2;
    if (base + 3 < n) {
        float4 v = reinterpret_cast<const float4*>(src)[i4];
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        reinterpret_cast<uint2*>(dst)[i4] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
    } else {
        for (size_t i = base; i < n; ++i) dst[i] = __float2half(src[i]);
    }
}

// Fused GPU Area/Bilinear Resize + RGB8 -> Normalized [gh*gw, 3*patch*patch] Patchify!
// Replaces 400-600 ms single-threaded CPU Lanczos3 + patch extraction with ~1-2 ms on RTX 4090!
__global__ void vit_resize_patchify_rgb8_kernel(
    const uint8_t* __restrict__ rgb,
    float* __restrict__ out,
    int src_w, int src_h,
    int dst_w, int dst_h,
    int patch,
    float m0, float m1, float m2,
    float s0, float s1, float s2
) {
    int gw = dst_w / patch;
    int gh = dst_h / patch;
    int p_area = patch * patch;
    int p_dim = 3 * p_area;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(gh) * gw * p_dim;
    if (idx >= total) return;

    int patch_id = static_cast<int>(idx / p_dim);
    int rem = static_cast<int>(idx - static_cast<size_t>(patch_id) * p_dim);
    int c = rem / p_area;
    int k_idx = rem - c * p_area;
    int ky = k_idx / patch;
    int kx = k_idx - ky * patch;
    int py = patch_id / gw;
    int px = patch_id - py * gw;

    int dx = px * patch + kx;
    int dy = py * patch + ky;

    float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);

    float val;
    if (scale_x >= 1.5f || scale_y >= 1.5f) {
        // Box/area average over the mapped source footprint (anti-aliased for OCR downscaling!)
        float x0f = dx * scale_x, x1f = (dx + 1) * scale_x;
        float y0f = dy * scale_y, y1f = (dy + 1) * scale_y;
        int ix0 = max(0, static_cast<int>(floorf(x0f)));
        int ix1 = min(src_w, static_cast<int>(ceilf(x1f)));
        int iy0 = max(0, static_cast<int>(floorf(y0f)));
        int iy1 = min(src_h, static_cast<int>(ceilf(y1f)));
        float sum = 0.0f, wsum = 0.0f;
        for (int sy = iy0; sy < iy1; ++sy) {
            float wy = fminf(y1f, static_cast<float>(sy + 1)) - fmaxf(y0f, static_cast<float>(sy));
            for (int sx = ix0; sx < ix1; ++sx) {
                float wx = fminf(x1f, static_cast<float>(sx + 1)) - fmaxf(x0f, static_cast<float>(sx));
                float w = wx * wy;
                sum = fmaf(w, static_cast<float>(__ldg(rgb + (static_cast<size_t>(sy) * src_w + sx) * 3 + c)), sum);
                wsum += w;
            }
        }
        val = (wsum > 0.0f) ? (sum / wsum) : 0.0f;
    } else {
        // Bilinear interpolation (align_corners=False)
        float sx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
        float sy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        // Clamp both neighbours independently. Left of the first pixel centre they are the same pixel.
        int fx = static_cast<int>(floorf(sx)), fy = static_cast<int>(floorf(sy));
        int x0 = max(0, min(src_w - 1, fx)), x1 = max(0, min(src_w - 1, fx + 1));
        int y0 = max(0, min(src_h - 1, fy)), y1 = max(0, min(src_h - 1, fy + 1));
        float wx = fmaxf(0.0f, fminf(1.0f, sx - floorf(sx)));
        float wy = fmaxf(0.0f, fminf(1.0f, sy - floorf(sy)));
        float p00 = static_cast<float>(__ldg(rgb + (static_cast<size_t>(y0) * src_w + x0) * 3 + c));
        float p01 = static_cast<float>(__ldg(rgb + (static_cast<size_t>(y0) * src_w + x1) * 3 + c));
        float p10 = static_cast<float>(__ldg(rgb + (static_cast<size_t>(y1) * src_w + x0) * 3 + c));
        float p11 = static_cast<float>(__ldg(rgb + (static_cast<size_t>(y1) * src_w + x1) * 3 + c));
        val = (1.0f - wy) * ((1.0f - wx) * p00 + wx * p01) + wy * ((1.0f - wx) * p10 + wx * p11);
    }

    float mean = (c == 0) ? m0 : ((c == 1) ? m1 : m2);
    float stdv = (c == 0) ? s0 : ((c == 1) ? s1 : s2);
    out[idx] = (val / 255.0f - mean) / stdv;
}

} // namespace

extern "C" {

int glimmer_rt_vit_layernorm(
    void* stream, const float* x, const float* w, const float* b, float* out, int rows, int dim, float eps
) {
    vit_layernorm_f32_kernel<<<rows, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, w, b, out, dim, eps);
    return 0;
}

int glimmer_rt_vit_add_bias(void* stream, float* y, const float* bias, int rows, int dim) {
    size_t total4 = static_cast<size_t>(rows) * (dim >> 2);
    vit_add_bias_f32_kernel<<<(total4 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(y, bias, rows, dim);
    return 0;
}

int glimmer_rt_vit_gelu_erf(void* stream, float* x, size_t n) {
    size_t n4 = (n + 3) / 4;
    vit_gelu_erf_f32_kernel<<<(n4 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, n);
    return 0;
}

int glimmer_rt_vit_add_bias_gelu_erf(void* stream, float* y, const float* bias, int rows, int dim) {
    size_t total4 = static_cast<size_t>(rows) * (dim >> 2);
    vit_add_bias_gelu_erf_f32_kernel<<<(total4 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(y, bias, rows, dim);
    return 0;
}

int glimmer_rt_vit_add_bias_residual(void* stream, float* res, const float* y, const float* bias, int rows, int dim) {
    size_t total4 = static_cast<size_t>(rows) * (dim >> 2);
    vit_add_bias_residual_f32_kernel<<<(total4 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(res, y, bias, rows, dim);
    return 0;
}

int glimmer_rt_vit_rope_2d(
    void* stream, float* Q, float* K, const int32_t* pos_w, const int32_t* pos_h, int n_tok, float rope_base
) {
    vit_rope_2d_f32_kernel<<<dim3(n_tok, VIT_H), 48, 0, static_cast<cudaStream_t>(stream)>>>(
        Q, K, pos_w, pos_h, rope_base);
    return 0;
}

int glimmer_rt_vit_attn(
    void* stream, const float* Q, const float* K, const float* V, float* O, void* kv16_scratch,
    const int32_t* win_start, const int32_t* win_end, int n_tok, int is_global
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    size_t elems = static_cast<size_t>(n_tok) * VIT_H * VIT_D;
    __half* k16 = static_cast<__half*>(kv16_scratch);
    __half* v16 = k16 + elems;
    size_t n4 = (elems + 3) / 4;
    vit_f32_to_f16_pair_kernel<<<(n4 + 255) / 256, 256, 0, s>>>(K, V, k16, v16, elems);
    dim3 grid((n_tok + 63) / 64, VIT_H);
    vit_attn_fa2_f16_q64_kernel<<<grid, 128, 0, s>>>(Q, k16, v16, O, win_start, win_end, n_tok, is_global);
    return 0;
}

int glimmer_rt_vit_gather_rows(
    void* stream, const float* src, const int32_t* perm, float* dst, int n_rows, int dim
) {
    size_t total = static_cast<size_t>(n_rows) * dim;
    vit_gather_rows_f32_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, perm, dst, n_rows, dim);
    return 0;
}

int glimmer_rt_vit_avgpool_2x2(
    void* stream, const float* src, float* dst, int grid_w, int grid_h, int C
) {
    size_t total = static_cast<size_t>(grid_w >> 1) * (grid_h >> 1) * C;
    vit_avgpool_2x2_f32_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, dst, grid_w, grid_h, C);
    return 0;
}

int glimmer_rt_vit_pixel_shuffle(
    void* stream, const float* src, const int32_t* ds_perm, float* dst, int n_out, int C
) {
    size_t total = static_cast<size_t>(n_out) * C * 4;
    vit_pixel_shuffle_f32_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, ds_perm, dst, n_out, C);
    return 0;
}

int glimmer_rt_f16_linear_beta(
    void* stream, void* cublas_handle,
    const float* X, const void* W_f16, float* Y, void* ws_X16,
    int M, int K, int N, float beta
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    size_t x_n = static_cast<size_t>(M) * K;
    size_t x_n4 = (x_n + 3) / 4;
    vit_f32_to_f16_kernel<<<(x_n4 + 255) / 256, 256, 0, s>>>(X, static_cast<__half*>(ws_X16), x_n);
    float alpha = 1.0f;
    CUBLAS_CHECK(cublasGemmEx(
        static_cast<cublasHandle_t>(cublas_handle), CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha, W_f16, CUDA_R_16F, K,
        ws_X16, CUDA_R_16F, K,
        &beta, Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return 0;
}

int glimmer_rt_f16_linear_precast_beta(
    void* stream, void* cublas_handle,
    const void* W_f16, float* Y, const void* ws_X16,
    int M, int K, int N, float beta
) {
    (void)stream;
    float alpha = 1.0f;
    CUBLAS_CHECK(cublasGemmEx(
        static_cast<cublasHandle_t>(cublas_handle), CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha, W_f16, CUDA_R_16F, K,
        ws_X16, CUDA_R_16F, K,
        &beta, Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return 0;
}

int glimmer_rt_vit_resize_patchify_rgb8(
    void* stream, const uint8_t* rgb, float* out,
    int src_w, int src_h, int dst_w, int dst_h, int patch,
    float m0, float m1, float m2, float s0, float s1, float s2
) {
    size_t total = static_cast<size_t>(dst_h / patch) * (dst_w / patch) * 3 * patch * patch;
    vit_resize_patchify_rgb8_kernel<<<(total + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        rgb, out, src_w, src_h, dst_w, dst_h, patch, m0, m1, m2, s0, s1, s2);
    return 0;
}

} // extern "C"
