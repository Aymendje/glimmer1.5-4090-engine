#include "common.cuh"

namespace {

constexpr int HQ = 32;
constexpr int HKV = 2;
constexpr int GQA = HQ / HKV; // 16 Q heads per KV head!
constexpr int D = 128;
constexpr int BLOCKS_PER_HEAD = D / 32; // 4 blocks of 32 values

__global__ void init_q_kernel(float* Q, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u + 13u;
        Q[i] = (static_cast<float>(h & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
    }
}

__global__ void init_kv_q4_kernel(Q4_0Block* K, Q4_0Block* V, size_t n_blocks) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_blocks) {
        uint32_t h = static_cast<uint32_t>(i) * 2246822519u + 7u;
        K[i].d = __float2half(0.02f + 0.01f * (static_cast<float>(h & 0xFFu) / 255.0f));
        V[i].d = __float2half(0.02f + 0.01f * (static_cast<float>((h >> 8) & 0xFFu) / 255.0f));
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            uint32_t b = (h ^ (static_cast<uint32_t>(j) * 0x45d9f3bu)) & 0xFFu;
            K[i].qs[j] = static_cast<uint8_t>(b);
            V[i].qs[j] = static_cast<uint8_t>((b * 3u + 17u) & 0xFFu);
        }
    }
}

// Convert legacy 18-byte Q4_0Block array into our engine's native 128B-aligned planar layout:
//   qs: [HKV, ctx, 4] of uint4  (64B/token/head -> exact 4 x 128-bit vectorized loads)
//   sc: [HKV, ctx, 4] of __half (8B/token/head  -> exact 1 x 64-bit uint2 load)
// Total size is IDENTICAL (72B/token/head = 3.656 GiB at 1M across 13 layers), but 100% coalesced!
__global__ void pack_q4_to_planar_kernel(
    const Q4_0Block* __restrict__ src,
    uint4* __restrict__ dst_qs,
    __half* __restrict__ dst_sc,
    size_t n_tokens_total
) {
    size_t t = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (t >= n_tokens_total) return;
    const Q4_0Block* sb = src + t * 4;
    uint4* dq = dst_qs + t * 4;
    __half* ds = dst_sc + t * 4;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        ds[blk] = sb[blk].d;
        uint4 v;
        memcpy(&v, sb[blk].qs, 16);
        dq[blk] = v;
    }
}

// Exact FP32 reference decode attention (on Q4_0Block layout).
__global__ void flash_decode_ref_kernel(
    const float* __restrict__ Q,
    const Q4_0Block* __restrict__ K,
    const Q4_0Block* __restrict__ V,
    float* __restrict__ O,
    int ctx_len
) {
    int qh = blockIdx.x;
    int kvh = qh / GQA;
    if (threadIdx.x != 0) return;

    const float scale = rsqrtf(static_cast<float>(D));
    float m = -1e30f;
    float l = 0.0f;
    float acc[D];
    for (int d = 0; d < D; ++d) acc[d] = 0.0f;

    const float* q = Q + qh * D;
    const Q4_0Block* k_base = K + static_cast<size_t>(kvh) * ctx_len * BLOCKS_PER_HEAD;
    const Q4_0Block* v_base = V + static_cast<size_t>(kvh) * ctx_len * BLOCKS_PER_HEAD;

    for (int t = 0; t < ctx_len; ++t) {
        const Q4_0Block* kb = k_base + static_cast<size_t>(t) * BLOCKS_PER_HEAD;
        const Q4_0Block* vb = v_base + static_cast<size_t>(t) * BLOCKS_PER_HEAD;

        float dot = 0.0f;
        for (int blk = 0; blk < 4; ++blk) {
            float dk = __half2float(kb[blk].d);
            for (int j = 0; j < 16; ++j) {
                uint8_t b = kb[blk].qs[j];
                int q0 = static_cast<int>(b & 0xFu) - 8;
                int q1 = static_cast<int>(b >> 4) - 8;
                dot += q[blk * 32 + j] * (static_cast<float>(q0) * dk);
                dot += q[blk * 32 + j + 16] * (static_cast<float>(q1) * dk);
            }
        }
        float s = dot * scale;
        float m_new = fmaxf(m, s);
        float alpha = expf(m - m_new);
        float beta = expf(s - m_new);
        l = l * alpha + beta;
        for (int blk = 0; blk < 4; ++blk) {
            float dv = __half2float(vb[blk].d);
            for (int j = 0; j < 16; ++j) {
                uint8_t b = vb[blk].qs[j];
                int v0 = static_cast<int>(b & 0xFu) - 8;
                int v1 = static_cast<int>(b >> 4) - 8;
                int d0 = blk * 32 + j;
                int d1 = d0 + 16;
                acc[d0] = acc[d0] * alpha + beta * (static_cast<float>(v0) * dv);
                acc[d1] = acc[d1] * alpha + beta * (static_cast<float>(v1) * dv);
            }
        }
        m = m_new;
    }
    float inv_l = 1.0f / l;
    for (int d = 0; d < D; ++d) O[qh * D + d] = acc[d] * inv_l;
}

// -----------------------------------------------------------------------------
// v0 Baseline: 18-byte Q4_0Block Split-K FlashDecoding (kept for comparison)
// -----------------------------------------------------------------------------
__global__ void flash_decode_q4_splitk_v0_kernel(
    const float* __restrict__ Q,
    const Q4_0Block* __restrict__ K,
    const Q4_0Block* __restrict__ V,
    float* __restrict__ part_O,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int ctx_len,
    int splits
) {
    int split_id = blockIdx.x;
    int kvh = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int chunk = (ctx_len + splits - 1) / splits;
    int t_start = split_id * chunk;
    int t_end = min(ctx_len, t_start + chunk);

    int qh0 = kvh * GQA + warp_id * 2;
    int qh1 = qh0 + 1;

    float q0[4], q1[4];
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        q0[blk] = Q[qh0 * D + blk * 32 + lane];
        q1[blk] = Q[qh1 * D + blk * 32 + lane];
    }

    float m0 = -1e30f, l0 = 0.0f, o0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m1 = -1e30f, l1 = 0.0f, o1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    constexpr int T_TILE = 16;
    __shared__ float smem_K[T_TILE][D];
    __shared__ float smem_V[T_TILE][D];

    const Q4_0Block* k_base = K + static_cast<size_t>(kvh) * ctx_len * BLOCKS_PER_HEAD;
    const Q4_0Block* v_base = V + static_cast<size_t>(kvh) * ctx_len * BLOCKS_PER_HEAD;
    const float scale = rsqrtf(static_cast<float>(D));

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        int tok = tid >> 4;
        int j = tid & 15;
        if (tok < n_tok) {
            const Q4_0Block* kb = k_base + static_cast<size_t>(t0 + tok) * BLOCKS_PER_HEAD;
            const Q4_0Block* vb = v_base + static_cast<size_t>(t0 + tok) * BLOCKS_PER_HEAD;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                float dk = __half2float(kb[blk].d);
                uint8_t bk = kb[blk].qs[j];
                smem_K[tok][blk * 32 + j]      = static_cast<float>(static_cast<int>(bk & 0xFu) - 8) * dk;
                smem_K[tok][blk * 32 + j + 16] = static_cast<float>(static_cast<int>(bk >> 4) - 8) * dk;

                float dv = __half2float(vb[blk].d);
                uint8_t bv = vb[blk].qs[j];
                smem_V[tok][blk * 32 + j]      = static_cast<float>(static_cast<int>(bv & 0xFu) - 8) * dv;
                smem_V[tok][blk * 32 + j + 16] = static_cast<float>(static_cast<int>(bv >> 4) - 8) * dv;
            }
        }
        __syncthreads();

        #pragma unroll 4
        for (int t = 0; t < n_tok; ++t) {
            float k_val[4], v_val[4];
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                k_val[blk] = smem_K[t][blk * 32 + lane];
                v_val[blk] = smem_V[t][blk * 32 + lane];
            }
            float dot0 = warp_reduce_sum(q0[0]*k_val[0] + q0[1]*k_val[1] + q0[2]*k_val[2] + q0[3]*k_val[3]) * scale;
            float dot1 = warp_reduce_sum(q1[0]*k_val[0] + q1[1]*k_val[1] + q1[2]*k_val[2] + q1[3]*k_val[3]) * scale;

            float m0_new = fmaxf(m0, dot0);
            float a0 = __expf(m0 - m0_new), b0 = __expf(dot0 - m0_new);
            l0 = l0 * a0 + b0; m0 = m0_new;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) o0[blk] = fmaf(o0[blk], a0, b0 * v_val[blk]);

            float m1_new = fmaxf(m1, dot1);
            float a1 = __expf(m1 - m1_new), b1 = __expf(dot1 - m1_new);
            l1 = l1 * a1 + b1; m1 = m1_new;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) o1[blk] = fmaf(o1[blk], a1, b1 * v_val[blk]);
        }
        __syncthreads();
    }

    size_t off0 = (static_cast<size_t>(qh0) * splits + split_id) * D;
    size_t off1 = (static_cast<size_t>(qh1) * splits + split_id) * D;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        part_O[off0 + blk * 32 + lane] = o0[blk];
        part_O[off1 + blk * 32 + lane] = o1[blk];
    }
    if (lane == 0) {
        part_m[qh0 * splits + split_id] = m0; part_l[qh0 * splits + split_id] = l0;
        part_m[qh1 * splits + split_id] = m1; part_l[qh1 * splits + split_id] = l1;
    }
}

// -----------------------------------------------------------------------------
// v1 Native Planar uint4-Aligned Split-K FlashDecoding for sm_89!
//
// Key design wins over v0:
//   1. Planar 128B-aligned KV: 256 threads load T_TILE=32 tokens of BOTH K_q4 and V_q4
//      in ONE single coalesced uint4 (16B) load per thread = 100% GDDR6X sector efficiency!
//   2. Dequant directly into packed FP16 shared memory (smem_K[32][128], smem_V[32][128] = 16 KB)
//      stored in half2 layout -> 2x faster smem reads & half the smem footprint!
//   3. splits = 128 -> 256 blocks = 2 blocks/SM across all 128 RTX 4090 SMs (hides DRAM latency).
//   4. Zero-sync register dequant + half2 FMA + __expf across 16 Q heads simultaneously (16x KV reuse).
// -----------------------------------------------------------------------------
__device__ __forceinline__ void dequant_u4_to_h2_row(uint4 q4, float sc, __half* dst_32) {
    // q4 holds 16 bytes: byte j has elem j in low nibble, elem j+16 in high nibble.
    const uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
    __half2 sc2 = __float2half2_rn(sc);
    __half2* lo_h2 = reinterpret_cast<__half2*>(dst_32);
    __half2* hi_h2 = reinterpret_cast<__half2*>(dst_32 + 16);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        uint32_t p = words[w];
        // Bytes 0,1 -> elements 4*w+0, 4*w+1 (low) and 16+4*w+0, 16+4*w+1 (high)
        int lo0 = static_cast<int>(p & 0xFu) - 8;
        int hi0 = static_cast<int>((p >> 4) & 0xFu) - 8;
        int lo1 = static_cast<int>((p >> 8) & 0xFu) - 8;
        int hi1 = static_cast<int>((p >> 12) & 0xFu) - 8;
        int lo2 = static_cast<int>((p >> 16) & 0xFu) - 8;
        int hi2 = static_cast<int>((p >> 20) & 0xFu) - 8;
        int lo3 = static_cast<int>((p >> 24) & 0xFu) - 8;
        int hi3 = static_cast<int>((p >> 28) & 0xFu) - 8;

        lo_h2[w * 2 + 0] = __hmul2(__floats2half2_rn(static_cast<float>(lo0), static_cast<float>(lo1)), sc2);
        lo_h2[w * 2 + 1] = __hmul2(__floats2half2_rn(static_cast<float>(lo2), static_cast<float>(lo3)), sc2);
        hi_h2[w * 2 + 0] = __hmul2(__floats2half2_rn(static_cast<float>(hi0), static_cast<float>(hi1)), sc2);
        hi_h2[w * 2 + 1] = __hmul2(__floats2half2_rn(static_cast<float>(hi2), static_cast<float>(hi3)), sc2);
    }
}

__global__ void flash_decode_planar_q4_sm89_kernel(
    const float* __restrict__ Q,       // [HQ, D]
    const uint4* __restrict__ K_qs,    // [HKV, ctx, 4]
    const __half* __restrict__ K_sc,   // [HKV, ctx, 4]
    const uint4* __restrict__ V_qs,    // [HKV, ctx, 4]
    const __half* __restrict__ V_sc,   // [HKV, ctx, 4]
    float* __restrict__ part_O,        // [HQ, splits, D]
    float* __restrict__ part_m,        // [HQ, splits]
    float* __restrict__ part_l,        // [HQ, splits]
    int ctx_len,
    int splits
) {
    int split_id = blockIdx.x;
    int kvh = blockIdx.y;
    int tid = threadIdx.x;    // 0..255 (8 warps)
    int warp_id = tid >> 5;   // 0..7
    int lane = tid & 31;      // 0..31

    int chunk = (ctx_len + splits - 1) / splits;
    int t_start = split_id * chunk;
    int t_end = min(ctx_len, t_start + chunk);

    int qh0 = kvh * GQA + warp_id * 2;
    int qh1 = qh0 + 1;

    // Each lane owns 4 contiguous elements: [lane*4 .. lane*4+3] -> 2x half2 / float2 reads from smem!
    // Pre-multiply Q by 1/sqrt(D) once outside the loop!
    const float scale = rsqrtf(static_cast<float>(D));
    float q0_0 = Q[qh0 * D + lane * 4 + 0] * scale;
    float q0_1 = Q[qh0 * D + lane * 4 + 1] * scale;
    float q0_2 = Q[qh0 * D + lane * 4 + 2] * scale;
    float q0_3 = Q[qh0 * D + lane * 4 + 3] * scale;

    float q1_0 = Q[qh1 * D + lane * 4 + 0] * scale;
    float q1_1 = Q[qh1 * D + lane * 4 + 1] * scale;
    float q1_2 = Q[qh1 * D + lane * 4 + 2] * scale;
    float q1_3 = Q[qh1 * D + lane * 4 + 3] * scale;

    float m0 = -1e30f, l0 = 0.0f, o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f, o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;

    constexpr int T_TILE = 32;
    // Padded slightly? 128 halfs = 256 bytes = 64 banks -> lane*4 halfs = 8 bytes (uint2), stride 8B/lane = zero conflict!
    __shared__ __align__(16) __half smem_K[T_TILE][D];
    __shared__ __align__(16) __half smem_V[T_TILE][D];

    const size_t head_base = static_cast<size_t>(kvh) * ctx_len * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);

        // Threads 0..127 load K (32 tokens x 4 blocks = 128 coalesced uint4 loads = 2048B)!
        // Threads 128..255 load V (32 tokens x 4 blocks = 128 coalesced uint4 loads = 2048B)!
        int is_v = tid >> 7;      // 0 = K, 1 = V
        int local_id = tid & 127; // 0..127
        int tok = local_id >> 2;  // 0..31
        int blk = local_id & 3;   // 0..3

        if (tok < n_tok) {
            size_t idx = static_cast<size_t>(t0 + tok) * 4 + blk;
            if (!is_v) {
                uint4 q4 = __ldg(kq_base + idx);
                float sc = __half2float(__ldg(ks_base + idx));
                dequant_u4_to_h2_row(q4, sc, &smem_K[tok][blk * 32]);
            } else {
                uint4 q4 = __ldg(vq_base + idx);
                float sc = __half2float(__ldg(vs_base + idx));
                dequant_u4_to_h2_row(q4, sc, &smem_V[tok][blk * 32]);
            }
        }
        __syncthreads();

        // All 8 warps (16 Q heads) consume all 32 tokens from FP16 smem via 64-bit uint2 loads!
        #pragma unroll 8
        for (int t = 0; t < n_tok; ++t) {
            uint2 k_u2 = *reinterpret_cast<const uint2*>(&smem_K[t][lane * 4]);
            uint2 v_u2 = *reinterpret_cast<const uint2*>(&smem_V[t][lane * 4]);
            const __half2* kh2 = reinterpret_cast<const __half2*>(&k_u2);
            const __half2* vh2 = reinterpret_cast<const __half2*>(&v_u2);
            float2 kf0 = __half22float2(kh2[0]);
            float2 kf1 = __half22float2(kh2[1]);
            float2 vf0 = __half22float2(vh2[0]);
            float2 vf1 = __half22float2(vh2[1]);

            float d0 = fmaf(q0_0, kf0.x, fmaf(q0_1, kf0.y, fmaf(q0_2, kf1.x, q0_3 * kf1.y)));
            float d1 = fmaf(q1_0, kf0.x, fmaf(q1_1, kf0.y, fmaf(q1_2, kf1.x, q1_3 * kf1.y)));
            d0 = warp_reduce_sum(d0);
            d1 = warp_reduce_sum(d1);

            float m0_new = fmaxf(m0, d0);
            float a0 = __expf(m0 - m0_new);
            float b0 = __expf(d0 - m0_new);
            l0 = fmaf(l0, a0, b0);
            m0 = m0_new;
            o0_0 = fmaf(o0_0, a0, b0 * vf0.x);
            o0_1 = fmaf(o0_1, a0, b0 * vf0.y);
            o0_2 = fmaf(o0_2, a0, b0 * vf1.x);
            o0_3 = fmaf(o0_3, a0, b0 * vf1.y);

            float m1_new = fmaxf(m1, d1);
            float a1 = __expf(m1 - m1_new);
            float b1 = __expf(d1 - m1_new);
            l1 = fmaf(l1, a1, b1);
            m1 = m1_new;
            o1_0 = fmaf(o1_0, a1, b1 * vf0.x);
            o1_1 = fmaf(o1_1, a1, b1 * vf0.y);
            o1_2 = fmaf(o1_2, a1, b1 * vf1.x);
            o1_3 = fmaf(o1_3, a1, b1 * vf1.y);
        }
        __syncthreads();
    }

    size_t off0 = (static_cast<size_t>(qh0) * splits + split_id) * D + lane * 4;
    size_t off1 = (static_cast<size_t>(qh1) * splits + split_id) * D + lane * 4;
    *reinterpret_cast<float4*>(part_O + off0) = make_float4(o0_0, o0_1, o0_2, o0_3);
    *reinterpret_cast<float4*>(part_O + off1) = make_float4(o1_0, o1_1, o1_2, o1_3);
    if (lane == 0) {
        part_m[qh0 * splits + split_id] = m0; part_l[qh0 * splits + split_id] = l0;
        part_m[qh1 * splits + split_id] = m1; part_l[qh1 * splits + split_id] = l1;
    }
}

__global__ void flash_decode_merge_kernel(
    const float* __restrict__ part_O,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    float* __restrict__ O,
    int splits
) {
    int qh = blockIdx.x;
    int d = threadIdx.x; // 0..127
    float m_max = -1e30f;
    for (int s = 0; s < splits; ++s) {
        m_max = fmaxf(m_max, part_m[qh * splits + s]);
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        float pm = part_m[qh * splits + s];
        float w = (pm > -1e29f) ? __expf(pm - m_max) : 0.0f;
        l_sum += part_l[qh * splits + s] * w;
        acc += part_O[(static_cast<size_t>(qh) * splits + s) * D + d] * w;
    }
    O[qh * D + d] = acc / l_sum;
}

// -----------------------------------------------------------------------------
// v2 GQA-16 Tensor Core FlashDecoding over 128B-Aligned Planar uint4 KV!
//
// Exploits Muse Glimmer 1.5's exact GQA=16 (32 Q heads / 2 KV heads, D=128):
//   - Q[16, 128] x K[16, 128]^T -> S[16, 16] via mma.sync.aligned.m16n8k16!
//   - Online softmax across 16 tokens in 2 shuffles (16x fewer SFU __expf ops!)
//   - ZERO-SHUFFLE register-to-register handoff from S[16,16] -> P[16,16] ->
//     O[16, 128] += P[16, 16] x V[16, 128] via mma.sync.aligned.m16n8k16!
//   - 4 warps/block process 64 tokens/tile (256 coalesced uint4 loads/tile)!
// -----------------------------------------------------------------------------
__global__ void flash_decode_planar_q4_tc_v2_kernel(
    const float* __restrict__ Q,       // [HQ, D]
    const uint4* __restrict__ K_qs,    // [HKV, ctx, 4]
    const __half* __restrict__ K_sc,   // [HKV, ctx, 4]
    const uint4* __restrict__ V_qs,    // [HKV, ctx, 4]
    const __half* __restrict__ V_sc,   // [HKV, ctx, 4]
    float* __restrict__ part_O,        // [HQ, splits*4, D]
    float* __restrict__ part_m,        // [HQ, splits*4]
    float* __restrict__ part_l,        // [HQ, splits*4]
    int ctx_len,
    int splits
) {
    int split_id = blockIdx.x;
    int kvh = blockIdx.y;
    int tid = threadIdx.x;     // 0..127 (4 warps)
    int warp_id = tid >> 5;    // 0..3
    int lane = tid & 31;       // 0..31
    int group_id = lane >> 2;  // 0..7
    int tig = lane & 3;        // 0..3

    constexpr int T_TILE = 64;
    __shared__ __align__(16) __half smem_Q[GQA][D + 8];
    __shared__ __align__(16) __half smem_K[T_TILE][D + 8];
    __shared__ __align__(16) __half smem_V[T_TILE][D + 8];

    // 1. Preload Q[kvh*16 .. kvh*16+15, 0..127] * 1/sqrt(D) into smem_Q ONCE!
    const float scale = rsqrtf(static_cast<float>(D));
    for (int idx = tid; idx < GQA * D; idx += 128) {
        int qh_l = idx >> 7;
        int d = idx & 127;
        smem_Q[qh_l][d] = __float2half(Q[(kvh * GQA + qh_l) * D + d] * scale);
    }
    __syncthreads();

    int chunk = (ctx_len + splits - 1) / splits;
    int t_start = split_id * chunk;
    int t_end = min(ctx_len, t_start + chunk);

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const size_t head_base = static_cast<size_t>(kvh) * ctx_len * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;

    int tok_base = warp_id * 16;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);

        // 2. Coalesced load & dequant of 64 tokens (256 blocks) of K and V (2 blocks/thread each).
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int b_idx = pass * 128 + tid; // 0..255
            int tok = b_idx >> 2;         // 0..63
            int blk = b_idx & 3;          // 0..3
            if (tok < n_tok) {
                size_t idx = static_cast<size_t>(t0 + tok) * 4 + blk;
                uint4 kq = __ldg(kq_base + idx);
                float ks = __half2float(__ldg(ks_base + idx));
                dequant_u4_to_h2_row(kq, ks, &smem_K[tok][blk * 32]);

                uint4 vq = __ldg(vq_base + idx);
                float vs = __half2float(__ldg(vs_base + idx));
                dequant_u4_to_h2_row(vq, vs, &smem_V[tok][blk * 32]);
            } else {
                // Zero-pad tail V so masked probabilities (0.0) never multiply uninitialized smem.
                uint4 zero4 = make_uint4(0, 0, 0, 0);
                uint4* vdst = reinterpret_cast<uint4*>(&smem_V[tok][blk * 32]);
                vdst[0] = zero4; vdst[1] = zero4; vdst[2] = zero4; vdst[3] = zero4;
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
            // 3. Q[16, 128] x K_warp[16, 128]^T -> s0[16, 8] (toks 0..7) & s1[16, 8] (toks 8..15)
            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d0 = ks * 16 + tig * 2;
                int d1 = d0 + 8;
                uint32_t a0, a1, a2, a3;
                memcpy(&a0, &smem_Q[group_id][d0], 4);
                memcpy(&a1, &smem_Q[group_id + 8][d0], 4);
                memcpy(&a2, &smem_Q[group_id][d1], 4);
                memcpy(&a3, &smem_Q[group_id + 8][d1], 4);

                uint32_t b0, b1, b2, b3;
                memcpy(&b0, &smem_K[tok_base + group_id][d0], 4);
                memcpy(&b1, &smem_K[tok_base + group_id][d1], 4);
                memcpy(&b2, &smem_K[tok_base + 8 + group_id][d0], 4);
                memcpy(&b3, &smem_K[tok_base + 8 + group_id][d1], 4);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s0[0]), "+f"(s0[1]), "+f"(s0[2]), "+f"(s0[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s1[0]), "+f"(s1[1]), "+f"(s1[2]), "+f"(s1[3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b2), "r"(b3)
                );
            }

            // Mask out-of-range tail tokens
            int tc0 = tok_base + tig * 2;
            int tc1 = tc0 + 1;
            int tc2 = tok_base + 8 + tig * 2;
            int tc3 = tc2 + 1;
            if (tc0 >= n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (tc1 >= n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (tc2 >= n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (tc3 >= n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }

            // 4. Online softmax across 16 tokens in just 2 warp shuffles!
            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = __expf(s0[0] - m0_new);
            float p0_1 = __expf(s0[1] - m0_new);
            float p0_2 = __expf(s1[0] - m0_new);
            float p0_3 = __expf(s1[1] - m0_new);
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0);
            m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = __expf(s0[2] - m1_new);
            float p1_1 = __expf(s0[3] - m1_new);
            float p1_2 = __expf(s1[2] - m1_new);
            float p1_3 = __expf(s1[3] - m1_new);
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1);
            m1 = m1_new;

            // Zero-shuffle P[16, 16] A-fragment packing for mma.m16n8k16!
            __half2 hp0 = __floats2half2_rn(p0_0, p0_1);
            __half2 hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3);
            __half2 hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4);
            memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            // 5. Rescale O + Tensor Core P[16, 16] x V_warp[16, 128] -> o_acc[16][4]!
            int vt0 = tok_base + tig * 2;
            int vt1 = vt0 + 1;
            int vt2 = tok_base + 8 + tig * 2;
            int vt3 = vt2 + 1;

            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;

                int col = dt * 8 + group_id;
                __half2 hv0 = __halves2half2(smem_V[vt0][col], smem_V[vt1][col]);
                __half2 hv1 = __halves2half2(smem_V[vt2][col], smem_V[vt3][col]);
                uint32_t vb0, vb1;
                memcpy(&vb0, &hv0, 4); memcpy(&vb1, &hv1, 4);

                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(o_acc[dt][0]), "+f"(o_acc[dt][1]), "+f"(o_acc[dt][2]), "+f"(o_acc[dt][3])
                    : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0), "r"(vb1)
                );
            }
        }
        __syncthreads();
    }

    int total_splits = splits * 4;
    int out_split = split_id * 4 + warp_id;
    int qh0 = kvh * GQA + group_id;
    int qh1 = qh0 + 8;

    size_t base0 = (static_cast<size_t>(qh0) * total_splits + out_split) * D;
    size_t base1 = (static_cast<size_t>(qh1) * total_splits + out_split) * D;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + tig * 2;
        part_O[base0 + d]     = o_acc[dt][0];
        part_O[base0 + d + 1] = o_acc[dt][1];
        part_O[base1 + d]     = o_acc[dt][2];
        part_O[base1 + d + 1] = o_acc[dt][3];
    }
    if (tig == 0) {
        part_m[qh0 * total_splits + out_split] = m0;
        part_l[qh0 * total_splits + out_split] = l0;
        part_m[qh1 * total_splits + out_split] = m1;
        part_l[qh1 * total_splits + out_split] = l1;
    }
}

} // namespace

// layout_mode: 0 = legacy 18B Q4_0Block struct (v0)
//              1 = native 128B-aligned planar uint4 layout (v1 scalar)
//              2 = native 128B-aligned planar uint4 layout (v2 GQA-16 Tensor Core!)
extern "C" int glimmer_bench_flash_decode_q4(int ctx_len, int layout_mode, GlimmerFlashDecodeResult* out) {
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    const int splits = (layout_mode == 0) ? 64 : 128;
    const int merge_splits = (layout_mode == 2) ? (splits * 4) : splits;
    const size_t n_tok_total = static_cast<size_t>(HKV) * ctx_len;
    const size_t kv_blocks = n_tok_total * BLOCKS_PER_HEAD;
    const size_t kv_bytes = kv_blocks * sizeof(Q4_0Block);

    float *d_Q = nullptr, *d_O = nullptr, *d_Oref = nullptr;
    float *d_partO = nullptr, *d_partM = nullptr, *d_partL = nullptr;
    Q4_0Block *d_K = nullptr, *d_V = nullptr;
    uint4 *d_Kq = nullptr, *d_Vq = nullptr;
    __half *d_Ks = nullptr, *d_Vs = nullptr;

    CUDA_CHECK(cudaMalloc(&d_Q, HQ * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O, HQ * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Oref, HQ * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partO, static_cast<size_t>(HQ) * merge_splits * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partM, static_cast<size_t>(HQ) * merge_splits * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_partL, static_cast<size_t>(HQ) * merge_splits * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K, kv_bytes));
    CUDA_CHECK(cudaMalloc(&d_V, kv_bytes));

    init_q_kernel<<<(HQ * D + 255) / 256, 256, 0, stream>>>(d_Q, HQ * D);
    init_kv_q4_kernel<<<(kv_blocks + 255) / 256, 256, 0, stream>>>(d_K, d_V, kv_blocks);

    if (layout_mode >= 1) {
        CUDA_CHECK(cudaMalloc(&d_Kq, kv_blocks * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_Vq, kv_blocks * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_Ks, kv_blocks * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_Vs, kv_blocks * sizeof(__half)));
        pack_q4_to_planar_kernel<<<(n_tok_total + 255) / 256, 256, 0, stream>>>(d_K, d_Kq, d_Ks, n_tok_total);
        pack_q4_to_planar_kernel<<<(n_tok_total + 255) / 256, 256, 0, stream>>>(d_V, d_Vq, d_Vs, n_tok_total);
    }

    // Parity check at min(ctx_len, 4096) against exact FP32 reference.
    int check_ctx = std::min(ctx_len, 4096);
    flash_decode_ref_kernel<<<HQ, 1, 0, stream>>>(d_Q, d_K, d_V, d_Oref, check_ctx);
    dim3 check_grid(splits, HKV);
    if (layout_mode == 0) {
        flash_decode_q4_splitk_v0_kernel<<<check_grid, 256, 0, stream>>>(
            d_Q, d_K, d_V, d_partO, d_partM, d_partL, check_ctx, splits);
    } else if (layout_mode == 1) {
        flash_decode_planar_q4_sm89_kernel<<<check_grid, 256, 0, stream>>>(
            d_Q, d_Kq, d_Ks, d_Vq, d_Vs, d_partO, d_partM, d_partL, check_ctx, splits);
    } else {
        flash_decode_planar_q4_tc_v2_kernel<<<check_grid, 128, 0, stream>>>(
            d_Q, d_Kq, d_Ks, d_Vq, d_Vs, d_partO, d_partM, d_partL, check_ctx, splits);
    }
    flash_decode_merge_kernel<<<HQ, D, 0, stream>>>(d_partO, d_partM, d_partL, d_O, merge_splits);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_ref(HQ * D), h_got(HQ * D);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_Oref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_O, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
    double max_abs = 0.0, num = 0.0, den = 0.0;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        double d = std::abs(static_cast<double>(h_ref[i]) - static_cast<double>(h_got[i]));
        if (d > max_abs) max_abs = d;
        num += d * d;
        den += static_cast<double>(h_ref[i]) * static_cast<double>(h_ref[i]);
    }
    double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : 0.0;

    L2Flusher flusher;
    if (ctx_len <= 131072) {
        if (flusher.init() != 0) return -1;
    }

    dim3 grid(splits, HKV);
    int iters = (ctx_len >= 524288) ? 30 : 40;
    double med_us = 0.0, p95_us = 0.0;
    int rc = bench_cuda_us(
        stream, 6, iters,
        [&]() {
            if (layout_mode == 0) {
                flash_decode_q4_splitk_v0_kernel<<<grid, 256, 0, stream>>>(
                    d_Q, d_K, d_V, d_partO, d_partM, d_partL, ctx_len, splits);
            } else if (layout_mode == 1) {
                flash_decode_planar_q4_sm89_kernel<<<grid, 256, 0, stream>>>(
                    d_Q, d_Kq, d_Ks, d_Vq, d_Vs, d_partO, d_partM, d_partL, ctx_len, splits);
            } else {
                flash_decode_planar_q4_tc_v2_kernel<<<grid, 128, 0, stream>>>(
                    d_Q, d_Kq, d_Ks, d_Vq, d_Vs, d_partO, d_partM, d_partL, ctx_len, splits);
            }
            flash_decode_merge_kernel<<<HQ, D, 0, stream>>>(d_partO, d_partM, d_partL, d_O, merge_splits);
        },
        med_us, p95_us, ctx_len <= 131072 ? &flusher : nullptr);
    flusher.destroy();
    if (rc != 0) return rc;

    const double bytes_read = 2.0 * static_cast<double>(kv_bytes);
    out->ctx_len = ctx_len;
    out->single_layer_us = med_us;
    out->all_13_layers_ms = (med_us * 13.0) / 1000.0;
    out->eff_gb_s = bytes_read / (med_us * 1e-6) / 1e9;
    out->max_abs_err = max_abs;
    out->rel_l2_err = rel_l2;

    if (d_Kq) CUDA_CHECK(cudaFree(d_Kq));
    if (d_Vq) CUDA_CHECK(cudaFree(d_Vq));
    if (d_Ks) CUDA_CHECK(cudaFree(d_Ks));
    if (d_Vs) CUDA_CHECK(cudaFree(d_Vs));
    CUDA_CHECK(cudaFree(d_Q));
    CUDA_CHECK(cudaFree(d_O));
    CUDA_CHECK(cudaFree(d_Oref));
    CUDA_CHECK(cudaFree(d_partO));
    CUDA_CHECK(cudaFree(d_partM));
    CUDA_CHECK(cudaFree(d_partL));
    CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return 0;
}
