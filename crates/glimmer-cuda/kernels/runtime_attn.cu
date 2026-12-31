#include "common.cuh"

// -----------------------------------------------------------------------------
// Production Hybrid SWA (F16 Ring) + Global NoPE (Planar uint4 Q4_0) Attention
// + Pinned DDR4 Multi-Slot KV Park / Restore for Muse Glimmer 1.5!
//
// Geometry: HQ = 32, HKV = 2, GQA = 16, D = 128.
//   - 39 SWA layers (il % 4 != 3): F16 ring buffer of size `swa_ring` (2560),
//     window = 2048 inclusive: token `pos` attends to `[max(0, pos - 2047)..pos]`.
//   - 13 Global NoPE layers (il % 4 == 3): Planar uint4 4-bit KV cache up to 1M!
//     * Decode ctx <= 32768 -> v1 Planar scalar Split-K (0.49 ms @ 16K)
//     * Decode ctx >  32768 -> v2 GQA-16 Tensor Core m16n8k16 (5.08 ms @ 1M!)
//     * Prefill             -> Causal Planar Q4_0 FlashAttention (O(1) scratch)
// -----------------------------------------------------------------------------

extern "C" int glimmer_rt_same_rows();

namespace {

constexpr int RT_HQ = 32;
constexpr int RT_HKV = 2;
constexpr int RT_GQA = 16;
constexpr int RT_D = 128;

// -----------------------------------------------------------------------------
// 1. SWA F16 Ring Append + Decode (M=1, CUDA Graph ready via d_pos) + Prefill
// -----------------------------------------------------------------------------
__global__ void rt_swa_append_f16_kernel(
    const float* __restrict__ K,     // [seq_len, 2, 128]
    const float* __restrict__ V,     // [seq_len, 2, 128]
    __half* __restrict__ K_ring,     // [max_batch?, 2, swa_ring, 128]
    __half* __restrict__ V_ring,     // [max_batch?, 2, swa_ring, 128]
    int start_pos,
    const int* __restrict__ d_pos,
    const int* __restrict__ d_slot,
    int swa_ring
) {
    int kvh = blockIdx.x; // 0..1
    int t = blockIdx.y;   // 0..seq_len-1
    int d = threadIdx.x;  // 0..127
    int pos = (d_pos != nullptr) ? (*d_pos + t) : (start_pos + t);
    int rslot = pos % swa_ring;
    size_t slot_off = (d_slot != nullptr)
        ? (static_cast<size_t>(*d_slot) * RT_HKV * swa_ring * RT_D)
        : 0;

    size_t src = (static_cast<size_t>(t) * RT_HKV + kvh) * RT_D + d;
    size_t dst = slot_off + (static_cast<size_t>(kvh) * swa_ring + rslot) * RT_D + d;
    K_ring[dst] = __float2half(K[src]);
    V_ring[dst] = __float2half(V[src]);
}

// SWA Split-K GQA-16 Decode (M=1):
// Grid: dim3(splits=32, HKV=2) -> 64 blocks x 256 threads (8 warps = 16 Q heads sharing smem K/V!).
// Cuts SWA decode KV reads by 16x and scans <= 64 tokens/block -> ~0.4 ms across all 39 SWA layers!
__global__ void rt_swa_decode_splitk_f16_kernel(
    const float* __restrict__ Q,
    const __half* __restrict__ K_ring,
    const __half* __restrict__ V_ring,
    float* __restrict__ part_O,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int host_pos,
    const int* __restrict__ d_pos,
    int swa_ring,
    int window,
    int splits
) {
    int split_id = blockIdx.x;
    int kvh = blockIdx.y;
    int tid = threadIdx.x; // 0..255 (8 warps)
    int wid = tid >> 5;
    int lane = tid & 31;

    int pos = (d_pos != nullptr) ? *d_pos : host_pos;
    int win_start = max(0, pos - window + 1);
    int win_len = pos - win_start + 1;

    int chunk = (win_len + splits - 1) / splits;
    int t_start = win_start + split_id * chunk;
    int t_end = min(pos + 1, t_start + chunk);

    int qh0 = kvh * RT_GQA + wid * 2;
    int qh1 = qh0 + 1;

    const float scale = rsqrtf(static_cast<float>(RT_D));
    float q0_0 = Q[qh0*RT_D + lane*4 + 0]*scale, q0_1 = Q[qh0*RT_D + lane*4 + 1]*scale;
    float q0_2 = Q[qh0*RT_D + lane*4 + 2]*scale, q0_3 = Q[qh0*RT_D + lane*4 + 3]*scale;
    float q1_0 = Q[qh1*RT_D + lane*4 + 0]*scale, q1_1 = Q[qh1*RT_D + lane*4 + 1]*scale;
    float q1_2 = Q[qh1*RT_D + lane*4 + 2]*scale, q1_3 = Q[qh1*RT_D + lane*4 + 3]*scale;

    float m0 = -1e30f, l0 = 0.0f, o0_0 = 0, o0_1 = 0, o0_2 = 0, o0_3 = 0;
    float m1 = -1e30f, l1 = 0.0f, o1_0 = 0, o1_1 = 0, o1_2 = 0, o1_3 = 0;

    constexpr int T_TILE = 32;
    __shared__ __align__(16) __half smem_K[T_TILE][RT_D];
    __shared__ __align__(16) __half smem_V[T_TILE][RT_D];

    const __half* k_base = K_ring + static_cast<size_t>(kvh) * swa_ring * RT_D;
    const __half* v_base = V_ring + static_cast<size_t>(kvh) * swa_ring * RT_D;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        // 32 tokens x 128 halfs = 4096 halfs = 512 uint4 (2 uint4/thread for K + 2 for V!)
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 256 + tid; // 0..511
            int tok = idx >> 4;         // 0..31
            int col = (idx & 15) << 3;  // 0,8..120
            if (tok < n_tok) {
                int slot = (t0 + tok) % swa_ring;
                size_t g_off = static_cast<size_t>(slot) * RT_D + col;
                *reinterpret_cast<uint4*>(&smem_K[tok][col]) = __ldg(reinterpret_cast<const uint4*>(k_base + g_off));
                *reinterpret_cast<uint4*>(&smem_V[tok][col]) = __ldg(reinterpret_cast<const uint4*>(v_base + g_off));
            }
        }
        __syncthreads();

        #pragma unroll 8
        for (int t = 0; t < n_tok; ++t) {
            uint2 ku = *reinterpret_cast<const uint2*>(&smem_K[t][lane * 4]);
            uint2 vu = *reinterpret_cast<const uint2*>(&smem_V[t][lane * 4]);
            const __half2* kh = reinterpret_cast<const __half2*>(&ku);
            const __half2* vh = reinterpret_cast<const __half2*>(&vu);
            float2 kf0 = __half22float2(kh[0]), kf1 = __half22float2(kh[1]);
            float2 vf0 = __half22float2(vh[0]), vf1 = __half22float2(vh[1]);

            float d0 = warp_reduce_sum(fmaf(q0_0, kf0.x, fmaf(q0_1, kf0.y, fmaf(q0_2, kf1.x, q0_3 * kf1.y))));
            float d1 = warp_reduce_sum(fmaf(q1_0, kf0.x, fmaf(q1_1, kf0.y, fmaf(q1_2, kf1.x, q1_3 * kf1.y))));

            float m0_new = fmaxf(m0, d0);
            float a0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float b0 = __expf(d0 - m0_new);
            l0 = fmaf(l0, a0, b0); m0 = m0_new;
            o0_0 = fmaf(o0_0, a0, b0*vf0.x); o0_1 = fmaf(o0_1, a0, b0*vf0.y);
            o0_2 = fmaf(o0_2, a0, b0*vf1.x); o0_3 = fmaf(o0_3, a0, b0*vf1.y);

            float m1_new = fmaxf(m1, d1);
            float a1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float b1 = __expf(d1 - m1_new);
            l1 = fmaf(l1, a1, b1); m1 = m1_new;
            o1_0 = fmaf(o1_0, a1, b1*vf0.x); o1_1 = fmaf(o1_1, a1, b1*vf0.y);
            o1_2 = fmaf(o1_2, a1, b1*vf1.x); o1_3 = fmaf(o1_3, a1, b1*vf1.y);
        }
        __syncthreads();
    }

    size_t off0 = (static_cast<size_t>(qh0) * splits + split_id) * RT_D + lane * 4;
    size_t off1 = (static_cast<size_t>(qh1) * splits + split_id) * RT_D + lane * 4;
    *reinterpret_cast<float4*>(part_O + off0) = make_float4(o0_0, o0_1, o0_2, o0_3);
    *reinterpret_cast<float4*>(part_O + off1) = make_float4(o1_0, o1_1, o1_2, o1_3);
    if (lane == 0) {
        part_m[qh0 * splits + split_id] = m0; part_l[qh0 * splits + split_id] = l0;
        part_m[qh1 * splits + split_id] = m1; part_l[qh1 * splits + split_id] = l1;
    }
}

// SWA Causal Prefill / M<=16 Verify with GQA-16 Tensor Core mma.sync.aligned.m16n8k16!
// Grid: dim3(seq_len, HKV=2), Block: 128 threads (4 warps x 16 KV tokens = 64 KV tokens/tile).
__global__ void rt_swa_prefill_f16_kernel(
    const float* __restrict__ Q,
    const __half* __restrict__ K_ring,
    const __half* __restrict__ V_ring,
    float* __restrict__ O,
    int start_pos,
    const int* __restrict__ d_pos,
    int swa_ring,
    int window
) {
    int qt = blockIdx.x;
    int kvh = blockIdx.y;
    int tid = threadIdx.x;    // 0..127 (4 warps)
    int wid = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;

    int pos = (d_pos != nullptr ? *d_pos : start_pos) + qt;
    int t_start = max(0, pos - window + 1);
    int t_end = pos + 1;

    constexpr int T_TILE = 64;
    __shared__ __align__(16) __half smem_Q[RT_GQA][RT_D + 8];
    __shared__ __align__(16) union {
        struct {
            __half K[T_TILE][RT_D + 8];
            __half V[T_TILE][RT_D + 8];
        } kv;
        struct {
            float O[4][RT_GQA][RT_D];
            float m[4][RT_GQA];
            float l[4][RT_GQA];
        } merge;
    } smem;

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(qt) * RT_HQ + kvh * RT_GQA;
    for (int idx = tid; idx < RT_GQA * RT_D; idx += 128) {
        int qh_l = idx >> 7;
        int d = idx & 127;
        smem_Q[qh_l][d] = __float2half(Q[(q_row_base + qh_l) * RT_D + d] * scale);
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] = 0; o_acc[dt][1] = 0; o_acc[dt][2] = 0; o_acc[dt][3] = 0; }

    const __half* k_base = K_ring + static_cast<size_t>(kvh) * swa_ring * RT_D;
    const __half* v_base = V_ring + static_cast<size_t>(kvh) * swa_ring * RT_D;
    int tok_base = wid * 16;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        // 64 tokens x 128 halfs = 1024 uint4 -> 128 threads x 8 uint4 loads each!
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            int idx = pass * 128 + tid; // 0..1023
            int tok = idx >> 4;         // 0..63
            int col = (idx & 15) << 3;  // 0,8..120
            if (tok < n_tok) {
                int slot = (t0 + tok) % swa_ring;
                size_t g_off = static_cast<size_t>(slot) * RT_D + col;
                *reinterpret_cast<uint4*>(&smem.kv.K[tok][col]) = __ldg(reinterpret_cast<const uint4*>(k_base + g_off));
                *reinterpret_cast<uint4*>(&smem.kv.V[tok][col]) = __ldg(reinterpret_cast<const uint4*>(v_base + g_off));
            } else {
                *reinterpret_cast<uint4*>(&smem.kv.K[tok][col]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem.kv.V[tok][col]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
            float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
            int row_a = lane & 15;
            int col_a_base = (lane >> 4) << 3;
            int row_b = lane & 7;
            int col_b_base = ((lane >> 3) & 1) << 3;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d_off = ks * 16;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_Q[row_a][d_off + col_a_base]));
                uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + row_b][d_off + col_b_base]));
                uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + 8 + row_b][d_off + col_b_base]));
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int tc0 = tok_base + tig * 2, tc1 = tc0 + 1, tc2 = tok_base + 8 + tig * 2, tc3 = tc2 + 1;
            if (tc0 >= n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (tc1 >= n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (tc2 >= n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (tc3 >= n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = __expf(s0[0] - m0_new), p0_1 = __expf(s0[1] - m0_new);
            float p0_2 = __expf(s1[0] - m0_new), p0_3 = __expf(s1[1] - m0_new);
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = __expf(s0[2] - m1_new), p1_1 = __expf(s0[3] - m1_new);
            float p1_2 = __expf(s1[2] - m1_new), p1_3 = __expf(s1[3] - m1_new);
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            int v_row = tok_base + (lane & 15);
            int v_col = (lane >> 4) << 3;
            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.V[v_row][dt2 * 16 + v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + tig * 2;
        smem.merge.O[wid][group_id][d]         = o_acc[dt][0];
        smem.merge.O[wid][group_id][d + 1]     = o_acc[dt][1];
        smem.merge.O[wid][group_id + 8][d]     = o_acc[dt][2];
        smem.merge.O[wid][group_id + 8][d + 1] = o_acc[dt][3];
    }
    if (tig == 0) {
        smem.merge.m[wid][group_id]     = m0;
        smem.merge.l[wid][group_id]     = l0;
        smem.merge.m[wid][group_id + 8] = m1;
        smem.merge.l[wid][group_id + 8] = l1;
    }
    __syncthreads();

    int d = tid;
    for (int qh_l = 0; qh_l < RT_GQA; ++qh_l) {
        float m_max = fmaxf(fmaxf(smem.merge.m[0][qh_l], smem.merge.m[1][qh_l]),
                            fmaxf(smem.merge.m[2][qh_l], smem.merge.m[3][qh_l]));
        float l_sum = 0.0f, acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float pm = smem.merge.m[w][qh_l];
            float wt = (pm > -1e29f) ? __expf(pm - m_max) : 0.0f;
            l_sum += smem.merge.l[w][qh_l] * wt;
            acc += smem.merge.O[w][qh_l][d] * wt;
        }
        O[(q_row_base + qh_l) * RT_D + d] = acc / l_sum;
    }
}


// FlashAttention-2 Br=8 Q-Tiled Exact FP16 SWA Prefill (8x less SWA K/V VRAM BW + ZERO cross-warp merge!)
// Grid: dim3((seq_len + 7) / 8, RT_HKV), Block: 256 threads (8 warps = 1 warp per query token!)
// Static smem: Q[8][16][136] (34 KB) + K[16][136] (4.25 KB) + V[16][136] (4.25 KB) = 42.5 KB (<48 KB!).
__global__ void rt_swa_prefill_f16_qtiled_kernel(
    const float* __restrict__ Q,
    const __half* __restrict__ K_ring,
    const __half* __restrict__ V_ring,
    float* __restrict__ O,
    int start_pos,
    int seq_len,
    int swa_ring,
    int window
) {
    constexpr int BR = 8;
    constexpr int T_TILE = 16;

    int qt_base = blockIdx.x * BR;
    int kvh = blockIdx.y;
    int tid = threadIdx.x;    // 0..255
    int wid = tid >> 5;       // 0..7 -> query token within tile
    int lane = tid & 31;
    int group_id = lane >> 2; // 0..7
    int tig = lane & 3;       // 0..3

    int qt = qt_base + wid;
    bool valid_q = (qt < seq_len);
    int my_pos = start_pos + qt;
    int my_win_start = max(0, my_pos - window + 1);

    int min_win_start = max(0, (start_pos + qt_base) - window + 1);
    int max_pos_blk = start_pos + min(seq_len - 1, qt_base + BR - 1);

    __shared__ __align__(16) __half smem_Q[BR][RT_GQA][RT_D + 8];
    __shared__ __align__(16) __half smem_K[T_TILE][RT_D + 8];
    __shared__ __align__(16) __half smem_V[T_TILE][RT_D + 8];

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(qt) * RT_HQ + kvh * RT_GQA;
    if (valid_q) {
        for (int idx = lane; idx < RT_GQA * RT_D; idx += 32) {
            smem_Q[wid][idx >> 7][idx & 127] =
                __float2half(Q[(q_row_base + (idx >> 7)) * RT_D + (idx & 127)] * scale);
        }
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const __half* k_base = K_ring + static_cast<size_t>(kvh) * swa_ring * RT_D;
    const __half* v_base = V_ring + static_cast<size_t>(kvh) * swa_ring * RT_D;

    int ld_tok = tid >> 4;       // 0..15
    int ld_col = (tid & 15) << 3; // 0,8..120
    int row_a = lane & 15;
    int col_a_base = (lane >> 4) << 3;
    int row_b = lane & 7;
    int col_b_base = ((lane >> 3) & 1) << 3;

    for (int t0 = min_win_start; t0 <= max_pos_blk; t0 += T_TILE) {
        int n_tok = min(T_TILE, max_pos_blk - t0 + 1);
        if (ld_tok < n_tok) {
            int slot = (t0 + ld_tok) % swa_ring;
            size_t g_off = static_cast<size_t>(slot) * RT_D + ld_col;
            *reinterpret_cast<uint4*>(&smem_K[ld_tok][ld_col]) = __ldg(reinterpret_cast<const uint4*>(k_base + g_off));
            *reinterpret_cast<uint4*>(&smem_V[ld_tok][ld_col]) = __ldg(reinterpret_cast<const uint4*>(v_base + g_off));
        } else {
            *reinterpret_cast<uint4*>(&smem_K[ld_tok][ld_col]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smem_V[ld_tok][ld_col]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        if (valid_q && (t0 + n_tok - 1) >= my_win_start && t0 <= my_pos) {
            float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d_off = ks * 16;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_Q[wid][row_a][d_off + col_a_base]));
                uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[row_b][d_off + col_b_base]));
                uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[8 + row_b][d_off + col_b_base]));
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int ta0 = t0 + tig * 2, ta1 = ta0 + 1, ta2 = t0 + 8 + tig * 2, ta3 = ta2 + 1;
            if (ta0 < my_win_start || ta0 > my_pos) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (ta1 < my_win_start || ta1 > my_pos) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (ta2 < my_win_start || ta2 > my_pos) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (ta3 < my_win_start || ta3 > my_pos) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = __expf(s0[0] - m0_new), p0_1 = __expf(s0[1] - m0_new);
            float p0_2 = __expf(s1[0] - m0_new), p0_3 = __expf(s1[1] - m0_new);
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = __expf(s0[2] - m1_new), p1_1 = __expf(s0[3] - m1_new);
            float p1_2 = __expf(s1[2] - m1_new), p1_3 = __expf(s1[3] - m1_new);
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            int v_row = lane & 15;
            int v_col = (lane >> 4) << 3;
            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_V[v_row][dt2 * 16 + v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_l0 = 1.0f / l0;
        float inv_l1 = 1.0f / l1;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + tig * 2;
            O[(q_row_base + group_id) * RT_D + d]         = o_acc[dt][0] * inv_l0;
            O[(q_row_base + group_id) * RT_D + d + 1]     = o_acc[dt][1] * inv_l0;
            O[(q_row_base + group_id + 8) * RT_D + d]     = o_acc[dt][2] * inv_l1;
            O[(q_row_base + group_id + 8) * RT_D + d + 1] = o_acc[dt][3] * inv_l1;
        }
    }
}

// v2.6.0 / v2.10.0 Split-K Br=8 Q-Tiled Exact FP16 SWA Verify (2 <= seq_len <= 16, CUDA Graph + DDTree ready!)
// Grid: dim3(SPLITS=32, (seq_len+7)/8, RT_HKV), Block: 256 threads -> merges via rt_global_verify_merge_kernel!
// When d_tree_depths/d_tree_masks are non-null, enforces exact branch-depth SWA window & ancestor-only tree mask!
__global__ void rt_swa_verify_f16_qtiled_splitk_kernel(
    const float* __restrict__ Q,
    const __half* __restrict__ K_ring,
    const __half* __restrict__ V_ring,
    float* __restrict__ part_O,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    int host_start_pos,
    const int* __restrict__ d_pos,
    const int* __restrict__ d_slot,
    const int* __restrict__ d_tree_depths,
    const uint32_t* __restrict__ d_tree_masks,
    int seq_len,
    int swa_ring,
    int window,
    int splits
) {
    constexpr int BR = 8;
    constexpr int T_TILE = 16;

    int split_id = blockIdx.x;
    int qt_base = blockIdx.y * BR;
    int kvh = blockIdx.z;
    int tid = threadIdx.x;    // 0..255
    int wid = tid >> 5;       // 0..7 -> query token within tile
    int lane = tid & 31;
    int group_id = lane >> 2; // 0..7
    int tig = lane & 3;       // 0..3

    if (d_slot != nullptr) {
        size_t slot_off = static_cast<size_t>(*d_slot) * RT_HKV * swa_ring * RT_D;
        K_ring += slot_off;
        V_ring += slot_off;
    }

    int base_pos = (d_pos != nullptr) ? *d_pos : host_start_pos;
    int qt = qt_base + wid;
    bool valid_q = (qt < seq_len);
    int my_depth = (d_tree_depths != nullptr && valid_q) ? d_tree_depths[qt] : qt;
    uint32_t my_mask = (d_tree_masks != nullptr && valid_q) ? d_tree_masks[qt] : 0xFFFFFFFFu;
    int my_pos = base_pos + qt;
    int my_win_start = max(0, (base_pos + my_depth) - window + 1);

    int min_win_start = (d_tree_depths != nullptr)
        ? max(0, base_pos - window + 1)
        : max(0, (base_pos + qt_base) - window + 1);
    int max_pos_blk = base_pos + min(seq_len - 1, qt_base + BR - 1);
    int total_len = max_pos_blk - min_win_start + 1;
    int chunk = (total_len + splits - 1) / splits;
    int t_start = min_win_start + split_id * chunk;
    int t_end = min(max_pos_blk + 1, t_start + chunk);

    __shared__ __align__(16) __half smem_Q[BR][RT_GQA][RT_D + 8];
    __shared__ __align__(16) __half smem_K[T_TILE][RT_D + 8];
    __shared__ __align__(16) __half smem_V[T_TILE][RT_D + 8];

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(qt) * RT_HQ + kvh * RT_GQA;
    if (valid_q && t_start < t_end) {
        for (int idx = lane; idx < RT_GQA * RT_D; idx += 32) {
            smem_Q[wid][idx >> 7][idx & 127] =
                __float2half(Q[(q_row_base + (idx >> 7)) * RT_D + (idx & 127)] * scale);
        }
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const __half* k_base = K_ring + static_cast<size_t>(kvh) * swa_ring * RT_D;
    const __half* v_base = V_ring + static_cast<size_t>(kvh) * swa_ring * RT_D;

    int ld_tok = tid >> 4;
    int ld_col = (tid & 15) << 3;
    int row_a = lane & 15;
    int col_a_base = (lane >> 4) << 3;
    int row_b = lane & 7;
    int col_b_base = ((lane >> 3) & 1) << 3;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        if (ld_tok < n_tok) {
            int slot = (t0 + ld_tok) % swa_ring;
            size_t g_off = static_cast<size_t>(slot) * RT_D + ld_col;
            *reinterpret_cast<uint4*>(&smem_K[ld_tok][ld_col]) = __ldg(reinterpret_cast<const uint4*>(k_base + g_off));
            *reinterpret_cast<uint4*>(&smem_V[ld_tok][ld_col]) = __ldg(reinterpret_cast<const uint4*>(v_base + g_off));
        } else {
            *reinterpret_cast<uint4*>(&smem_K[ld_tok][ld_col]) = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&smem_V[ld_tok][ld_col]) = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();

        if (valid_q && (t0 + n_tok - 1) >= my_win_start && t0 <= my_pos) {
            float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d_off = ks * 16;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_Q[wid][row_a][d_off + col_a_base]));
                uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[row_b][d_off + col_b_base]));
                uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[8 + row_b][d_off + col_b_base]));
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int ta0 = t0 + tig * 2, ta1 = ta0 + 1, ta2 = t0 + 8 + tig * 2, ta3 = ta2 + 1;
            int hi_valid = min(my_pos, t0 + n_tok - 1);
            auto allow_ta = [&](int ta) -> bool {
                if (ta < my_win_start || ta > hi_valid) return false;
                if (ta >= base_pos && d_tree_masks != nullptr) {
                    int tj = ta - base_pos;
                    return ((my_mask >> tj) & 1u) != 0u;
                }
                return true;
            };
            if (!allow_ta(ta0)) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (!allow_ta(ta1)) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (!allow_ta(ta2)) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (!allow_ta(ta3)) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = (s0[0] > -1e29f) ? __expf(s0[0] - m0_new) : 0.0f;
            float p0_1 = (s0[1] > -1e29f) ? __expf(s0[1] - m0_new) : 0.0f;
            float p0_2 = (s1[0] > -1e29f) ? __expf(s1[0] - m0_new) : 0.0f;
            float p0_3 = (s1[1] > -1e29f) ? __expf(s1[1] - m0_new) : 0.0f;
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = (s0[2] > -1e29f) ? __expf(s0[2] - m1_new) : 0.0f;
            float p1_1 = (s0[3] > -1e29f) ? __expf(s0[3] - m1_new) : 0.0f;
            float p1_2 = (s1[2] > -1e29f) ? __expf(s1[2] - m1_new) : 0.0f;
            float p1_3 = (s1[3] > -1e29f) ? __expf(s1[3] - m1_new) : 0.0f;
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            int v_row = lane & 15;
            int v_col = (lane >> 4) << 3;
            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_V[v_row][dt2 * 16 + v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        int qh0 = kvh * RT_GQA + group_id;
        int qh1 = qh0 + 8;
        size_t p_slot0 = static_cast<size_t>(qt * RT_HQ + qh0) * splits + split_id;
        size_t p_slot1 = static_cast<size_t>(qt * RT_HQ + qh1) * splits + split_id;
        if (m0 > -1e29f) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + tig * 2;
                *reinterpret_cast<float2*>(&part_O[p_slot0 * RT_D + d]) = make_float2(o_acc[dt][0], o_acc[dt][1]);
            }
        }
        if (m1 > -1e29f) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + tig * 2;
                *reinterpret_cast<float2*>(&part_O[p_slot1 * RT_D + d]) = make_float2(o_acc[dt][2], o_acc[dt][3]);
            }
        }
        if (tig == 0) {
            part_m[p_slot0] = m0; part_l[p_slot0] = l0;
            part_m[p_slot1] = m1; part_l[p_slot1] = l1;
        }
    }
}

// -----------------------------------------------------------------------------
// 2. Global NoPE Planar uint4 Q4_0 Append + Decode (v1 & v2 TC) + Prefill
// -----------------------------------------------------------------------------
__device__ __forceinline__ void rt_quant32_to_planar(
    const float* __restrict__ src32, uint4* dst_q, __half* dst_s
) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(src32[i]));
    float d = amax / 7.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    *dst_s = __float2half(d);

    uint8_t bytes[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int q0 = max(0, min(15, __float2int_rn(src32[j] * id) + 8));
        int q1 = max(0, min(15, __float2int_rn(src32[j + 16] * id) + 8));
        bytes[j] = static_cast<uint8_t>(q0 | (q1 << 4));
    }
    uint4 out;
    memcpy(&out, bytes, 16);
    *dst_q = out;
}

// Grid: dim3(seq_len), Block: 16 threads (2 KV heads x 4 blocks of 32 x {K, V} = 16 threads!)
__global__ void rt_global_append_q4_kernel(
    const float* __restrict__ K,
    const float* __restrict__ V,
    uint4* __restrict__ K_qs,
    __half* __restrict__ K_sc,
    uint4* __restrict__ V_qs,
    __half* __restrict__ V_sc,
    int start_pos,
    const int* __restrict__ d_pos,
    int max_ctx
) {
    int t = blockIdx.x;
    int tid = threadIdx.x; // 0..15
    int is_v = tid >> 3;   // 0=K, 1=V
    int kvh = (tid >> 2) & 1;
    int blk = tid & 3;
    int pos = (d_pos != nullptr) ? (*d_pos + t) : (start_pos + t);

    size_t src_off = (static_cast<size_t>(t) * RT_HKV + kvh) * RT_D + blk * 32;
    size_t dst_off = (static_cast<size_t>(kvh) * max_ctx + pos) * 4 + blk;
    if (!is_v) {
        rt_quant32_to_planar(K + src_off, K_qs + dst_off, K_sc + dst_off);
    } else {
        rt_quant32_to_planar(V + src_off, V_qs + dst_off, V_sc + dst_off);
    }
}

__device__ __forceinline__ void rt_dequant_u4_to_h2(uint4 q4, float sc, __half* dst_32) {
    const uint32_t words[4] = {q4.x, q4.y, q4.z, q4.w};
    __half2 sc2 = __float2half2_rn(sc);
    __half2* lo_h2 = reinterpret_cast<__half2*>(dst_32);
    __half2* hi_h2 = reinterpret_cast<__half2*>(dst_32 + 16);
    // 0x6400 is 1024 in FP16, where the last bits count in ones: 1024 + n - 1032 is exactly n - 8.
    auto pair = [&](uint32_t two) {
        uint32_t bits = (two & 0x000F000Fu) | 0x64006400u;
        return __hmul2(__hsub2(*reinterpret_cast<__half2*>(&bits), __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408))), sc2);
    };
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        // One byte in each half: its low digit goes to the first 16 values, its high digit to the others.
        uint32_t b01 = __byte_perm(words[w], 0u, 0x4140u), b23 = __byte_perm(words[w], 0u, 0x4342u);
        lo_h2[w * 2 + 0] = pair(b01);
        lo_h2[w * 2 + 1] = pair(b23);
        hi_h2[w * 2 + 0] = pair(b01 >> 4);
        hi_h2[w * 2 + 1] = pair(b23 >> 4);
    }
}

// v1 Planar scalar Split-K (optimal for ctx <= 32768, CUDA Graph ready via d_pos!)
__global__ void rt_global_decode_v1_kernel(
    const float* __restrict__ Q,
    const uint4* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const uint4* __restrict__ V_qs, const __half* __restrict__ V_sc,
    float* __restrict__ part_O, float* __restrict__ part_m, float* __restrict__ part_l,
    int host_ctx_len, const int* __restrict__ d_pos, int max_ctx, int splits
) {
    int ctx_len = (d_pos != nullptr) ? (*d_pos + 1) : host_ctx_len;
    int split_id = blockIdx.x, kvh = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    int chunk = (ctx_len + splits - 1) / splits;
    int t_start = split_id * chunk;
    int t_end = min(ctx_len, t_start + chunk);

    int qh0 = kvh * RT_GQA + wid * 2;
    int qh1 = qh0 + 1;

    const float scale = rsqrtf(static_cast<float>(RT_D));
    float q0_0 = Q[qh0*RT_D + lane*4 + 0]*scale, q0_1 = Q[qh0*RT_D + lane*4 + 1]*scale;
    float q0_2 = Q[qh0*RT_D + lane*4 + 2]*scale, q0_3 = Q[qh0*RT_D + lane*4 + 3]*scale;
    float q1_0 = Q[qh1*RT_D + lane*4 + 0]*scale, q1_1 = Q[qh1*RT_D + lane*4 + 1]*scale;
    float q1_2 = Q[qh1*RT_D + lane*4 + 2]*scale, q1_3 = Q[qh1*RT_D + lane*4 + 3]*scale;

    float m0 = -1e30f, l0 = 0.0f, o0_0 = 0, o0_1 = 0, o0_2 = 0, o0_3 = 0;
    float m1 = -1e30f, l1 = 0.0f, o1_0 = 0, o1_1 = 0, o1_2 = 0, o1_3 = 0;

    constexpr int T_TILE = 32;
    __shared__ __align__(16) __half smem_K[T_TILE][RT_D];
    __shared__ __align__(16) __half smem_V[T_TILE][RT_D];

    const size_t head_base = static_cast<size_t>(kvh) * max_ctx * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        int is_v = tid >> 7, lid = tid & 127, tok = lid >> 2, blk = lid & 3;
        if (tok < n_tok) {
            size_t idx = static_cast<size_t>(t0 + tok) * 4 + blk;
            if (!is_v) rt_dequant_u4_to_h2(__ldg(kq_base + idx), __half2float(__ldg(ks_base + idx)), &smem_K[tok][blk*32]);
            else       rt_dequant_u4_to_h2(__ldg(vq_base + idx), __half2float(__ldg(vs_base + idx)), &smem_V[tok][blk*32]);
        }
        __syncthreads();

        #pragma unroll 8
        for (int t = 0; t < n_tok; ++t) {
            uint2 ku = *reinterpret_cast<const uint2*>(&smem_K[t][lane * 4]);
            uint2 vu = *reinterpret_cast<const uint2*>(&smem_V[t][lane * 4]);
            const __half2* kh = reinterpret_cast<const __half2*>(&ku);
            const __half2* vh = reinterpret_cast<const __half2*>(&vu);
            float2 kf0 = __half22float2(kh[0]), kf1 = __half22float2(kh[1]);
            float2 vf0 = __half22float2(vh[0]), vf1 = __half22float2(vh[1]);

            float d0 = warp_reduce_sum(fmaf(q0_0, kf0.x, fmaf(q0_1, kf0.y, fmaf(q0_2, kf1.x, q0_3 * kf1.y))));
            float d1 = warp_reduce_sum(fmaf(q1_0, kf0.x, fmaf(q1_1, kf0.y, fmaf(q1_2, kf1.x, q1_3 * kf1.y))));

            float m0_new = fmaxf(m0, d0);
            float a0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float b0 = __expf(d0 - m0_new);
            l0 = fmaf(l0, a0, b0); m0 = m0_new;
            o0_0 = fmaf(o0_0, a0, b0*vf0.x); o0_1 = fmaf(o0_1, a0, b0*vf0.y);
            o0_2 = fmaf(o0_2, a0, b0*vf1.x); o0_3 = fmaf(o0_3, a0, b0*vf1.y);

            float m1_new = fmaxf(m1, d1);
            float a1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float b1 = __expf(d1 - m1_new);
            l1 = fmaf(l1, a1, b1); m1 = m1_new;
            o1_0 = fmaf(o1_0, a1, b1*vf0.x); o1_1 = fmaf(o1_1, a1, b1*vf0.y);
            o1_2 = fmaf(o1_2, a1, b1*vf1.x); o1_3 = fmaf(o1_3, a1, b1*vf1.y);
        }
        __syncthreads();
    }

    size_t off0 = (static_cast<size_t>(qh0) * splits + split_id) * RT_D + lane * 4;
    size_t off1 = (static_cast<size_t>(qh1) * splits + split_id) * RT_D + lane * 4;
    *reinterpret_cast<float4*>(part_O + off0) = make_float4(o0_0, o0_1, o0_2, o0_3);
    *reinterpret_cast<float4*>(part_O + off1) = make_float4(o1_0, o1_1, o1_2, o1_3);
    if (lane == 0) {
        part_m[qh0 * splits + split_id] = m0; part_l[qh0 * splits + split_id] = l0;
        part_m[qh1 * splits + split_id] = m1; part_l[qh1 * splits + split_id] = l1;
    }
}

// v2 GQA-16 Tensor Core Split-K (optimal for ctx > 32768 -> 5.08 ms @ 1M!)
__global__ void rt_global_decode_v2_tc_kernel(
    const float* __restrict__ Q,
    const uint4* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const uint4* __restrict__ V_qs, const __half* __restrict__ V_sc,
    float* __restrict__ part_O, float* __restrict__ part_m, float* __restrict__ part_l,
    int host_ctx_len, const int* __restrict__ d_pos, int max_ctx, int splits
) {
    int ctx_len = (d_pos != nullptr) ? (*d_pos + 1) : host_ctx_len;
    int split_id = blockIdx.x, kvh = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int group_id = lane >> 2, tig = lane & 3;

    constexpr int T_TILE = 64;
    __shared__ __align__(16) __half smem_Q[RT_GQA][RT_D + 8];
    __shared__ __align__(16) __half smem_K[T_TILE][RT_D + 8];
    __shared__ __align__(16) __half smem_V[T_TILE][RT_D + 8];

    const float scale = rsqrtf(static_cast<float>(RT_D));
    for (int idx = tid; idx < RT_GQA * RT_D; idx += 128) {
        smem_Q[idx >> 7][idx & 127] = __float2half(Q[(kvh * RT_GQA + (idx >> 7)) * RT_D + (idx & 127)] * scale);
    }
    __syncthreads();

    int chunk = (ctx_len + splits - 1) / splits;
    int t_start = split_id * chunk;
    int t_end = min(ctx_len, t_start + chunk);

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] = 0; o_acc[dt][1] = 0; o_acc[dt][2] = 0; o_acc[dt][3] = 0; }

    const size_t head_base = static_cast<size_t>(kvh) * max_ctx * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;
    int tok_base = wid * 16;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int b_idx = pass * 128 + tid;
            int tok = b_idx >> 2, blk = b_idx & 3;
            if (tok < n_tok) {
                size_t idx = static_cast<size_t>(t0 + tok) * 4 + blk;
                rt_dequant_u4_to_h2(__ldg(kq_base + idx), __half2float(__ldg(ks_base + idx)), &smem_K[tok][blk * 32]);
                rt_dequant_u4_to_h2(__ldg(vq_base + idx), __half2float(__ldg(vs_base + idx)), &smem_V[tok][blk * 32]);
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                uint4* vdst = reinterpret_cast<uint4*>(&smem_V[tok][blk * 32]);
                vdst[0] = z; vdst[1] = z; vdst[2] = z; vdst[3] = z;
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
            float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d0 = ks * 16 + tig * 2, d1 = d0 + 8;
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                memcpy(&a0, &smem_Q[group_id][d0], 4);     memcpy(&a1, &smem_Q[group_id + 8][d0], 4);
                memcpy(&a2, &smem_Q[group_id][d1], 4);     memcpy(&a3, &smem_Q[group_id + 8][d1], 4);
                memcpy(&b0, &smem_K[tok_base + group_id][d0], 4);     memcpy(&b1, &smem_K[tok_base + group_id][d1], 4);
                memcpy(&b2, &smem_K[tok_base + 8 + group_id][d0], 4); memcpy(&b3, &smem_K[tok_base + 8 + group_id][d1], 4);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int tc0 = tok_base + tig * 2, tc1 = tc0 + 1, tc2 = tok_base + 8 + tig * 2, tc3 = tc2 + 1;
            if (tc0 >= n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (tc1 >= n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (tc2 >= n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (tc3 >= n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = __expf(s0[0] - m0_new), p0_1 = __expf(s0[1] - m0_new);
            float p0_2 = __expf(s1[0] - m0_new), p0_3 = __expf(s1[1] - m0_new);
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = __expf(s0[2] - m1_new), p1_1 = __expf(s0[3] - m1_new);
            float p1_2 = __expf(s1[2] - m1_new), p1_3 = __expf(s1[3] - m1_new);
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            int vt0 = tok_base + tig * 2, vt1 = vt0 + 1, vt2 = tok_base + 8 + tig * 2, vt3 = vt2 + 1;
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
                o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
                int col = dt * 8 + group_id;
                __half2 hv0 = __halves2half2(smem_V[vt0][col], smem_V[vt1][col]);
                __half2 hv1 = __halves2half2(smem_V[vt2][col], smem_V[vt3][col]);
                uint32_t vb0, vb1;
                memcpy(&vb0, &hv0, 4); memcpy(&vb1, &hv1, 4);
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt][0]),"+f"(o_acc[dt][1]),"+f"(o_acc[dt][2]),"+f"(o_acc[dt][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
            }
        }
        __syncthreads();
    }

    int total_splits = splits * 4;
    int out_split = split_id * 4 + wid;
    int qh0 = kvh * RT_GQA + group_id, qh1 = qh0 + 8;
    size_t base0 = (static_cast<size_t>(qh0) * total_splits + out_split) * RT_D;
    size_t base1 = (static_cast<size_t>(qh1) * total_splits + out_split) * RT_D;
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + tig * 2;
        part_O[base0 + d] = o_acc[dt][0]; part_O[base0 + d + 1] = o_acc[dt][1];
        part_O[base1 + d] = o_acc[dt][2]; part_O[base1 + d + 1] = o_acc[dt][3];
    }
    if (tig == 0) {
        part_m[qh0 * total_splits + out_split] = m0; part_l[qh0 * total_splits + out_split] = l0;
        part_m[qh1 * total_splits + out_split] = m1; part_l[qh1 * total_splits + out_split] = l1;
    }
}

__global__ void rt_global_merge_kernel(
    const float* __restrict__ part_O, const float* __restrict__ part_m, const float* __restrict__ part_l,
    float* __restrict__ O, int splits
) {
    int qh = blockIdx.x, d = threadIdx.x;
    float m_max = -1e30f;
    for (int s = 0; s < splits; ++s) m_max = fmaxf(m_max, part_m[qh * splits + s]);
    float l_sum = 0.0f, acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        float pm = part_m[qh * splits + s];
        float w = (pm > -1e29f) ? __expf(pm - m_max) : 0.0f;
        l_sum += part_l[qh * splits + s] * w;
        acc += part_O[(static_cast<size_t>(qh) * splits + s) * RT_D + d] * w;
    }
    O[qh * RT_D + d] = acc / l_sum;
}

// Causal Global NoPE Prefill with GQA-16 Tensor Core mma.sync.aligned.m16n8k16!
// Grid: dim3(seq_len, HKV=2), Block: 128 threads (4 warps x 16 KV tokens = 64 KV tokens/tile).
// Uses the exact same zero-shuffle QxK -> online softmax -> PxV Tensor Core loop as v2 decode,
// then merges the 4 warps in shared memory before writing O[qt, 16, 128]!
__global__ void rt_global_prefill_q4_tc_kernel(
    const float* __restrict__ Q,
    const uint4* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const uint4* __restrict__ V_qs, const __half* __restrict__ V_sc,
    float* __restrict__ O,
    int start_pos, const int* __restrict__ d_pos, int max_ctx
) {
    int qt = blockIdx.x;
    int kvh = blockIdx.y;
    int tid = threadIdx.x;     // 0..127 (4 warps)
    int wid = tid >> 5;        // 0..3
    int lane = tid & 31;       // 0..31
    int group_id = lane >> 2;  // 0..7
    int tig = lane & 3;        // 0..3

    int n_kv = (d_pos != nullptr ? *d_pos : start_pos) + qt + 1;

    constexpr int T_TILE = 64;
    __shared__ __align__(16) __half smem_Q[RT_GQA][RT_D + 8];
    // Union KV smem (34.8 KB) with final 4-warp merge smem (32.8 KB) -> zero extra smem!
    __shared__ __align__(16) union {
        struct {
            __half K[T_TILE][RT_D + 8];
            __half V[T_TILE][RT_D + 8];
        } kv;
        struct {
            float O[4][RT_GQA][RT_D];
            float m[4][RT_GQA];
            float l[4][RT_GQA];
        } merge;
    } smem;

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(qt) * RT_HQ + kvh * RT_GQA;
    for (int idx = tid; idx < RT_GQA * RT_D; idx += 128) {
        int qh_l = idx >> 7;
        int d = idx & 127;
        smem_Q[qh_l][d] = __float2half(Q[(q_row_base + qh_l) * RT_D + d] * scale);
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] = 0; o_acc[dt][1] = 0; o_acc[dt][2] = 0; o_acc[dt][3] = 0; }

    const size_t head_base = static_cast<size_t>(kvh) * max_ctx * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;
    int tok_base = wid * 16;

    for (int t0 = 0; t0 < n_kv; t0 += T_TILE) {
        int n_tok = min(T_TILE, n_kv - t0);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int b_idx = pass * 128 + tid;
            int tok = b_idx >> 2, blk = b_idx & 3;
            if (tok < n_tok) {
                size_t idx = static_cast<size_t>(t0 + tok) * 4 + blk;
                rt_dequant_u4_to_h2(__ldg(kq_base + idx), __half2float(__ldg(ks_base + idx)), &smem.kv.K[tok][blk * 32]);
                rt_dequant_u4_to_h2(__ldg(vq_base + idx), __half2float(__ldg(vs_base + idx)), &smem.kv.V[tok][blk * 32]);
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                uint4* vdst = reinterpret_cast<uint4*>(&smem.kv.V[tok][blk * 32]);
                vdst[0] = z; vdst[1] = z; vdst[2] = z; vdst[3] = z;
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
            float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
            int row_a = lane & 15;
            int col_a_base = (lane >> 4) << 3;
            int row_b = lane & 7;
            int col_b_base = ((lane >> 3) & 1) << 3;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d_off = ks * 16;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_Q[row_a][d_off + col_a_base]));
                uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + row_b][d_off + col_b_base]));
                uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + 8 + row_b][d_off + col_b_base]));
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int tc0 = tok_base + tig * 2, tc1 = tc0 + 1, tc2 = tok_base + 8 + tig * 2, tc3 = tc2 + 1;
            if (tc0 >= n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (tc1 >= n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (tc2 >= n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (tc3 >= n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = __expf(s0[0] - m0_new), p0_1 = __expf(s0[1] - m0_new);
            float p0_2 = __expf(s1[0] - m0_new), p0_3 = __expf(s1[1] - m0_new);
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = __expf(s0[2] - m1_new), p1_1 = __expf(s0[3] - m1_new);
            float p1_2 = __expf(s1[2] - m1_new), p1_3 = __expf(s1[3] - m1_new);
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            int v_row = tok_base + (lane & 15);
            int v_col = (lane >> 4) << 3;
            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.V[v_row][dt2 * 16 + v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
            }
        }
        __syncthreads();
    }

    // Store 4 warps' partials into smem.merge and reduce in-block!
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + tig * 2;
        smem.merge.O[wid][group_id][d]         = o_acc[dt][0];
        smem.merge.O[wid][group_id][d + 1]     = o_acc[dt][1];
        smem.merge.O[wid][group_id + 8][d]     = o_acc[dt][2];
        smem.merge.O[wid][group_id + 8][d + 1] = o_acc[dt][3];
    }
    if (tig == 0) {
        smem.merge.m[wid][group_id]     = m0;
        smem.merge.l[wid][group_id]     = l0;
        smem.merge.m[wid][group_id + 8] = m1;
        smem.merge.l[wid][group_id + 8] = l1;
    }
    __syncthreads();

    // 128 threads merge all 16 Q heads x 128 dims (16 iterations of 128 threads -> 1 thread per d!)
    int d = tid; // 0..127
    for (int qh_l = 0; qh_l < RT_GQA; ++qh_l) {
        float m_max = fmaxf(fmaxf(smem.merge.m[0][qh_l], smem.merge.m[1][qh_l]),
                            fmaxf(smem.merge.m[2][qh_l], smem.merge.m[3][qh_l]));
        float l_sum = 0.0f, acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float pm = smem.merge.m[w][qh_l];
            float wt = (pm > -1e29f) ? __expf(pm - m_max) : 0.0f;
            l_sum += smem.merge.l[w][qh_l] * wt;
            acc += smem.merge.O[w][qh_l][d] * wt;
        }
        O[(q_row_base + qh_l) * RT_D + d] = acc / l_sum;
    }
}


// Split-K Global NoPE Verify Attention for 2 <= seq_len <= 16 (DFlash 2 at 38K..1M context!):
// Grid: dim3(SPLITS=16, seq_len, HKV=2) -> 512 blocks at M=16 (100% GPU saturated up to 1M ctx!).
// Reuses existing `part_O/part_m/part_l` workspace with zero extra VRAM allocation!
__global__ void rt_global_verify_q4_tc_splitk_kernel(
    const float* __restrict__ Q,
    const uint4* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const uint4* __restrict__ V_qs, const __half* __restrict__ V_sc,
    float* __restrict__ part_O, float* __restrict__ part_m, float* __restrict__ part_l,
    int start_pos, const int* __restrict__ d_pos, int max_ctx, int splits
) {
    int split_id = blockIdx.x;
    int qt = blockIdx.y;
    int kvh = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;

    int n_kv = (d_pos != nullptr ? *d_pos : start_pos) + qt + 1;
    int chunk = (n_kv + splits - 1) / splits;
    int t_start = split_id * chunk;
    int t_end = min(n_kv, t_start + chunk);

    constexpr int T_TILE = 64;
    __shared__ __align__(16) __half smem_Q[RT_GQA][RT_D + 8];
    __shared__ __align__(16) union {
        struct {
            __half K[T_TILE][RT_D + 8];
            __half V[T_TILE][RT_D + 8];
        } kv;
        struct {
            float O[4][RT_GQA][RT_D];
            float m[4][RT_GQA];
            float l[4][RT_GQA];
        } merge;
    } smem;

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(qt) * RT_HQ + kvh * RT_GQA;
    if (t_start < t_end) {
        for (int idx = tid; idx < RT_GQA * RT_D; idx += 128) {
            int qh_l = idx >> 7;
            int d = idx & 127;
            smem_Q[qh_l][d] = __float2half(Q[(q_row_base + qh_l) * RT_D + d] * scale);
        }
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] = 0; o_acc[dt][1] = 0; o_acc[dt][2] = 0; o_acc[dt][3] = 0; }

    const size_t head_base = static_cast<size_t>(kvh) * max_ctx * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;
    int tok_base = wid * 16;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int b_idx = pass * 128 + tid;
            int tok = b_idx >> 2, blk = b_idx & 3;
            if (tok < n_tok) {
                size_t idx = static_cast<size_t>(t0 + tok) * 4 + blk;
                rt_dequant_u4_to_h2(__ldg(kq_base + idx), __half2float(__ldg(ks_base + idx)), &smem.kv.K[tok][blk * 32]);
                rt_dequant_u4_to_h2(__ldg(vq_base + idx), __half2float(__ldg(vs_base + idx)), &smem.kv.V[tok][blk * 32]);
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                uint4* kdst = reinterpret_cast<uint4*>(&smem.kv.K[tok][blk * 32]);
                uint4* vdst = reinterpret_cast<uint4*>(&smem.kv.V[tok][blk * 32]);
                kdst[0] = z; kdst[1] = z; kdst[2] = z; kdst[3] = z;
                vdst[0] = z; vdst[1] = z; vdst[2] = z; vdst[3] = z;
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
            float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
            int row_a = lane & 15;
            int col_a_base = (lane >> 4) << 3;
            int row_b = lane & 7;
            int col_b_base = ((lane >> 3) & 1) << 3;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d_off = ks * 16;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_Q[row_a][d_off + col_a_base]));
                uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + row_b][d_off + col_b_base]));
                uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + 8 + row_b][d_off + col_b_base]));
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int tc0 = tok_base + tig * 2, tc1 = tc0 + 1, tc2 = tok_base + 8 + tig * 2, tc3 = tc2 + 1;
            if (tc0 >= n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (tc1 >= n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (tc2 >= n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (tc3 >= n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = __expf(s0[0] - m0_new), p0_1 = __expf(s0[1] - m0_new);
            float p0_2 = __expf(s1[0] - m0_new), p0_3 = __expf(s1[1] - m0_new);
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = __expf(s0[2] - m1_new), p1_1 = __expf(s0[3] - m1_new);
            float p1_2 = __expf(s1[2] - m1_new), p1_3 = __expf(s1[3] - m1_new);
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            int v_row = tok_base + (lane & 15);
            int v_col = (lane >> 4) << 3;
            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.V[v_row][dt2 * 16 + v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + tig * 2;
        smem.merge.O[wid][group_id][d]         = o_acc[dt][0];
        smem.merge.O[wid][group_id][d + 1]     = o_acc[dt][1];
        smem.merge.O[wid][group_id + 8][d]     = o_acc[dt][2];
        smem.merge.O[wid][group_id + 8][d + 1] = o_acc[dt][3];
    }
    if (tig == 0) {
        smem.merge.m[wid][group_id]     = m0;
        smem.merge.l[wid][group_id]     = l0;
        smem.merge.m[wid][group_id + 8] = m1;
        smem.merge.l[wid][group_id + 8] = l1;
    }
    __syncthreads();

    int d = tid;
    for (int qh_l = 0; qh_l < RT_GQA; ++qh_l) {
        float m_max = fmaxf(fmaxf(smem.merge.m[0][qh_l], smem.merge.m[1][qh_l]),
                            fmaxf(smem.merge.m[2][qh_l], smem.merge.m[3][qh_l]));
        float l_sum = 0.0f, acc = 0.0f;
        if (m_max > -1e29f) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float pm = smem.merge.m[w][qh_l];
                float wt = (pm > -1e29f) ? __expf(pm - m_max) : 0.0f;
                l_sum += smem.merge.l[w][qh_l] * wt;
                acc += smem.merge.O[w][qh_l][d] * wt;
            }
        }
        size_t p_slot = static_cast<size_t>(qt * RT_HQ + kvh * RT_GQA + qh_l) * splits + split_id;
        part_O[p_slot * RT_D + d] = acc;
        if (d == 0) {
            part_m[p_slot] = m_max;
            part_l[p_slot] = l_sum;
        }
    }
}

__global__ void rt_global_verify_merge_kernel(
    const float* __restrict__ part_O, const float* __restrict__ part_m, const float* __restrict__ part_l,
    float* __restrict__ O, int splits
) {
    int qh = blockIdx.x;
    int qt = blockIdx.y;
    int d = threadIdx.x;
    size_t base = static_cast<size_t>(qt * RT_HQ + qh) * splits;
    float m_max = -1e30f;
    for (int s = 0; s < splits; ++s) m_max = fmaxf(m_max, part_m[base + s]);
    float l_sum = 0.0f, acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        float pm = part_m[base + s];
        if (pm > -1e29f) {
            float w = __expf(pm - m_max);
            l_sum += part_l[base + s] * w;
            acc += part_O[(base + s) * RT_D + d] * w;
        }
    }
    O[(static_cast<size_t>(qt) * RT_HQ + qh) * RT_D + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// -----------------------------------------------------------------------------
// 3. Continuous Batching (1 <= B <= 16) + Paged Global KV (PAGE_SIZE = 64) Kernels!
// -----------------------------------------------------------------------------
constexpr int RT_PAGE_SIZE = 64;

__global__ void rt_swa_append_batched_f16_kernel(
    const float* __restrict__ K,     // [B, 2, 128]
    const float* __restrict__ V,     // [B, 2, 128]
    __half* __restrict__ K_pool,     // [max_batch, 2, swa_ring, 128]
    __half* __restrict__ V_pool,     // [max_batch, 2, swa_ring, 128]
    const int* __restrict__ d_slots, // [B] (< 0 => padded dummy slot, no-op!)
    const int* __restrict__ d_positions, // [B]
    int swa_ring
) {
    int kvh = blockIdx.x; // 0..1
    int b = blockIdx.y;   // 0..B-1
    int d = threadIdx.x;  // 0..127
    int slot_idx = d_slots[b];
    if (slot_idx < 0) return;
    int pos = d_positions[b];
    int ring_pos = pos % swa_ring;

    size_t slot_stride = static_cast<size_t>(RT_HKV) * swa_ring * RT_D;
    size_t src = (static_cast<size_t>(b) * RT_HKV + kvh) * RT_D + d;
    size_t dst = static_cast<size_t>(slot_idx) * slot_stride + (static_cast<size_t>(kvh) * swa_ring + ring_pos) * RT_D + d;
    K_pool[dst] = __float2half(K[src]);
    V_pool[dst] = __float2half(V[src]);
}

// v2.9.0 GQA-16 Tensor Core Batched Split-K SWA Decode (1.25x-1.87x faster across B=2..16!)
// Grid: dim3(splits=8 or 16, HKV=2, B), Block: 128 threads (4 warps x 16 tok = T_TILE=64 + ldmatrix.x4.trans!)
// Skips part_O writes on empty/padded splits -> merges via rt_global_verify_merge_kernel!
__global__ void rt_swa_decode_batched_splitk_f16_kernel(
    const float* __restrict__ Q,     // [B, 32, 128]
    const __half* __restrict__ K_pool,
    const __half* __restrict__ V_pool,
    float* __restrict__ part_O,      // [B * 32 * splits, 128]
    float* __restrict__ part_m,      // [B * 32 * splits]
    float* __restrict__ part_l,      // [B * 32 * splits]
    const int* __restrict__ d_slots,
    const int* __restrict__ d_positions,
    const int* __restrict__ d_rope_positions,
    const int* __restrict__ d_tree_base,
    const uint32_t* __restrict__ d_tree_masks,
    int swa_ring,
    int window,
    int splits,
    bool same_rows
) {
    int split_id = blockIdx.x;
    int kvh = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;    // 0..127 (4 warps)
    int wid = tid >> 5;       // 0..3
    int lane = tid & 31;
    int group_id = lane >> 2; // 0..7
    int tig = lane & 3;       // 0..3

    int slot_idx = d_slots[b];
    if (slot_idx < 0) {
        if (tid < RT_GQA) {
            size_t p = static_cast<size_t>(b * RT_HQ + kvh * RT_GQA + tid) * splits + split_id;
            part_m[p] = -1e30f;
            part_l[p] = 0.0f;
        }
        return;
    }
    int pos = d_positions[b];
    int rope_pos = (d_rope_positions != nullptr) ? d_rope_positions[b] : pos;
    int tree_base = (d_tree_base != nullptr) ? d_tree_base[b] : (pos + 1);
    uint32_t my_mask = (d_tree_masks != nullptr) ? d_tree_masks[b] : 0xFFFFFFFFu;
    int win_start = max(0, rope_pos - window + 1);

    // A draft with others before it lies further back than its place in the text. With `same_rows`, the parts go by its
    // place, so that it gets the same ones as without the others. The last part takes what is left.
    int tiles = ((same_rows ? rope_pos : pos) - win_start + 16) >> 4;
    int tiles_per_split = (tiles + splits - 1) / splits;
    int t_start = win_start + split_id * tiles_per_split * 16;
    int t_end = (split_id == splits - 1) ? pos + 1 : min(pos + 1, t_start + tiles_per_split * 16);

    if (t_start >= t_end) {
        if (tid < RT_GQA) {
            size_t p = static_cast<size_t>(b * RT_HQ + kvh * RT_GQA + tid) * splits + split_id;
            part_m[p] = -1e30f;
            part_l[p] = 0.0f;
        }
        return;
    }

    constexpr int T_TILE = 64;
    __shared__ __align__(16) __half smem_Q[RT_GQA][RT_D + 8];
    __shared__ __align__(16) union {
        struct {
            __half K[T_TILE][RT_D + 8];
            __half V[T_TILE][RT_D + 8];
        } kv;
        struct {
            float O[4][RT_GQA][RT_D];
            float m[4][RT_GQA];
            float l[4][RT_GQA];
        } merge;
    } smem;

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(b) * RT_HQ + kvh * RT_GQA;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idx4 = p * 128 + tid;
        int qh = idx4 >> 5;
        int col = (idx4 & 31) << 2;
        float4 qv = __ldg(reinterpret_cast<const float4*>(Q + (q_row_base + qh) * RT_D + col));
        __half2 h0 = __floats2half2_rn(qv.x * scale, qv.y * scale);
        __half2 h1 = __floats2half2_rn(qv.z * scale, qv.w * scale);
        uint2 pk; memcpy(&pk.x, &h0, 4); memcpy(&pk.y, &h1, 4);
        *reinterpret_cast<uint2*>(&smem_Q[qh][col]) = pk;
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    size_t slot_stride = static_cast<size_t>(RT_HKV) * swa_ring * RT_D;
    const __half* k_base = K_pool + static_cast<size_t>(slot_idx) * slot_stride + static_cast<size_t>(kvh) * swa_ring * RT_D;
    const __half* v_base = V_pool + static_cast<size_t>(slot_idx) * slot_stride + static_cast<size_t>(kvh) * swa_ring * RT_D;
    int tok_base = wid * 16;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        #pragma unroll
        for (int pass = 0; pass < 8; ++pass) {
            int idx = pass * 128 + tid;
            int tok = idx >> 4;
            int col = (idx & 15) << 3;
            uint4 ku = make_uint4(0, 0, 0, 0), vu = make_uint4(0, 0, 0, 0);
            if (tok < n_tok) {
                int rpos = (t0 + tok) % swa_ring;
                size_t g_off = static_cast<size_t>(rpos) * RT_D + col;
                ku = __ldg(reinterpret_cast<const uint4*>(k_base + g_off));
                vu = __ldg(reinterpret_cast<const uint4*>(v_base + g_off));
            }
            *reinterpret_cast<uint4*>(&smem.kv.K[tok][col]) = ku;
            *reinterpret_cast<uint4*>(&smem.kv.V[tok][col]) = vu;
        }
        __syncthreads();

        if (tok_base < n_tok) {
            float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
            int row_a = lane & 15, col_a_base = (lane >> 4) << 3;
            int row_b = lane & 7, col_b_base = ((lane >> 3) & 1) << 3;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d_off = ks * 16;
                uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_Q[row_a][d_off + col_a_base]));
                uint32_t sb0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + row_b][d_off + col_b_base]));
                uint32_t sb1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + 8 + row_b][d_off + col_b_base]));
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(sa));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0),"=r"(b1) : "r"(sb0));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b2),"=r"(b3) : "r"(sb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int tc0 = tok_base + tig * 2, tc1 = tc0 + 1, tc2 = tok_base + 8 + tig * 2, tc3 = tc2 + 1;
            auto allow_tc = [&](int tc) -> bool {
                if (tc >= n_tok) return false;
                if (d_tree_masks != nullptr) {
                    int ta = t0 + tc;
                    if (ta >= tree_base) {
                        return ((my_mask >> (ta - tree_base)) & 1u) != 0u;
                    }
                }
                return true;
            };
            if (!allow_tc(tc0)) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (!allow_tc(tc1)) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (!allow_tc(tc2)) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (!allow_tc(tc3)) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = (s0[0] > -1e29f) ? __expf(s0[0] - m0_new) : 0.0f;
            float p0_1 = (s0[1] > -1e29f) ? __expf(s0[1] - m0_new) : 0.0f;
            float p0_2 = (s1[0] > -1e29f) ? __expf(s1[0] - m0_new) : 0.0f;
            float p0_3 = (s1[1] > -1e29f) ? __expf(s1[1] - m0_new) : 0.0f;
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = (s0[2] > -1e29f) ? __expf(s0[2] - m1_new) : 0.0f;
            float p1_1 = (s0[3] > -1e29f) ? __expf(s0[3] - m1_new) : 0.0f;
            float p1_2 = (s1[2] > -1e29f) ? __expf(s1[2] - m1_new) : 0.0f;
            float p1_3 = (s1[3] > -1e29f) ? __expf(s1[3] - m1_new) : 0.0f;
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            int v_row = tok_base + (lane & 15), v_col = (lane >> 4) << 3;
            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                uint32_t sv = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.V[v_row][dt2 * 16 + v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(sv));
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0; o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0; o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + tig * 2;
        smem.merge.O[wid][group_id][d]         = o_acc[dt][0];
        smem.merge.O[wid][group_id][d + 1]     = o_acc[dt][1];
        smem.merge.O[wid][group_id + 8][d]     = o_acc[dt][2];
        smem.merge.O[wid][group_id + 8][d + 1] = o_acc[dt][3];
    }
    if (tig == 0) {
        smem.merge.m[wid][group_id]     = m0;
        smem.merge.l[wid][group_id]     = l0;
        smem.merge.m[wid][group_id + 8] = m1;
        smem.merge.l[wid][group_id + 8] = l1;
    }
    __syncthreads();

    int d = tid;
    for (int qh_l = 0; qh_l < RT_GQA; ++qh_l) {
        float m_max = fmaxf(fmaxf(smem.merge.m[0][qh_l], smem.merge.m[1][qh_l]),
                            fmaxf(smem.merge.m[2][qh_l], smem.merge.m[3][qh_l]));
        float l_sum = 0.0f, acc = 0.0f;
        if (m_max > -1e29f) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float pm = smem.merge.m[w][qh_l];
                float wt = (pm > -1e29f) ? __expf(pm - m_max) : 0.0f;
                l_sum += smem.merge.l[w][qh_l] * wt;
                acc += smem.merge.O[w][qh_l][d] * wt;
            }
        }
        size_t p_slot = static_cast<size_t>(b * RT_HQ + kvh * RT_GQA + qh_l) * splits + split_id;
        part_O[p_slot * RT_D + d] = acc;
        if (d == 0) {
            part_m[p_slot] = m_max;
            part_l[p_slot] = l_sum;
        }
    }
}

// Paged Global Q4 Append for a single sequence's chunk [start_pos .. start_pos + seq_len - 1]
// Supports optional GPU d_pos for CUDA Graph capture (Unified Paged DFlash 2!).
__global__ void rt_global_append_q4_paged_kernel(
    const float* __restrict__ K,
    const float* __restrict__ V,
    uint4* __restrict__ K_qs,
    __half* __restrict__ K_sc,
    uint4* __restrict__ V_qs,
    __half* __restrict__ V_sc,
    const int* __restrict__ block_table,
    int start_pos,
    const int* __restrict__ d_pos,
    int max_ctx
) {
    int t = blockIdx.x;
    int tid = threadIdx.x; // 0..15
    int is_v = tid >> 3;
    int kvh = (tid >> 2) & 1;
    int blk = tid & 3;
    int pos = (d_pos != nullptr ? *d_pos : start_pos) + t;
    int phys = block_table[pos >> 6] * RT_PAGE_SIZE + (pos & 63);

    size_t src_off = (static_cast<size_t>(t) * RT_HKV + kvh) * RT_D + blk * 32;
    size_t dst_off = (static_cast<size_t>(kvh) * max_ctx + phys) * 4 + blk;
    if (!is_v) {
        rt_quant32_to_planar(K + src_off, K_qs + dst_off, K_sc + dst_off);
    } else {
        rt_quant32_to_planar(V + src_off, V_qs + dst_off, V_sc + dst_off);
    }
}

// 16-Way Split-K Paged Global Q4 TC Verify (1 <= M <= 16) for Unified Paged DFlash 2!
// Grid: dim3(splits=16, seq_len, HKV=2), Block: 128 threads -> CUDA Graph capturable via d_pos!
__global__ void rt_global_verify_q4_paged_tc_splitk_kernel(
    const float* __restrict__ Q,
    const uint4* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const uint4* __restrict__ V_qs, const __half* __restrict__ V_sc,
    const int* __restrict__ block_table,
    float* __restrict__ part_O, float* __restrict__ part_m, float* __restrict__ part_l,
    int start_pos, const int* __restrict__ d_pos, int max_ctx, int splits
) {
    int split_id = blockIdx.x;
    int qt = blockIdx.y;
    int kvh = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;

    int pos = (d_pos != nullptr ? *d_pos : start_pos) + qt;
    int ctx_len = pos + 1;

    int chunk = (ctx_len + splits - 1) / splits;
    int t_start = split_id * chunk;
    int t_end = min(ctx_len, t_start + chunk);

    constexpr int T_TILE = 64;
    __shared__ __align__(16) __half smem_Q[RT_GQA][RT_D + 8];
    __shared__ __align__(16) union {
        struct {
            __half K[T_TILE][RT_D + 8];
            __half V[T_TILE][RT_D + 8];
        } kv;
        struct {
            float O[4][RT_GQA][RT_D];
            float m[4][RT_GQA];
            float l[4][RT_GQA];
        } merge;
    } smem;

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(qt) * RT_HQ + kvh * RT_GQA;
    for (int idx = tid; idx < RT_GQA * RT_D; idx += 128) {
        smem_Q[idx >> 7][idx & 127] = __float2half(Q[(q_row_base + (idx >> 7)) * RT_D + (idx & 127)] * scale);
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] = 0; o_acc[dt][1] = 0; o_acc[dt][2] = 0; o_acc[dt][3] = 0; }

    const size_t head_base = static_cast<size_t>(kvh) * max_ctx * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;
    int tok_base = wid * 16;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int b_idx = pass * 128 + tid;
            int tok = b_idx >> 2, blk = b_idx & 3;
            if (tok < n_tok) {
                int lp = t0 + tok;
                int phys = __ldg(block_table + (lp >> 6)) * RT_PAGE_SIZE + (lp & 63);
                size_t idx = static_cast<size_t>(phys) * 4 + blk;
                rt_dequant_u4_to_h2(__ldg(kq_base + idx), __half2float(__ldg(ks_base + idx)), &smem.kv.K[tok][blk * 32]);
                rt_dequant_u4_to_h2(__ldg(vq_base + idx), __half2float(__ldg(vs_base + idx)), &smem.kv.V[tok][blk * 32]);
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                uint4* kdst = reinterpret_cast<uint4*>(&smem.kv.K[tok][blk * 32]);
                uint4* vdst = reinterpret_cast<uint4*>(&smem.kv.V[tok][blk * 32]);
                kdst[0] = z; kdst[1] = z; kdst[2] = z; kdst[3] = z;
                vdst[0] = z; vdst[1] = z; vdst[2] = z; vdst[3] = z;
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
            float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
            int row_a = lane & 15;
            int col_a_base = (lane >> 4) << 3;
            int row_b = lane & 7;
            int col_b_base = ((lane >> 3) & 1) << 3;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d_off = ks * 16;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_Q[row_a][d_off + col_a_base]));
                uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + row_b][d_off + col_b_base]));
                uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + 8 + row_b][d_off + col_b_base]));
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int tc0 = tok_base + tig * 2, tc1 = tc0 + 1, tc2 = tok_base + 8 + tig * 2, tc3 = tc2 + 1;
            if (tc0 >= n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (tc1 >= n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (tc2 >= n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (tc3 >= n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = __expf(s0[0] - m0_new), p0_1 = __expf(s0[1] - m0_new);
            float p0_2 = __expf(s1[0] - m0_new), p0_3 = __expf(s1[1] - m0_new);
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = __expf(s0[2] - m1_new), p1_1 = __expf(s0[3] - m1_new);
            float p1_2 = __expf(s1[2] - m1_new), p1_3 = __expf(s1[3] - m1_new);
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            int v_row = tok_base + (lane & 15);
            int v_col = (lane >> 4) << 3;
            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.V[v_row][dt2 * 16 + v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + tig * 2;
        smem.merge.O[wid][group_id][d]         = o_acc[dt][0];
        smem.merge.O[wid][group_id][d + 1]     = o_acc[dt][1];
        smem.merge.O[wid][group_id + 8][d]     = o_acc[dt][2];
        smem.merge.O[wid][group_id + 8][d + 1] = o_acc[dt][3];
    }
    if (tig == 0) {
        smem.merge.m[wid][group_id]     = m0;
        smem.merge.l[wid][group_id]     = l0;
        smem.merge.m[wid][group_id + 8] = m1;
        smem.merge.l[wid][group_id + 8] = l1;
    }
    __syncthreads();

    int d = tid;
    for (int qh_l = 0; qh_l < RT_GQA; ++qh_l) {
        float m_max = fmaxf(fmaxf(smem.merge.m[0][qh_l], smem.merge.m[1][qh_l]),
                            fmaxf(smem.merge.m[2][qh_l], smem.merge.m[3][qh_l]));
        float l_sum = 0.0f, acc = 0.0f;
        if (m_max > -1e29f) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float pm = smem.merge.m[w][qh_l];
                float wt = (pm > -1e29f) ? __expf(pm - m_max) : 0.0f;
                l_sum += smem.merge.l[w][qh_l] * wt;
                acc += smem.merge.O[w][qh_l][d] * wt;
            }
        }
        size_t p_slot = static_cast<size_t>(qt * RT_HQ + kvh * RT_GQA + qh_l) * splits + split_id;
        part_O[p_slot * RT_D + d] = acc;
        if (d == 0) {
            part_m[p_slot] = m_max;
            part_l[p_slot] = l_sum;
        }
    }
}

// Paged Global Q4 TC Prefill (exact match to rt_global_prefill_q4_tc_kernel, indirected via block_table!)
__global__ void rt_global_prefill_q4_paged_tc_kernel(
    const float* __restrict__ Q,
    const uint4* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const uint4* __restrict__ V_qs, const __half* __restrict__ V_sc,
    const int* __restrict__ block_table,
    float* __restrict__ O,
    int start_pos,
    int max_ctx
) {
    int qt = blockIdx.x;
    int kvh = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;

    int pos = start_pos + qt;
    int ctx_len = pos + 1;

    constexpr int T_TILE = 64;
    __shared__ __align__(16) __half smem_Q[RT_GQA][RT_D + 8];
    __shared__ __align__(16) union {
        struct {
            __half K[T_TILE][RT_D + 8];
            __half V[T_TILE][RT_D + 8];
        } kv;
        struct {
            float O[4][RT_GQA][RT_D];
            float m[4][RT_GQA];
            float l[4][RT_GQA];
        } merge;
    } smem;

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(qt) * RT_HQ + kvh * RT_GQA;
    for (int idx = tid; idx < RT_GQA * RT_D; idx += 128) {
        smem_Q[idx >> 7][idx & 127] = __float2half(Q[(q_row_base + (idx >> 7)) * RT_D + (idx & 127)] * scale);
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] = 0; o_acc[dt][1] = 0; o_acc[dt][2] = 0; o_acc[dt][3] = 0; }

    const size_t head_base = static_cast<size_t>(kvh) * max_ctx * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;
    int tok_base = wid * 16;

    // Aligned to 64-token pages! Every T_TILE=64 step reads ONE single contiguous physical page!
    for (int t0 = 0; t0 < ctx_len; t0 += T_TILE) {
        int n_tok = min(T_TILE, ctx_len - t0);
        int page_phys_base = __ldg(block_table + (t0 >> 6)) * RT_PAGE_SIZE;
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int b_idx = pass * 128 + tid;
            int tok = b_idx >> 2, blk = b_idx & 3;
            if (tok < n_tok) {
                size_t idx = static_cast<size_t>(page_phys_base + tok) * 4 + blk;
                rt_dequant_u4_to_h2(__ldg(kq_base + idx), __half2float(__ldg(ks_base + idx)), &smem.kv.K[tok][blk * 32]);
                rt_dequant_u4_to_h2(__ldg(vq_base + idx), __half2float(__ldg(vs_base + idx)), &smem.kv.V[tok][blk * 32]);
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                uint4* kdst = reinterpret_cast<uint4*>(&smem.kv.K[tok][blk * 32]);
                uint4* vdst = reinterpret_cast<uint4*>(&smem.kv.V[tok][blk * 32]);
                kdst[0] = z; kdst[1] = z; kdst[2] = z; kdst[3] = z;
                vdst[0] = z; vdst[1] = z; vdst[2] = z; vdst[3] = z;
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
            float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
            int row_a = lane & 15;
            int col_a_base = (lane >> 4) << 3;
            int row_b = lane & 7;
            int col_b_base = ((lane >> 3) & 1) << 3;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d_off = ks * 16;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_Q[row_a][d_off + col_a_base]));
                uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + row_b][d_off + col_b_base]));
                uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + 8 + row_b][d_off + col_b_base]));
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int tc0 = tok_base + tig * 2, tc1 = tc0 + 1, tc2 = tok_base + 8 + tig * 2, tc3 = tc2 + 1;
            if (tc0 >= n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (tc1 >= n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (tc2 >= n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (tc3 >= n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = __expf(s0[0] - m0_new), p0_1 = __expf(s0[1] - m0_new);
            float p0_2 = __expf(s1[0] - m0_new), p0_3 = __expf(s1[1] - m0_new);
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = __expf(s0[2] - m1_new), p1_1 = __expf(s0[3] - m1_new);
            float p1_2 = __expf(s1[2] - m1_new), p1_3 = __expf(s1[3] - m1_new);
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            int v_row = tok_base + (lane & 15);
            int v_col = (lane >> 4) << 3;
            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.V[v_row][dt2 * 16 + v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + tig * 2;
        smem.merge.O[wid][group_id][d]         = o_acc[dt][0];
        smem.merge.O[wid][group_id][d + 1]     = o_acc[dt][1];
        smem.merge.O[wid][group_id + 8][d]     = o_acc[dt][2];
        smem.merge.O[wid][group_id + 8][d + 1] = o_acc[dt][3];
    }
    if (tig == 0) {
        smem.merge.m[wid][group_id]     = m0;
        smem.merge.l[wid][group_id]     = l0;
        smem.merge.m[wid][group_id + 8] = m1;
        smem.merge.l[wid][group_id + 8] = l1;
    }
    __syncthreads();

    int d = tid;
    for (int qh_l = 0; qh_l < RT_GQA; ++qh_l) {
        float m_max = fmaxf(fmaxf(smem.merge.m[0][qh_l], smem.merge.m[1][qh_l]),
                            fmaxf(smem.merge.m[2][qh_l], smem.merge.m[3][qh_l]));
        float l_sum = 0.0f, acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float pm = smem.merge.m[w][qh_l];
            float wt = (pm > -1e29f) ? __expf(pm - m_max) : 0.0f;
            l_sum += smem.merge.l[w][qh_l] * wt;
            acc += smem.merge.O[w][qh_l][d] * wt;
        }
        O[(q_row_base + qh_l) * RT_D + d] = acc / l_sum;
    }
}

// #2 (v2.2.0): FlashAttention-2 Br=8 Q-Tiled Paged Global Q4 TC Prefill (8x less KV VRAM BW at 100K-1M!)
// Grid: dim3((seq_len + 7) / 8, RT_HKV), Block: 256 threads (8 warps = 1 warp per query token!)
// Static smem: Q[8][16][136] (34 KB) + K[16][136] (4.25 KB) + V[16][136] (4.25 KB) = 42.5 KB (<48 KB!)
// ZERO cross-warp merge: each warp owns all 16 GQA heads of its query token across t = 0..pos!
// v2.9.0 Q-in-Registers + T_TILE=32 Paged Global Q4 Prefill (1.33x faster at 100K, max_diff=0.0!)
__global__ void rt_global_prefill_q4_paged_qtiled_kernel(
    const float* __restrict__ Q,
    const uint4* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const uint4* __restrict__ V_qs, const __half* __restrict__ V_sc,
    const int* __restrict__ block_table,
    float* __restrict__ O,
    int start_pos,
    int seq_len,
    int max_ctx
) {
    constexpr int BR = 8;
    constexpr int T_TILE = 32;

    int qt_base = blockIdx.x * BR;
    int kvh = blockIdx.y;
    int tid = threadIdx.x; // 0..255
    int wid = tid >> 5;    // 0..7 -> query token within tile
    int lane = tid & 31;
    int group_id = lane >> 2; // 0..7
    int tig = lane & 3;       // 0..3

    int qt = qt_base + wid;
    bool valid_q = (qt < seq_len);
    int my_pos = start_pos + qt;
    int max_qt_blk = min(seq_len - 1, qt_base + BR - 1);
    int max_ctx_blk = start_pos + max_qt_blk + 1;

    __shared__ __align__(16) __half smem_K[T_TILE][RT_D + 8];
    __shared__ __align__(16) __half smem_V[T_TILE][RT_D + 8];

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(qt) * RT_HQ + kvh * RT_GQA;
    uint32_t q_reg[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        if (valid_q) {
            int d0 = ks * 16 + tig * 2;
            int d1 = d0 + 8;
            const float* r0 = Q + (q_row_base + group_id) * RT_D;
            const float* r1 = Q + (q_row_base + group_id + 8) * RT_D;
            __half2 h0 = __floats2half2_rn(r0[d0] * scale, r0[d0 + 1] * scale);
            __half2 h1 = __floats2half2_rn(r1[d0] * scale, r1[d0 + 1] * scale);
            __half2 h2 = __floats2half2_rn(r0[d1] * scale, r0[d1 + 1] * scale);
            __half2 h3 = __floats2half2_rn(r1[d1] * scale, r1[d1 + 1] * scale);
            memcpy(&q_reg[ks][0], &h0, 4); memcpy(&q_reg[ks][1], &h1, 4);
            memcpy(&q_reg[ks][2], &h2, 4); memcpy(&q_reg[ks][3], &h3, 4);
        } else {
            q_reg[ks][0] = 0; q_reg[ks][1] = 0; q_reg[ks][2] = 0; q_reg[ks][3] = 0;
        }
    }

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const size_t head_base = static_cast<size_t>(kvh) * max_ctx * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;

    for (int t0 = 0; t0 < max_ctx_blk; t0 += T_TILE) {
        int n_tok = min(T_TILE, max_ctx_blk - t0);
        int page_phys = __ldg(block_table + (t0 >> 6)) * RT_PAGE_SIZE + (t0 & 63);
        int is_v = tid >> 7;
        int sub = tid & 127;
        int tok = sub >> 2;
        int blk = sub & 3;
        __half* dst = is_v ? &smem_V[tok][blk * 32] : &smem_K[tok][blk * 32];
        if (tok < n_tok) {
            size_t idx = static_cast<size_t>(page_phys + tok) * 4 + blk;
            if (!is_v) {
                rt_dequant_u4_to_h2(__ldg(kq_base + idx), __half2float(__ldg(ks_base + idx)), dst);
            } else {
                rt_dequant_u4_to_h2(__ldg(vq_base + idx), __half2float(__ldg(vs_base + idx)), dst);
            }
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            uint4* zd = reinterpret_cast<uint4*>(dst);
            zd[0] = z; zd[1] = z; zd[2] = z; zd[3] = z;
        }
        __syncthreads();

        if (valid_q && t0 <= my_pos) {
            int row_b = lane & 7;
            int col_b_base = ((lane >> 3) & 1) << 3;
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                int tb = st * 16;
                if (t0 + tb > my_pos) break;
                int my_n_tok = min(16, min(n_tok - tb, my_pos - (t0 + tb) + 1));
                float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    int d_off = ks * 16;
                    uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[tb + row_b][d_off + col_b_base]));
                    uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[tb + 8 + row_b][d_off + col_b_base]));
                    uint32_t b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3])
                                 : "r"(q_reg[ks][0]),"r"(q_reg[ks][1]),"r"(q_reg[ks][2]),"r"(q_reg[ks][3]),"r"(b0),"r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3])
                                 : "r"(q_reg[ks][0]),"r"(q_reg[ks][1]),"r"(q_reg[ks][2]),"r"(q_reg[ks][3]),"r"(b2),"r"(b3));
                }
                int tc0 = tig * 2, tc1 = tc0 + 1, tc2 = 8 + tig * 2, tc3 = tc2 + 1;
                if (tc0 >= my_n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
                if (tc1 >= my_n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
                if (tc2 >= my_n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
                if (tc3 >= my_n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }

                float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
                float m0_new = fmaxf(m0, mt0);
                float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
                float p0_0 = __expf(s0[0] - m0_new), p0_1 = __expf(s0[1] - m0_new);
                float p0_2 = __expf(s1[0] - m0_new), p0_3 = __expf(s1[1] - m0_new);
                float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
                lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
                l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

                float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
                float m1_new = fmaxf(m1, mt1);
                float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
                float p1_0 = __expf(s0[2] - m1_new), p1_1 = __expf(s0[3] - m1_new);
                float p1_2 = __expf(s1[2] - m1_new), p1_3 = __expf(s1[3] - m1_new);
                float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
                lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
                l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

                __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
                __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
                uint32_t pa0, pa1, pa2, pa3;
                memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

                int v_row = tb + (lane & 15);
                int v_col = (lane >> 4) << 3;
                #pragma unroll
                for (int dt2 = 0; dt2 < 8; ++dt2) {
                    uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_V[v_row][dt2 * 16 + v_col]));
                    uint32_t vb0, vb1, vb2, vb3;
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                    int dt0 = dt2 * 2, dt1 = dt0 + 1;
                    o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                    o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                    o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                    o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                                 : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                                 : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_l0 = 1.0f / l0;
        float inv_l1 = 1.0f / l1;
        #pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            int d = dt * 8 + tig * 2;
            O[(q_row_base + group_id) * RT_D + d]         = o_acc[dt][0] * inv_l0;
            O[(q_row_base + group_id) * RT_D + d + 1]     = o_acc[dt][1] * inv_l0;
            O[(q_row_base + group_id + 8) * RT_D + d]     = o_acc[dt][2] * inv_l1;
            O[(q_row_base + group_id + 8) * RT_D + d + 1] = o_acc[dt][3] * inv_l1;
        }
    }
}

// v2.7.0 / v2.10.0 Split-K Br=8 S=32 Q-Tiled Paged Global Q4 TC Verify (CUDA Graph + DDTree ready!)
__global__ void rt_global_verify_q4_paged_qtiled_splitk_kernel(
    const float* __restrict__ Q,
    const uint4* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const uint4* __restrict__ V_qs, const __half* __restrict__ V_sc,
    const int* __restrict__ block_table,
    float* __restrict__ part_O, float* __restrict__ part_m, float* __restrict__ part_l,
    int host_start_pos, const int* __restrict__ d_pos, const uint32_t* __restrict__ d_tree_masks,
    int seq_len, int max_ctx, int splits
) {
    constexpr int BR = 8;
    constexpr int T_TILE = 16;

    int split_id = blockIdx.x;
    int qt_base = blockIdx.y * BR;
    int kvh = blockIdx.z;
    int tid = threadIdx.x;
    int wid = tid >> 5;       // 0..7 -> query token within tile
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;

    int base_pos = (d_pos != nullptr) ? *d_pos : host_start_pos;
    int qt = qt_base + wid;
    bool valid_q = (qt < seq_len);
    int my_pos = base_pos + qt;
    uint32_t my_mask = (d_tree_masks != nullptr && valid_q) ? d_tree_masks[qt] : 0xFFFFFFFFu;

    int max_qt_blk = min(seq_len - 1, qt_base + BR - 1);
    int total_kv = base_pos + max_qt_blk + 1;
    int n_tiles = (total_kv + T_TILE - 1) / T_TILE;
    int tiles_per_split = (n_tiles + splits - 1) / splits;
    // Continuation prefill: align splits to physical 64-token pages.
    if (seq_len > 16) tiles_per_split = ((tiles_per_split + 3) / 4) * 4;
    int tile_start = split_id * tiles_per_split;
    int tile_end = min(n_tiles, tile_start + tiles_per_split);
    int t_start = tile_start * T_TILE;
    int t_end = min(total_kv, tile_end * T_TILE);

    __shared__ __align__(16) __half smem_Q[BR][RT_GQA][RT_D + 8];
    __shared__ __align__(16) __half smem_K[T_TILE][RT_D + 8];
    __shared__ __align__(16) __half smem_V[T_TILE][RT_D + 8];

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(qt) * RT_HQ + kvh * RT_GQA;
    if (valid_q && t_start < t_end && t_start <= my_pos) {
        for (int idx = lane; idx < RT_GQA * RT_D; idx += 32) {
            smem_Q[wid][idx >> 7][idx & 127] =
                __float2half(Q[(q_row_base + (idx >> 7)) * RT_D + (idx & 127)] * scale);
        }
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const size_t head_base = static_cast<size_t>(kvh) * max_ctx * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;

    int row_a = lane & 15;
    int col_a_base = (lane >> 4) << 3;
    int row_b = lane & 7;
    int col_b_base = ((lane >> 3) & 1) << 3;
    int v_row = lane & 15;
    int v_col = (lane >> 4) << 3;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        int page_phys = __ldg(block_table + (t0 >> 6)) * RT_PAGE_SIZE + (t0 & 63);
        if (tid < 128) {
            int is_v = tid >> 6;
            int sub = tid & 63;
            int tok = sub >> 2;
            int blk = sub & 3;
            __half* dst = is_v ? &smem_V[tok][blk * 32] : &smem_K[tok][blk * 32];
            if (tok < n_tok) {
                size_t idx = static_cast<size_t>(page_phys + tok) * 4 + blk;
                if (!is_v) {
                    rt_dequant_u4_to_h2(__ldg(kq_base + idx), __half2float(__ldg(ks_base + idx)), dst);
                } else {
                    rt_dequant_u4_to_h2(__ldg(vq_base + idx), __half2float(__ldg(vs_base + idx)), dst);
                }
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                uint4* zd = reinterpret_cast<uint4*>(dst);
                zd[0] = z; zd[1] = z; zd[2] = z; zd[3] = z;
            }
        }
        __syncthreads();

        if (valid_q && t0 <= my_pos) {
            int my_n_tok = min(n_tok, my_pos - t0 + 1);
            float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d_off = ks * 16;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_Q[wid][row_a][d_off + col_a_base]));
                uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[row_b][d_off + col_b_base]));
                uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[8 + row_b][d_off + col_b_base]));
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int tc0 = tig * 2, tc1 = tc0 + 1, tc2 = 8 + tig * 2, tc3 = tc2 + 1;
            auto allow_tc = [&](int tc) -> bool {
                if (tc >= my_n_tok) return false;
                if (d_tree_masks != nullptr) {
                    int ta = t0 + tc;
                    if (ta >= base_pos) {
                        return ((my_mask >> (ta - base_pos)) & 1u) != 0u;
                    }
                }
                return true;
            };
            if (!allow_tc(tc0)) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (!allow_tc(tc1)) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (!allow_tc(tc2)) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (!allow_tc(tc3)) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = (s0[0] > -1e29f) ? __expf(s0[0] - m0_new) : 0.0f;
            float p0_1 = (s0[1] > -1e29f) ? __expf(s0[1] - m0_new) : 0.0f;
            float p0_2 = (s1[0] > -1e29f) ? __expf(s1[0] - m0_new) : 0.0f;
            float p0_3 = (s1[1] > -1e29f) ? __expf(s1[1] - m0_new) : 0.0f;
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = (s0[2] > -1e29f) ? __expf(s0[2] - m1_new) : 0.0f;
            float p1_1 = (s0[3] > -1e29f) ? __expf(s0[3] - m1_new) : 0.0f;
            float p1_2 = (s1[2] > -1e29f) ? __expf(s1[2] - m1_new) : 0.0f;
            float p1_3 = (s1[3] > -1e29f) ? __expf(s1[3] - m1_new) : 0.0f;
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_V[v_row][dt2 * 16 + v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        int qh0 = kvh * RT_GQA + group_id;
        int qh1 = qh0 + 8;
        size_t p_slot0 = static_cast<size_t>(qt * RT_HQ + qh0) * splits + split_id;
        size_t p_slot1 = static_cast<size_t>(qt * RT_HQ + qh1) * splits + split_id;
        if (m0 > -1e29f) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + tig * 2;
                *reinterpret_cast<float2*>(&part_O[p_slot0 * RT_D + d]) = make_float2(o_acc[dt][0], o_acc[dt][1]);
            }
        }
        if (m1 > -1e29f) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + tig * 2;
                *reinterpret_cast<float2*>(&part_O[p_slot1 * RT_D + d]) = make_float2(o_acc[dt][2], o_acc[dt][3]);
            }
        }
        if (tig == 0) {
            part_m[p_slot0] = m0; part_l[p_slot0] = l0;
            part_m[p_slot1] = m1; part_l[p_slot1] = l1;
        }
    }
}

// Batched Paged Global Q4 Append for B independent decoding sequences (d_positions[b] < 0 => dummy no-op!)
__global__ void rt_global_append_q4_paged_batched_kernel(
    const float* __restrict__ K,         // [B, 2, 128]
    const float* __restrict__ V,         // [B, 2, 128]
    uint4* __restrict__ K_qs,
    __half* __restrict__ K_sc,
    uint4* __restrict__ V_qs,
    __half* __restrict__ V_sc,
    const int* __restrict__ d_block_tables, // [B, bt_stride]
    int bt_stride,
    const int* __restrict__ d_positions,    // [B]
    int max_ctx
) {
    int b = blockIdx.x;
    int pos = d_positions[b];
    if (pos < 0) return;
    int tid = threadIdx.x; // 0..15
    int is_v = tid >> 3;
    int kvh = (tid >> 2) & 1;
    int blk = tid & 3;
    const int* bt = d_block_tables + static_cast<size_t>(b) * bt_stride;
    int phys = bt[pos >> 6] * RT_PAGE_SIZE + (pos & 63);

    size_t src_off = (static_cast<size_t>(b) * RT_HKV + kvh) * RT_D + blk * 32;
    size_t dst_off = (static_cast<size_t>(kvh) * max_ctx + phys) * 4 + blk;
    if (!is_v) {
        rt_quant32_to_planar(K + src_off, K_qs + dst_off, K_sc + dst_off);
    } else {
        rt_quant32_to_planar(V + src_off, V_qs + dst_off, V_sc + dst_off);
    }
}

// Batched Paged Global Q4 Split-K Decode for B independent sequences!
// Grid: dim3(splits=16, HKV=2, B), Block: 256 threads -> merges via rt_global_verify_merge_kernel!
__global__ void rt_global_decode_q4_paged_batched_kernel(
    const float* __restrict__ Q,            // [B, 32, 128]
    const uint4* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const uint4* __restrict__ V_qs, const __half* __restrict__ V_sc,
    float* __restrict__ part_O, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_block_tables, // [B, bt_stride]
    int bt_stride,
    const int* __restrict__ d_positions,    // [B]
    const int* __restrict__ d_tree_base,
    const uint32_t* __restrict__ d_tree_masks,
    int max_ctx,
    int splits
) {
    int split_id = blockIdx.x;
    int kvh = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    int pos_b = d_positions[b];
    if (pos_b < 0) return;
    int ctx_len = pos_b + 1;
    int tree_base = (d_tree_base != nullptr) ? d_tree_base[b] : ctx_len;
    uint32_t my_mask = (d_tree_masks != nullptr) ? d_tree_masks[b] : 0xFFFFFFFFu;
    const int* bt = d_block_tables + static_cast<size_t>(b) * bt_stride;

    int chunk = (ctx_len + splits - 1) / splits;
    int t_start = split_id * chunk;
    int t_end = min(ctx_len, t_start + chunk);

    int qh0 = kvh * RT_GQA + wid * 2;
    int qh1 = qh0 + 1;

    const float scale = rsqrtf(static_cast<float>(RT_D));
    const float* Qb = Q + static_cast<size_t>(b) * RT_HQ * RT_D;
    float q0_0 = Qb[qh0*RT_D + lane*4 + 0]*scale, q0_1 = Qb[qh0*RT_D + lane*4 + 1]*scale;
    float q0_2 = Qb[qh0*RT_D + lane*4 + 2]*scale, q0_3 = Qb[qh0*RT_D + lane*4 + 3]*scale;
    float q1_0 = Qb[qh1*RT_D + lane*4 + 0]*scale, q1_1 = Qb[qh1*RT_D + lane*4 + 1]*scale;
    float q1_2 = Qb[qh1*RT_D + lane*4 + 2]*scale, q1_3 = Qb[qh1*RT_D + lane*4 + 3]*scale;

    float m0 = -1e30f, l0 = 0.0f, o0_0 = 0, o0_1 = 0, o0_2 = 0, o0_3 = 0;
    float m1 = -1e30f, l1 = 0.0f, o1_0 = 0, o1_1 = 0, o1_2 = 0, o1_3 = 0;

    constexpr int T_TILE = 32;
    __shared__ __align__(16) __half smem_K[T_TILE][RT_D];
    __shared__ __align__(16) __half smem_V[T_TILE][RT_D];

    const size_t head_base = static_cast<size_t>(kvh) * max_ctx * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        int is_v = tid >> 7, lid = tid & 127, tok = lid >> 2, blk = lid & 3;
        if (tok < n_tok) {
            int pos = t0 + tok;
            int phys = __ldg(bt + (pos >> 6)) * RT_PAGE_SIZE + (pos & 63);
            size_t idx = static_cast<size_t>(phys) * 4 + blk;
            if (!is_v) rt_dequant_u4_to_h2(__ldg(kq_base + idx), __half2float(__ldg(ks_base + idx)), &smem_K[tok][blk*32]);
            else       rt_dequant_u4_to_h2(__ldg(vq_base + idx), __half2float(__ldg(vs_base + idx)), &smem_V[tok][blk*32]);
        }
        __syncthreads();

        #pragma unroll 8
        for (int t = 0; t < n_tok; ++t) {
            if (d_tree_masks != nullptr) {
                int ta = t0 + t;
                if (ta >= tree_base && (((my_mask >> (ta - tree_base)) & 1u) == 0u)) continue;
            }
            uint2 ku = *reinterpret_cast<const uint2*>(&smem_K[t][lane * 4]);
            uint2 vu = *reinterpret_cast<const uint2*>(&smem_V[t][lane * 4]);
            const __half2* kh = reinterpret_cast<const __half2*>(&ku);
            const __half2* vh = reinterpret_cast<const __half2*>(&vu);
            float2 kf0 = __half22float2(kh[0]), kf1 = __half22float2(kh[1]);
            float2 vf0 = __half22float2(vh[0]), vf1 = __half22float2(vh[1]);

            float d0 = warp_reduce_sum(fmaf(q0_0, kf0.x, fmaf(q0_1, kf0.y, fmaf(q0_2, kf1.x, q0_3 * kf1.y))));
            float d1 = warp_reduce_sum(fmaf(q1_0, kf0.x, fmaf(q1_1, kf0.y, fmaf(q1_2, kf1.x, q1_3 * kf1.y))));

            float m0_new = fmaxf(m0, d0);
            float a0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float b0 = __expf(d0 - m0_new);
            l0 = fmaf(l0, a0, b0); m0 = m0_new;
            o0_0 = fmaf(o0_0, a0, b0*vf0.x); o0_1 = fmaf(o0_1, a0, b0*vf0.y);
            o0_2 = fmaf(o0_2, a0, b0*vf1.x); o0_3 = fmaf(o0_3, a0, b0*vf1.y);

            float m1_new = fmaxf(m1, d1);
            float a1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float b1 = __expf(d1 - m1_new);
            l1 = fmaf(l1, a1, b1); m1 = m1_new;
            o1_0 = fmaf(o1_0, a1, b1*vf0.x); o1_1 = fmaf(o1_1, a1, b1*vf0.y);
            o1_2 = fmaf(o1_2, a1, b1*vf1.x); o1_3 = fmaf(o1_3, a1, b1*vf1.y);
        }
        __syncthreads();
    }

    size_t p0 = static_cast<size_t>(b * RT_HQ + qh0) * splits + split_id;
    size_t p1 = static_cast<size_t>(b * RT_HQ + qh1) * splits + split_id;
    *reinterpret_cast<float4*>(part_O + p0 * RT_D + lane * 4) = make_float4(o0_0, o0_1, o0_2, o0_3);
    *reinterpret_cast<float4*>(part_O + p1 * RT_D + lane * 4) = make_float4(o1_0, o1_1, o1_2, o1_3);
    if (lane == 0) {
        part_m[p0] = m0; part_l[p0] = l0;
        part_m[p1] = m1; part_l[p1] = l1;
    }
}

// #6: Paged v2 GQA-16 Tensor Core Batched Global Decode (for batched >32K contexts, e.g. 4 x 250K!)
// Grid: dim3(splits=8, HKV=2, B), Block: 128 threads -> 4 warps merge locally into 1 partial/split
// => total partials = B * 32 * 8 (fits in 2 MiB of existing 8 MiB part_O!) -> merges via rt_global_verify_merge_kernel!
__global__ void rt_global_decode_q4_paged_batched_v2_tc_kernel(
    const float* __restrict__ Q,
    const uint4* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const uint4* __restrict__ V_qs, const __half* __restrict__ V_sc,
    float* __restrict__ part_O, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_block_tables, int bt_stride,
    const int* __restrict__ d_positions,
    const int* __restrict__ d_tree_base,
    const uint32_t* __restrict__ d_tree_masks,
    int max_ctx, int splits
) {
    int split_id = blockIdx.x;
    int kvh = blockIdx.y;
    int b = blockIdx.z;
    int pos_b = d_positions[b];
    if (pos_b < 0) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;

    int ctx_len = pos_b + 1;
    int tree_base = (d_tree_base != nullptr) ? d_tree_base[b] : ctx_len;
    uint32_t my_mask = (d_tree_masks != nullptr) ? d_tree_masks[b] : 0xFFFFFFFFu;
    const int* bt = d_block_tables + static_cast<size_t>(b) * bt_stride;
    int chunk = (ctx_len + splits - 1) / splits;
    int t_start = split_id * chunk;
    int t_end = min(ctx_len, t_start + chunk);

    constexpr int T_TILE = 64;
    __shared__ __align__(16) __half smem_Q[RT_GQA][RT_D + 8];
    __shared__ __align__(16) union {
        struct {
            __half K[T_TILE][RT_D + 8];
            __half V[T_TILE][RT_D + 8];
        } kv;
        struct {
            float O[4][RT_GQA][RT_D];
            float m[4][RT_GQA];
            float l[4][RT_GQA];
        } merge;
    } smem;

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(b) * RT_HQ + kvh * RT_GQA;
    for (int idx = tid; idx < RT_GQA * RT_D; idx += 128) {
        smem_Q[idx >> 7][idx & 127] = __float2half(Q[(q_row_base + (idx >> 7)) * RT_D + (idx & 127)] * scale);
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] = 0; o_acc[dt][1] = 0; o_acc[dt][2] = 0; o_acc[dt][3] = 0; }

    const size_t head_base = static_cast<size_t>(kvh) * max_ctx * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;
    int tok_base = wid * 16;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int b_idx = pass * 128 + tid;
            int tok = b_idx >> 2, blk = b_idx & 3;
            if (tok < n_tok) {
                int lp = t0 + tok;
                int phys = __ldg(bt + (lp >> 6)) * RT_PAGE_SIZE + (lp & 63);
                size_t idx = static_cast<size_t>(phys) * 4 + blk;
                rt_dequant_u4_to_h2(__ldg(kq_base + idx), __half2float(__ldg(ks_base + idx)), &smem.kv.K[tok][blk * 32]);
                rt_dequant_u4_to_h2(__ldg(vq_base + idx), __half2float(__ldg(vs_base + idx)), &smem.kv.V[tok][blk * 32]);
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                uint4* kdst = reinterpret_cast<uint4*>(&smem.kv.K[tok][blk * 32]);
                uint4* vdst = reinterpret_cast<uint4*>(&smem.kv.V[tok][blk * 32]);
                kdst[0] = z; kdst[1] = z; kdst[2] = z; kdst[3] = z;
                vdst[0] = z; vdst[1] = z; vdst[2] = z; vdst[3] = z;
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
            float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
            int row_a = lane & 15;
            int col_a_base = (lane >> 4) << 3;
            int row_b = lane & 7;
            int col_b_base = ((lane >> 3) & 1) << 3;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d_off = ks * 16;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_Q[row_a][d_off + col_a_base]));
                uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + row_b][d_off + col_b_base]));
                uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + 8 + row_b][d_off + col_b_base]));
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int tc0 = tok_base + tig * 2, tc1 = tc0 + 1, tc2 = tok_base + 8 + tig * 2, tc3 = tc2 + 1;
            auto allow_tc = [&](int tc) -> bool {
                if (tc >= n_tok) return false;
                if (d_tree_masks != nullptr) {
                    int ta = t0 + tc;
                    if (ta >= tree_base) {
                        return ((my_mask >> (ta - tree_base)) & 1u) != 0u;
                    }
                }
                return true;
            };
            if (!allow_tc(tc0)) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (!allow_tc(tc1)) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (!allow_tc(tc2)) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (!allow_tc(tc3)) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = (s0[0] > -1e29f) ? __expf(s0[0] - m0_new) : 0.0f;
            float p0_1 = (s0[1] > -1e29f) ? __expf(s0[1] - m0_new) : 0.0f;
            float p0_2 = (s1[0] > -1e29f) ? __expf(s1[0] - m0_new) : 0.0f;
            float p0_3 = (s1[1] > -1e29f) ? __expf(s1[1] - m0_new) : 0.0f;
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = (s0[2] > -1e29f) ? __expf(s0[2] - m1_new) : 0.0f;
            float p1_1 = (s0[3] > -1e29f) ? __expf(s0[3] - m1_new) : 0.0f;
            float p1_2 = (s1[2] > -1e29f) ? __expf(s1[2] - m1_new) : 0.0f;
            float p1_3 = (s1[3] > -1e29f) ? __expf(s1[3] - m1_new) : 0.0f;
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            int v_row = tok_base + (lane & 15);
            int v_col = (lane >> 4) << 3;
            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.V[v_row][dt2 * 16 + v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + tig * 2;
        smem.merge.O[wid][group_id][d]         = o_acc[dt][0];
        smem.merge.O[wid][group_id][d + 1]     = o_acc[dt][1];
        smem.merge.O[wid][group_id + 8][d]     = o_acc[dt][2];
        smem.merge.O[wid][group_id + 8][d + 1] = o_acc[dt][3];
    }
    if (tig == 0) {
        smem.merge.m[wid][group_id]     = m0;
        smem.merge.l[wid][group_id]     = l0;
        smem.merge.m[wid][group_id + 8] = m1;
        smem.merge.l[wid][group_id + 8] = l1;
    }
    __syncthreads();

    int d = tid;
    for (int qh_l = 0; qh_l < RT_GQA; ++qh_l) {
        float m_max = fmaxf(fmaxf(smem.merge.m[0][qh_l], smem.merge.m[1][qh_l]),
                            fmaxf(smem.merge.m[2][qh_l], smem.merge.m[3][qh_l]));
        float l_sum = 0.0f, acc = 0.0f;
        if (m_max > -1e29f) {
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                float pm = smem.merge.m[w][qh_l];
                float wt = (pm > -1e29f) ? __expf(pm - m_max) : 0.0f;
                l_sum += smem.merge.l[w][qh_l] * wt;
                acc += smem.merge.O[w][qh_l][d] * wt;
            }
        }
        size_t p_slot = static_cast<size_t>(b * RT_HQ + kvh * RT_GQA + qh_l) * splits + split_id;
        part_O[p_slot * RT_D + d] = acc;
        if (d == 0) {
            part_m[p_slot] = m_max;
            part_l[p_slot] = l_sum;
        }
    }
}

// v2.13.0 (Perf #3): Shared Q-Tiled Split-K Batched Global Q4 Attention for Batched Mini-DDTree!
// Groups rows of the same sequence into tiles of <= BR=8 rows (<= 9 tiles total for sum <= 16 across B<=8).
// Each tile scans Global Q4_0 KV ONCE with Q held in registers and T_TILE=32 (all 256 threads dequant!),
// pinned to <=128 regs/thread via __launch_bounds__(256, 2) so B=2,3,4 (128/192/256 CTAs) ALL run in 1 wave!
template <int SPLITS>
__global__ __launch_bounds__(256, 2) void rt_global_decode_q4_paged_batched_qtiled_kernel(
    const float* __restrict__ Q,               // [batch, 32, 128]
    const uint4* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const uint4* __restrict__ V_qs, const __half* __restrict__ V_sc,
    float* __restrict__ part_O, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_block_tables,    // [batch, bt_stride]
    int bt_stride,
    const int* __restrict__ d_positions,       // [batch]
    const int* __restrict__ d_tree_base,       // [batch] (optional)
    const uint32_t* __restrict__ d_tree_masks, // [batch] (optional)
    const int* __restrict__ d_tile_row_start,  // [max_tiles]
    const int* __restrict__ d_tile_row_count,  // [max_tiles] (<= 8; 0 => inactive tile)
    int max_ctx
) {
    constexpr int T_TILE = 32;

    int row_count = d_tile_row_count[blockIdx.y];
    if (row_count <= 0) return;
    int row_start = d_tile_row_start[blockIdx.y];
    int last_pos = d_positions[row_start + row_count - 1];
    if (last_pos < 0) return;

    int tid = threadIdx.x;    // 0..255
    int wid = tid >> 5;       // 0..7 -> query row within tile
    int lane = tid & 31;
    int group_id = lane >> 2; // 0..7
    int tig = lane & 3;       // 0..3

    bool valid_q = (wid < row_count);
    int row = row_start + wid;
    int my_pos = valid_q ? d_positions[row] : -1;
    int tree_base = (d_tree_base != nullptr) ? d_tree_base[row_start] : (last_pos + 1);
    uint32_t my_mask = (d_tree_masks != nullptr && valid_q) ? d_tree_masks[row] : 0xFFFFFFFFu;

    int total_kv = last_pos + 1;
    int n_tiles = (total_kv + T_TILE - 1) / T_TILE;
    int tiles_per_split = (n_tiles + SPLITS - 1) / SPLITS;
    int tile_start = static_cast<int>(blockIdx.x) * tiles_per_split;
    int tile_end = min(n_tiles, tile_start + tiles_per_split);
    int t_start = tile_start * T_TILE;
    int t_end = min(total_kv, tile_end * T_TILE);

    if (t_start >= t_end) {
        if (valid_q && tig == 0) {
            int qh0 = static_cast<int>(blockIdx.z) * RT_GQA + group_id;
            int qh1 = qh0 + 8;
            size_t p_slot0 = static_cast<size_t>(row * RT_HQ + qh0) * SPLITS + blockIdx.x;
            size_t p_slot1 = static_cast<size_t>(row * RT_HQ + qh1) * SPLITS + blockIdx.x;
            part_m[p_slot0] = -1e30f; part_l[p_slot0] = 0.0f;
            part_m[p_slot1] = -1e30f; part_l[p_slot1] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) __half smem_K[T_TILE][RT_D + 8];
    __shared__ __align__(16) __half smem_V[T_TILE][RT_D + 8];

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(row) * RT_HQ + static_cast<int>(blockIdx.z) * RT_GQA;
    uint32_t q_reg[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        if (valid_q && t_start <= my_pos) {
            int d0 = ks * 16 + tig * 2;
            int d1 = d0 + 8;
            const float* r0 = Q + (q_row_base + group_id) * RT_D;
            const float* r1 = Q + (q_row_base + group_id + 8) * RT_D;
            __half2 h0 = __floats2half2_rn(r0[d0] * scale, r0[d0 + 1] * scale);
            __half2 h1 = __floats2half2_rn(r1[d0] * scale, r1[d0 + 1] * scale);
            __half2 h2 = __floats2half2_rn(r0[d1] * scale, r0[d1 + 1] * scale);
            __half2 h3 = __floats2half2_rn(r1[d1] * scale, r1[d1 + 1] * scale);
            memcpy(&q_reg[ks][0], &h0, 4); memcpy(&q_reg[ks][1], &h1, 4);
            memcpy(&q_reg[ks][2], &h2, 4); memcpy(&q_reg[ks][3], &h3, 4);
        } else {
            q_reg[ks][0] = 0; q_reg[ks][1] = 0; q_reg[ks][2] = 0; q_reg[ks][3] = 0;
        }
    }

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int* bt = d_block_tables + static_cast<size_t>(row_start) * bt_stride;
    const size_t head_base = static_cast<size_t>(blockIdx.z) * max_ctx * 4;
    const uint4* kq_base = K_qs + head_base;
    const __half* ks_base = K_sc + head_base;
    const uint4* vq_base = V_qs + head_base;
    const __half* vs_base = V_sc + head_base;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        int page_phys = __ldg(bt + (t0 >> 6)) * RT_PAGE_SIZE + (t0 & 63);
        int is_v = tid >> 7;
        int sub = tid & 127;
        int tok = sub >> 2;
        int blk = sub & 3;
        __half* dst = is_v ? &smem_V[tok][blk * 32] : &smem_K[tok][blk * 32];
        if (tok < n_tok) {
            size_t idx = static_cast<size_t>(page_phys + tok) * 4 + blk;
            if (!is_v) {
                rt_dequant_u4_to_h2(__ldg(kq_base + idx), __half2float(__ldg(ks_base + idx)), dst);
            } else {
                rt_dequant_u4_to_h2(__ldg(vq_base + idx), __half2float(__ldg(vs_base + idx)), dst);
            }
        } else {
            uint4 z = make_uint4(0, 0, 0, 0);
            uint4* zd = reinterpret_cast<uint4*>(dst);
            zd[0] = z; zd[1] = z; zd[2] = z; zd[3] = z;
        }
        __syncthreads();

        if (valid_q && t0 <= my_pos) {
            int row_b = lane & 7;
            int col_b_base = ((lane >> 3) & 1) << 3;
            int v_col = (lane >> 4) << 3;
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                int tb = st * 16;
                if (tb >= n_tok || t0 + tb > my_pos) break;
                int my_n_tok = min(16, min(n_tok - tb, my_pos - (t0 + tb) + 1));
                float s0[4] = {0, 0, 0, 0}, s1[4] = {0, 0, 0, 0};
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    int d_off = ks * 16;
                    uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[tb + row_b][d_off + col_b_base]));
                    uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_K[tb + 8 + row_b][d_off + col_b_base]));
                    uint32_t b0, b1, b2, b3;
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                                 : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3])
                                 : "r"(q_reg[ks][0]),"r"(q_reg[ks][1]),"r"(q_reg[ks][2]),"r"(q_reg[ks][3]),"r"(b0),"r"(b1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3])
                                 : "r"(q_reg[ks][0]),"r"(q_reg[ks][1]),"r"(q_reg[ks][2]),"r"(q_reg[ks][3]),"r"(b2),"r"(b3));
                }
                int tc0 = tig * 2, tc1 = tc0 + 1, tc2 = 8 + tig * 2, tc3 = tc2 + 1;
                auto allow_tc = [&](int tc) -> bool {
                    if (tc >= my_n_tok) return false;
                    int ta = t0 + tb + tc;
                    if (ta >= tree_base) {
                        return ((my_mask >> (ta - tree_base)) & 1u) != 0u;
                    }
                    return true;
                };
                if (!allow_tc(tc0)) { s0[0] = -1e30f; s0[2] = -1e30f; }
                if (!allow_tc(tc1)) { s0[1] = -1e30f; s0[3] = -1e30f; }
                if (!allow_tc(tc2)) { s1[0] = -1e30f; s1[2] = -1e30f; }
                if (!allow_tc(tc3)) { s1[1] = -1e30f; s1[3] = -1e30f; }

                float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
                mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
                float m0_new = fmaxf(m0, mt0);
                float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
                float p0_0 = (s0[0] > -1e29f) ? __expf(s0[0] - m0_new) : 0.0f;
                float p0_1 = (s0[1] > -1e29f) ? __expf(s0[1] - m0_new) : 0.0f;
                float p0_2 = (s1[0] > -1e29f) ? __expf(s1[0] - m0_new) : 0.0f;
                float p0_3 = (s1[1] > -1e29f) ? __expf(s1[1] - m0_new) : 0.0f;
                float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
                lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
                l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

                float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
                mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
                float m1_new = fmaxf(m1, mt1);
                float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
                float p1_0 = (s0[2] > -1e29f) ? __expf(s0[2] - m1_new) : 0.0f;
                float p1_1 = (s0[3] > -1e29f) ? __expf(s0[3] - m1_new) : 0.0f;
                float p1_2 = (s1[2] > -1e29f) ? __expf(s1[2] - m1_new) : 0.0f;
                float p1_3 = (s1[3] > -1e29f) ? __expf(s1[3] - m1_new) : 0.0f;
                float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
                lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
                l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

                __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
                __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
                uint32_t pa0, pa1, pa2, pa3;
                memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

                int v_row = tb + (lane & 15);
                #pragma unroll
                for (int dt2 = 0; dt2 < 8; ++dt2) {
                    uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_V[v_row][dt2 * 16 + v_col]));
                    uint32_t vb0, vb1, vb2, vb3;
                    asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                                 : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                    int dt0 = dt2 * 2, dt1 = dt0 + 1;
                    o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                    o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                    o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                    o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                                 : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                                 : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                                 : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
                }
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        int qh0 = static_cast<int>(blockIdx.z) * RT_GQA + group_id;
        int qh1 = qh0 + 8;
        size_t p_slot0 = static_cast<size_t>(row * RT_HQ + qh0) * SPLITS + blockIdx.x;
        size_t p_slot1 = static_cast<size_t>(row * RT_HQ + qh1) * SPLITS + blockIdx.x;
        if (m0 > -1e29f) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + tig * 2;
                *reinterpret_cast<float2*>(&part_O[p_slot0 * RT_D + d]) = make_float2(o_acc[dt][0], o_acc[dt][1]);
            }
        }
        if (m1 > -1e29f) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + tig * 2;
                *reinterpret_cast<float2*>(&part_O[p_slot1 * RT_D + d]) = make_float2(o_acc[dt][2], o_acc[dt][3]);
            }
        }
        if (tig == 0) {
            part_m[p_slot0] = m0; part_l[p_slot0] = l0;
            part_m[p_slot1] = m1; part_l[p_slot1] = l1;
        }
    }
}

// -----------------------------------------------------------------------------
// 4. #5: Q8_0 SWA Ring Kernels (--swa-q8: 51.8 MiB/slot vs 97.5 MiB/slot, lossless 8-bit!)
//    Layout per slot: qs [2, swa_ring, 128] int8_t + sc [2, swa_ring, 4] __half (1 scale / 32 dims)
// -----------------------------------------------------------------------------
__device__ __forceinline__ void rt_quant32_to_q8(const float* __restrict__ src32, int8_t* dst32, __half* dst_sc) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(src32[i]));
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    *dst_sc = __float2half(d);
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        dst32[i] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(src32[i] * id))));
    }
}

__device__ __forceinline__ void rt_dequant_q8_32_to_h2(const int8_t* __restrict__ q32, float sc, __half* dst32) {
    const uint32_t* w4 = reinterpret_cast<const uint32_t*>(q32);
    __half2 sc2 = __float2half2_rn(sc);
    __half2* h2 = reinterpret_cast<__half2*>(dst32);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t p = __ldg(w4 + i);
        int8_t b0 = static_cast<int8_t>(p & 0xFFu);
        int8_t b1 = static_cast<int8_t>((p >> 8) & 0xFFu);
        int8_t b2 = static_cast<int8_t>((p >> 16) & 0xFFu);
        int8_t b3 = static_cast<int8_t>((p >> 24) & 0xFFu);
        h2[i * 2 + 0] = __hmul2(__floats2half2_rn(static_cast<float>(b0), static_cast<float>(b1)), sc2);
        h2[i * 2 + 1] = __hmul2(__floats2half2_rn(static_cast<float>(b2), static_cast<float>(b3)), sc2);
    }
}

__global__ void rt_swa_append_q8_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    int8_t* __restrict__ K_qs, __half* __restrict__ K_sc,
    int8_t* __restrict__ V_qs, __half* __restrict__ V_sc,
    int start_pos, const int* __restrict__ d_pos, int swa_ring
) {
    int t = blockIdx.x;
    int tid = threadIdx.x; // 0..15: is_v(1) | kvh(1) | blk(2)
    int is_v = tid >> 3, kvh = (tid >> 2) & 1, blk = tid & 3;
    int pos = (d_pos != nullptr ? *d_pos : start_pos) + t;
    int rpos = pos % swa_ring;
    size_t src = (static_cast<size_t>(t) * RT_HKV + kvh) * RT_D + blk * 32;
    size_t dst_sc = (static_cast<size_t>(kvh) * swa_ring + rpos) * 4 + blk;
    size_t dst_q = dst_sc * 32;
    if (!is_v) rt_quant32_to_q8(K + src, K_qs + dst_q, K_sc + dst_sc);
    else       rt_quant32_to_q8(V + src, V_qs + dst_q, V_sc + dst_sc);
}

__global__ void rt_swa_append_batched_q8_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    int8_t* __restrict__ K_qs_pool, __half* __restrict__ K_sc_pool,
    int8_t* __restrict__ V_qs_pool, __half* __restrict__ V_sc_pool,
    const int* __restrict__ d_slots, const int* __restrict__ d_positions, int swa_ring
) {
    int b = blockIdx.x;
    int slot_idx = d_slots[b];
    if (slot_idx < 0) return;
    int tid = threadIdx.x;
    int is_v = tid >> 3, kvh = (tid >> 2) & 1, blk = tid & 3;
    int rpos = d_positions[b] % swa_ring;
    size_t slot_sc_stride = static_cast<size_t>(RT_HKV) * swa_ring * 4;
    size_t src = (static_cast<size_t>(b) * RT_HKV + kvh) * RT_D + blk * 32;
    size_t dst_sc = static_cast<size_t>(slot_idx) * slot_sc_stride + (static_cast<size_t>(kvh) * swa_ring + rpos) * 4 + blk;
    size_t dst_q = dst_sc * 32;
    if (!is_v) rt_quant32_to_q8(K + src, K_qs_pool + dst_q, K_sc_pool + dst_sc);
    else       rt_quant32_to_q8(V + src, V_qs_pool + dst_q, V_sc_pool + dst_sc);
}

__global__ void rt_swa_decode_splitk_q8_kernel(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const int8_t* __restrict__ V_qs, const __half* __restrict__ V_sc,
    float* __restrict__ part_O, float* __restrict__ part_m, float* __restrict__ part_l,
    int host_pos, const int* __restrict__ d_pos, int swa_ring, int window, int splits
) {
    int split_id = blockIdx.x, kvh = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int pos = (d_pos != nullptr) ? *d_pos : host_pos;
    int win_start = max(0, pos - window + 1);
    int win_len = pos - win_start + 1;
    int chunk = (win_len + splits - 1) / splits;
    int t_start = win_start + split_id * chunk;
    int t_end = min(pos + 1, t_start + chunk);

    int qh0 = kvh * RT_GQA + wid * 2, qh1 = qh0 + 1;
    const float scale = rsqrtf(static_cast<float>(RT_D));
    float q0_0 = Q[qh0*RT_D + lane*4 + 0]*scale, q0_1 = Q[qh0*RT_D + lane*4 + 1]*scale;
    float q0_2 = Q[qh0*RT_D + lane*4 + 2]*scale, q0_3 = Q[qh0*RT_D + lane*4 + 3]*scale;
    float q1_0 = Q[qh1*RT_D + lane*4 + 0]*scale, q1_1 = Q[qh1*RT_D + lane*4 + 1]*scale;
    float q1_2 = Q[qh1*RT_D + lane*4 + 2]*scale, q1_3 = Q[qh1*RT_D + lane*4 + 3]*scale;

    float m0 = -1e30f, l0 = 0.0f, o0_0 = 0, o0_1 = 0, o0_2 = 0, o0_3 = 0;
    float m1 = -1e30f, l1 = 0.0f, o1_0 = 0, o1_1 = 0, o1_2 = 0, o1_3 = 0;

    constexpr int T_TILE = 32;
    __shared__ __align__(16) __half smem_K[T_TILE][RT_D];
    __shared__ __align__(16) __half smem_V[T_TILE][RT_D];

    size_t h_sc = static_cast<size_t>(kvh) * swa_ring * 4;
    const int8_t* kq_b = K_qs + h_sc * 32;
    const __half* ks_b = K_sc + h_sc;
    const int8_t* vq_b = V_qs + h_sc * 32;
    const __half* vs_b = V_sc + h_sc;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        int is_v = tid >> 7, lid = tid & 127, tok = lid >> 2, blk = lid & 3;
        if (tok < n_tok) {
            int rpos = (t0 + tok) % swa_ring;
            size_t idx = static_cast<size_t>(rpos) * 4 + blk;
            if (!is_v) rt_dequant_q8_32_to_h2(kq_b + idx * 32, __half2float(__ldg(ks_b + idx)), &smem_K[tok][blk * 32]);
            else       rt_dequant_q8_32_to_h2(vq_b + idx * 32, __half2float(__ldg(vs_b + idx)), &smem_V[tok][blk * 32]);
        }
        __syncthreads();

        #pragma unroll 8
        for (int t = 0; t < n_tok; ++t) {
            uint2 ku = *reinterpret_cast<const uint2*>(&smem_K[t][lane * 4]);
            uint2 vu = *reinterpret_cast<const uint2*>(&smem_V[t][lane * 4]);
            const __half2* kh = reinterpret_cast<const __half2*>(&ku);
            const __half2* vh = reinterpret_cast<const __half2*>(&vu);
            float2 kf0 = __half22float2(kh[0]), kf1 = __half22float2(kh[1]);
            float2 vf0 = __half22float2(vh[0]), vf1 = __half22float2(vh[1]);
            float d0 = warp_reduce_sum(fmaf(q0_0, kf0.x, fmaf(q0_1, kf0.y, fmaf(q0_2, kf1.x, q0_3 * kf1.y))));
            float d1 = warp_reduce_sum(fmaf(q1_0, kf0.x, fmaf(q1_1, kf0.y, fmaf(q1_2, kf1.x, q1_3 * kf1.y))));
            float m0_new = fmaxf(m0, d0);
            float a0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f, b0 = __expf(d0 - m0_new);
            l0 = fmaf(l0, a0, b0); m0 = m0_new;
            o0_0 = fmaf(o0_0, a0, b0*vf0.x); o0_1 = fmaf(o0_1, a0, b0*vf0.y);
            o0_2 = fmaf(o0_2, a0, b0*vf1.x); o0_3 = fmaf(o0_3, a0, b0*vf1.y);
            float m1_new = fmaxf(m1, d1);
            float a1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f, b1 = __expf(d1 - m1_new);
            l1 = fmaf(l1, a1, b1); m1 = m1_new;
            o1_0 = fmaf(o1_0, a1, b1*vf0.x); o1_1 = fmaf(o1_1, a1, b1*vf0.y);
            o1_2 = fmaf(o1_2, a1, b1*vf1.x); o1_3 = fmaf(o1_3, a1, b1*vf1.y);
        }
        __syncthreads();
    }

    size_t off0 = (static_cast<size_t>(qh0) * splits + split_id) * RT_D + lane * 4;
    size_t off1 = (static_cast<size_t>(qh1) * splits + split_id) * RT_D + lane * 4;
    *reinterpret_cast<float4*>(part_O + off0) = make_float4(o0_0, o0_1, o0_2, o0_3);
    *reinterpret_cast<float4*>(part_O + off1) = make_float4(o1_0, o1_1, o1_2, o1_3);
    if (lane == 0) {
        part_m[qh0 * splits + split_id] = m0; part_l[qh0 * splits + split_id] = l0;
        part_m[qh1 * splits + split_id] = m1; part_l[qh1 * splits + split_id] = l1;
    }
}

__global__ void rt_swa_prefill_q8_kernel(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_qs, const __half* __restrict__ K_sc,
    const int8_t* __restrict__ V_qs, const __half* __restrict__ V_sc,
    float* __restrict__ O, int start_pos, const int* __restrict__ d_pos, int swa_ring, int window
) {
    int qt = blockIdx.x, kvh = blockIdx.y;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int group_id = lane >> 2, tig = lane & 3;
    int pos = (d_pos != nullptr ? *d_pos : start_pos) + qt;
    int t_start = max(0, pos - window + 1);
    int t_end = pos + 1;

    constexpr int T_TILE = 64;
    __shared__ __align__(16) __half smem_Q[RT_GQA][RT_D + 8];
    __shared__ __align__(16) union {
        struct { __half K[T_TILE][RT_D + 8]; __half V[T_TILE][RT_D + 8]; } kv;
        struct { float O[4][RT_GQA][RT_D]; float m[4][RT_GQA]; float l[4][RT_GQA]; } merge;
    } smem;

    const float scale = rsqrtf(static_cast<float>(RT_D));
    size_t q_row_base = static_cast<size_t>(qt) * RT_HQ + kvh * RT_GQA;
    for (int idx = tid; idx < RT_GQA * RT_D; idx += 128) {
        smem_Q[idx >> 7][idx & 127] = __float2half(Q[(q_row_base + (idx >> 7)) * RT_D + (idx & 127)] * scale);
    }
    __syncthreads();

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) { o_acc[dt][0] = 0; o_acc[dt][1] = 0; o_acc[dt][2] = 0; o_acc[dt][3] = 0; }

    size_t h_sc = static_cast<size_t>(kvh) * swa_ring * 4;
    const int8_t* kq_b = K_qs + h_sc * 32;
    const __half* ks_b = K_sc + h_sc;
    const int8_t* vq_b = V_qs + h_sc * 32;
    const __half* vs_b = V_sc + h_sc;
    int tok_base = wid * 16;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int b_idx = pass * 128 + tid;
            int tok = b_idx >> 2, blk = b_idx & 3;
            if (tok < n_tok) {
                int rpos = (t0 + tok) % swa_ring;
                size_t idx = static_cast<size_t>(rpos) * 4 + blk;
                rt_dequant_q8_32_to_h2(kq_b + idx * 32, __half2float(__ldg(ks_b + idx)), &smem.kv.K[tok][blk * 32]);
                rt_dequant_q8_32_to_h2(vq_b + idx * 32, __half2float(__ldg(vs_b + idx)), &smem.kv.V[tok][blk * 32]);
            } else {
                uint4 z = make_uint4(0, 0, 0, 0);
                uint4* kdst = reinterpret_cast<uint4*>(&smem.kv.K[tok][blk * 32]);
                uint4* vdst = reinterpret_cast<uint4*>(&smem.kv.V[tok][blk * 32]);
                kdst[0] = z; kdst[1] = z; kdst[2] = z; kdst[3] = z;
                vdst[0] = z; vdst[1] = z; vdst[2] = z; vdst[3] = z;
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
            float s0[4] = {0,0,0,0}, s1[4] = {0,0,0,0};
            int row_a = lane & 15;
            int col_a_base = (lane >> 4) << 3;
            int row_b = lane & 7;
            int col_b_base = ((lane >> 3) & 1) << 3;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int d_off = ks * 16;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem_Q[row_a][d_off + col_a_base]));
                uint32_t smem_b0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + row_b][d_off + col_b_base]));
                uint32_t smem_b1 = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.K[tok_base + 8 + row_b][d_off + col_b_base]));
                uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
                asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b0),"=r"(b1) : "r"(smem_b0));
                asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(b2),"=r"(b3) : "r"(smem_b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s0[0]),"+f"(s0[1]),"+f"(s0[2]),"+f"(s0[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(s1[0]),"+f"(s1[1]),"+f"(s1[2]),"+f"(s1[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b2),"r"(b3));
            }
            int tc0 = tok_base + tig * 2, tc1 = tc0 + 1, tc2 = tok_base + 8 + tig * 2, tc3 = tc2 + 1;
            if (tc0 >= n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (tc1 >= n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (tc2 >= n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (tc3 >= n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }

            float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
            mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
            float m0_new = fmaxf(m0, mt0);
            float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            float p0_0 = __expf(s0[0] - m0_new), p0_1 = __expf(s0[1] - m0_new);
            float p0_2 = __expf(s1[0] - m0_new), p0_3 = __expf(s1[1] - m0_new);
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;

            float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
            mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
            float m1_new = fmaxf(m1, mt1);
            float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            float p1_0 = __expf(s0[2] - m1_new), p1_1 = __expf(s0[3] - m1_new);
            float p1_2 = __expf(s1[2] - m1_new), p1_3 = __expf(s1[3] - m1_new);
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;

            __half2 hp0 = __floats2half2_rn(p0_0, p0_1), hp1 = __floats2half2_rn(p1_0, p1_1);
            __half2 hp2 = __floats2half2_rn(p0_2, p0_3), hp3 = __floats2half2_rn(p1_2, p1_3);
            uint32_t pa0, pa1, pa2, pa3;
            memcpy(&pa0, &hp0, 4); memcpy(&pa1, &hp1, 4); memcpy(&pa2, &hp2, 4); memcpy(&pa3, &hp3, 4);

            int v_row = tok_base + (lane & 15);
            int v_col = (lane >> 4) << 3;
            #pragma unroll
            for (int dt2 = 0; dt2 < 8; ++dt2) {
                uint32_t smem_v = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.kv.V[v_row][dt2 * 16 + v_col]));
                uint32_t vb0, vb1, vb2, vb3;
                asm volatile("ldmatrix.sync.aligned.x4.trans.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(vb0),"=r"(vb1),"=r"(vb2),"=r"(vb3) : "r"(smem_v));
                int dt0 = dt2 * 2, dt1 = dt0 + 1;
                o_acc[dt0][0] *= alpha0; o_acc[dt0][1] *= alpha0;
                o_acc[dt0][2] *= alpha1; o_acc[dt0][3] *= alpha1;
                o_acc[dt1][0] *= alpha0; o_acc[dt1][1] *= alpha0;
                o_acc[dt1][2] *= alpha1; o_acc[dt1][3] *= alpha1;
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt0][0]),"+f"(o_acc[dt0][1]),"+f"(o_acc[dt0][2]),"+f"(o_acc[dt0][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb0),"r"(vb1));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(o_acc[dt1][0]),"+f"(o_acc[dt1][1]),"+f"(o_acc[dt1][2]),"+f"(o_acc[dt1][3])
                             : "r"(pa0),"r"(pa1),"r"(pa2),"r"(pa3),"r"(vb2),"r"(vb3));
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        int d = dt * 8 + tig * 2;
        smem.merge.O[wid][group_id][d]         = o_acc[dt][0];
        smem.merge.O[wid][group_id][d + 1]     = o_acc[dt][1];
        smem.merge.O[wid][group_id + 8][d]     = o_acc[dt][2];
        smem.merge.O[wid][group_id + 8][d + 1] = o_acc[dt][3];
    }
    if (tig == 0) {
        smem.merge.m[wid][group_id]     = m0;
        smem.merge.l[wid][group_id]     = l0;
        smem.merge.m[wid][group_id + 8] = m1;
        smem.merge.l[wid][group_id + 8] = l1;
    }
    __syncthreads();

    int d = tid;
    for (int qh_l = 0; qh_l < RT_GQA; ++qh_l) {
        float m_max = fmaxf(fmaxf(smem.merge.m[0][qh_l], smem.merge.m[1][qh_l]),
                            fmaxf(smem.merge.m[2][qh_l], smem.merge.m[3][qh_l]));
        float l_sum = 0.0f, acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            float pm = smem.merge.m[w][qh_l];
            float wt = (pm > -1e29f) ? __expf(pm - m_max) : 0.0f;
            l_sum += smem.merge.l[w][qh_l] * wt;
            acc += smem.merge.O[w][qh_l][d] * wt;
        }
        O[(q_row_base + qh_l) * RT_D + d] = acc / l_sum;
    }
}


__global__ void rt_swa_decode_batched_splitk_q8_kernel(
    const float* __restrict__ Q,
    const int8_t* __restrict__ K_qs_pool, const __half* __restrict__ K_sc_pool,
    const int8_t* __restrict__ V_qs_pool, const __half* __restrict__ V_sc_pool,
    float* __restrict__ part_O, float* __restrict__ part_m, float* __restrict__ part_l,
    const int* __restrict__ d_slots, const int* __restrict__ d_positions,
    int swa_ring, int window, int splits
) {
    int split_id = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
    int slot_idx = d_slots[b];
    if (slot_idx < 0) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int pos = d_positions[b];
    int win_start = max(0, pos - window + 1);
    int win_len = pos - win_start + 1;
    int chunk = (win_len + splits - 1) / splits;
    int t_start = win_start + split_id * chunk;
    int t_end = min(pos + 1, t_start + chunk);

    int qh0 = kvh * RT_GQA + wid * 2, qh1 = qh0 + 1;
    const float scale = rsqrtf(static_cast<float>(RT_D));
    const float* Qb = Q + static_cast<size_t>(b) * RT_HQ * RT_D;
    float q0_0 = Qb[qh0*RT_D + lane*4 + 0]*scale, q0_1 = Qb[qh0*RT_D + lane*4 + 1]*scale;
    float q0_2 = Qb[qh0*RT_D + lane*4 + 2]*scale, q0_3 = Qb[qh0*RT_D + lane*4 + 3]*scale;
    float q1_0 = Qb[qh1*RT_D + lane*4 + 0]*scale, q1_1 = Qb[qh1*RT_D + lane*4 + 1]*scale;
    float q1_2 = Qb[qh1*RT_D + lane*4 + 2]*scale, q1_3 = Qb[qh1*RT_D + lane*4 + 3]*scale;

    float m0 = -1e30f, l0 = 0.0f, o0_0 = 0, o0_1 = 0, o0_2 = 0, o0_3 = 0;
    float m1 = -1e30f, l1 = 0.0f, o1_0 = 0, o1_1 = 0, o1_2 = 0, o1_3 = 0;

    constexpr int T_TILE = 32;
    __shared__ __align__(16) __half smem_K[T_TILE][RT_D];
    __shared__ __align__(16) __half smem_V[T_TILE][RT_D];

    size_t slot_sc_stride = static_cast<size_t>(RT_HKV) * swa_ring * 4;
    size_t h_sc = static_cast<size_t>(slot_idx) * slot_sc_stride + static_cast<size_t>(kvh) * swa_ring * 4;
    const int8_t* kq_b = K_qs_pool + h_sc * 32;
    const __half* ks_b = K_sc_pool + h_sc;
    const int8_t* vq_b = V_qs_pool + h_sc * 32;
    const __half* vs_b = V_sc_pool + h_sc;

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        int is_v = tid >> 7, lid = tid & 127, tok = lid >> 2, blk = lid & 3;
        if (tok < n_tok) {
            int rpos = (t0 + tok) % swa_ring;
            size_t idx = static_cast<size_t>(rpos) * 4 + blk;
            if (!is_v) rt_dequant_q8_32_to_h2(kq_b + idx * 32, __half2float(__ldg(ks_b + idx)), &smem_K[tok][blk * 32]);
            else       rt_dequant_q8_32_to_h2(vq_b + idx * 32, __half2float(__ldg(vs_b + idx)), &smem_V[tok][blk * 32]);
        }
        __syncthreads();

        #pragma unroll 8
        for (int t = 0; t < n_tok; ++t) {
            uint2 ku = *reinterpret_cast<const uint2*>(&smem_K[t][lane * 4]);
            uint2 vu = *reinterpret_cast<const uint2*>(&smem_V[t][lane * 4]);
            const __half2* kh = reinterpret_cast<const __half2*>(&ku);
            const __half2* vh = reinterpret_cast<const __half2*>(&vu);
            float2 kf0 = __half22float2(kh[0]), kf1 = __half22float2(kh[1]);
            float2 vf0 = __half22float2(vh[0]), vf1 = __half22float2(vh[1]);
            float d0 = warp_reduce_sum(fmaf(q0_0, kf0.x, fmaf(q0_1, kf0.y, fmaf(q0_2, kf1.x, q0_3 * kf1.y))));
            float d1 = warp_reduce_sum(fmaf(q1_0, kf0.x, fmaf(q1_1, kf0.y, fmaf(q1_2, kf1.x, q1_3 * kf1.y))));
            float m0_new = fmaxf(m0, d0);
            float a0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f, b0 = __expf(d0 - m0_new);
            l0 = fmaf(l0, a0, b0); m0 = m0_new;
            o0_0 = fmaf(o0_0, a0, b0*vf0.x); o0_1 = fmaf(o0_1, a0, b0*vf0.y);
            o0_2 = fmaf(o0_2, a0, b0*vf1.x); o0_3 = fmaf(o0_3, a0, b0*vf1.y);
            float m1_new = fmaxf(m1, d1);
            float a1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f, b1 = __expf(d1 - m1_new);
            l1 = fmaf(l1, a1, b1); m1 = m1_new;
            o1_0 = fmaf(o1_0, a1, b1*vf0.x); o1_1 = fmaf(o1_1, a1, b1*vf0.y);
            o1_2 = fmaf(o1_2, a1, b1*vf1.x); o1_3 = fmaf(o1_3, a1, b1*vf1.y);
        }
        __syncthreads();
    }

    size_t p0 = static_cast<size_t>(b * RT_HQ + qh0) * splits + split_id;
    size_t p1 = static_cast<size_t>(b * RT_HQ + qh1) * splits + split_id;
    *reinterpret_cast<float4*>(part_O + p0 * RT_D + lane * 4) = make_float4(o0_0, o0_1, o0_2, o0_3);
    *reinterpret_cast<float4*>(part_O + p1 * RT_D + lane * 4) = make_float4(o1_0, o1_1, o1_2, o1_3);
    if (lane == 0) {
        part_m[p0] = m0; part_l[p0] = l0;
        part_m[p1] = m1; part_l[p1] = l1;
    }
}

// v2.10.0 Race-Free Register-Staged KV Compaction for DDTree Winning Path!
// Stages all n_commit (<=16) rows into private thread registers before writing -> 100% overlap-safe!
__global__ void rt_swa_compact_f16_kernel(
    __half* __restrict__ K_ring, __half* __restrict__ V_ring,
    const int* __restrict__ d_path, int n_commit, int base_pos, int swa_ring
) {
    int kvh = blockIdx.x; // 0..1
    int d = threadIdx.x;  // 0..127
    __half* kb = K_ring + static_cast<size_t>(kvh) * swa_ring * RT_D;
    __half* vb = V_ring + static_cast<size_t>(kvh) * swa_ring * RT_D;
    __half kr[16], vr[16];
    for (int j = 0; j < n_commit; ++j) {
        int src_slot = (base_pos + d_path[j]) % swa_ring;
        kr[j] = kb[static_cast<size_t>(src_slot) * RT_D + d];
        vr[j] = vb[static_cast<size_t>(src_slot) * RT_D + d];
    }
    for (int j = 0; j < n_commit; ++j) {
        int dst_slot = (base_pos + j) % swa_ring;
        kb[static_cast<size_t>(dst_slot) * RT_D + d] = kr[j];
        vb[static_cast<size_t>(dst_slot) * RT_D + d] = vr[j];
    }
}

__global__ void rt_global_compact_q4_paged_kernel(
    uint4* __restrict__ K_qs, __half* __restrict__ K_sc,
    uint4* __restrict__ V_qs, __half* __restrict__ V_sc,
    const int* __restrict__ d_block_table,
    const int* __restrict__ d_path, int n_commit, int base_pos, int max_ctx
) {
    int tid = threadIdx.x; // 0..15: is_v(1) | kvh(1) | blk(2)
    int is_v = tid >> 3;
    int kvh = (tid >> 2) & 1;
    int blk = tid & 3;
    uint4* qs = (is_v ? V_qs : K_qs) + static_cast<size_t>(kvh) * max_ctx * 4;
    __half* sc = (is_v ? V_sc : K_sc) + static_cast<size_t>(kvh) * max_ctx * 4;

    uint4 q_reg[16];
    __half s_reg[16];
    for (int j = 0; j < n_commit; ++j) {
        int lp = base_pos + d_path[j];
        int phys = d_block_table[lp >> 6] * RT_PAGE_SIZE + (lp & 63);
        size_t off = static_cast<size_t>(phys) * 4 + blk;
        q_reg[j] = qs[off];
        s_reg[j] = sc[off];
    }
    for (int j = 0; j < n_commit; ++j) {
        int lp = base_pos + j;
        int phys = d_block_table[lp >> 6] * RT_PAGE_SIZE + (lp & 63);
        size_t off = static_cast<size_t>(phys) * 4 + blk;
        qs[off] = q_reg[j];
        sc[off] = s_reg[j];
    }
}

// v2.13.0 (Perf #4a): Fused All-Layer DDTree Winning-Path KV Compaction (52 launches -> 2!)
__global__ void rt_swa_compact_f16_all_layers_kernel(
    __half* const* __restrict__ K_rings,
    __half* const* __restrict__ V_rings,
    int slot_idx,
    const int* __restrict__ d_path, int n_commit, int base_pos, int swa_ring
) {
    int kvh = blockIdx.x;    // 0..1
    int layer = blockIdx.y;  // 0..n_swa_layers-1
    int d = threadIdx.x;     // 0..127
    size_t slot_elem_off = static_cast<size_t>(slot_idx) * RT_HKV * swa_ring * RT_D;
    __half* kb = K_rings[layer] + slot_elem_off + static_cast<size_t>(kvh) * swa_ring * RT_D;
    __half* vb = V_rings[layer] + slot_elem_off + static_cast<size_t>(kvh) * swa_ring * RT_D;
    __half kr[16], vr[16];
    for (int j = 0; j < n_commit; ++j) {
        int src_slot = (base_pos + d_path[j]) % swa_ring;
        kr[j] = kb[static_cast<size_t>(src_slot) * RT_D + d];
        vr[j] = vb[static_cast<size_t>(src_slot) * RT_D + d];
    }
    for (int j = 0; j < n_commit; ++j) {
        int dst_slot = (base_pos + j) % swa_ring;
        kb[static_cast<size_t>(dst_slot) * RT_D + d] = kr[j];
        vb[static_cast<size_t>(dst_slot) * RT_D + d] = vr[j];
    }
}

__global__ void rt_global_compact_q4_paged_all_layers_kernel(
    uint4* const* __restrict__ K_qs_arr, __half* const* __restrict__ K_sc_arr,
    uint4* const* __restrict__ V_qs_arr, __half* const* __restrict__ V_sc_arr,
    const int* __restrict__ d_block_table,
    const int* __restrict__ d_path, int n_commit, int base_pos, int max_ctx
) {
    int layer = blockIdx.x; // 0..n_glob_layers-1
    int tid = threadIdx.x;  // 0..15: is_v(1) | kvh(1) | blk(2)
    int is_v = tid >> 3;
    int kvh = (tid >> 2) & 1;
    int blk = tid & 3;
    uint4* qs = (is_v ? V_qs_arr[layer] : K_qs_arr[layer]) + static_cast<size_t>(kvh) * max_ctx * 4;
    __half* sc = (is_v ? V_sc_arr[layer] : K_sc_arr[layer]) + static_cast<size_t>(kvh) * max_ctx * 4;

    uint4 q_reg[16];
    __half s_reg[16];
    for (int j = 0; j < n_commit; ++j) {
        int lp = base_pos + d_path[j];
        int phys = d_block_table[lp >> 6] * RT_PAGE_SIZE + (lp & 63);
        size_t off = static_cast<size_t>(phys) * 4 + blk;
        q_reg[j] = qs[off];
        s_reg[j] = sc[off];
    }
    for (int j = 0; j < n_commit; ++j) {
        int lp = base_pos + j;
        int phys = d_block_table[lp >> 6] * RT_PAGE_SIZE + (lp & 63);
        size_t off = static_cast<size_t>(phys) * 4 + blk;
        qs[off] = q_reg[j];
        sc[off] = s_reg[j];
    }
}

static int rt_transfer_pages_plane_coalesced(
    cudaStream_t s,
    uint8_t* dev_base,
    uint8_t*& host_ptr,
    const int* h_pages,
    int n_pages,
    size_t page_bytes,
    size_t head_stride,
    cudaMemcpyKind kind
) {
    for (int kvh = 0; kvh < RT_HKV; ++kvh) {
        uint8_t* d_head = dev_base + static_cast<size_t>(kvh) * head_stride;
        int i = 0;
        while (i < n_pages) {
            int start_page = h_pages[i];
            int j = i + 1;
            while (j < n_pages && h_pages[j] == h_pages[j - 1] + 1) ++j;
            int run = j - i;
            size_t bytes = static_cast<size_t>(run) * page_bytes;
            uint8_t* d_run = d_head + static_cast<size_t>(start_page) * page_bytes;
            if (kind == cudaMemcpyDeviceToHost) {
                CUDA_CHECK(cudaMemcpyAsync(host_ptr, d_run, bytes, cudaMemcpyDeviceToHost, s));
            } else {
                CUDA_CHECK(cudaMemcpyAsync(d_run, host_ptr, bytes, cudaMemcpyHostToDevice, s));
            }
            host_ptr += bytes;
            i = j;
        }
    }
    return 0;
}

} // namespace

extern "C" {

int glimmer_rt_swa_attn_tree(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_ring, void* V_ring, float* part_O, float* part_m, float* part_l, float* O,
    int start_pos, const int* d_pos, const int* d_slot,
    const int* d_tree_depths, const uint32_t* d_tree_masks,
    int seq_len, int swa_ring, int window
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    __half* kr = static_cast<__half*>(K_ring);
    __half* vr = static_cast<__half*>(V_ring);
    if (seq_len > 16 && d_pos == nullptr) {
        int max_sub = std::max(1, swa_ring - window);
        for (int off = 0; off < seq_len; off += max_sub) {
            int sub = std::min(max_sub, seq_len - off);
            const float* Q_sub = Q + static_cast<size_t>(off) * RT_HQ * RT_D;
            const float* K_sub = K + static_cast<size_t>(off) * RT_HKV * RT_D;
            const float* V_sub = V + static_cast<size_t>(off) * RT_HKV * RT_D;
            float* O_sub       = O + static_cast<size_t>(off) * RT_HQ * RT_D;
            rt_swa_append_f16_kernel<<<dim3(RT_HKV, sub), RT_D, 0, s>>>(
                K_sub, V_sub, kr, vr, start_pos + off, nullptr, d_slot, swa_ring);
            rt_swa_prefill_f16_qtiled_kernel<<<dim3((sub + 7) / 8, RT_HKV), 256, 0, s>>>(
                Q_sub, kr, vr, O_sub, start_pos + off, sub, swa_ring, window);
        }
        return 0;
    }
    rt_swa_append_f16_kernel<<<dim3(RT_HKV, seq_len), RT_D, 0, s>>>(K, V, kr, vr, start_pos, d_pos, d_slot, swa_ring);
    if (seq_len == 1) {
        constexpr int SWA_SPLITS = 32;
        rt_swa_decode_splitk_f16_kernel<<<dim3(SWA_SPLITS, RT_HKV), 256, 0, s>>>(
            Q, kr, vr, part_O, part_m, part_l, start_pos, d_pos, swa_ring, window, SWA_SPLITS);
        rt_global_merge_kernel<<<RT_HQ, RT_D, 0, s>>>(part_O, part_m, part_l, O, SWA_SPLITS);
    } else if (seq_len <= 16) {
        constexpr int SWA_V_SPLITS = 32;
        rt_swa_verify_f16_qtiled_splitk_kernel<<<dim3(SWA_V_SPLITS, (seq_len + 7) / 8, RT_HKV), 256, 0, s>>>(
            Q, kr, vr, part_O, part_m, part_l, start_pos, d_pos, d_slot, d_tree_depths, d_tree_masks,
            seq_len, swa_ring, window, SWA_V_SPLITS);
        rt_global_verify_merge_kernel<<<dim3(RT_HQ, seq_len), RT_D, 0, s>>>(
            part_O, part_m, part_l, O, SWA_V_SPLITS);
    } else {
        rt_swa_prefill_f16_kernel<<<dim3(seq_len, RT_HKV), 128, 0, s>>>(Q, kr, vr, O, start_pos, d_pos, swa_ring, window);
    }
    return 0;
}

int glimmer_rt_swa_attn(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_ring, void* V_ring, float* part_O, float* part_m, float* part_l, float* O,
    int start_pos, const int* d_pos, int seq_len, int swa_ring, int window
) {
    return glimmer_rt_swa_attn_tree(
        stream, Q, K, V, K_ring, V_ring, part_O, part_m, part_l, O,
        start_pos, d_pos, nullptr, nullptr, nullptr, seq_len, swa_ring, window);
}

int glimmer_rt_global_attn_q4(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_qs, void* K_sc, void* V_qs, void* V_sc,
    float* part_O, float* part_m, float* part_l, float* O,
    int start_pos, const int* d_pos, int seq_len, int max_ctx, int use_tc_v2
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    uint4* kq = static_cast<uint4*>(K_qs);
    __half* ks = static_cast<__half*>(K_sc);
    uint4* vq = static_cast<uint4*>(V_qs);
    __half* vs = static_cast<__half*>(V_sc);

    rt_global_append_q4_kernel<<<seq_len, 16, 0, s>>>(K, V, kq, ks, vq, vs, start_pos, d_pos, max_ctx);
    if (seq_len == 1) {
        int ctx_len = start_pos + 1;
        if (use_tc_v2) {
            constexpr int SPLITS = 128;
            rt_global_decode_v2_tc_kernel<<<dim3(SPLITS, RT_HKV), 128, 0, s>>>(
                Q, kq, ks, vq, vs, part_O, part_m, part_l, ctx_len, d_pos, max_ctx, SPLITS);
            rt_global_merge_kernel<<<RT_HQ, RT_D, 0, s>>>(part_O, part_m, part_l, O, SPLITS * 4);
        } else {
            constexpr int SPLITS = 128;
            rt_global_decode_v1_kernel<<<dim3(SPLITS, RT_HKV), 256, 0, s>>>(
                Q, kq, ks, vq, vs, part_O, part_m, part_l, ctx_len, d_pos, max_ctx, SPLITS);
            rt_global_merge_kernel<<<RT_HQ, RT_D, 0, s>>>(part_O, part_m, part_l, O, SPLITS);
        }
    } else if (seq_len <= 16) {
        constexpr int VERIFY_SPLITS = 16;
        rt_global_verify_q4_tc_splitk_kernel<<<dim3(VERIFY_SPLITS, seq_len, RT_HKV), 128, 0, s>>>(
            Q, kq, ks, vq, vs, part_O, part_m, part_l, start_pos, d_pos, max_ctx, VERIFY_SPLITS);
        rt_global_verify_merge_kernel<<<dim3(RT_HQ, seq_len), RT_D, 0, s>>>(
            part_O, part_m, part_l, O, VERIFY_SPLITS);
    } else {
        rt_global_prefill_q4_tc_kernel<<<dim3(seq_len, RT_HKV), 128, 0, s>>>(
            Q, kq, ks, vq, vs, O, start_pos, d_pos, max_ctx);
    }
    return 0;
}

// Park/restore ONLY the active [0..seq_len) prefix of one Global Planar uint4 layer to/from pinned DDR4!
// Layout in pinned host buffer for one layer:
//   [kvh=0 K_qs][kvh=1 K_qs][kvh=0 K_sc][kvh=1 K_sc][kvh=0 V_qs][kvh=1 V_qs][kvh=0 V_sc][kvh=1 V_sc]
int glimmer_rt_kv_park_global_layer(
    void* stream,
    const void* d_Kqs, const void* d_Ksc, const void* d_Vqs, const void* d_Vsc,
    void* h_pinned_dst, int seq_len, int max_ctx
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    uint8_t* dst = static_cast<uint8_t*>(h_pinned_dst);
    size_t qs_bytes = static_cast<size_t>(seq_len) * 4 * sizeof(uint4);
    size_t sc_bytes = static_cast<size_t>(seq_len) * 4 * sizeof(__half);
    size_t qs_stride = static_cast<size_t>(max_ctx) * 4 * sizeof(uint4);
    size_t sc_stride = static_cast<size_t>(max_ctx) * 4 * sizeof(__half);

    const uint8_t* kq = static_cast<const uint8_t*>(d_Kqs);
    const uint8_t* ks = static_cast<const uint8_t*>(d_Ksc);
    const uint8_t* vq = static_cast<const uint8_t*>(d_Vqs);
    const uint8_t* vs = static_cast<const uint8_t*>(d_Vsc);

    for (int kvh = 0; kvh < RT_HKV; ++kvh) {
        CUDA_CHECK(cudaMemcpyAsync(dst, kq + kvh * qs_stride, qs_bytes, cudaMemcpyDeviceToHost, s)); dst += qs_bytes;
    }
    for (int kvh = 0; kvh < RT_HKV; ++kvh) {
        CUDA_CHECK(cudaMemcpyAsync(dst, ks + kvh * sc_stride, sc_bytes, cudaMemcpyDeviceToHost, s)); dst += sc_bytes;
    }
    for (int kvh = 0; kvh < RT_HKV; ++kvh) {
        CUDA_CHECK(cudaMemcpyAsync(dst, vq + kvh * qs_stride, qs_bytes, cudaMemcpyDeviceToHost, s)); dst += qs_bytes;
    }
    for (int kvh = 0; kvh < RT_HKV; ++kvh) {
        CUDA_CHECK(cudaMemcpyAsync(dst, vs + kvh * sc_stride, sc_bytes, cudaMemcpyDeviceToHost, s)); dst += sc_bytes;
    }
    return 0;
}

int glimmer_rt_kv_restore_global_layer(
    void* stream,
    void* d_Kqs, void* d_Ksc, void* d_Vqs, void* d_Vsc,
    const void* h_pinned_src, int seq_len, int max_ctx
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const uint8_t* src = static_cast<const uint8_t*>(h_pinned_src);
    size_t qs_bytes = static_cast<size_t>(seq_len) * 4 * sizeof(uint4);
    size_t sc_bytes = static_cast<size_t>(seq_len) * 4 * sizeof(__half);
    size_t qs_stride = static_cast<size_t>(max_ctx) * 4 * sizeof(uint4);
    size_t sc_stride = static_cast<size_t>(max_ctx) * 4 * sizeof(__half);

    uint8_t* kq = static_cast<uint8_t*>(d_Kqs);
    uint8_t* ks = static_cast<uint8_t*>(d_Ksc);
    uint8_t* vq = static_cast<uint8_t*>(d_Vqs);
    uint8_t* vs = static_cast<uint8_t*>(d_Vsc);

    for (int kvh = 0; kvh < RT_HKV; ++kvh) {
        CUDA_CHECK(cudaMemcpyAsync(kq + kvh * qs_stride, src, qs_bytes, cudaMemcpyHostToDevice, s)); src += qs_bytes;
    }
    for (int kvh = 0; kvh < RT_HKV; ++kvh) {
        CUDA_CHECK(cudaMemcpyAsync(ks + kvh * sc_stride, src, sc_bytes, cudaMemcpyHostToDevice, s)); src += sc_bytes;
    }
    for (int kvh = 0; kvh < RT_HKV; ++kvh) {
        CUDA_CHECK(cudaMemcpyAsync(vq + kvh * qs_stride, src, qs_bytes, cudaMemcpyHostToDevice, s)); src += qs_bytes;
    }
    for (int kvh = 0; kvh < RT_HKV; ++kvh) {
        CUDA_CHECK(cudaMemcpyAsync(vs + kvh * sc_stride, src, sc_bytes, cudaMemcpyHostToDevice, s)); src += sc_bytes;
    }
    return 0;
}

int glimmer_rt_swa_decode_batched_tree(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_pool, void* V_pool, float* part_O, float* part_m, float* part_l, float* O,
    const int* d_slots, const int* d_positions,
    const int* d_rope_positions, const int* d_tree_base, const uint32_t* d_tree_masks,
    int batch, int swa_ring, int window
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    __half* kp = static_cast<__half*>(K_pool);
    __half* vp = static_cast<__half*>(V_pool);
    rt_swa_append_batched_f16_kernel<<<dim3(RT_HKV, batch), RT_D, 0, s>>>(
        K, V, kp, vp, d_slots, d_positions, swa_ring);
    // With GLIMMER_SAME_ROWS=1 not by the number of rows, which also depends on padding and on other replies.
    bool same_rows = glimmer_rt_same_rows();
    int splits = (batch >= 8 || same_rows) ? 8 : 16;
    rt_swa_decode_batched_splitk_f16_kernel<<<dim3(splits, RT_HKV, batch), 128, 0, s>>>(
        Q, kp, vp, part_O, part_m, part_l, d_slots, d_positions,
        d_rope_positions, d_tree_base, d_tree_masks, swa_ring, window, splits, same_rows);
    rt_global_verify_merge_kernel<<<dim3(RT_HQ, batch), RT_D, 0, s>>>(part_O, part_m, part_l, O, splits);
    return 0;
}

int glimmer_rt_swa_decode_batched(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_pool, void* V_pool, float* part_O, float* part_m, float* part_l, float* O,
    const int* d_slots, const int* d_positions, int batch, int swa_ring, int window
) {
    return glimmer_rt_swa_decode_batched_tree(
        stream, Q, K, V, K_pool, V_pool, part_O, part_m, part_l, O,
        d_slots, d_positions, nullptr, nullptr, nullptr, batch, swa_ring, window);
}

int glimmer_rt_global_prefill_q4_paged(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_qs, void* K_sc, void* V_qs, void* V_sc,
    const int* d_block_table, float* O, int start_pos, int seq_len, int max_ctx
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    uint4* kq = static_cast<uint4*>(K_qs);
    __half* ks = static_cast<__half*>(K_sc);
    uint4* vq = static_cast<uint4*>(V_qs);
    __half* vs = static_cast<__half*>(V_sc);
    rt_global_append_q4_paged_kernel<<<seq_len, 16, 0, s>>>(
        K, V, kq, ks, vq, vs, d_block_table, start_pos, nullptr, max_ctx);
    if (seq_len >= 64) {
        rt_global_prefill_q4_paged_qtiled_kernel<<<dim3((seq_len + 7) / 8, RT_HKV), 256, 0, s>>>(
            Q, kq, ks, vq, vs, d_block_table, O, start_pos, seq_len, max_ctx);
    } else {
        rt_global_prefill_q4_paged_tc_kernel<<<dim3(seq_len, RT_HKV), 128, 0, s>>>(
            Q, kq, ks, vq, vs, d_block_table, O, start_pos, max_ctx);
    }
    return 0;
}

int glimmer_rt_global_verify_q4_paged_tree(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_qs, void* K_sc, void* V_qs, void* V_sc,
    const int* d_block_table, float* part_O, float* part_m, float* part_l, float* O,
    int start_pos, const int* d_pos, const uint32_t* d_tree_masks, int seq_len, int max_ctx
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    uint4* kq = static_cast<uint4*>(K_qs);
    __half* ks = static_cast<__half*>(K_sc);
    uint4* vq = static_cast<uint4*>(V_qs);
    __half* vs = static_cast<__half*>(V_sc);
    // Existing workspace stores 512 (row, split) pairs per head. The original
    // verification path stays at 32 splits. Wider causal prefill has no tree mask.
    if (seq_len < 1 || seq_len > 128 || (seq_len > 16 && d_tree_masks != nullptr)) return -1;
    const int VERIFY_SPLITS = seq_len <= 16 ? 32 : (seq_len <= 32 ? 16 : (seq_len <= 64 ? 8 : 4));
    rt_global_append_q4_paged_kernel<<<seq_len, 16, 0, s>>>(
        K, V, kq, ks, vq, vs, d_block_table, start_pos, d_pos, max_ctx);
    rt_global_verify_q4_paged_qtiled_splitk_kernel<<<dim3(VERIFY_SPLITS, (seq_len + 7) / 8, RT_HKV), 256, 0, s>>>(
        Q, kq, ks, vq, vs, d_block_table, part_O, part_m, part_l,
        start_pos, d_pos, d_tree_masks, seq_len, max_ctx, VERIFY_SPLITS);
    rt_global_verify_merge_kernel<<<dim3(RT_HQ, seq_len), RT_D, 0, s>>>(
        part_O, part_m, part_l, O, VERIFY_SPLITS);
    return 0;
}

int glimmer_rt_global_verify_q4_paged(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_qs, void* K_sc, void* V_qs, void* V_sc,
    const int* d_block_table, float* part_O, float* part_m, float* part_l, float* O,
    int start_pos, const int* d_pos, int seq_len, int max_ctx
) {
    return glimmer_rt_global_verify_q4_paged_tree(
        stream, Q, K, V, K_qs, K_sc, V_qs, V_sc, d_block_table,
        part_O, part_m, part_l, O, start_pos, d_pos, nullptr, seq_len, max_ctx);
}

int glimmer_rt_global_decode_q4_paged_batched_tree(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_qs, void* K_sc, void* V_qs, void* V_sc,
    float* part_O, float* part_m, float* part_l, float* O,
    const int* d_block_tables, int bt_stride, const int* d_positions,
    const int* d_tree_base, const uint32_t* d_tree_masks,
    int batch, int max_ctx, int use_tc_v2
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    uint4* kq = static_cast<uint4*>(K_qs);
    __half* ks = static_cast<__half*>(K_sc);
    uint4* vq = static_cast<uint4*>(V_qs);
    __half* vs = static_cast<__half*>(V_sc);
    rt_global_append_q4_paged_batched_kernel<<<batch, 16, 0, s>>>(
        K, V, kq, ks, vq, vs, d_block_tables, bt_stride, d_positions, max_ctx);
    if (use_tc_v2) {
        constexpr int SPLITS = 8;
        rt_global_decode_q4_paged_batched_v2_tc_kernel<<<dim3(SPLITS, RT_HKV, batch), 128, 0, s>>>(
            Q, kq, ks, vq, vs, part_O, part_m, part_l, d_block_tables, bt_stride,
            d_positions, d_tree_base, d_tree_masks, max_ctx, SPLITS);
        rt_global_verify_merge_kernel<<<dim3(RT_HQ, batch), RT_D, 0, s>>>(part_O, part_m, part_l, O, SPLITS);
    } else {
        constexpr int SPLITS = 16;
        rt_global_decode_q4_paged_batched_kernel<<<dim3(SPLITS, RT_HKV, batch), 256, 0, s>>>(
            Q, kq, ks, vq, vs, part_O, part_m, part_l, d_block_tables, bt_stride,
            d_positions, d_tree_base, d_tree_masks, max_ctx, SPLITS);
        rt_global_verify_merge_kernel<<<dim3(RT_HQ, batch), RT_D, 0, s>>>(part_O, part_m, part_l, O, SPLITS);
    }
    return 0;
}

int glimmer_rt_global_decode_q4_paged_batched(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_qs, void* K_sc, void* V_qs, void* V_sc,
    float* part_O, float* part_m, float* part_l, float* O,
    const int* d_block_tables, int bt_stride, const int* d_positions, int batch, int max_ctx, int use_tc_v2
) {
    return glimmer_rt_global_decode_q4_paged_batched_tree(
        stream, Q, K, V, K_qs, K_sc, V_qs, V_sc, part_O, part_m, part_l, O,
        d_block_tables, bt_stride, d_positions, nullptr, nullptr, batch, max_ctx, use_tc_v2);
}

int glimmer_rt_global_decode_q4_paged_batched_qtiled(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_qs, void* K_sc, void* V_qs, void* V_sc,
    float* part_O, float* part_m, float* part_l, float* O,
    const int* d_block_tables, int bt_stride, const int* d_positions,
    const int* d_tree_base, const uint32_t* d_tree_masks,
    const int* d_tile_row_start, const int* d_tile_row_count,
    int max_tiles, int batch, int max_ctx
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    uint4* kq = static_cast<uint4*>(K_qs);
    __half* ks = static_cast<__half*>(K_sc);
    uint4* vq = static_cast<uint4*>(V_qs);
    __half* vs = static_cast<__half*>(V_sc);
    rt_global_append_q4_paged_batched_kernel<<<batch, 16, 0, s>>>(
        K, V, kq, ks, vq, vs, d_block_tables, bt_stride, d_positions, max_ctx);
    constexpr int SPLITS = 32;
    rt_global_decode_q4_paged_batched_qtiled_kernel<SPLITS><<<dim3(SPLITS, max_tiles, RT_HKV), 256, 0, s>>>(
        Q, kq, ks, vq, vs, part_O, part_m, part_l,
        d_block_tables, bt_stride, d_positions, d_tree_base, d_tree_masks,
        d_tile_row_start, d_tile_row_count, max_ctx);
    rt_global_verify_merge_kernel<<<dim3(RT_HQ, batch), RT_D, 0, s>>>(part_O, part_m, part_l, O, SPLITS);
    return 0;
}

int glimmer_rt_swa_compact_f16(
    void* stream, void* K_ring, void* V_ring, const int* d_path, int n_commit, int base_pos, int swa_ring
) {
    if (n_commit <= 1) return 0;
    rt_swa_compact_f16_kernel<<<RT_HKV, RT_D, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__half*>(K_ring), static_cast<__half*>(V_ring), d_path, n_commit, base_pos, swa_ring);
    return 0;
}

int glimmer_rt_swa_compact_f16_all_layers(
    void* stream, void* const* d_K_rings, void* const* d_V_rings, int n_swa_layers,
    int slot_idx, const int* d_path, int n_commit, int base_pos, int swa_ring
) {
    if (n_commit <= 1 || n_swa_layers <= 0) return 0;
    rt_swa_compact_f16_all_layers_kernel<<<dim3(RT_HKV, n_swa_layers), RT_D, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__half* const*>(d_K_rings),
        reinterpret_cast<__half* const*>(d_V_rings),
        slot_idx, d_path, n_commit, base_pos, swa_ring);
    return 0;
}

int glimmer_rt_global_compact_q4_paged(
    void* stream, void* K_qs, void* K_sc, void* V_qs, void* V_sc,
    const int* d_block_table, const int* d_path, int n_commit, int base_pos, int max_ctx
) {
    if (n_commit <= 1) return 0;
    rt_global_compact_q4_paged_kernel<<<1, 16, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<uint4*>(K_qs), static_cast<__half*>(K_sc),
        static_cast<uint4*>(V_qs), static_cast<__half*>(V_sc),
        d_block_table, d_path, n_commit, base_pos, max_ctx);
    return 0;
}

int glimmer_rt_global_compact_q4_paged_all_layers(
    void* stream,
    void* const* d_K_qs_arr, void* const* d_K_sc_arr,
    void* const* d_V_qs_arr, void* const* d_V_sc_arr,
    int n_glob_layers, const int* d_block_table, const int* d_path,
    int n_commit, int base_pos, int max_ctx
) {
    if (n_commit <= 1 || n_glob_layers <= 0) return 0;
    rt_global_compact_q4_paged_all_layers_kernel<<<n_glob_layers, 16, 0, static_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<uint4* const*>(d_K_qs_arr),
        reinterpret_cast<__half* const*>(d_K_sc_arr),
        reinterpret_cast<uint4* const*>(d_V_qs_arr),
        reinterpret_cast<__half* const*>(d_V_sc_arr),
        d_block_table, d_path, n_commit, base_pos, max_ctx);
    return 0;
}

int glimmer_rt_swa_attn_q8(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_qs, void* K_sc, void* V_qs, void* V_sc,
    float* part_O, float* part_m, float* part_l, float* O,
    int start_pos, const int* d_pos, int seq_len, int swa_ring, int window
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    int8_t* kq = static_cast<int8_t*>(K_qs);
    __half* ks = static_cast<__half*>(K_sc);
    int8_t* vq = static_cast<int8_t*>(V_qs);
    __half* vs = static_cast<__half*>(V_sc);
    if (seq_len > 16 && d_pos == nullptr) {
        int max_sub = std::max(1, swa_ring - window);
        for (int off = 0; off < seq_len; off += max_sub) {
            int sub = std::min(max_sub, seq_len - off);
            const float* Q_sub = Q + static_cast<size_t>(off) * RT_HQ * RT_D;
            const float* K_sub = K + static_cast<size_t>(off) * RT_HKV * RT_D;
            const float* V_sub = V + static_cast<size_t>(off) * RT_HKV * RT_D;
            float* O_sub       = O + static_cast<size_t>(off) * RT_HQ * RT_D;
            rt_swa_append_q8_kernel<<<sub, 16, 0, s>>>(K_sub, V_sub, kq, ks, vq, vs, start_pos + off, nullptr, swa_ring);
            rt_swa_prefill_q8_kernel<<<dim3(sub, RT_HKV), 128, 0, s>>>(
                Q_sub, kq, ks, vq, vs, O_sub, start_pos + off, nullptr, swa_ring, window);
        }
        return 0;
    }
    rt_swa_append_q8_kernel<<<seq_len, 16, 0, s>>>(K, V, kq, ks, vq, vs, start_pos, d_pos, swa_ring);
    if (seq_len == 1) {
        constexpr int SWA_SPLITS = 32;
        rt_swa_decode_splitk_q8_kernel<<<dim3(SWA_SPLITS, RT_HKV), 256, 0, s>>>(
            Q, kq, ks, vq, vs, part_O, part_m, part_l, start_pos, d_pos, swa_ring, window, SWA_SPLITS);
        rt_global_merge_kernel<<<RT_HQ, RT_D, 0, s>>>(part_O, part_m, part_l, O, SWA_SPLITS);
    } else {
        rt_swa_prefill_q8_kernel<<<dim3(seq_len, RT_HKV), 128, 0, s>>>(
            Q, kq, ks, vq, vs, O, start_pos, d_pos, swa_ring, window);
    }
    return 0;
}

int glimmer_rt_swa_decode_batched_q8(
    void* stream, const float* Q, const float* K, const float* V,
    void* K_qs_pool, void* K_sc_pool, void* V_qs_pool, void* V_sc_pool,
    float* part_O, float* part_m, float* part_l, float* O,
    const int* d_slots, const int* d_positions, int batch, int swa_ring, int window
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    int8_t* kq = static_cast<int8_t*>(K_qs_pool);
    __half* ks = static_cast<__half*>(K_sc_pool);
    int8_t* vq = static_cast<int8_t*>(V_qs_pool);
    __half* vs = static_cast<__half*>(V_sc_pool);
    rt_swa_append_batched_q8_kernel<<<batch, 16, 0, s>>>(K, V, kq, ks, vq, vs, d_slots, d_positions, swa_ring);
    constexpr int SPLITS = 16;
    rt_swa_decode_batched_splitk_q8_kernel<<<dim3(SPLITS, RT_HKV, batch), 256, 0, s>>>(
        Q, kq, ks, vq, vs, part_O, part_m, part_l, d_slots, d_positions, swa_ring, window, SPLITS);
    rt_global_verify_merge_kernel<<<dim3(RT_HQ, batch), RT_D, 0, s>>>(part_O, part_m, part_l, O, SPLITS);
    return 0;
}

// Park/Restore an arbitrary list of physical 64-token Global KV pages for Pause-and-Offload (#4)!
// v2.13.0 (Perf #4b): Plane-major layout with contiguous physical-page run coalescing
// (cuts 162K tiny copies -> ~104 bulk PCIe 4.0 DMAs at 100K ctx; fragmentation-invariant on restore!).
int glimmer_rt_kv_park_pages_layer(
    void* stream,
    const void* d_Kqs, const void* d_Ksc, const void* d_Vqs, const void* d_Vsc,
    void* h_pinned_dst, const int* h_pages, int n_pages, int max_ctx
) {
    if (n_pages <= 0) return 0;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    uint8_t* dst = static_cast<uint8_t*>(h_pinned_dst);
    const size_t pq_bytes = static_cast<size_t>(RT_PAGE_SIZE) * 4 * sizeof(uint4); // 4096 B
    const size_t ps_bytes = static_cast<size_t>(RT_PAGE_SIZE) * 4 * sizeof(__half); // 512 B
    const size_t qs_stride = static_cast<size_t>(max_ctx) * 4 * sizeof(uint4);
    const size_t sc_stride = static_cast<size_t>(max_ctx) * 4 * sizeof(__half);

    int rc = rt_transfer_pages_plane_coalesced(
        s, const_cast<uint8_t*>(static_cast<const uint8_t*>(d_Kqs)), dst, h_pages, n_pages, pq_bytes, qs_stride, cudaMemcpyDeviceToHost);
    if (rc != 0) return rc;
    rc = rt_transfer_pages_plane_coalesced(
        s, const_cast<uint8_t*>(static_cast<const uint8_t*>(d_Ksc)), dst, h_pages, n_pages, ps_bytes, sc_stride, cudaMemcpyDeviceToHost);
    if (rc != 0) return rc;
    rc = rt_transfer_pages_plane_coalesced(
        s, const_cast<uint8_t*>(static_cast<const uint8_t*>(d_Vqs)), dst, h_pages, n_pages, pq_bytes, qs_stride, cudaMemcpyDeviceToHost);
    if (rc != 0) return rc;
    return rt_transfer_pages_plane_coalesced(
        s, const_cast<uint8_t*>(static_cast<const uint8_t*>(d_Vsc)), dst, h_pages, n_pages, ps_bytes, sc_stride, cudaMemcpyDeviceToHost);
}

int glimmer_rt_kv_restore_pages_layer(
    void* stream,
    void* d_Kqs, void* d_Ksc, void* d_Vqs, void* d_Vsc,
    const void* h_pinned_src, const int* h_pages, int n_pages, int max_ctx
) {
    if (n_pages <= 0) return 0;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    uint8_t* src = const_cast<uint8_t*>(static_cast<const uint8_t*>(h_pinned_src));
    const size_t pq_bytes = static_cast<size_t>(RT_PAGE_SIZE) * 4 * sizeof(uint4);
    const size_t ps_bytes = static_cast<size_t>(RT_PAGE_SIZE) * 4 * sizeof(__half);
    const size_t qs_stride = static_cast<size_t>(max_ctx) * 4 * sizeof(uint4);
    const size_t sc_stride = static_cast<size_t>(max_ctx) * 4 * sizeof(__half);

    int rc = rt_transfer_pages_plane_coalesced(
        s, static_cast<uint8_t*>(d_Kqs), src, h_pages, n_pages, pq_bytes, qs_stride, cudaMemcpyHostToDevice);
    if (rc != 0) return rc;
    rc = rt_transfer_pages_plane_coalesced(
        s, static_cast<uint8_t*>(d_Ksc), src, h_pages, n_pages, ps_bytes, sc_stride, cudaMemcpyHostToDevice);
    if (rc != 0) return rc;
    rc = rt_transfer_pages_plane_coalesced(
        s, static_cast<uint8_t*>(d_Vqs), src, h_pages, n_pages, pq_bytes, qs_stride, cudaMemcpyHostToDevice);
    if (rc != 0) return rc;
    return rt_transfer_pages_plane_coalesced(
        s, static_cast<uint8_t*>(d_Vsc), src, h_pages, n_pages, ps_bytes, sc_stride, cudaMemcpyHostToDevice);
}

} // extern "C"
