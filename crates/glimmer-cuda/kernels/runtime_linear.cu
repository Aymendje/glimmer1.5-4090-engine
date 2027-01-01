#include <atomic>
#include <cstring>
#include "common.cuh"

// -----------------------------------------------------------------------------
// Production sm_89 Linear Backends for glimmer-runtime:
//   1. EXL3 mul1 (cb=2, k2 in {6,7,8,10}):
//      - M == 1:  Branchless 3-word coalesced uint4 GEMV + dynamic Split-K
//      - M <= 16: Branchless 3-word coalesced TC m16n8k16 + dynamic Split-K
//      - M > 16:  Either Two-Pass EXL3->INT8 cuBLAS (660 TOPS, ~3,900 tok/s!)
//                 OR Exact Two-Pass EXL3->FP16 cuBLAS (for attention / exact parity)
//   2. GGML Q6_K (for output.weight [6656, 202048] + 2 FFN tensors):
//      - M == 1:  Fast warp-per-row Q6_K GEMV (~1.5 ms for 202,048 vocab!)
//      - M > 1:   Dequant Q6_K -> FP16 + cuBLAS FP16
//   3. Dense FP16 (for the 42 tiny non-EXL3 weights dequanted at load time):
//      - M == 1:  Coalesced uint4 FP16 GEMV
//      - M > 1:   cuBLAS FP16
//
// ZERO allocations inside any forward call! 100% CUDA Graph capturable!
// -----------------------------------------------------------------------------

extern "C" int glimmer_rt_same_rows();

namespace {

__device__ __forceinline__ void rt_had128_warp(float v[4]) {
    float a0 = v[0] + v[1], b0 = v[0] - v[1];
    float a1 = v[2] + v[3], b1 = v[2] - v[3];
    v[0] = a0 + a1; v[2] = a0 - a1;
    v[1] = b0 + b1; v[3] = b0 - b1;
    int lane = threadIdx.x & 31;
    #pragma unroll
    for (int xor_mask = 1; xor_mask <= 16; xor_mask <<= 1) {
        bool hi = (lane & xor_mask) != 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float peer = __shfl_xor_sync(0xffffffffu, v[j], xor_mask);
            v[j] = hi ? (peer - v[j]) : (v[j] + peer);
        }
    }
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] *= inv_sqrt128;
}

__device__ __forceinline__ __half rt_decode_mul1_h(uint32_t code16) {
    uint32_t w = code16 * 0x83DCD12Du;
    uint32_t hbits = __dp4a(w, 0x01010101u, 0x6400u);
    return __hfma(__ushort_as_half(static_cast<uint16_t>(hbits)),
                  __ushort_as_half(0x1EEEu),
                  __ushort_as_half(0xC931u));
}

// The same weight divided by 128, for sums in FP16. The norm of 32 weights is at most 0.153 then, and that of 32
// FP16 inputs at most 370,600, so a sum of 32 products can't overflow (56,600 of 65,504).
constexpr float RT_SUM_SCALE = 128.0f;
__device__ __forceinline__ __half rt_decode_mul1_small_h(uint32_t code16) {
    uint32_t w = code16 * 0x83DCD12Du;
    uint32_t hbits = __dp4a(w, 0x01010101u, 0x6400u);
    return __hfma(__ushort_as_half(static_cast<uint16_t>(hbits)),
                  __ushort_as_half(0x0377u),
                  __ushort_as_half(0xAD31u));
}

struct RtRingInfo {
    int w0, w1, w2;
    uint32_t sh0;
};

template <int K2>
__device__ __forceinline__ RtRingInfo rt_make_ring(int lane) {
    constexpr int WORDS = K2 * 4;
    constexpr int BITS = WORDS * 32;
    int pos0 = lane * 8;
    int end0 = ((K2 & 1) == 0) ? ((pos0 + 1) * (K2 >> 1))
                               : ((pos0 + 1) * (K2 >> 1) + ((pos0 + 1) >> 1));
    int b0 = end0 - 16;
    if (b0 < 0) b0 += BITS;
    int w0 = b0 >> 5;
    int w1 = (w0 + 1 >= WORDS) ? (w0 + 1 - WORDS) : (w0 + 1);
    int w2 = (w0 + 2 >= WORDS) ? (w0 + 2 - WORDS) : (w0 + 2);
    return RtRingInfo{w0, w1, w2, static_cast<uint32_t>(b0 & 31)};
}

template <int K2, int J>
__device__ __forceinline__ uint32_t rt_extract_64(uint32_t hi, uint32_t lo) {
    constexpr int D = ((K2 & 1) == 0) ? (J * (K2 >> 1))
                                      : (J * (K2 >> 1) + ((J + 1) >> 1));
    if constexpr (D + 16 <= 32) {
        return (hi >> (16 - D)) & 0xFFFFu;
    } else if constexpr (D < 32) {
        return __funnelshift_l(lo, hi, static_cast<uint32_t>(D)) >> 16;
    } else {
        return (lo >> (48 - D)) & 0xFFFFu;
    }
}

template <int K2, bool SMALL = false>
__device__ __forceinline__ void rt_decode_8(
    const uint32_t* __restrict__ tile, const RtRingInfo& ri, __half out[8]
) {
    uint32_t r0 = tile[ri.w0], r1 = tile[ri.w1], r2 = tile[ri.w2];
    uint32_t hi = __funnelshift_l(r1, r0, ri.sh0);
    uint32_t lo = __funnelshift_l(r2, r1, ri.sh0);
    auto decode = [](uint32_t code) { return SMALL ? rt_decode_mul1_small_h(code) : rt_decode_mul1_h(code); };
    out[0] = decode(rt_extract_64<K2, 0>(hi, lo));
    out[1] = decode(rt_extract_64<K2, 1>(hi, lo));
    out[2] = decode(rt_extract_64<K2, 2>(hi, lo));
    out[3] = decode(rt_extract_64<K2, 3>(hi, lo));
    out[4] = decode(rt_extract_64<K2, 4>(hi, lo));
    out[5] = decode(rt_extract_64<K2, 5>(hi, lo));
    out[6] = decode(rt_extract_64<K2, 6>(hi, lo));
    out[7] = decode(rt_extract_64<K2, 7>(hi, lo));
}

// 4-warp (128-thread) pre-rotation: 4 x 128-blocks per CTA -> 4x higher SM warp scheduling!
__global__ void rt_exl3_prerot_kernel(
    const float* __restrict__ X, const __half* __restrict__ suh, __half* __restrict__ Xr, int M, int K
) {
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 4 + wid;
    int base = blk * 128 + lane * 4;
    if (base >= K) return;
    float4 x4 = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K + base);
    uint2 s2 = __ldg(reinterpret_cast<const uint2*>(suh + base));
    const __half2* sh = reinterpret_cast<const __half2*>(&s2);
    float2 s0 = __half22float2(sh[0]), s1 = __half22float2(sh[1]);
    float v[4] = { x4.x * s0.x, x4.y * s0.y, x4.z * s1.x, x4.w * s1.y };
    rt_had128_warp(v);
    __half2 h0 = __floats2half2_rn(v[0], v[1]);
    __half2 h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(Xr + static_cast<size_t>(m) * K + base) =
        make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
}

// 4-warp (128-thread) fused attn_out * sigmoid(gate) + next EXL3 Hadamard-128 pre-rotation (for multi-stream fork-join!)
__global__ void rt_sigmoid_mul_prerot_kernel(
    const float* __restrict__ attn_out, const float* __restrict__ gate,
    const __half* __restrict__ next_suh, __half* __restrict__ next_xr, int M, int N
) {
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 4 + wid;
    int base = blk * 128 + lane * 4;
    if (base >= N) return;
    size_t row_off = static_cast<size_t>(m) * N + base;
    float4 a = *reinterpret_cast<const float4*>(attn_out + row_off);
    float4 g = *reinterpret_cast<const float4*>(gate + row_off);
    uint2 ns2 = __ldg(reinterpret_cast<const uint2*>(next_suh + base));
    const __half2* nsh = reinterpret_cast<const __half2*>(&ns2);
    float2 ns0 = __half22float2(nsh[0]), ns1 = __half22float2(nsh[1]);
    float v[4] = {
        (a.x / (1.0f + __expf(-g.x))) * ns0.x,
        (a.y / (1.0f + __expf(-g.y))) * ns0.y,
        (a.z / (1.0f + __expf(-g.z))) * ns1.x,
        (a.w / (1.0f + __expf(-g.w))) * ns1.y
    };
    rt_had128_warp(v);
    __half2 h0 = __floats2half2_rn(v[0], v[1]);
    __half2 h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(next_xr + row_off) =
        make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
}

// 4-warp (128-thread) fused silu(gate) * up + next EXL3 Hadamard-128 pre-rotation (for multi-stream FFN fork-join!)
__global__ void rt_swiglu_prerot_kernel(
    const float* __restrict__ gate, const float* __restrict__ up,
    const __half* __restrict__ next_suh, __half* __restrict__ next_xr, int M, int N
) {
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 4 + wid;
    int base = blk * 128 + lane * 4;
    if (base >= N) return;
    size_t row_off = static_cast<size_t>(m) * N + base;
    float4 g = *reinterpret_cast<const float4*>(gate + row_off);
    float4 u = *reinterpret_cast<const float4*>(up + row_off);
    uint2 ns2 = __ldg(reinterpret_cast<const uint2*>(next_suh + base));
    const __half2* nsh = reinterpret_cast<const __half2*>(&ns2);
    float2 ns0 = __half22float2(nsh[0]), ns1 = __half22float2(nsh[1]);
    float v[4] = {
        ((g.x / (1.0f + __expf(-g.x))) * u.x) * ns0.x,
        ((g.y / (1.0f + __expf(-g.y))) * u.y) * ns0.y,
        ((g.z / (1.0f + __expf(-g.z))) * u.z) * ns1.x,
        ((g.w / (1.0f + __expf(-g.w))) * u.w) * ns1.y
    };
    rt_had128_warp(v);
    __half2 h0 = __floats2half2_rn(v[0], v[1]);
    __half2 h1 = __floats2half2_rn(v[2], v[3]);
    *reinterpret_cast<uint2*>(next_xr + row_off) =
        make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
}

__device__ __forceinline__ float4 rt_apply_epilogue4(
    float4 val, const float* aux, size_t off, int epilogue_mode
) {
    if (epilogue_mode == 1) {
        // Fused attn_gate: aux * sigmoid(val)
        float4 a = *reinterpret_cast<const float4*>(aux + off);
        return make_float4(
            a.x / (1.0f + __expf(-val.x)),
            a.y / (1.0f + __expf(-val.y)),
            a.z / (1.0f + __expf(-val.z)),
            a.w / (1.0f + __expf(-val.w))
        );
    } else if (epilogue_mode == 2) {
        // Fused ffn_up SwiGLU: silu(aux) * val
        float4 g = *reinterpret_cast<const float4*>(aux + off);
        return make_float4(
            (g.x / (1.0f + __expf(-g.x))) * val.x,
            (g.y / (1.0f + __expf(-g.y))) * val.y,
            (g.z / (1.0f + __expf(-g.z))) * val.z,
            (g.w / (1.0f + __expf(-g.w))) * val.w
        );
    }
    return val;
}

__device__ __forceinline__ void rt_store_epilogue_or_prerot4(
    float4 out, const float* aux, float* Y,
    const __half* next_suh, __half* next_xr,
    size_t row_off, int base, int epilogue_mode
) {
    if (epilogue_mode == 3 || epilogue_mode == 4) {
        // Fused epilogue (3=attn_gate sigmoid_mul, 4=ffn_up SwiGLU) + NEXT layer's EXL3 Hadamard-128 pre-rotation!
        // Writes FP16 straight into next_xr (eliminates FP32 Y write+read + 104 prerot launches/step, bit-exact!).
        out = rt_apply_epilogue4(out, aux, row_off, epilogue_mode - 2);
        uint2 ns2 = __ldg(reinterpret_cast<const uint2*>(next_suh + base));
        const __half2* nsh = reinterpret_cast<const __half2*>(&ns2);
        float2 ns0 = __half22float2(nsh[0]), ns1 = __half22float2(nsh[1]);
        float nv[4] = { out.x * ns0.x, out.y * ns0.y, out.z * ns1.x, out.w * ns1.y };
        rt_had128_warp(nv);
        __half2 h0 = __floats2half2_rn(nv[0], nv[1]);
        __half2 h1 = __floats2half2_rn(nv[2], nv[3]);
        *reinterpret_cast<uint2*>(next_xr + row_off) =
            make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
    } else {
        out = rt_apply_epilogue4(out, aux, row_off, epilogue_mode);
        *reinterpret_cast<float4*>(Y + row_off) = out;
    }
}

// 4-warp (128-thread) deterministic Split-K reduction + Hadamard-128 post-rotation + svh + optional epilogue [+ next prerot]!
// Eliminates cudaMemsetAsync + global atomicAdd contention + separate SwiGLU/sigmoid_mul/prerot launches!
__global__ void rt_exl3_postrot_reduce_kernel(
    const float* __restrict__ Z, const __half* __restrict__ svh,
    const float* aux, float* Y,
    const __half* __restrict__ next_suh, __half* __restrict__ next_xr,
    int M, int N, int k_splits, int epilogue_mode
) {
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 4 + wid;
    int base = blk * 128 + lane * 4;
    if (base >= N) return;

    size_t slice_stride = static_cast<size_t>(M) * N;
    size_t row_off = static_cast<size_t>(m) * N + base;
    float4 sum = *reinterpret_cast<const float4*>(Z + row_off);
    for (int ks = 1; ks < k_splits; ++ks) {
        float4 p = *reinterpret_cast<const float4*>(Z + static_cast<size_t>(ks) * slice_stride + row_off);
        sum.x += p.x; sum.y += p.y; sum.z += p.z; sum.w += p.w;
    }
    float v[4] = { sum.x, sum.y, sum.z, sum.w };
    rt_had128_warp(v);
    uint2 s2 = __ldg(reinterpret_cast<const uint2*>(svh + base));
    const __half2* sh = reinterpret_cast<const __half2*>(&s2);
    float2 s0 = __half22float2(sh[0]), s1 = __half22float2(sh[1]);
    float4 out = make_float4(v[0] * s0.x, v[1] * s0.y, v[2] * s1.x, v[3] * s1.y);
    rt_store_epilogue_or_prerot4(out, aux, Y, next_suh, next_xr, row_off, base, epilogue_mode);
}

__global__ void rt_exl3_postrot_kernel(
    const float* __restrict__ Z, const __half* __restrict__ svh,
    const float* aux, float* Y,
    const __half* __restrict__ next_suh, __half* __restrict__ next_xr,
    int M, int N, int epilogue_mode
) {
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 4 + wid;
    int base = blk * 128 + lane * 4;
    if (base >= N) return;
    size_t row_off = static_cast<size_t>(m) * N + base;
    float4 z4 = *reinterpret_cast<const float4*>(Z + row_off);
    float v[4] = {z4.x, z4.y, z4.z, z4.w};
    rt_had128_warp(v);
    uint2 s2 = __ldg(reinterpret_cast<const uint2*>(svh + base));
    const __half2* sh = reinterpret_cast<const __half2*>(&s2);
    float2 s0 = __half22float2(sh[0]), s1 = __half22float2(sh[1]);
    float4 out = make_float4(v[0] * s0.x, v[1] * s0.y, v[2] * s1.x, v[3] * s1.y);
    rt_store_epilogue_or_prerot4(out, aux, Y, next_suh, next_xr, row_off, base, epilogue_mode);
}

__device__ __forceinline__ void cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}

// For data that is read once per pass: it leaves the L2 cache first.
__device__ __forceinline__ void cp_async_cg_16b_once(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy));
}

__device__ __forceinline__ void cp_async_commit_grp() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait_grp() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

template <int K2>
__global__ void rt_exl3_gemv_kernel(
    const __half* __restrict__ Xr, const uint32_t* __restrict__ T, float* __restrict__ Z,
    int K, int N, int k_splits
) {
    constexpr int WORDS = K2 * 4;
    constexpr int TN_BLK = 4;
    constexpr int TK_BLK = 2;
    constexpr int ROW_U4 = (TN_BLK * WORDS) / 4; // 24, 28, 32, 40
    constexpr int TOTAL_U4 = TK_BLK * ROW_U4;    // 48, 56, 64, 80 (<= 128 threads!)

    // 3-stage ring buffer fed by cp.async.cg (only 3.84 KB smem -> zero WAR hazard with 1 sync/iter!)
    __shared__ __align__(16) uint32_t smem_T[3][TK_BLK][TN_BLK][WORDS];

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int tn_base = blockIdx.x * TN_BLK;
    int tns = N >> 4;
    if (tn_base >= tns) return;

    int ks_id = blockIdx.y;
    int pairs = (K >> 4) >> 1;
    int p_start = (pairs * ks_id) / k_splits;
    int p_end = (pairs * (ks_id + 1)) / k_splits;

    int group_id = lane >> 2;
    int tig = lane & 3;
    RtRingInfo ri = rt_make_ring<K2>(lane);
    float acc0 = 0.0f, acc1 = 0.0f;

    auto issue_stage = [&](int stage, int p_idx) {
        if (tid < TOTAL_U4) {
            int dt = (tid < ROW_U4) ? 0 : 1;
            int u4_in_row = (dt == 0) ? tid : (tid - ROW_U4);
            const uint4* src = reinterpret_cast<const uint4*>(
                T + (static_cast<size_t>(p_idx * 2 + dt) * tns + tn_base) * WORDS
            );
            uint4* dst = reinterpret_cast<uint4*>(&smem_T[stage][dt][0][0]);
            cp_async_cg_16b_once(dst + u4_in_row, src + u4_in_row);
        }
        cp_async_commit_grp();
    };

    // Prologue: prefetch first stage
    issue_stage(0, p_start);
    int cur_stage = 0;

    for (int p = p_start; p < p_end; ++p) {
        int next_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
        if (p + 1 < p_end) {
            issue_stage(next_stage, p + 1);
            cp_async_wait_grp<1>();
        } else {
            cp_async_wait_grp<0>();
        }
        __syncthreads();

        int tk0 = p * 2;
        #pragma unroll
        for (int dt = 0; dt < TK_BLK; ++dt) {
            int k_base = (tk0 + dt) * 16;
            float2 xlf = __half22float2(__ldg(reinterpret_cast<const __half2*>(Xr + k_base + tig * 2)));
            float2 xhf = __half22float2(__ldg(reinterpret_cast<const __half2*>(Xr + k_base + tig * 2 + 8)));
            __half w[8];
            rt_decode_8<K2>(smem_T[cur_stage][dt][warp_id], ri, w);
            acc0 = fmaf(xlf.x, __half2float(w[0]), fmaf(xlf.y, __half2float(w[1]),
                   fmaf(xhf.x, __half2float(w[2]), fmaf(xhf.y, __half2float(w[3]), acc0))));
            acc1 = fmaf(xlf.x, __half2float(w[4]), fmaf(xlf.y, __half2float(w[5]),
                   fmaf(xhf.x, __half2float(w[6]), fmaf(xhf.y, __half2float(w[7]), acc1))));
        }
        cur_stage = next_stage;
    }

    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
    acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);
    acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);

    int tn = tn_base + warp_id;
    if (tig == 0 && tn < tns) {
        size_t z_off = static_cast<size_t>(ks_id) * N + tn * 16 + group_id;
        Z[z_off]     = acc0;
        Z[z_off + 8] = acc1;
    }
}

// High-bandwidth TN_BLK=8 (128 N-cols/CTA, 2x X-reuse per warp!) EXL3 TC m16n8k16 kernel!
// - When k_splits == 1: fuses exact Hadamard-128 post-rotation + svh + epilogue [0..4] directly into Y / next_xr!
// - When k_splits > 1: writes deterministic per-split slice Z[ks_id, M, N] with float2 stores!
template <int K2>
__global__ void rt_exl3_tc_m16_kernel(
    const __half* __restrict__ Xr, const uint32_t* __restrict__ T,
    float* __restrict__ Z, const __half* __restrict__ svh,
    const float* aux, float* Y,
    const __half* __restrict__ next_suh, __half* __restrict__ next_xr,
    int M, int K, int N, int k_splits, int epilogue_mode
) {
    constexpr int WORDS = K2 * 4;
    constexpr int TN_BLK = 8; // 8 x 16 = 128 consecutive N-cols per CTA (matches Hadamard-128 block!)
    constexpr int TK_BLK = 2;
    constexpr int ROW_U4 = (TN_BLK * WORDS) / 4; // 48, 56, 64, 80
    constexpr int TOTAL_U4 = TK_BLK * ROW_U4;    // 96, 112, 128, 160

    // Union reuses the 11.25 KB pipeline smem as 8 KB Hadamard staging when k_splits == 1!
    __shared__ __align__(16) union {
        struct {
            __half X[3][16][32 + 8];
            uint32_t T[3][TK_BLK][TN_BLK][WORDS];
        } pipe;
        float out_z[16][128];
    } smem;

    int tid = threadIdx.x; // 0..127 (4 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;
    int tn_base = blockIdx.x * TN_BLK;
    int ks_id = blockIdx.z;
    int tns = N >> 4;
    if (tn_base >= tns) return;

    int pairs = (K >> 4) >> 1;
    int p_start = (pairs * ks_id) / k_splits;
    int p_end = (pairs * (ks_id + 1)) / k_splits;

    RtRingInfo ri = rt_make_ring<K2>(lane);
    // 2 N-tiles (32 cols) per warp x 2 mma-N (8 cols each) x 4 floats
    float acc[2][2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
        #pragma unroll
        for (int nm = 0; nm < 2; ++nm) {
            acc[nt][nm][0] = 0.0f; acc[nt][nm][1] = 0.0f; acc[nt][nm][2] = 0.0f; acc[nt][nm][3] = 0.0f;
        }

    auto issue_stage = [&](int stage, int p_idx) {
        int tk0 = p_idx * 2;
        if (tid < 64) {
            int rm = tid >> 2;
            int ck = (tid & 3) << 3;
            if (rm < M) {
                cp_async_cg_16b(&smem.pipe.X[stage][rm][ck], Xr + static_cast<size_t>(rm) * K + tk0 * 16 + ck);
            } else {
                *reinterpret_cast<uint4*>(&smem.pipe.X[stage][rm][ck]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = tid; u < TOTAL_U4; u += 128) {
            int dt = (u < ROW_U4) ? 0 : 1;
            int u4_in_row = (dt == 0) ? u : (u - ROW_U4);
            const uint4* src = reinterpret_cast<const uint4*>(
                T + (static_cast<size_t>(tk0 + dt) * tns + tn_base) * WORDS
            );
            uint4* dst = reinterpret_cast<uint4*>(&smem.pipe.T[stage][dt][0][0]);
            cp_async_cg_16b_once(dst + u4_in_row, src + u4_in_row);
        }
        cp_async_commit_grp();
    };

    issue_stage(0, p_start);
    int cur_stage = 0;

    for (int p = p_start; p < p_end; ++p) {
        int next_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
        if (p + 1 < p_end) {
            issue_stage(next_stage, p + 1);
            cp_async_wait_grp<1>();
        } else {
            cp_async_wait_grp<0>();
        }
        __syncthreads();

        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            int row_ld = lane & 15;
            int col_ld = dt * 16 + ((lane >> 4) << 3);
            uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pipe.X[cur_stage][row_ld][col_ld]));
            uint32_t a0, a1, a2, a3;
            asm volatile(
                "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_a)
            );

            __half w0[8], w1[8];
            rt_decode_8<K2>(smem.pipe.T[cur_stage][dt][warp_id * 2 + 0], ri, w0);
            rt_decode_8<K2>(smem.pipe.T[cur_stage][dt][warp_id * 2 + 1], ri, w1);

            __half2 bh00 = __halves2half2(w0[0], w0[1]), bh01 = __halves2half2(w0[2], w0[3]);
            __half2 bh02 = __halves2half2(w0[4], w0[5]), bh03 = __halves2half2(w0[6], w0[7]);
            __half2 bh10 = __halves2half2(w1[0], w1[1]), bh11 = __halves2half2(w1[2], w1[3]);
            __half2 bh12 = __halves2half2(w1[4], w1[5]), bh13 = __halves2half2(w1[6], w1[7]);
            uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
            memcpy(&b00, &bh00, 4); memcpy(&b01, &bh01, 4); memcpy(&b02, &bh02, 4); memcpy(&b03, &bh03, 4);
            memcpy(&b10, &bh10, 4); memcpy(&b11, &bh11, 4); memcpy(&b12, &bh12, 4); memcpy(&b13, &bh13, 4);

            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[0][0][0]),"+f"(acc[0][0][1]),"+f"(acc[0][0][2]),"+f"(acc[0][0][3])
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b00),"r"(b01));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[0][1][0]),"+f"(acc[0][1][1]),"+f"(acc[0][1][2]),"+f"(acc[0][1][3])
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b02),"r"(b03));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[1][0][0]),"+f"(acc[1][0][1]),"+f"(acc[1][0][2]),"+f"(acc[1][0][3])
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b10),"r"(b11));
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                : "+f"(acc[1][1][0]),"+f"(acc[1][1][1]),"+f"(acc[1][1][2]),"+f"(acc[1][1][3])
                : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b12),"r"(b13));
        }
        cur_stage = next_stage;
    }

    int out_m0 = group_id, out_m1 = group_id + 8;
    if (k_splits == 1) {
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int nm = 0; nm < 2; ++nm) {
                int ln = (warp_id * 2 + nt) * 16 + nm * 8 + tig * 2;
                smem.out_z[out_m0][ln]     = acc[nt][nm][0];
                smem.out_z[out_m0][ln + 1] = acc[nt][nm][1];
                smem.out_z[out_m1][ln]     = acc[nt][nm][2];
                smem.out_z[out_m1][ln + 1] = acc[nt][nm][3];
            }
        }
        __syncthreads();
        int gn_base = tn_base * 16 + lane * 4;
        uint2 s2 = __ldg(reinterpret_cast<const uint2*>(svh + gn_base));
        const __half2* sh = reinterpret_cast<const __half2*>(&s2);
        float2 s0 = __half22float2(sh[0]), s1 = __half22float2(sh[1]);
        for (int m = warp_id; m < M; m += 4) {
            size_t row_off = static_cast<size_t>(m) * N + gn_base;
            float4 z4 = *reinterpret_cast<const float4*>(&smem.out_z[m][lane * 4]);
            float v[4] = { z4.x, z4.y, z4.z, z4.w };
            rt_had128_warp(v);
            float4 out = make_float4(v[0] * s0.x, v[1] * s0.y, v[2] * s1.x, v[3] * s1.y);
            rt_store_epilogue_or_prerot4(out, aux, Y, next_suh, next_xr, row_off, gn_base, epilogue_mode);
        }
    } else {
        float* Z_slice = Z + static_cast<size_t>(ks_id) * M * N;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            #pragma unroll
            for (int nm = 0; nm < 2; ++nm) {
                int out_n = (tn_base + warp_id * 2 + nt) * 16 + nm * 8 + tig * 2;
                if (out_n + 1 < N) {
                    if (out_m0 < M) {
                        *reinterpret_cast<float2*>(&Z_slice[static_cast<size_t>(out_m0) * N + out_n]) =
                            make_float2(acc[nt][nm][0], acc[nt][nm][1]);
                    }
                    if (out_m1 < M) {
                        *reinterpret_cast<float2*>(&Z_slice[static_cast<size_t>(out_m1) * N + out_n]) =
                            make_float2(acc[nt][nm][2], acc[nt][nm][3]);
                    }
                }
            }
        }
    }
}

// v2.10.0 Short-Prefill Exact FP32-Acc EXL3 BM=32 x BN=128 Kernel (17 <= M <= 96)!
// - 4 warps (128 threads, 15 KB smem -> 4-6 CTAs/SM occupancy vs BM=64's 21.5 KB / 256 threads!)
// - Eliminates 28-SM wave tail imbalance at M=33..64 (FFN_GATE/UP: 156*2 = 312 CTAs @ ks=1, ZERO ws_Z!)
// - Eliminates 50% wasted MMA rows on M=17..32 & 33% wasted rows on M=65..96!
template <int K2>
__global__ void __launch_bounds__(128, 4) rt_exl3_tc_bm32_kernel(
    const __half* __restrict__ Xr, const uint32_t* __restrict__ T,
    float* __restrict__ Z, const __half* __restrict__ svh,
    const float* aux, float* Y, // may be the same buffer
    const __half* __restrict__ next_suh, __half* __restrict__ next_xr,
    int M, int K, int N, int k_splits, int epilogue_mode
) {
    constexpr int WORDS = K2 * 4;
    constexpr int BM = 32;
    constexpr int TN_BLK = 8; // 128 cols/CTA = exact 1 Hadamard-128 block!
    constexpr int TK_BLK = 2;
    constexpr int ROW_U4 = (TN_BLK * WORDS) / 4; // 48, 56, 64, 80
    constexpr int TOTAL_U4 = TK_BLK * ROW_U4;    // 96, 112, 128, 160

    __shared__ __align__(16) union {
        struct {
            __half X[3][BM][32 + 8];
            uint32_t T[3][TK_BLK][TN_BLK][WORDS];
        } pipe;
        float out_z[16][128]; // 8 KB < pipeline smem -> zero extra smem!
    } smem;

    int tid = threadIdx.x;    // 0..127 (4 warps)
    int warp_n = tid >> 5;    // 0..3
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;

    int n_blk, m_blk;
    if (k_splits == 1 && gridDim.y > 1) {
        constexpr int SWIZ = 16;
        int linear = blockIdx.y * gridDim.x + blockIdx.x;
        int group_size = SWIZ * gridDim.y;
        int group_id_b = linear / group_size;
        int first_n = group_id_b * SWIZ;
        int width = min(SWIZ, static_cast<int>(gridDim.x) - first_n);
        int rem = linear - group_id_b * group_size;
        m_blk = rem / width;
        n_blk = first_n + (rem - m_blk * width);
    } else {
        n_blk = blockIdx.x;
        m_blk = blockIdx.y;
    }
    int tn_base = n_blk * TN_BLK;
    int m_base = m_blk * BM;
    int ks_id = blockIdx.z;
    int tns = N >> 4;
    if (tn_base >= tns || m_base >= M) return;

    int pairs = (K >> 4) >> 1;
    int p_start = (pairs * ks_id) / k_splits;
    int p_end = (pairs * (ks_id + 1)) / k_splits;
    int n_iters = p_end - p_start;
    if (n_iters <= 0) return;

    RtRingInfo ri = rt_make_ring<K2>(lane);
    float acc[2][2][2][4]; // [mt][nt][nm][4]
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            #pragma unroll
            for (int nm = 0; nm < 2; ++nm) {
                acc[mt][nt][nm][0] = 0.0f; acc[mt][nt][nm][1] = 0.0f;
                acc[mt][nt][nm][2] = 0.0f; acc[mt][nt][nm][3] = 0.0f;
            }

    auto issue_stage = [&](int stage, int p_idx) {
        int tk0 = p_idx * 2;
        int rm = tid >> 2;         // 0..31 (exact 128 threads = 32 rows x 4 uint4!)
        int ck = (tid & 3) << 3;   // 0, 8, 16, 24
        int gm = m_base + rm;
        if (gm < M) {
            cp_async_cg_16b(&smem.pipe.X[stage][rm][ck], Xr + static_cast<size_t>(gm) * K + tk0 * 16 + ck);
        } else {
            *reinterpret_cast<uint4*>(&smem.pipe.X[stage][rm][ck]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = tid; u < TOTAL_U4; u += 128) {
            int dt = (u < ROW_U4) ? 0 : 1;
            int u4_in_row = (dt == 0) ? u : (u - ROW_U4);
            const uint4* src = reinterpret_cast<const uint4*>(
                T + (static_cast<size_t>(tk0 + dt) * tns + tn_base) * WORDS
            );
            uint4* dst = reinterpret_cast<uint4*>(&smem.pipe.T[stage][dt][0][0]);
            cp_async_cg_16b_once(dst + u4_in_row, src + u4_in_row);
        }
        cp_async_commit_grp();
    };

    issue_stage(0, p_start);
    if (n_iters > 1) issue_stage(1, p_start + 1);
    int cur_stage = 0;

    int row_ld = lane & 15;
    int col_ld_base = (lane >> 4) << 3;

    for (int it = 0; it < n_iters; ++it) {
        int p = p_start + it;
        int rem = n_iters - 1 - it;
        if (rem >= 1) cp_async_wait_grp<1>();
        else          cp_async_wait_grp<0>();
        __syncthreads();
        if (p + 2 < p_end) {
            int nxt = (cur_stage == 0) ? 2 : (cur_stage - 1);
            issue_stage(nxt, p + 2);
        }

        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            int col_ld = dt * 16 + col_ld_base;
            __half w0[8], w1[8];
            rt_decode_8<K2>(smem.pipe.T[cur_stage][dt][warp_n * 2 + 0], ri, w0);
            rt_decode_8<K2>(smem.pipe.T[cur_stage][dt][warp_n * 2 + 1], ri, w1);

            __half2 bh00 = __halves2half2(w0[0], w0[1]), bh01 = __halves2half2(w0[2], w0[3]);
            __half2 bh02 = __halves2half2(w0[4], w0[5]), bh03 = __halves2half2(w0[6], w0[7]);
            __half2 bh10 = __halves2half2(w1[0], w1[1]), bh11 = __halves2half2(w1[2], w1[3]);
            __half2 bh12 = __halves2half2(w1[4], w1[5]), bh13 = __halves2half2(w1[6], w1[7]);
            uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
            memcpy(&b00, &bh00, 4); memcpy(&b01, &bh01, 4); memcpy(&b02, &bh02, 4); memcpy(&b03, &bh03, 4);
            memcpy(&b10, &bh10, 4); memcpy(&b11, &bh11, 4); memcpy(&b12, &bh12, 4); memcpy(&b13, &bh13, 4);

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r_m = mt * 16 + row_ld;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pipe.X[cur_stage][r_m][col_ld]));
                uint32_t a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(acc[mt][0][0][0]),"+f"(acc[mt][0][0][1]),"+f"(acc[mt][0][0][2]),"+f"(acc[mt][0][0][3])
                             : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b00),"r"(b01));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(acc[mt][0][1][0]),"+f"(acc[mt][0][1][1]),"+f"(acc[mt][0][1][2]),"+f"(acc[mt][0][1][3])
                             : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b02),"r"(b03));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(acc[mt][1][0][0]),"+f"(acc[mt][1][0][1]),"+f"(acc[mt][1][0][2]),"+f"(acc[mt][1][0][3])
                             : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b10),"r"(b11));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(acc[mt][1][1][0]),"+f"(acc[mt][1][1][1]),"+f"(acc[mt][1][1][2]),"+f"(acc[mt][1][1][3])
                             : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b12),"r"(b13));
            }
        }
        cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
    }

    if (k_splits == 1) {
        int gn_base = tn_base * 16 + lane * 4;
        uint2 s2 = __ldg(reinterpret_cast<const uint2*>(svh + gn_base));
        const __half2* sh = reinterpret_cast<const __half2*>(&s2);
        float2 s0 = __half22float2(sh[0]), s1 = __half22float2(sh[1]);
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            __syncthreads();
            int r0 = group_id, r1 = group_id + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int nm = 0; nm < 2; ++nm) {
                    int ln = (warp_n * 2 + nt) * 16 + nm * 8 + tig * 2;
                    smem.out_z[r0][ln]     = acc[mt][nt][nm][0];
                    smem.out_z[r0][ln + 1] = acc[mt][nt][nm][1];
                    smem.out_z[r1][ln]     = acc[mt][nt][nm][2];
                    smem.out_z[r1][ln + 1] = acc[mt][nt][nm][3];
                }
            }
            __syncthreads();
            #pragma unroll
            for (int r = warp_n; r < 16; r += 4) {
                int gm = m_base + mt * 16 + r;
                if (gm < M) {
                    size_t row_off = static_cast<size_t>(gm) * N + gn_base;
                    float4 z4 = *reinterpret_cast<const float4*>(&smem.out_z[r][lane * 4]);
                    float v[4] = { z4.x, z4.y, z4.z, z4.w };
                    rt_had128_warp(v);
                    float4 out = make_float4(v[0] * s0.x, v[1] * s0.y, v[2] * s1.x, v[3] * s1.y);
                    rt_store_epilogue_or_prerot4(out, aux, Y, next_suh, next_xr, row_off, gn_base, epilogue_mode);
                }
            }
        }
    } else {
        float* Z_slice = Z + static_cast<size_t>(ks_id) * M * N;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int gm0 = m_base + mt * 16 + group_id;
            int gm1 = gm0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int nm = 0; nm < 2; ++nm) {
                    int out_n = (tn_base + warp_n * 2 + nt) * 16 + nm * 8 + tig * 2;
                    if (out_n + 1 < N) {
                        if (gm0 < M) {
                            *reinterpret_cast<float2*>(&Z_slice[static_cast<size_t>(gm0) * N + out_n]) =
                                make_float2(acc[mt][nt][nm][0], acc[mt][nt][nm][1]);
                        }
                        if (gm1 < M) {
                            *reinterpret_cast<float2*>(&Z_slice[static_cast<size_t>(gm1) * N + out_n]) =
                                make_float2(acc[mt][nt][nm][2], acc[mt][nt][nm][3]);
                        }
                    }
                }
            }
        }
    }
}

// v2.6.0 Fused EXL3 BM=64 x BN=128 Exact FP32-Acc TC Kernel for ALL M >= 17 (17..=1024)!
// - 8 warps (2 M-warps x 4 N-warps), 3-stage 1-sync cp.async, 2x EXL3 decode amortization across mt=0,1!
// - Beats 2-pass EXL3->FP16 + cuBLAS by 1.3x-4.0x (135-139 TFLOPS = 84% Ada FP32-acc peak, ZERO ws_Wtmp!)
// - When k_splits == 1: fuses Hadamard-128 + svh + epilogue [0..4] right inside its 21.5 KB smem union!
template <int K2>
__global__ void __launch_bounds__(256, 3) rt_exl3_tc_bm64_kernel(
    const __half* __restrict__ Xr, const uint32_t* __restrict__ T,
    float* __restrict__ Z, const __half* __restrict__ svh,
    const float* aux, float* Y, // may be the same buffer
    const __half* __restrict__ next_suh, __half* __restrict__ next_xr,
    int M, int K, int N, int k_splits, int epilogue_mode
) {
    constexpr int WORDS = K2 * 4;
    constexpr int BM = 64;
    constexpr int TN_BLK = 8; // 128 cols/CTA = exact 1 Hadamard-128 block!
    constexpr int TK_BLK = 2;
    constexpr int ROW_U4 = (TN_BLK * WORDS) / 4; // 48, 56, 64, 80
    constexpr int TOTAL_U4 = TK_BLK * ROW_U4;    // 96, 112, 128, 160 (<= 256 threads!)

    __shared__ __align__(16) union {
        struct {
            __half X[3][BM][32 + 8];
            uint32_t T[3][TK_BLK][TN_BLK][WORDS];
        } pipe;
        float out_z[32][128]; // 16 KB < pipeline smem -> zero extra smem!
    } smem;

    int tid = threadIdx.x;    // 0..255
    int wid = tid >> 5;       // 0..7
    int warp_m = wid >> 2;    // 0..1
    int warp_n = wid & 3;     // 0..3
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;

    // 2D L2 Tile Swizzle (SWIZ=16) when k_splits==1: groups 16 N-blocks x all M-blocks for max L2 hit!
    int n_blk, m_blk;
    if (k_splits == 1) {
        constexpr int SWIZ = 16;
        int linear = blockIdx.y * gridDim.x + blockIdx.x;
        int group_size = SWIZ * gridDim.y;
        int group_id_b = linear / group_size;
        int first_n = group_id_b * SWIZ;
        int width = min(SWIZ, static_cast<int>(gridDim.x) - first_n);
        int rem = linear - group_id_b * group_size;
        m_blk = rem / width;
        n_blk = first_n + (rem - m_blk * width);
    } else {
        n_blk = blockIdx.x;
        m_blk = blockIdx.y;
    }
    int tn_base = n_blk * TN_BLK;
    int m_base = m_blk * BM;
    int ks_id = blockIdx.z;
    int tns = N >> 4;
    if (tn_base >= tns || m_base >= M) return;

    int pairs = (K >> 4) >> 1;
    int p_start = (pairs * ks_id) / k_splits;
    int p_end = (pairs * (ks_id + 1)) / k_splits;
    int n_iters = p_end - p_start;
    if (n_iters <= 0) return;

    RtRingInfo ri = rt_make_ring<K2>(lane);
    float acc[2][2][2][4]; // [mt][nt][nm][4]
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt)
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt)
            #pragma unroll
            for (int nm = 0; nm < 2; ++nm) {
                acc[mt][nt][nm][0] = 0.0f; acc[mt][nt][nm][1] = 0.0f;
                acc[mt][nt][nm][2] = 0.0f; acc[mt][nt][nm][3] = 0.0f;
            }

    auto issue_stage = [&](int stage, int p_idx) {
        int tk0 = p_idx * 2;
        int rm = tid >> 2;
        int ck = (tid & 3) << 3;
        int gm = m_base + rm;
        if (gm < M) {
            cp_async_cg_16b(&smem.pipe.X[stage][rm][ck], Xr + static_cast<size_t>(gm) * K + tk0 * 16 + ck);
        } else {
            *reinterpret_cast<uint4*>(&smem.pipe.X[stage][rm][ck]) = make_uint4(0, 0, 0, 0);
        }
        if (tid < TOTAL_U4) {
            int dt = (tid < ROW_U4) ? 0 : 1;
            int u4_in_row = (dt == 0) ? tid : (tid - ROW_U4);
            const uint4* src = reinterpret_cast<const uint4*>(
                T + (static_cast<size_t>(tk0 + dt) * tns + tn_base) * WORDS
            );
            uint4* dst = reinterpret_cast<uint4*>(&smem.pipe.T[stage][dt][0][0]);
            cp_async_cg_16b_once(dst + u4_in_row, src + u4_in_row);
        }
        cp_async_commit_grp();
    };

    issue_stage(0, p_start);
    if (n_iters > 1) issue_stage(1, p_start + 1);
    int cur_stage = 0;

    int row_ld = lane & 15;
    int col_ld_base = (lane >> 4) << 3;

    for (int it = 0; it < n_iters; ++it) {
        int p = p_start + it;
        int rem = n_iters - 1 - it;
        if (rem >= 1) cp_async_wait_grp<1>();
        else          cp_async_wait_grp<0>();
        __syncthreads();
        if (p + 2 < p_end) {
            int nxt = (cur_stage == 0) ? 2 : (cur_stage - 1);
            issue_stage(nxt, p + 2);
        }

        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            int col_ld = dt * 16 + col_ld_base;
            __half w0[8], w1[8];
            rt_decode_8<K2>(smem.pipe.T[cur_stage][dt][warp_n * 2 + 0], ri, w0);
            rt_decode_8<K2>(smem.pipe.T[cur_stage][dt][warp_n * 2 + 1], ri, w1);

            __half2 bh00 = __halves2half2(w0[0], w0[1]), bh01 = __halves2half2(w0[2], w0[3]);
            __half2 bh02 = __halves2half2(w0[4], w0[5]), bh03 = __halves2half2(w0[6], w0[7]);
            __half2 bh10 = __halves2half2(w1[0], w1[1]), bh11 = __halves2half2(w1[2], w1[3]);
            __half2 bh12 = __halves2half2(w1[4], w1[5]), bh13 = __halves2half2(w1[6], w1[7]);
            uint32_t b00, b01, b02, b03, b10, b11, b12, b13;
            memcpy(&b00, &bh00, 4); memcpy(&b01, &bh01, 4); memcpy(&b02, &bh02, 4); memcpy(&b03, &bh03, 4);
            memcpy(&b10, &bh10, 4); memcpy(&b11, &bh11, 4); memcpy(&b12, &bh12, 4); memcpy(&b13, &bh13, 4);

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int r_m = warp_m * 32 + mt * 16 + row_ld;
                uint32_t smem_a = static_cast<uint32_t>(__cvta_generic_to_shared(&smem.pipe.X[cur_stage][r_m][col_ld]));
                uint32_t a0, a1, a2, a3;
                asm volatile(
                    "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                    : "=r"(a0),"=r"(a1),"=r"(a2),"=r"(a3) : "r"(smem_a));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(acc[mt][0][0][0]),"+f"(acc[mt][0][0][1]),"+f"(acc[mt][0][0][2]),"+f"(acc[mt][0][0][3])
                             : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b00),"r"(b01));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(acc[mt][0][1][0]),"+f"(acc[mt][0][1][1]),"+f"(acc[mt][0][1][2]),"+f"(acc[mt][0][1][3])
                             : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b02),"r"(b03));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(acc[mt][1][0][0]),"+f"(acc[mt][1][0][1]),"+f"(acc[mt][1][0][2]),"+f"(acc[mt][1][0][3])
                             : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b10),"r"(b11));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                             : "+f"(acc[mt][1][1][0]),"+f"(acc[mt][1][1][1]),"+f"(acc[mt][1][1][2]),"+f"(acc[mt][1][1][3])
                             : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b12),"r"(b13));
            }
        }
        cur_stage = (cur_stage == 2) ? 0 : (cur_stage + 1);
    }

    if (k_splits == 1) {
        int gn_base = tn_base * 16 + lane * 4;
        uint2 s2 = __ldg(reinterpret_cast<const uint2*>(svh + gn_base));
        const __half2* sh = reinterpret_cast<const __half2*>(&s2);
        float2 s0 = __half22float2(sh[0]), s1 = __half22float2(sh[1]);
        #pragma unroll
        for (int hm = 0; hm < 2; ++hm) {
            __syncthreads();
            if (warp_m == hm) {
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    int r0 = mt * 16 + group_id, r1 = r0 + 8;
                    #pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        #pragma unroll
                        for (int nm = 0; nm < 2; ++nm) {
                            int ln = (warp_n * 2 + nt) * 16 + nm * 8 + tig * 2;
                            smem.out_z[r0][ln]     = acc[mt][nt][nm][0];
                            smem.out_z[r0][ln + 1] = acc[mt][nt][nm][1];
                            smem.out_z[r1][ln]     = acc[mt][nt][nm][2];
                            smem.out_z[r1][ln + 1] = acc[mt][nt][nm][3];
                        }
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (int r = wid; r < 32; r += 8) {
                int gm = m_base + hm * 32 + r;
                if (gm < M) {
                    size_t row_off = static_cast<size_t>(gm) * N + gn_base;
                    float4 z4 = *reinterpret_cast<const float4*>(&smem.out_z[r][lane * 4]);
                    float v[4] = { z4.x, z4.y, z4.z, z4.w };
                    rt_had128_warp(v);
                    float4 out = make_float4(v[0] * s0.x, v[1] * s0.y, v[2] * s1.x, v[3] * s1.y);
                    rt_store_epilogue_or_prerot4(out, aux, Y, next_suh, next_xr, row_off, gn_base, epilogue_mode);
                }
            }
        }
    } else {
        float* Z_slice = Z + static_cast<size_t>(ks_id) * M * N;
        #pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            int gm0 = m_base + warp_m * 32 + mt * 16 + group_id;
            int gm1 = gm0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                #pragma unroll
                for (int nm = 0; nm < 2; ++nm) {
                    int out_n = (tn_base + warp_n * 2 + nt) * 16 + nm * 8 + tig * 2;
                    if (out_n + 1 < N) {
                        if (gm0 < M) {
                            *reinterpret_cast<float2*>(&Z_slice[static_cast<size_t>(gm0) * N + out_n]) =
                                make_float2(acc[mt][nt][nm][0], acc[mt][nt][nm][1]);
                        }
                        if (gm1 < M) {
                            *reinterpret_cast<float2*>(&Z_slice[static_cast<size_t>(gm1) * N + out_n]) =
                                make_float2(acc[mt][nt][nm][2], acc[mt][nt][nm][3]);
                        }
                    }
                }
            }
        }
    }
}

// The same product for long prompts, 1.2 to 1.5 times as fast. GeForce cards run the tensor cores at half speed when
// they add up in FP32, so each step adds its 32 products in FP16, and only that sum goes to the FP32 total. Against
// the kernel above, results differ by 0.03% (relative RMS).
// - 4 warps, each with MT x 16 rows and 32 columns. More rows share one decoded weight than above.
// - While one row tile is multiplied, the next is loaded and the sums of the one before are added.
template <int K2, int MT>
__global__ void __launch_bounds__(128, MT == 8 ? 2 : 4) rt_exl3_tc_f16_sums_kernel(
    const __half* __restrict__ Xr, const uint32_t* __restrict__ T,
    float* __restrict__ Z, const __half* __restrict__ svh,
    const float* aux, float* Y, // may be the same buffer
    const __half* __restrict__ next_suh, __half* __restrict__ next_xr,
    int M, int K, int N, int k_splits, int epilogue_mode
) {
    constexpr int WORDS = K2 * 4;
    constexpr int BM = MT * 16;
    constexpr int TN_BLK = 8; // 128 columns, one Hadamard block
    constexpr int ROW_U4 = TN_BLK * WORDS / 4;
    constexpr int NM = 4; // 8-column tiles per warp

    __shared__ __align__(16) union {
        struct {
            __half X[3][BM][32 + 8];
            uint32_t T[3][2][TN_BLK][WORDS];
        } pipe;
        float out_z[32][128];
    } smem;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int group_id = lane >> 2, tig = lane & 3;
    int n_blk = blockIdx.x, m_blk = blockIdx.y;
    if (k_splits == 1) {
        // Neighbouring blocks share their weights and rows in the L2 cache.
        constexpr int SWIZ = 16;
        int linear = blockIdx.y * gridDim.x + blockIdx.x;
        int group_size = SWIZ * gridDim.y;
        int group = linear / group_size;
        int width = min(SWIZ, static_cast<int>(gridDim.x) - group * SWIZ);
        int rem = linear - group * group_size;
        m_blk = rem / width;
        n_blk = group * SWIZ + (rem - m_blk * width);
    }
    int tn_base = n_blk * TN_BLK, m_base = m_blk * BM, tns = N >> 4;
    if (tn_base >= tns || m_base >= M) return;

    int pairs = K >> 5;
    int p_start = (pairs * static_cast<int>(blockIdx.z)) / k_splits;
    int p_end = (pairs * (static_cast<int>(blockIdx.z) + 1)) / k_splits;
    if (p_start >= p_end) return;

    RtRingInfo ri = rt_make_ring<K2>(lane);
    float acc[MT][NM][4];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt)
        #pragma unroll
        for (int n = 0; n < NM; ++n)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[mt][n][c] = 0.0f;

    auto issue_stage = [&](int stage, int p) {
        #pragma unroll
        for (int i = tid; i < BM * 4; i += 128) {
            int rm = i >> 2, ck = (i & 3) << 3, gm = m_base + rm;
            if (gm < M) {
                cp_async_cg_16b(&smem.pipe.X[stage][rm][ck], Xr + static_cast<size_t>(gm) * K + p * 32 + ck);
            } else {
                *reinterpret_cast<uint4*>(&smem.pipe.X[stage][rm][ck]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int i = tid; i < 2 * ROW_U4; i += 128) {
            int dt = i < ROW_U4 ? 0 : 1, u = i - dt * ROW_U4;
            cp_async_cg_16b_once(reinterpret_cast<uint4*>(&smem.pipe.T[stage][dt][0][0]) + u,
                reinterpret_cast<const uint4*>(T + (static_cast<size_t>(p * 2 + dt) * tns + tn_base) * WORDS) + u);
        }
        cp_async_commit_grp();
    };
    issue_stage(0, p_start);
    if (p_start + 1 < p_end) issue_stage(1, p_start + 1);

    int stage = 0;
    auto load_rows = [&](int mt, uint32_t (&x)[2][4]) {
        #pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            uint32_t from = static_cast<uint32_t>(__cvta_generic_to_shared(
                &smem.pipe.X[stage][mt * 16 + (lane & 15)][dt * 16 + ((lane >> 4) << 3)]));
            asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(x[dt][0]), "=r"(x[dt][1]), "=r"(x[dt][2]), "=r"(x[dt][3]) : "r"(from));
        }
    };
    auto add_sums = [&](int mt, const uint32_t (&sum)[NM][2]) {
        #pragma unroll
        for (int n = 0; n < NM; ++n)
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                __half2 h;
                memcpy(&h, &sum[n][c], 4);
                acc[mt][n][c * 2] += __low2float(h);
                acc[mt][n][c * 2 + 1] += __high2float(h);
            }
    };

    for (int p = p_start; p < p_end; ++p) {
        if (p + 1 < p_end) cp_async_wait_grp<1>();
        else               cp_async_wait_grp<0>();
        __syncthreads();
        if (p + 2 < p_end) issue_stage(stage == 0 ? 2 : stage - 1, p + 2);

        uint32_t w[2][NM * 2];
        #pragma unroll
        for (int dt = 0; dt < 2; ++dt)
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                __half h[8];
                rt_decode_8<K2, true>(smem.pipe.T[stage][dt][wid * 2 + nt], ri, h);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    __half2 pair = __halves2half2(h[j * 2], h[j * 2 + 1]);
                    memcpy(&w[dt][nt * 4 + j], &pair, 4);
                }
            }

        uint32_t x[2][2][4], before[NM][2];
        load_rows(0, x[0]);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            uint32_t sum[NM][2] = {};
            if (mt + 1 < MT) load_rows(mt + 1, x[(mt + 1) & 1]);
            #pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
                const uint32_t* a = x[mt & 1][dt];
                #pragma unroll
                for (int n = 0; n < NM; ++n) {
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};\n"
                                 : "+r"(sum[n][0]), "+r"(sum[n][1])
                                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(w[dt][n * 2]), "r"(w[dt][n * 2 + 1]));
                }
            }
            if (mt > 0) add_sums(mt - 1, before);
            if (mt + 1 == MT) add_sums(mt, sum);
            memcpy(before, sum, sizeof(sum));
        }
        stage = stage == 2 ? 0 : stage + 1;
    }

    if (k_splits == 1) {
        int gn_base = tn_base * 16 + lane * 4;
        uint2 s2 = __ldg(reinterpret_cast<const uint2*>(svh + gn_base));
        const __half2* sh = reinterpret_cast<const __half2*>(&s2);
        float2 s0 = __half22float2(sh[0]), s1 = __half22float2(sh[1]);
        // 32 rows at a time go through shared memory for the Hadamard transform.
        #pragma unroll
        for (int hm = 0; hm < MT / 2; ++hm) {
            __syncthreads();
            #pragma unroll
            for (int mt = 0; mt < 2; ++mt)
                #pragma unroll
                for (int n = 0; n < NM; ++n) {
                    int r = mt * 16 + group_id, ln = wid * 32 + n * 8 + tig * 2;
                    const float* c = acc[hm * 2 + mt][n];
                    smem.out_z[r][ln] = c[0];     smem.out_z[r][ln + 1] = c[1];
                    smem.out_z[r + 8][ln] = c[2]; smem.out_z[r + 8][ln + 1] = c[3];
                }
            __syncthreads();
            #pragma unroll
            for (int r = wid; r < 32; r += 4) {
                int gm = m_base + hm * 32 + r;
                if (gm < M) {
                    size_t row_off = static_cast<size_t>(gm) * N + gn_base;
                    float4 z4 = *reinterpret_cast<const float4*>(&smem.out_z[r][lane * 4]);
                    float v[4] = { z4.x, z4.y, z4.z, z4.w };
                    rt_had128_warp(v);
                    float4 out = make_float4(v[0] * s0.x * RT_SUM_SCALE, v[1] * s0.y * RT_SUM_SCALE,
                                             v[2] * s1.x * RT_SUM_SCALE, v[3] * s1.y * RT_SUM_SCALE);
                    rt_store_epilogue_or_prerot4(out, aux, Y, next_suh, next_xr, row_off, gn_base, epilogue_mode);
                }
            }
        }
    } else {
        float* Z_slice = Z + static_cast<size_t>(blockIdx.z) * M * N;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            #pragma unroll
            for (int n = 0; n < NM; ++n)
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int gm = m_base + mt * 16 + half * 8 + group_id;
                    int out_n = tn_base * 16 + wid * 32 + n * 8 + tig * 2;
                    if (gm < M) {
                        *reinterpret_cast<float2*>(&Z_slice[static_cast<size_t>(gm) * N + out_n]) =
                            make_float2(acc[mt][n][half * 2] * RT_SUM_SCALE, acc[mt][n][half * 2 + 1] * RT_SUM_SCALE);
                    }
                }
    }
}

// High-bandwidth TN_BLK=8 (256 threads, 128 N-rows/CTA) EXL3 -> FP16 W_hat[N, K] (exact cuBLAS prefill!)
template <int K2>
__global__ void rt_exl3_dequant_f16_kernel(
    const uint32_t* __restrict__ T, __half* __restrict__ W_f16, int K, int N
) {
    constexpr int WORDS = K2 * 4;
    constexpr int TN_BLK = 8;
    constexpr int ROW_U4 = (TN_BLK * WORDS) / 4; // 48, 56, 64, 80 (<= 256 threads!)

    __shared__ __align__(16) uint32_t smem_T[TN_BLK][WORDS];
    __shared__ __align__(16) __half smem_W[TN_BLK][16][16];

    int tid = threadIdx.x;    // 0..255 (8 warps)
    int warp_id = tid >> 5;   // 0..7
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;
    int tn_base = blockIdx.x * TN_BLK;
    int tk = blockIdx.y;
    int tns = N >> 4;
    if (tn_base >= tns) return;

    if (tid < ROW_U4) {
        const uint4* src = reinterpret_cast<const uint4*>(T + (static_cast<size_t>(tk) * tns + tn_base) * WORDS);
        reinterpret_cast<uint4*>(&smem_T[0][0])[tid] = __ldg(src + tid);
    }
    __syncthreads();

    RtRingInfo ri = rt_make_ring<K2>(lane);
    __half w[8];
    rt_decode_8<K2>(smem_T[warp_id], ri, w);

    int r0 = tig * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
    int c0 = group_id, c1 = group_id + 8;
    smem_W[warp_id][c0][r0] = w[0]; smem_W[warp_id][c0][r1] = w[1];
    smem_W[warp_id][c0][r2] = w[2]; smem_W[warp_id][c0][r3] = w[3];
    smem_W[warp_id][c1][r0] = w[4]; smem_W[warp_id][c1][r1] = w[5];
    smem_W[warp_id][c1][r2] = w[6]; smem_W[warp_id][c1][r3] = w[7];
    __syncthreads();

    // 256 threads write 128 rows x 2 uint4 (16 halfs = 32 bytes/row)
    int row_idx = tid >> 1; // 0..127
    int half_id = tid & 1;  // 0..1
    int dn = row_idx >> 4;  // 0..7
    int c  = row_idx & 15;
    int gn = (tn_base + dn) * 16 + c;
    if (gn < N) {
        *reinterpret_cast<uint4*>(W_f16 + static_cast<size_t>(gn) * K + tk * 16 + half_id * 8) =
            *reinterpret_cast<const uint4*>(&smem_W[dn][c][half_id * 8]);
    }
}

// Single-pass EXL3 -> INT8 cuBLAS prefill kernels
constexpr float RT_EXL3_I8_SCALE     = 3.454f / 127.0f;
constexpr float RT_EXL3_I8_INV_SCALE = 127.0f / 3.454f;

__global__ void rt_exl3_prerot_to_i8_kernel(
    const float* __restrict__ X, const __half* __restrict__ suh,
    float* __restrict__ Xr_tmp, int8_t* __restrict__ Xr_i8, float* __restrict__ sx_out,
    int M, int K
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, n_blks = K / 128;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float* xr_row = Xr_tmp + static_cast<size_t>(m) * K;
    float local_max = 0.0f;
    for (int blk = wid; blk < n_blks; blk += 8) {
        int base = blk * 128 + lane * 4;
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = x_row[base + j] * __half2float(__ldg(suh + base + j));
        rt_had128_warp(v);
        *reinterpret_cast<float4*>(xr_row + base) = make_float4(v[0], v[1], v[2], v[3]);
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))));
    }
    __shared__ float smem_max[8];
    float wmax = warp_reduce_max(local_max);
    if (lane == 0) smem_max[wid] = wmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem_max[lane] : 0.0f;
        v = warp_reduce_max(v);
        if (lane == 0) { smem_max[0] = v; sx_out[m] = v / 127.0f; }
    }
    __syncthreads();
    float inv_sc = (smem_max[0] > 0.0f) ? (127.0f / smem_max[0]) : 0.0f;
    int8_t* dst = Xr_i8 + static_cast<size_t>(m) * K;
    for (int blk = wid; blk < n_blks; blk += 8) {
        int base = blk * 128 + lane * 4;
        float4 f = *reinterpret_cast<const float4*>(xr_row + base);
        int8_t q[4] = {
            static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.x * inv_sc)))),
            static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.y * inv_sc)))),
            static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.z * inv_sc)))),
            static_cast<int8_t>(max(-127, min(127, __float2int_rn(f.w * inv_sc))))
        };
        *reinterpret_cast<uint32_t*>(dst + base) = *reinterpret_cast<const uint32_t*>(q);
    }
}

template <int K2>
__global__ void rt_exl3_dequant_i8_kernel(
    const uint32_t* __restrict__ T, int8_t* __restrict__ W_i8, int K, int N
) {
    constexpr int WORDS = K2 * 4;
    constexpr int TN_BLK = 4;
    constexpr int ROW_U4 = (TN_BLK * WORDS) / 4;
    __shared__ __align__(16) uint32_t smem_T[TN_BLK][WORDS];
    __shared__ __align__(16) int8_t smem_W[TN_BLK][16][16];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int group_id = lane >> 2, tig = lane & 3;
    int tn_base = blockIdx.x * TN_BLK, tk = blockIdx.y, tns = N >> 4;
    if (tn_base >= tns) return;

    if (tid < ROW_U4) {
        const uint4* src = reinterpret_cast<const uint4*>(T + (static_cast<size_t>(tk) * tns + tn_base) * WORDS);
        reinterpret_cast<uint4*>(&smem_T[0][0])[tid] = __ldg(src + tid);
    }
    __syncthreads();

    RtRingInfo ri = rt_make_ring<K2>(lane);
    __half w[8];
    rt_decode_8<K2>(smem_T[wid], ri, w);
    auto to_i8 = [](__half h) -> int8_t {
        return static_cast<int8_t>(max(-127, min(127, __float2int_rn(__half2float(h) * RT_EXL3_I8_INV_SCALE))));
    };
    int r0 = tig * 2, r1 = r0 + 1, r2 = r0 + 8, r3 = r0 + 9;
    int c0 = group_id, c1 = group_id + 8;
    smem_W[wid][c0][r0] = to_i8(w[0]); smem_W[wid][c0][r1] = to_i8(w[1]);
    smem_W[wid][c0][r2] = to_i8(w[2]); smem_W[wid][c0][r3] = to_i8(w[3]);
    smem_W[wid][c1][r0] = to_i8(w[4]); smem_W[wid][c1][r1] = to_i8(w[5]);
    smem_W[wid][c1][r2] = to_i8(w[6]); smem_W[wid][c1][r3] = to_i8(w[7]);
    __syncthreads();

    if (tid < 64) {
        int dn = tid >> 4, c = tid & 15;
        int gn = (tn_base + dn) * 16 + c;
        if (gn < N) {
            *reinterpret_cast<uint4*>(W_i8 + static_cast<size_t>(gn) * K + tk * 16) =
                *reinterpret_cast<const uint4*>(&smem_W[dn][c][0]);
        }
    }
}

__global__ void rt_exl3_postrot_i32_kernel(
    const int32_t* __restrict__ C_i32, const float* __restrict__ sx,
    const __half* __restrict__ svh, const float* aux, float* Y,
    int M, int N, int epilogue_mode
) {
    int m = blockIdx.y;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk = blockIdx.x * 4 + wid;
    int base = blk * 128 + lane * 4;
    if (base >= N) return;
    size_t row_off = static_cast<size_t>(m) * N + base;
    float sc = __ldg(sx + m) * RT_EXL3_I8_SCALE;
    int4 c4 = *reinterpret_cast<const int4*>(C_i32 + row_off);
    float v[4] = { c4.x * sc, c4.y * sc, c4.z * sc, c4.w * sc };
    rt_had128_warp(v);
    uint2 s2 = __ldg(reinterpret_cast<const uint2*>(svh + base));
    const __half2* sh = reinterpret_cast<const __half2*>(&s2);
    float2 s0 = __half22float2(sh[0]), s1 = __half22float2(sh[1]);
    float4 out = make_float4(v[0] * s0.x, v[1] * s0.y, v[2] * s1.x, v[3] * s1.y);
    out = rt_apply_epilogue4(out, aux, row_off, epilogue_mode);
    *reinterpret_cast<float4*>(Y + row_off) = out;
}

inline int rt_pick_ks_m1(int n_blocks, int K) {
    int pairs = K / 32;
    int ks = (n_blocks >= 384) ? 1 : ((384 + n_blocks - 1) / n_blocks);
    return std::max(1, std::min(ks, std::min(32, std::max(1, pairs / 4))));
}

// Cold-GDDR6X optimal Split-K for M<=16 on RTX 4090 (measured 865-875 GB/s = 92% peak!):
//   nb=156 (FFN_GATE/UP) -> ks=2 (312 CTAs, 865.6 GB/s)
//   nb=52  (FFN_DOWN/ATTN_OUT) -> ks=4 (208 CTAs, 874.3 GB/s, 2x less ws_Z traffic!)
//   nb=32  (ATTN_Q/GATE) -> ks=8 (256 CTAs = exact 2.00 waves, 703.9 GB/s!)
//   nb=2   (ATTN_K/V)    -> ks=26 (52 CTAs, 91% hidden behind Q via 3-stream fork-join!)
inline int rt_pick_ks_m16(int n_blocks_128, int K, int M, int N) {
    int pairs = K / 32;
    int max_ks_ws = std::max(1, (512 * 19968) / std::max(1, M * N));
    int ks;
    if (n_blocks_128 >= 256) ks = 1;
    else if (n_blocks_128 >= 128) ks = 2;
    else if (n_blocks_128 >= 48) ks = 4;
    else ks = (256 + n_blocks_128 - 1) / n_blocks_128;
    return std::max(1, std::min(ks, std::min(32, std::min(max_ks_ws, std::max(1, pairs / 8)))));
}

inline int rt_pick_ks_bm32(int base_ctas, int K, int M, int N) {
    if (base_ctas >= 256) return 1;
    int pairs = K / 32;
    int max_ks_ws = std::max(1, (512 * 19968) / std::max(1, M * N));
    int ks;
    if (base_ctas >= 128) ks = 2;
    else if (base_ctas >= 96) ks = 2;
    else if (base_ctas >= 48) ks = 4;
    else ks = (256 + base_ctas - 1) / std::max(1, base_ctas);
    return std::max(1, std::min(ks, std::min(32, std::min(max_ks_ws, std::max(1, pairs / 8)))));
}

// Target ks==1 (fused in-smem Hadamard + ZERO ws_Z!) whenever base_ctas >= 128;
// when split_tail_wave is enabled and base_ctas is in [128..192] (e.g. nb=156, mb64=1 -> 28-SM tail wave!),
// ks=2 yields 312 CTAs (2.44 waves) with ONLY 1x weight read!
inline int rt_pick_ks_bm64(int base_ctas, int K, int M, int N, bool split_tail_wave = false) {
    if (base_ctas >= 128) {
        if (split_tail_wave && base_ctas <= 192) {
            int max_ks_ws = std::max(1, (512 * 19968) / std::max(1, M * N));
            if (max_ks_ws >= 2 && (K / 32) >= 16) return 2;
        }
        return 1;
    }
    int pairs = K / 32;
    int max_ks_ws = std::max(1, (512 * 19968) / std::max(1, M * N));
    int ks = (256 + base_ctas - 1) / std::max(1, base_ctas);
    return std::max(1, std::min(ks, std::min(32, std::min(max_ks_ws, std::max(1, pairs / 8)))));
}

// -----------------------------------------------------------------------------
// GGML Q6_K GPU Kernels (exact block_q6_K = 210 bytes for 256 elements)
// -----------------------------------------------------------------------------
struct __attribute__((packed)) BlockQ6K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    __half  d;
};
static_assert(sizeof(BlockQ6K) == 210, "BlockQ6K must be 210 bytes");

// Fast warp-per-row Q6_K GEMV (M = 1): 4 warps/block -> 4 rows/block!
__global__ void rt_q6k_gemv_kernel(
    const float* __restrict__ X,
    const BlockQ6K* __restrict__ W,
    float* __restrict__ Y,
    int K, int N
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + wid;
    if (n >= N) return;

    int nb = K >> 8; // K / 256
    const BlockQ6K* row = W + static_cast<size_t>(n) * nb;
    float acc = 0.0f;
    int is = lane >> 4; // 0 for lane 0..15, 1 for lane 16..31

    for (int b = 0; b < nb; ++b) {
        const BlockQ6K* blk = row + b;
        float d = __half2float(blk->d);
        int k_base = b * 256;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk->ql + half * 64;
            const uint8_t* qh = blk->qh + half * 32;
            const int8_t* sc  = blk->scales + half * 8;
            uint8_t ql0 = ql[lane];
            uint8_t ql1 = ql[lane + 32];
            uint8_t qhv = qh[lane];

            int q1 = static_cast<int>((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32;
            int q2 = static_cast<int>((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32;
            int q3 = static_cast<int>((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32;
            int q4 = static_cast<int>((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32;

            int kb = k_base + half * 128 + lane;
            float s0 = d * static_cast<float>(sc[is + 0]);
            float s2 = d * static_cast<float>(sc[is + 2]);
            float s4 = d * static_cast<float>(sc[is + 4]);
            float s6 = d * static_cast<float>(sc[is + 6]);

            acc = fmaf(s0 * static_cast<float>(q1), __ldg(X + kb +  0), acc);
            acc = fmaf(s2 * static_cast<float>(q2), __ldg(X + kb + 32), acc);
            acc = fmaf(s4 * static_cast<float>(q3), __ldg(X + kb + 64), acc);
            acc = fmaf(s6 * static_cast<float>(q4), __ldg(X + kb + 96), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[n] = acc;
}

// Repacked [nb, N/8, 8] Q6_K -> FP16 dequant for M > 16 cuBLAS (8 warps = 1 warp per row in 8-row group!)
__global__ void rt_q6k_dequant_f16_kernel(
    const BlockQ6K* __restrict__ W_rep, __half* __restrict__ out, int N, int nb
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ng = blockIdx.x;
    int b = blockIdx.y;
    int is = lane >> 4;
    const BlockQ6K* blk = W_rep + (static_cast<size_t>(b) * (N >> 3) + ng) * 8 + wid;
    float d = __half2float(blk->d);
    int n = ng * 8 + wid;
    __half* dst = out + static_cast<size_t>(n) * (nb * 256) + b * 256;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql = blk->ql + half * 64;
        const uint8_t* qh = blk->qh + half * 32;
        const int8_t* sc  = blk->scales + half * 8;
        uint8_t ql0 = ql[lane], ql1 = ql[lane + 32], qhv = qh[lane];
        int q1 = static_cast<int>((ql0 & 0xFu) | (((qhv >> 0) & 3u) << 4)) - 32;
        int q2 = static_cast<int>((ql1 & 0xFu) | (((qhv >> 2) & 3u) << 4)) - 32;
        int q3 = static_cast<int>((ql0 >> 4)   | (((qhv >> 4) & 3u) << 4)) - 32;
        int q4 = static_cast<int>((ql1 >> 4)   | (((qhv >> 6) & 3u) << 4)) - 32;
        __half* y = dst + half * 128 + lane;
        y[0]  = __float2half(d * static_cast<float>(sc[is + 0]) * q1);
        y[32] = __float2half(d * static_cast<float>(sc[is + 2]) * q2);
        y[64] = __float2half(d * static_cast<float>(sc[is + 4]) * q3);
        y[96] = __float2half(d * static_cast<float>(sc[is + 6]) * q4);
    }
}

// -----------------------------------------------------------------------------
// Dense FP16 GEMV (M = 1) + F32->F16 cast for cuBLAS (M > 1)
// -----------------------------------------------------------------------------
__global__ void rt_f16_gemv_kernel(
    const float* __restrict__ X, const __half* __restrict__ W, float* __restrict__ Y, int K, int N
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + wid;
    if (n >= N) return;
    const __half* w_row = W + static_cast<size_t>(n) * K;
    float acc = 0.0f;
    int vecs = K >> 3; // 8 halfs per uint4
    for (int v = lane; v < vecs; v += 32) {
        uint4 w4 = __ldg(reinterpret_cast<const uint4*>(w_row + v * 8));
        const __half2* wh = reinterpret_cast<const __half2*>(&w4);
        float4 x0 = *reinterpret_cast<const float4*>(X + v * 8);
        float4 x1 = *reinterpret_cast<const float4*>(X + v * 8 + 4);
        float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]);
        float2 w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w1.x, x0.z, fmaf(w1.y, x0.w, acc))));
        acc = fmaf(w2.x, x1.x, fmaf(w2.y, x1.y, fmaf(w3.x, x1.z, fmaf(w3.y, x1.w, acc))));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[n] = acc;
}

__global__ void rt_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// FP16 matrix times FP16 inputs, for part `blockIdx.z` of K. Each warp works on 16 * `RT` rows and 32 outputs, and a
// block is `R` warps deep in rows and `C` warps wide in outputs.
//
// Every row is worked out by itself, in the same order whatever the tile. cuBLAS chooses its algorithm by the number
// of rows, and then nearly every value changes in its last bits. That made a reply depend on the pieces in which its
// prompt was read, and on how many drafts were checked with it.
template <int RT, int R, int C>
__global__ void rt_f16_rows_kernel(
    const __half* __restrict__ X, const __half* __restrict__ W, float* __restrict__ parts, int M, int K, int N, int ks
) {
    constexpr int BM = 16 * RT * R, BN = 32 * C, BK = 32;
    __shared__ __align__(16) __half smem_X[2][BM][BK + 8], smem_W[2][BN][BK + 8];
    // Blocks with the same weights run side by side, so that all but the first find them in the L2 cache.
    int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN;
    int steps = K / BK, per = (steps + ks - 1) / ks;
    int k0 = blockIdx.z * per, k1 = min(steps, k0 + per);
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int g = lane >> 2, c = lane & 3, row = (warp % R) * 16 * RT + g, col = (warp / R) * 32;
    float acc[RT][4][4] = {};

    auto fetch = [](const __half* from, __half* to) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
            :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(to))), "l"(from));
    };
    auto load = [&](int k, int buf) {
        for (int i = threadIdx.x; i < BM * BK / 8; i += blockDim.x) {
            int r = i / (BK / 8), q = i % (BK / 8) * 8;
            if (m0 + r < M) fetch(X + static_cast<size_t>(m0 + r) * K + k * BK + q, &smem_X[buf][r][q]);
        }
        for (int i = threadIdx.x; i < BN * BK / 8; i += blockDim.x) {
            int r = i / (BK / 8), q = i % (BK / 8) * 8;
            if (n0 + r < N) fetch(W + static_cast<size_t>(n0 + r) * K + k * BK + q, &smem_W[buf][r][q]);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    // Rows and outputs past the end hold whatever was there. They are never stored, and each output has its own sum.
    if (k0 < k1) load(k0, 0);
    for (int k = k0; k < k1; ++k) {
        int cur = (k - k0) & 1;
        if (k + 1 < k1) {
            load(k + 1, cur ^ 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        for (int kk = 0; kk < BK; kk += 16) {
            auto pair = [](const __half* p) { return *reinterpret_cast<const uint32_t*>(p); };
            uint32_t a[RT][4], b[4][2];
            for (int i = 0; i < RT; ++i) {
                const __half* xa = &smem_X[cur][row + 16 * i][kk + 2 * c];
                const __half* xb = &smem_X[cur][row + 16 * i + 8][kk + 2 * c];
                a[i][0] = pair(xa); a[i][1] = pair(xb); a[i][2] = pair(xa + 8); a[i][3] = pair(xb + 8);
            }
            for (int j = 0; j < 4; ++j) {
                const __half* w = &smem_W[cur][col + j * 8 + g][kk + 2 * c];
                b[j][0] = pair(w); b[j][1] = pair(w + 8);
            }
            for (int i = 0; i < RT; ++i) {
                for (int j = 0; j < 4; ++j) {
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                        : "+f"(acc[i][j][0]), "+f"(acc[i][j][1]), "+f"(acc[i][j][2]), "+f"(acc[i][j][3])
                        : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[j][0]), "r"(b[j][1]));
                }
            }
        }
        __syncthreads();
    }

    float* out = parts + static_cast<size_t>(blockIdx.z) * M * N;
    for (int i = 0; i < RT; ++i) {
        for (int j = 0; j < 4; ++j) {
            int n = n0 + col + j * 8 + 2 * c;
            size_t m = m0 + row + 16 * i;
            if (n + 1 >= N) continue;
            if (m < M) *reinterpret_cast<float2*>(&out[m * N + n]) = make_float2(acc[i][j][0], acc[i][j][1]);
            if (m + 8 < M) *reinterpret_cast<float2*>(&out[(m + 8) * N + n]) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
    }
}

inline void launch_f16_rows(cudaStream_t s, const __half* X, const __half* W, float* parts, int M, int K, int N, int ks) {
    if (M <= 16) {
        rt_f16_rows_kernel<1, 1, 4><<<dim3(1, (N + 127) / 128, ks), 128, 0, s>>>(X, W, parts, M, K, N, ks);
    } else if (M <= 256 || N <= 1024) {
        rt_f16_rows_kernel<2, 2, 2><<<dim3((M + 63) / 64, (N + 63) / 64, ks), 128, 0, s>>>(X, W, parts, M, K, N, ks);
    } else {
        rt_f16_rows_kernel<2, 4, 2><<<dim3((M + 127) / 128, (N + 63) / 64, ks), 256, 0, s>>>(X, W, parts, M, K, N, ks);
    }
}

// Adds the parts in their order. `Y` may be where the first of them is.
__global__ void rt_add_parts_kernel(const float* parts, float* Y, size_t n, int ks) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        float sum = parts[i];
        for (int k = 1; k < ks; ++k) sum += parts[i + k * n];
        Y[i] = sum;
    }
}

// Sums of 32 products in FP16 while reading long prompts. GLIMMER_FP16_SUMS=0 turns it off.
std::atomic<int> rt_f16_sums_choice{-1};
inline bool rt_f16_sums() {
    static const bool on = [] {
        const char* env = std::getenv("GLIMMER_FP16_SUMS");
        return env == nullptr || env[0] != '0';
    }();
    int choice = rt_f16_sums_choice.load(std::memory_order_relaxed);
    return choice < 0 ? on : choice != 0;
}

// Switchable short-prefill EXL3 dispatch via GLIMMER_EXL3_BM32:
//   0 = BM=64 everywhere (v2.9.0 control)
//   1 = BM=32 for M<=96, BM=64 for M>96 (default: fastest in the project's own A/B tests)
//   2 = Hybrid: BM=32 for 17..32 & 65..96, BM=64+ks2 for 33..64 (measured 3.3 ms slower than 1)
//   3 = BM=32 for 17..32, BM=64+tail-split for M>=33
// The engine doesn't start with anything else (`check_bm32`). Here it means 1, for the sums and for their name alike.
inline int rt_bm32_mode() {
    static const int mode = [] {
        const char* env = std::getenv("GLIMMER_EXL3_BM32");
        return env != nullptr && env[0] >= '0' && env[0] <= '3' && env[1] == '\0' ? env[0] - '0' : 1;
    }();
    return mode;
}

template <int K2>
int run_exl3_k2(
    cudaStream_t s, cublasHandle_t cublas,
    const float* X, const __half* suh, const __half* svh, const uint32_t* T,
    const float* aux, float* Y,
    const __half* next_suh, __half* next_xr,
    __half* ws_Xr, float* ws_Z, float* ws_Xr_tmp, int8_t* ws_Xi8, void* ws_Wtmp, float* ws_sx, int32_t* ws_Ci32,
    int M, int K, int N, int use_int8_prefill, int epilogue_mode, int skip_prerot, int ks_override
) {
    int k_blks4 = (K / 128 + 3) / 4;
    int n_blks4 = (N / 128 + 3) / 4;
    if (M == 1) {
        if (!skip_prerot) {
            rt_exl3_prerot_kernel<<<dim3(k_blks4, 1), 128, 0, s>>>(X, suh, ws_Xr, 1, K);
        }
        int nb = (N + 63) / 64;
        int ks = (ks_override > 0) ? ks_override : rt_pick_ks_m1(nb, K);
        rt_exl3_gemv_kernel<K2><<<dim3(nb, ks), 128, 0, s>>>(ws_Xr, T, ws_Z, K, N, ks);
        rt_exl3_postrot_reduce_kernel<<<dim3(n_blks4, 1), 128, 0, s>>>(ws_Z, svh, aux, Y, next_suh, next_xr, 1, N, ks, epilogue_mode);
    } else if (M <= 16) {
        if (!skip_prerot) {
            rt_exl3_prerot_kernel<<<dim3(k_blks4, M), 128, 0, s>>>(X, suh, ws_Xr, M, K);
        }
        int nb128 = (N + 127) / 128;
        int ks = (ks_override > 0) ? ks_override : rt_pick_ks_m16(nb128, K, M, N);
        // Only forbid ks==1 fused next_xr if next_xr aliases ws_Xr!
        if (epilogue_mode >= 3 && ks == 1 && next_xr == ws_Xr) ks = 2;
        rt_exl3_tc_m16_kernel<K2><<<dim3(nb128, 1, ks), 128, 0, s>>>(
            ws_Xr, T, ws_Z, svh, aux, Y, next_suh, next_xr, M, K, N, ks, epilogue_mode);
        if (ks > 1) {
            rt_exl3_postrot_reduce_kernel<<<dim3(n_blks4, M), 128, 0, s>>>(
                ws_Z, svh, aux, Y, next_suh, next_xr, M, N, ks, epilogue_mode);
        }
    } else if (use_int8_prefill && (M % 4 == 0)) {
        rt_exl3_prerot_to_i8_kernel<<<M, 256, 0, s>>>(X, suh, ws_Xr_tmp, ws_Xi8, ws_sx, M, K);
        rt_exl3_dequant_i8_kernel<K2><<<dim3((N + 63) / 64, K / 16), 128, 0, s>>>(T, static_cast<int8_t*>(ws_Wtmp), K, N);
        int32_t alpha = 1, beta = 0;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K,
            &alpha, ws_Wtmp, CUDA_R_8I, K,
            ws_Xi8, CUDA_R_8I, K,
            &beta, ws_Ci32, CUDA_R_32I, N,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        int i8_epi = (epilogue_mode >= 3) ? (epilogue_mode - 2) : epilogue_mode;
        rt_exl3_postrot_i32_kernel<<<dim3(n_blks4, M), 128, 0, s>>>(ws_Ci32, ws_sx, svh, aux, Y, M, N, i8_epi);
    } else {
        int bm32_mode = rt_bm32_mode();
        if (!skip_prerot) {
            rt_exl3_prerot_kernel<<<dim3(k_blks4, M), 128, 0, s>>>(X, suh, ws_Xr, M, K);
        }
        int nb128 = (N + 127) / 128;
        bool pick_bm32 =
            (bm32_mode == 1 && M <= 96) ||
            (bm32_mode == 2 && (M <= 32 || (M >= 65 && M <= 96))) ||
            (bm32_mode == 3 && M <= 32);
        if (pick_bm32) {
            int mb32 = (M + 31) / 32;
            int ks = (ks_override > 0) ? ks_override : rt_pick_ks_bm32(nb128 * mb32, K, M, N);
            if (epilogue_mode >= 3 && ks == 1 && next_xr == ws_Xr) ks = 2;
            rt_exl3_tc_bm32_kernel<K2><<<dim3(nb128, mb32, ks), 128, 0, s>>>(
                ws_Xr, T, ws_Z, svh, aux, Y, next_suh, next_xr, M, K, N, ks, epilogue_mode);
            if (ks > 1) {
                rt_exl3_postrot_reduce_kernel<<<dim3(n_blks4, M), 128, 0, s>>>(
                    ws_Z, svh, aux, Y, next_suh, next_xr, M, N, ks, epilogue_mode);
            }
        } else {
            if (rt_f16_sums()) {
                // Larger tiles need enough of them to fill the card (256 or 512 run at once).
                bool large = M > 256;
                int mb = (M + (large ? 127 : 63)) / (large ? 128 : 64);
                int ks = (ks_override > 0) ? ks_override : rt_pick_ks_bm64(nb128 * mb, K, M, N);
                if (epilogue_mode >= 3 && ks == 1 && next_xr == ws_Xr) ks = 2;
                auto kernel = large ? rt_exl3_tc_f16_sums_kernel<K2, 8> : rt_exl3_tc_f16_sums_kernel<K2, 4>;
                kernel<<<dim3(nb128, mb, ks), 128, 0, s>>>(
                    ws_Xr, T, ws_Z, svh, aux, Y, next_suh, next_xr, M, K, N, ks, epilogue_mode);
                if (ks > 1) {
                    rt_exl3_postrot_reduce_kernel<<<dim3(n_blks4, M), 128, 0, s>>>(
                        ws_Z, svh, aux, Y, next_suh, next_xr, M, N, ks, epilogue_mode);
                }
                return 0;
            }
            // v2.6.0+ Single-pass Fused EXL3 BM=64 Exact FP32-Acc TC with 2D L2 Tile Swizzle (SWIZ=16)!
            int mb64 = (M + 63) / 64;
            bool split_tail = (bm32_mode >= 2);
            int ks = (ks_override > 0) ? ks_override : rt_pick_ks_bm64(nb128 * mb64, K, M, N, split_tail);
            if (epilogue_mode >= 3 && ks == 1 && next_xr == ws_Xr) ks = 2;
            rt_exl3_tc_bm64_kernel<K2><<<dim3(nb128, mb64, ks), 256, 0, s>>>(
                ws_Xr, T, ws_Z, svh, aux, Y, next_suh, next_xr, M, K, N, ks, epilogue_mode);
            if (ks > 1) {
                rt_exl3_postrot_reduce_kernel<<<dim3(n_blks4, M), 128, 0, s>>>(
                    ws_Z, svh, aux, Y, next_suh, next_xr, M, N, ks, epilogue_mode);
            }
        }
    }
    return 0;
}

} // namespace

extern "C" {

// GLIMMER_SAME_ROWS=1: a row comes out the same whatever is computed with it, for 0.5 to 1% less speed.
int glimmer_rt_same_rows() {
    static const bool on = [] {
        const char* env = std::getenv("GLIMMER_SAME_ROWS");
        return env != nullptr && std::strcmp(env, "1") == 0;
    }();
    return on;
}

// The settings that change how the model's sums are rounded, and with them its cache. 0 if all are the usual ones.
unsigned glimmer_rt_arithmetic() {
    int bm32 = rt_bm32_mode();
    unsigned short_prompts = bm32 == 1 ? 0 : bm32 == 0 ? 1 : bm32; // so that the usual mode is 0
    return (glimmer_rt_same_rows() ? 1u : 0u) | (rt_f16_sums() ? 0u : 2u) | short_prompts << 2;
}

// For checks: 1 or 0 turns FP16 sums on or off, -1 goes back to GLIMMER_FP16_SUMS.
int glimmer_rt_set_f16_sums(int choice) {
    rt_f16_sums_choice.store(choice, std::memory_order_relaxed);
    return 0;
}

int glimmer_rt_sigmoid_mul_prerot(
    void* stream, const float* attn_out, const float* gate,
    const void* next_suh_f16, void* next_xr_f16, int M, int N
) {
    int n_blks4 = (N / 128 + 3) / 4;
    rt_sigmoid_mul_prerot_kernel<<<dim3(n_blks4, M), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        attn_out, gate, static_cast<const __half*>(next_suh_f16), static_cast<__half*>(next_xr_f16), M, N);
    return 0;
}

int glimmer_rt_swiglu_prerot(
    void* stream, const float* gate, const float* up,
    const void* next_suh_f16, void* next_xr_f16, int M, int N
) {
    int n_blks4 = (N / 128 + 3) / 4;
    rt_swiglu_prerot_kernel<<<dim3(n_blks4, M), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        gate, up, static_cast<const __half*>(next_suh_f16), static_cast<__half*>(next_xr_f16), M, N);
    return 0;
}

int glimmer_rt_exl3_linear_ks(
    void* stream, void* cublas_handle,
    const float* X, const void* suh_f16, const void* svh_f16, const void* trellis_u32,
    const float* aux, float* Y,
    const void* next_suh_f16, void* next_xr_f16,
    void* ws_Xr, float* ws_Z, float* ws_Xr_tmp, int8_t* ws_Xi8, void* ws_Wtmp, float* ws_sx, int32_t* ws_Ci32,
    int M, int K, int N, int k2, int use_int8_prefill, int epilogue_mode, int skip_prerot, int ks_override
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    cublasHandle_t h = static_cast<cublasHandle_t>(cublas_handle);
    const __half* suh = static_cast<const __half*>(suh_f16);
    const __half* svh = static_cast<const __half*>(svh_f16);
    const uint32_t* T = static_cast<const uint32_t*>(trellis_u32);
    const __half* n_suh = static_cast<const __half*>(next_suh_f16);
    __half* n_xr = static_cast<__half*>(next_xr_f16);
    __half* xr = static_cast<__half*>(ws_Xr);

    switch (k2) {
        case 6:  return run_exl3_k2<6>(s, h, X, suh, svh, T, aux, Y, n_suh, n_xr, xr, ws_Z, ws_Xr_tmp, ws_Xi8, ws_Wtmp, ws_sx, ws_Ci32, M, K, N, use_int8_prefill, epilogue_mode, skip_prerot, ks_override);
        case 7:  return run_exl3_k2<7>(s, h, X, suh, svh, T, aux, Y, n_suh, n_xr, xr, ws_Z, ws_Xr_tmp, ws_Xi8, ws_Wtmp, ws_sx, ws_Ci32, M, K, N, use_int8_prefill, epilogue_mode, skip_prerot, ks_override);
        case 8:  return run_exl3_k2<8>(s, h, X, suh, svh, T, aux, Y, n_suh, n_xr, xr, ws_Z, ws_Xr_tmp, ws_Xi8, ws_Wtmp, ws_sx, ws_Ci32, M, K, N, use_int8_prefill, epilogue_mode, skip_prerot, ks_override);
        case 10: return run_exl3_k2<10>(s, h, X, suh, svh, T, aux, Y, n_suh, n_xr, xr, ws_Z, ws_Xr_tmp, ws_Xi8, ws_Wtmp, ws_sx, ws_Ci32, M, K, N, use_int8_prefill, epilogue_mode, skip_prerot, ks_override);
        default:
            std::fprintf(stderr, "glimmer_rt_exl3_linear_ks: unsupported k2=%d\n", k2);
            return -5;
    }
}

int glimmer_rt_exl3_linear_fused(
    void* stream, void* cublas_handle,
    const float* X, const void* suh_f16, const void* svh_f16, const void* trellis_u32,
    const float* aux, float* Y,
    const void* next_suh_f16, void* next_xr_f16,
    void* ws_Xr, float* ws_Z, float* ws_Xr_tmp, int8_t* ws_Xi8, void* ws_Wtmp, float* ws_sx, int32_t* ws_Ci32,
    int M, int K, int N, int k2, int use_int8_prefill, int epilogue_mode, int skip_prerot
) {
    return glimmer_rt_exl3_linear_ks(
        stream, cublas_handle, X, suh_f16, svh_f16, trellis_u32, aux, Y,
        next_suh_f16, next_xr_f16, ws_Xr, ws_Z, ws_Xr_tmp, ws_Xi8, ws_Wtmp, ws_sx, ws_Ci32,
        M, K, N, k2, use_int8_prefill, epilogue_mode, skip_prerot, 0);
}

int glimmer_rt_exl3_linear_epilogue(
    void* stream, void* cublas_handle,
    const float* X, const void* suh_f16, const void* svh_f16, const void* trellis_u32,
    const float* aux, float* Y,
    void* ws_Xr, float* ws_Z, float* ws_Xr_tmp, int8_t* ws_Xi8, void* ws_Wtmp, float* ws_sx, int32_t* ws_Ci32,
    int M, int K, int N, int k2, int use_int8_prefill, int epilogue_mode
) {
    return glimmer_rt_exl3_linear_fused(
        stream, cublas_handle, X, suh_f16, svh_f16, trellis_u32, aux, Y,
        nullptr, nullptr, ws_Xr, ws_Z, ws_Xr_tmp, ws_Xi8, ws_Wtmp, ws_sx, ws_Ci32,
        M, K, N, k2, use_int8_prefill, epilogue_mode, 0);
}

int glimmer_rt_exl3_linear(
    void* stream, void* cublas_handle,
    const float* X, const void* suh_f16, const void* svh_f16, const void* trellis_u32, float* Y,
    void* ws_Xr, float* ws_Z, float* ws_Xr_tmp, int8_t* ws_Xi8, void* ws_Wtmp, float* ws_sx, int32_t* ws_Ci32,
    int M, int K, int N, int k2, int use_int8_prefill
) {
    return glimmer_rt_exl3_linear_epilogue(
        stream, cublas_handle, X, suh_f16, svh_f16, trellis_u32, nullptr, Y,
        ws_Xr, ws_Z, ws_Xr_tmp, ws_Xi8, ws_Wtmp, ws_sx, ws_Ci32, M, K, N, k2, use_int8_prefill, 0);
}

extern "C" int glimmer_rt_q6k_gemm_m16(
    void* stream, const float* X, const void* W_q6k, float* Y, void* ws_X16, int M, int K, int N
);

int glimmer_rt_q6k_linear(
    void* stream, void* cublas_handle,
    const float* X, const void* W_q6k, float* Y,
    void* ws_W16, void* ws_X16,
    int M, int K, int N
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const BlockQ6K* w = static_cast<const BlockQ6K*>(W_q6k);
    if (M <= 16) {
        return glimmer_rt_q6k_gemm_m16(stream, X, W_q6k, Y, ws_X16, M, K, N);
    }
    int nb = K >> 8;
    rt_q6k_dequant_f16_kernel<<<dim3(N >> 3, nb), 256, 0, s>>>(w, static_cast<__half*>(ws_W16), N, nb);
    size_t x_n = static_cast<size_t>(M) * K;
    rt_f32_to_f16_kernel<<<(x_n + 255) / 256, 256, 0, s>>>(X, static_cast<__half*>(ws_X16), x_n);
    if (glimmer_rt_same_rows()) {
        launch_f16_rows(s, static_cast<const __half*>(ws_X16), static_cast<const __half*>(ws_W16), Y, M, K, N, 1);
        return 0;
    }
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        static_cast<cublasHandle_t>(cublas_handle), CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha, ws_W16, CUDA_R_16F, K,
        ws_X16, CUDA_R_16F, K,
        &beta, Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return 0;
}

// For GLIMMER_SAME_ROWS=1: the result of a row does not depend on the other rows, or on how many there are.
// A single row still goes through its own kernel. K has to be a multiple of 32, N of 2.
int glimmer_rt_f16_linear_rows(
    void* stream, const float* X, const void* W_f16, float* Y,
    void* ws_X16, float* ws_parts, size_t ws_parts_bytes, int M, int K, int N
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* w = static_cast<const __half*>(W_f16);
    if (M == 1) {
        rt_f16_gemv_kernel<<<(N + 3) / 4, 128, 0, s>>>(X, w, Y, K, N);
        return 0;
    }
    // Small matrices need parts of K to fill the card. How many must depend on the matrix only.
    int ks = N <= 1024 ? 16 : (N <= 8192 ? 2 : 1);
    size_t n = static_cast<size_t>(M) * N;
    if (K % 32 != 0 || N % 2 != 0 || (ks > 1 && ks * n * sizeof(float) > ws_parts_bytes)) {
        std::fprintf(stderr, "glimmer_rt_f16_linear_rows: %d rows of %d x %d do not fit\n", M, K, N);
        return -1;
    }
    __half* x16 = static_cast<__half*>(ws_X16);
    size_t x_n = static_cast<size_t>(M) * K;
    rt_f32_to_f16_kernel<<<(x_n + 255) / 256, 256, 0, s>>>(X, x16, x_n);
    float* out = ks > 1 ? ws_parts : Y;
    launch_f16_rows(s, x16, w, out, M, K, N, ks);
    if (ks > 1) {
        rt_add_parts_kernel<<<static_cast<int>(std::min<size_t>(256, (n + 255) / 256)), 256, 0, s>>>(out, Y, n, ks);
    }
    return 0;
}

int glimmer_rt_f16_linear(
    void* stream, void* cublas_handle,
    const float* X, const void* W_f16, float* Y,
    void* ws_X16,
    int M, int K, int N
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* w = static_cast<const __half*>(W_f16);
    if (M == 1) {
        rt_f16_gemv_kernel<<<(N + 3) / 4, 128, 0, s>>>(X, w, Y, K, N);
        return 0;
    }
    size_t x_n = static_cast<size_t>(M) * K;
    rt_f32_to_f16_kernel<<<(x_n + 255) / 256, 256, 0, s>>>(X, static_cast<__half*>(ws_X16), x_n);
    float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(
        static_cast<cublasHandle_t>(cublas_handle), CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha, w, CUDA_R_16F, K,
        ws_X16, CUDA_R_16F, K,
        &beta, Y, CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    return 0;
}

} // extern "C"
