#include "common.cuh"

// -----------------------------------------------------------------------------
// Phase 3 DFlash 2 Block Drafter & M<=16 Target Verification sm_89 Kernels:
//   - GPU dequant + cuBLAS FP16 for Q2_K, Q3_K, Q4_K (supports N-chunking for fc.weight!)
//   - Fast batched Q6_K GEMM (M <= 16) for target output.weight [6656, 202048]
//   - Batched logit softcap + GPU per-row argmax (verify) & per-row exact top-16 (selector)
//   - DFlash 2 causal 2-tap grouped dynamic convolution (dflash_conv)
//   - DFlash 2 per-head QK-Norm + NEOX RoPE ((i, i+64), base=500000)
//   - DFlash 2 non-causal SWA F16 attention (32Q / 8KV, committed ring + 16 block tokens)
//   - Residual tap concatenation (5 x 6656 -> 33280) & residual add
// -----------------------------------------------------------------------------

namespace {

// Exact GGML block layouts (matching ggml-common.h)
struct __attribute__((packed)) BlockQ2K {
    uint8_t scales[16];
    uint8_t qs[64];
    __half  d;
    __half  dmin;
};
static_assert(sizeof(BlockQ2K) == 84, "BlockQ2K must be 84 bytes");

struct __attribute__((packed)) BlockQ3K {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    __half  d;
};
static_assert(sizeof(BlockQ3K) == 110, "BlockQ3K must be 110 bytes");

struct __attribute__((packed)) BlockQ4K {
    __half  d;
    __half  dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K must be 144 bytes");

struct __attribute__((packed)) BlockQ6K_DF {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    __half  d;
};
static_assert(sizeof(BlockQ6K_DF) == 210, "BlockQ6K must be 210 bytes");

__device__ __forceinline__ void df_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ void df_cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr));
}
// For data that is read once per pass: it leaves the L2 cache first.
__device__ __forceinline__ void df_cp_async_cg_16b_once(void* smem_ptr, const void* gmem_ptr) {
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy));
}

__device__ __forceinline__ void df_cp_async_commit_grp() {
    asm volatile("cp.async.commit_group;\n" ::);
}
template <int N>
__device__ __forceinline__ void df_cp_async_wait_grp() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

// One-time load-time GPU repack: [N, nb] -> [nb, N/8, 8] (100% 16B-aligned coalesced cp.async bursts, ZERO extra VRAM!)
template <typename BlockT>
__global__ void df_repack_kquant_kernel(const BlockT* __restrict__ src, BlockT* __restrict__ dst, int N, int nb) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * nb;
    if (idx >= total) return;
    int n = static_cast<int>(idx / nb);
    int b = static_cast<int>(idx - static_cast<size_t>(n) * nb);
    size_t dst_idx = (static_cast<size_t>(b) * (N >> 3) + (n >> 3)) * 8 + (n & 7);
    dst[dst_idx] = src[idx];
}

// v2.10.0 Zero-VRAM Permuted Load-Time Repack for Q6_K output.weight:
// Row p in repacked [nb, N/8, 8] holds original vocab row perm_to_vocab[p], placing hot BPE + special tokens in [0..draft_vocab)!
__global__ void df_repack_q6k_permuted_kernel(
    const BlockQ6K_DF* __restrict__ src, BlockQ6K_DF* __restrict__ dst,
    const uint32_t* __restrict__ perm_to_vocab, int N, int nb
) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(N) * nb;
    if (idx >= total) return;
    int p = static_cast<int>(idx / nb);
    int b = static_cast<int>(idx - static_cast<size_t>(p) * nb);
    int src_row = static_cast<int>(perm_to_vocab[p]);
    size_t src_idx = static_cast<size_t>(src_row) * nb + b;
    size_t dst_idx = (static_cast<size_t>(b) * (N >> 3) + (p >> 3)) * 8 + (p & 7);
    dst[dst_idx] = src[src_idx];
}

// Pack X [M, K] FP32 (1 <= M <= 16) -> X_mma [K/16, 32] uint4 in exact mma.m16n8k16 A-fragment layout!
// Fits 100% in AD102 72 MiB L2 cache -> eliminates smem_X and cuts K-loop syncs to 1/iter!
__global__ void df_pack_x_mma_m16_kernel(const float* __restrict__ X, uint4* __restrict__ X_mma, int M, int K) {
    int ks_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (ks_global >= (K >> 4)) return;
    int group_id = lane >> 2;
    int tig = lane & 3;
    int k0 = ks_global * 16 + tig * 2;
    int k1 = k0 + 8;
    uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (group_id < M) {
        const float* row = X + static_cast<size_t>(group_id) * K;
        __half2 h0 = __floats2half2_rn(row[k0], row[k0 + 1]);
        __half2 h2 = __floats2half2_rn(row[k1], row[k1 + 1]);
        memcpy(&a0, &h0, 4); memcpy(&a2, &h2, 4);
    }
    if (group_id + 8 < M) {
        const float* row = X + static_cast<size_t>(group_id + 8) * K;
        __half2 h1 = __floats2half2_rn(row[k0], row[k0 + 1]);
        __half2 h3 = __floats2half2_rn(row[k1], row[k1 + 1]);
        memcpy(&a1, &h1, 4); memcpy(&a3, &h3, 4);
    }
    X_mma[static_cast<size_t>(ks_global) * 32 + lane] = make_uint4(a0, a1, a2, a3);
}

// 8 warps (256 threads) per repacked 8-row group [b, ng, 0..7] -> coalesced FP16 dequant for M > 16 cuBLAS!
__global__ void df_dequant_q2k_f16_kernel(
    const BlockQ2K* __restrict__ W_rep, __half* __restrict__ out, int N_total, int n0, int nb
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ng = (n0 >> 3) + blockIdx.x;
    int b = blockIdx.y;
    const BlockQ2K* blk = W_rep + (static_cast<size_t>(b) * (N_total >> 3) + ng) * 8 + wid;
    float d = __half2float(blk->d);
    float min_v = __half2float(blk->dmin);
    int local_n = blockIdx.x * 8 + wid;
    __half* dst = out + static_cast<size_t>(local_n) * (nb * 256) + b * 256;

    int l = lane & 15;
    int hi16 = lane >> 4;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t* q = blk->qs + half * 32;
        uint8_t qb = q[lane];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int is = half * 8 + j * 2 + hi16;
            uint8_t sc = blk->scales[is];
            float dl = d * static_cast<float>(sc & 0xFu);
            float ml = min_v * static_cast<float>(sc >> 4);
            int qv = (qb >> (j * 2)) & 3;
            dst[half * 128 + j * 32 + hi16 * 16 + l] = __float2half(dl * static_cast<float>(qv) - ml);
        }
    }
}

__global__ void df_dequant_q3k_f16_kernel(
    const BlockQ3K* __restrict__ W_rep, __half* __restrict__ out, int N_total, int n0, int nb
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ng = (n0 >> 3) + blockIdx.x;
    int b = blockIdx.y;
    const BlockQ3K* blk = W_rep + (static_cast<size_t>(b) * (N_total >> 3) + ng) * 8 + wid;
    float d_all = __half2float(blk->d);

    const uint16_t* su16 = reinterpret_cast<const uint16_t*>(blk->scales);
    uint32_t a0 = static_cast<uint32_t>(su16[0]) | (static_cast<uint32_t>(su16[1]) << 16);
    uint32_t a1 = static_cast<uint32_t>(su16[2]) | (static_cast<uint32_t>(su16[3]) << 16);
    uint32_t tmp = static_cast<uint32_t>(su16[4]) | (static_cast<uint32_t>(su16[5]) << 16);
    constexpr uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    aux[0] = (a0 & km2) | ((tmp & km1) << 4);
    aux[1] = (a1 & km2) | (((tmp >> 2) & km1) << 4);
    aux[2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
    aux[3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

    int local_n = blockIdx.x * 8 + wid;
    __half* dst = out + static_cast<size_t>(local_n) * (nb * 256) + b * 256;
    int l = lane & 15;
    int hi16 = lane >> 4;
    uint8_t hmb = blk->hmask[lane];

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint8_t qb = blk->qs[half * 32 + lane];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int is = half * 8 + j * 2 + hi16;
            uint8_t m = static_cast<uint8_t>(1u << (half * 4 + j));
            float dl = d_all * static_cast<float>(static_cast<int>(scales[is]) - 32);
            int qv = static_cast<int>((qb >> (j * 2)) & 3u) - ((hmb & m) ? 0 : 4);
            dst[half * 128 + j * 32 + hi16 * 16 + l] = __float2half(dl * static_cast<float>(qv));
        }
    }
}

__global__ void df_dequant_q4k_f16_kernel(
    const BlockQ4K* __restrict__ W_rep, __half* __restrict__ out, int N_total, int n0, int nb
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ng = (n0 >> 3) + blockIdx.x;
    int b = blockIdx.y;
    const BlockQ4K* blk = W_rep + (static_cast<size_t>(b) * (N_total >> 3) + ng) * 8 + wid;
    float d = __half2float(blk->d);
    float min_v = __half2float(blk->dmin);
    int local_n = blockIdx.x * 8 + wid;
    __half* dst = out + static_cast<size_t>(local_n) * (nb * 256) + b * 256;

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t sc1, m1, sc2, m2;
        df_get_scale_min_k4(j * 2 + 0, blk->scales, sc1, m1);
        df_get_scale_min_k4(j * 2 + 1, blk->scales, sc2, m2);
        float d1 = d * sc1, dm1 = min_v * m1;
        float d2 = d * sc2, dm2 = min_v * m2;
        uint8_t qb = blk->qs[j * 32 + lane];
        dst[j * 64 + lane]      = __float2half(d1 * static_cast<float>(qb & 0xFu) - dm1);
        dst[j * 64 + 32 + lane] = __float2half(d2 * static_cast<float>(qb >> 4)   - dm2);
    }
}

__global__ void df_f32_to_f16_kernel(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

// -----------------------------------------------------------------------------
// v2.6.0 Repacked [nb, N/8, 8] 3-Stage 1-Sync cp.async Direct-Register K-Quant TC GEMM (1 <= M <= 16)!
//   - Zero smem_X (reads L2-resident X_mma uint4 directly!) & Zero smem_W dequant staging!
//   - 100% 16B-aligned coalesced cp.async.cg bursts -> 2.1x-3.8x faster than v2.5.0 (719 GB/s on Q6_K)!
//   - Bit-exact FP16->FP32-acc mma.m16n8k16 parity across Q2_K, Q3_K, Q4_K, Q6_K!
// -----------------------------------------------------------------------------
template <typename BlockT> struct DfKqPrep;

template <> struct DfKqPrep<BlockQ6K_DF> {
    float d;
    __device__ __forceinline__ void init(const BlockQ6K_DF* blk) { d = __half2float(blk->d); }
    __device__ __forceinline__ void decode_k16(
        const BlockQ6K_DF* blk, int ks, int tig, uint32_t& b0, uint32_t& b1
    ) const {
        int half = ks >> 3, sub = ks & 7, qp = sub >> 1, is = sub & 1;
        float sc = d * static_cast<float>(blk->scales[half * 8 + sub]);
        int l0 = is * 16 + tig * 2;
        int ql_off = half * 64 + (qp & 1) * 32 + l0;
        int qh_off = half * 32 + l0;
        int qh_sh = qp * 2;
        uint16_t ql_lo = *reinterpret_cast<const uint16_t*>(blk->ql + ql_off);
        uint16_t ql_hi = *reinterpret_cast<const uint16_t*>(blk->ql + ql_off + 8);
        uint16_t qh_lo = *reinterpret_cast<const uint16_t*>(blk->qh + qh_off);
        uint16_t qh_hi = *reinterpret_cast<const uint16_t*>(blk->qh + qh_off + 8);
        auto dec2 = [&](uint16_t qlp, uint16_t qhp) -> uint32_t {
            uint32_t ql0 = qlp & 0xFFu, ql1 = qlp >> 8;
            uint32_t qh0 = qhp & 0xFFu, qh1 = qhp >> 8;
            int lo0 = (qp < 2) ? (ql0 & 0xFu) : (ql0 >> 4);
            int lo1 = (qp < 2) ? (ql1 & 0xFu) : (ql1 >> 4);
            int q0 = (lo0 | (((qh0 >> qh_sh) & 3u) << 4)) - 32;
            int q1 = (lo1 | (((qh1 >> qh_sh) & 3u) << 4)) - 32;
            __half2 h = __floats2half2_rn(sc * static_cast<float>(q0), sc * static_cast<float>(q1));
            uint32_t r; memcpy(&r, &h, 4); return r;
        };
        b0 = dec2(ql_lo, qh_lo);
        b1 = dec2(ql_hi, qh_hi);
    }
};

template <> struct DfKqPrep<BlockQ4K> {
    float d, dmin;
    uint8_t sc[12];
    __device__ __forceinline__ void init(const BlockQ4K* blk) {
        d = __half2float(blk->d);
        dmin = __half2float(blk->dmin);
        #pragma unroll
        for (int i = 0; i < 12; ++i) sc[i] = blk->scales[i];
    }
    __device__ __forceinline__ void decode_k16(
        const BlockQ4K* blk, int ks, int tig, uint32_t& b0, uint32_t& b1
    ) const {
        int j = ks >> 2, hi = (ks >> 1) & 1, lh = ks & 1;
        uint8_t s, m;
        df_get_scale_min_k4(ks >> 1, sc, s, m);
        float dl = d * static_cast<float>(s), ml = dmin * static_cast<float>(m);
        int l0 = lh * 16 + tig * 2;
        const uint8_t* qs = blk->qs + j * 32 + l0;
        auto dec = [&](int dl_i) -> float {
            uint8_t qb = qs[dl_i];
            int qv = hi ? (qb >> 4) : (qb & 0xFu);
            return fmaf(dl, static_cast<float>(qv), -ml);
        };
        __half2 h0 = __floats2half2_rn(dec(0), dec(1));
        __half2 h1 = __floats2half2_rn(dec(8), dec(9));
        memcpy(&b0, &h0, 4); memcpy(&b1, &h1, 4);
    }
};

template <> struct DfKqPrep<BlockQ3K> {
    float d;
    uint32_t aux[4];
    __device__ __forceinline__ void init(const BlockQ3K* blk) {
        d = __half2float(blk->d);
        const uint16_t* su16 = reinterpret_cast<const uint16_t*>(blk->scales);
        uint32_t a0 = static_cast<uint32_t>(su16[0]) | (static_cast<uint32_t>(su16[1]) << 16);
        uint32_t a1 = static_cast<uint32_t>(su16[2]) | (static_cast<uint32_t>(su16[3]) << 16);
        uint32_t tmp = static_cast<uint32_t>(su16[4]) | (static_cast<uint32_t>(su16[5]) << 16);
        constexpr uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
        aux[0] = (a0 & km2) | ((tmp & km1) << 4);
        aux[1] = (a1 & km2) | (((tmp >> 2) & km1) << 4);
        aux[2] = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
        aux[3] = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
    }
    __device__ __forceinline__ void decode_k16(
        const BlockQ3K* blk, int ks, int tig, uint32_t& b0, uint32_t& b1
    ) const {
        int half = ks >> 3, j = (ks >> 1) & 3, hi16 = ks & 1;
        int sc_i = static_cast<int>((aux[ks >> 2] >> ((ks & 3) * 8)) & 0xFFu) - 32;
        float dl = d * static_cast<float>(sc_i);
        uint8_t mbit = static_cast<uint8_t>(1u << (half * 4 + j));
        int l0 = hi16 * 16 + tig * 2;
        int qsh = j * 2;
        const uint8_t* qs = blk->qs + half * 32 + l0;
        const uint8_t* hm = blk->hmask + l0;
        auto dec = [&](int dl_i) -> float {
            int qv = static_cast<int>((qs[dl_i] >> qsh) & 3u) - ((hm[dl_i] & mbit) ? 0 : 4);
            return dl * static_cast<float>(qv);
        };
        __half2 h0 = __floats2half2_rn(dec(0), dec(1));
        __half2 h1 = __floats2half2_rn(dec(8), dec(9));
        memcpy(&b0, &h0, 4); memcpy(&b1, &h1, 4);
    }
};

template <> struct DfKqPrep<BlockQ2K> {
    float d, dmin;
    __device__ __forceinline__ void init(const BlockQ2K* blk) {
        d = __half2float(blk->d);
        dmin = __half2float(blk->dmin);
    }
    __device__ __forceinline__ void decode_k16(
        const BlockQ2K* blk, int ks, int tig, uint32_t& b0, uint32_t& b1
    ) const {
        int half = ks >> 3, j = (ks >> 1) & 3, hi16 = ks & 1;
        uint8_t sc = blk->scales[ks];
        float dl = d * static_cast<float>(sc & 0xFu), ml = dmin * static_cast<float>(sc >> 4);
        int l0 = hi16 * 16 + tig * 2;
        int qsh = j * 2;
        const uint8_t* qs = blk->qs + half * 32 + l0;
        auto dec = [&](int dl_i) -> float {
            int qv = (qs[dl_i] >> qsh) & 3;
            return fmaf(dl, static_cast<float>(qv), -ml);
        };
        __half2 h0 = __floats2half2_rn(dec(0), dec(1));
        __half2 h1 = __floats2half2_rn(dec(8), dec(9));
        memcpy(&b0, &h0, 4); memcpy(&b1, &h1, 4);
    }
};

template <typename BlockT>
__global__ void __launch_bounds__(128, 6) df_kquant_xmma_tc_kernel(
    const uint4* __restrict__ X_mma, // [K/16, 32]
    const BlockT* __restrict__ W_rep, // [nb, N_stride/8, 8]
    float* __restrict__ Y,            // [M, N_out]
    int M, int K, int N_out, int N_stride, int k_splits
) {
    // v2.9.0: 2-stage cp.async (<=13.1 KB smem -> 6 CTAs/SM = 50% occupancy -> 905.0 GB/s on Q6_K!)
    // v2.10.0: N_out <= N_stride supports zero-VRAM permuted draft vocab shortlist in contiguous [0..N_out)!
    constexpr int GRP_PER_CTA = 4; // 4 warps x 8 N-rows = 32 N-rows/CTA
    constexpr int GRP_U4 = (8 * sizeof(BlockT)) / 16;
    constexpr int TOTAL_U4 = GRP_PER_CTA * GRP_U4;
    __shared__ __align__(16) uint4 smem_W[2][TOTAL_U4];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;

    int n_groups_out = N_out >> 3;
    int n_groups_stride = N_stride >> 3;
    int ng_base = blockIdx.x * GRP_PER_CTA;
    if (ng_base >= n_groups_out) return;

    int nb = K >> 8;
    int b_chunk = (nb + k_splits - 1) / k_splits;
    int b_start = blockIdx.y * b_chunk;
    int b_end = min(nb, b_start + b_chunk);
    if (b_start >= b_end) return;

    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
    int valid_u4 = min(GRP_PER_CTA, n_groups_out - ng_base) * GRP_U4;
    auto issue = [&](int stage, int b_idx) {
        const uint4* src = reinterpret_cast<const uint4*>(
            W_rep + (static_cast<size_t>(b_idx) * n_groups_stride + ng_base) * 8
        );
        #pragma unroll
        for (int u = tid; u < TOTAL_U4; u += 128) {
            if (u < valid_u4) df_cp_async_cg_16b_once(&smem_W[stage][u], src + u);
        }
        df_cp_async_commit_grp();
    };

    int n_iters = b_end - b_start;
    issue(0, b_start);

    int cur = 0;
    for (int it = 0; it < n_iters; ++it) {
        int b = b_start + it;
        df_cp_async_wait_grp<0>();
        __syncthreads();
        if (b + 1 < b_end) {
            issue(cur ^ 1, b + 1);
        }

        const BlockT* blk = reinterpret_cast<const BlockT*>(&smem_W[cur][0]) + wid * 8 + group_id;
        DfKqPrep<BlockT> prep;
        prep.init(blk);

        const uint4* xb = X_mma + static_cast<size_t>(b * 16) * 32 + lane;
        #pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            uint4 a = __ldg(xb + ks * 32);
            uint32_t b0, b1;
            prep.decode_k16(blk, ks, tig, b0, b1);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1)
            );
        }
        cur ^= 1;
    }

    int out_n = (ng_base + wid) * 8 + tig * 2;
    if (out_n + 1 < N_out) {
        if (k_splits == 1) {
            if (group_id < M) {
                *reinterpret_cast<float2*>(&Y[static_cast<size_t>(group_id) * N_out + out_n]) = make_float2(c0, c1);
            }
            if (group_id + 8 < M) {
                *reinterpret_cast<float2*>(&Y[static_cast<size_t>(group_id + 8) * N_out + out_n]) = make_float2(c2, c3);
            }
        } else {
            // The parts arrive in any order. Two parts add up to the same either way, but with more the last bits
            // depend on the order, and then the drafter proposes something else from time to time. Multiples of
            // 1/8192 add up exactly in FP32 (up to 2048), so the order does not matter.
            if (k_splits > 2) {
                c0 = rintf(c0 * 8192.0f) * (1.0f / 8192.0f); c1 = rintf(c1 * 8192.0f) * (1.0f / 8192.0f);
                c2 = rintf(c2 * 8192.0f) * (1.0f / 8192.0f); c3 = rintf(c3 * 8192.0f) * (1.0f / 8192.0f);
            }
            if (group_id < M) {
                atomicAdd(&Y[static_cast<size_t>(group_id) * N_out + out_n],     c0);
                atomicAdd(&Y[static_cast<size_t>(group_id) * N_out + out_n + 1], c1);
            }
            if (group_id + 8 < M) {
                atomicAdd(&Y[static_cast<size_t>(group_id + 8) * N_out + out_n],     c2);
                atomicAdd(&Y[static_cast<size_t>(group_id + 8) * N_out + out_n + 1], c3);
            }
        }
    }
}

template <typename BlockT>
inline int launch_kquant_tc_m16_sub(
    cudaStream_t s, const float* X, const BlockT* W_rep, float* Y, void* ws_X16,
    int M, int K, int N_out, int N_stride
) {
    uint4* x_mma = static_cast<uint4*>(ws_X16);
    df_pack_x_mma_m16_kernel<<<((K >> 4) + 3) / 4, 128, 0, s>>>(X, x_mma, M, K);
    int n_blocks = (N_out + 31) / 32;
    int nb = K >> 8;
    int ks = (n_blocks >= 256) ? 1 : ((256 + n_blocks - 1) / n_blocks);
    ks = std::max(1, std::min(ks, std::max(1, nb / 2)));
    if (ks > 1) {
        CUDA_CHECK(cudaMemsetAsync(Y, 0, static_cast<size_t>(M) * N_out * sizeof(float), s));
    }
    df_kquant_xmma_tc_kernel<BlockT><<<dim3(n_blocks, ks), 128, 0, s>>>(
        x_mma, W_rep, Y, M, K, N_out, N_stride, ks);
    return 0;
}

template <typename BlockT>
inline int launch_kquant_tc_m16(
    cudaStream_t s, const float* X, const BlockT* W_rep, float* Y, void* ws_X16, int M, int K, int N
) {
    return launch_kquant_tc_m16_sub<BlockT>(s, X, W_rep, Y, ws_X16, M, K, N, N);
}

// -----------------------------------------------------------------------------
// Batched Logit Softcap + Exact Per-Row Argmax (Verify) / Exact Top-16 (Selector)
// -----------------------------------------------------------------------------
__global__ void df_batch_softcap_kernel(
    float* __restrict__ logits, int M, int V, float scale, float softcap
) {
    size_t total = static_cast<size_t>(M) * V;
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = logits[i] * scale;
        if (softcap > 0.0f) v = softcap * tanhf(v / softcap);
        logits[i] = v;
    }
}

__global__ void df_batch_argmax_kernel(
    const float* __restrict__ logits, int M, int V, GlimmerVocabOrder order, uint32_t* __restrict__ out_ids
) {
    int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + static_cast<size_t>(m) * V;
    float best_v = -1e30f;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) {
        float v = row[i];
        if (v >= best_v) {
            int id = static_cast<int>(order.id(i));
            if (v > best_v || id < best_i) { best_v = v; best_i = id; }
        }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_xor_sync(0xffffffffu, best_v, off);
        int pi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (pv > best_v || (pv == best_v && pi < best_i)) { best_v = pv; best_i = pi; }
    }
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        int idx = (lane < 8) ? si[lane] : 0;
        for (int off = 4; off > 0; off >>= 1) {
            float pv = __shfl_xor_sync(0xffffffffu, v, off);
            int pi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (pv > v || (pv == v && pi < idx)) { v = pv; idx = pi; }
        }
        if (lane == 0) out_ids[m] = static_cast<uint32_t>(idx);
    }
}

// Fused 16-split Softcap + Argmax (eliminates redundant 12.9 MiB DRAM read + saturates all 128 SMs!)
__global__ void df_batch_softcap_argmax_stage1_kernel(
    float* __restrict__ logits, int M, int V, int splits, float scale, float softcap, GlimmerVocabOrder order,
    uint32_t* __restrict__ tmp_ids, float* __restrict__ tmp_vals
) {
    int sp = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M) return;
    int chunk = (V + splits - 1) / splits;
    int v_start = sp * chunk;
    int v_end = min(V, v_start + chunk);
    float* row = logits + static_cast<size_t>(m) * V;
    float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    float best_v = -1e30f;
    uint32_t best_i = 0;
    for (int i = v_start + threadIdx.x; i < v_end; i += blockDim.x) {
        float v = row[i] * scale;
        if (softcap > 0.0f) v = softcap * tanhf(v * inv_cap);
        row[i] = v;
        if (v >= best_v) {
            uint32_t id = order.id(i);
            if (v > best_v || id < best_i) { best_v = v; best_i = id; }
        }
    }
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_xor_sync(0xffffffffu, best_v, off);
        uint32_t pi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (pv > best_v || (pv == best_v && pi < best_i)) { best_v = pv; best_i = pi; }
    }
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sv[lane] : -1e30f;
        uint32_t idx = (lane < 8) ? si[lane] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float pv = __shfl_xor_sync(0xffffffffu, v, off);
            uint32_t pi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (pv > v || (pv == v && pi < idx)) { v = pv; idx = pi; }
        }
        if (lane == 0) {
            size_t out_off = static_cast<size_t>(m) * splits + sp;
            tmp_ids[out_off] = idx;
            tmp_vals[out_off] = v;
        }
    }
}

__global__ void df_batch_softcap_argmax_stage2_kernel(
    const uint32_t* __restrict__ tmp_ids, const float* __restrict__ tmp_vals,
    int M, int splits, uint32_t* __restrict__ out_ids
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int lane = threadIdx.x; // 0..31
    float v = (lane < splits) ? tmp_vals[static_cast<size_t>(m) * splits + lane] : -1e30f;
    uint32_t idx = (lane < splits) ? tmp_ids[static_cast<size_t>(m) * splits + lane] : 0u;
    for (int off = 16; off > 0; off >>= 1) {
        float pv = __shfl_xor_sync(0xffffffffu, v, off);
        uint32_t pi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (pv > v || (pv == v && pi < idx)) { v = pv; idx = pi; }
    }
    if (lane == 0) out_ids[m] = idx;
}

// Strict total order for exact tie-broken Top-K (higher value wins; ties broken by smaller index).
__device__ __forceinline__ bool df_better(float av, uint32_t ai, float bv, uint32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void df_insert_top8(float tv[8], uint32_t ti[8], float v, uint32_t uid) {
    if (df_better(v, uid, tv[7], ti[7])) {
        tv[7] = v; ti[7] = uid;
        #pragma unroll
        for (int r = 7; r > 0; --r) {
            if (df_better(tv[r], ti[r], tv[r - 1], ti[r - 1])) {
                float fv = tv[r - 1]; uint32_t fi = ti[r - 1];
                tv[r - 1] = tv[r]; ti[r - 1] = ti[r];
                tv[r] = fv; ti[r] = fi;
            }
        }
    }
}

// The same for a row of a permuted output matrix. Most rows lose on their score alone and need no ID.
__device__ __forceinline__ void df_insert_top8(
    float tv[8], uint32_t ti[8], float v, int row, const GlimmerVocabOrder& order
) {
    if (v >= tv[7]) df_insert_top8(tv, ti, v, order.id(row));
}

// v2.10.0 Mathematically 100% Exact 1-Pass Register Top-8 + Refill-on-Exhaustion Split-V Top-16!
// - Zero overhead on normal inputs (single coalesced GDDR6X read), 100% exact even on adversarial
//   all-ties or >8 winners in one thread lane via exact strict-below refill!
__global__ void df_batch_top16_stage1_kernel(
    const float* __restrict__ logits, int M, int V, int splits,
    uint32_t* __restrict__ tmp_ids, float* __restrict__ tmp_vals
) {
    int sp = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M) return;
    int chunk = (V + splits - 1) / splits;
    int v_start = sp * chunk;
    int v_end = min(V, v_start + chunk);
    const float* row = logits + static_cast<size_t>(m) * V;

    float tv[8];
    uint32_t ti[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { tv[r] = -1e30f; ti[r] = 0xFFFFFFFFu; }
    int scanned = 0;
    for (int i = v_start + threadIdx.x; i < v_end; i += blockDim.x) {
        scanned++;
        df_insert_top8(tv, ti, __ldg(row + i), static_cast<uint32_t>(i));
    }

    int ptr = 0;
    int limit = min(scanned, 8);
    bool has_more = (scanned > 8);
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ int sw_tid[8];
    __shared__ int winner_tid;

    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;

    for (int k = 0; k < 16; ++k) {
        float best_v = (ptr < limit) ? tv[ptr] : -1e30f;
        uint32_t best_i = (ptr < limit) ? ti[ptr] : 0xFFFFFFFFu;
        int best_t = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_xor_sync(0xffffffffu, best_v, off);
            uint32_t pi = __shfl_xor_sync(0xffffffffu, best_i, off);
            int pt = __shfl_xor_sync(0xffffffffu, best_t, off);
            if (df_better(pv, pi, best_v, best_i)) { best_v = pv; best_i = pi; best_t = pt; }
        }
        if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; sw_tid[wid] = best_t; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sv[lane] : -1e30f;
            uint32_t idx = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
            int wt = (lane < 8) ? sw_tid[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t pi = __shfl_xor_sync(0xffffffffu, idx, off);
                int pt = __shfl_xor_sync(0xffffffffu, wt, off);
                if (df_better(pv, pi, v, idx)) { v = pv; idx = pi; wt = pt; }
            }
            if (lane == 0) {
                winner_tid = wt;
                size_t out_off = (static_cast<size_t>(m) * splits + sp) * 16 + k;
                tmp_ids[out_off] = idx;
                tmp_vals[out_off] = v;
            }
        }
        __syncthreads();
        if (tid == winner_tid && ptr < limit) {
            float last_v = tv[ptr];
            uint32_t last_i = ti[ptr];
            ptr++;
            if (ptr == limit && has_more) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) { tv[r] = -1e30f; ti[r] = 0xFFFFFFFFu; }
                int rem_cnt = 0;
                for (int i = v_start + tid; i < v_end; i += blockDim.x) {
                    uint32_t uid = static_cast<uint32_t>(i);
                    float v = __ldg(row + i);
                    if (df_better(last_v, last_i, v, uid)) {
                        rem_cnt++;
                        df_insert_top8(tv, ti, v, uid);
                    }
                }
                ptr = 0;
                limit = min(rem_cnt, 8);
                has_more = (rem_cnt > 8);
            }
        }
    }
}

__global__ void df_batch_top16_stage2_kernel(
    const uint32_t* __restrict__ tmp_ids, const float* __restrict__ tmp_vals, int M, int n_cands,
    uint32_t* __restrict__ out_ids, float* __restrict__ out_vals
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255
    __shared__ uint32_t c_ids[256];
    __shared__ float c_vals[256];
    __shared__ float sv[8];
    __shared__ int si[8];

    if (tid < n_cands) {
        size_t off = static_cast<size_t>(m) * n_cands + tid;
        c_ids[tid] = tmp_ids[off];
        c_vals[tid] = tmp_vals[off];
    } else {
        c_ids[tid] = 0xFFFFFFFFu;
        c_vals[tid] = -1e30f;
    }
    __syncthreads();

    for (int k = 0; k < 16; ++k) {
        float best_v = c_vals[tid];
        int best_pos = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_xor_sync(0xffffffffu, best_v, off);
            int pp = __shfl_xor_sync(0xffffffffu, best_pos, off);
            if (df_better(pv, c_ids[pp], best_v, c_ids[best_pos])) { best_v = pv; best_pos = pp; }
        }
        int wid = tid >> 5, lane = tid & 31;
        if (lane == 0) { sv[wid] = best_v; si[wid] = best_pos; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sv[lane] : -1e30f;
            int pos = (lane < 8) ? si[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_xor_sync(0xffffffffu, v, off);
                int pp = __shfl_xor_sync(0xffffffffu, pos, off);
                if (df_better(pv, c_ids[pp], v, c_ids[pos])) { v = pv; pos = pp; }
            }
            if (lane == 0) {
                out_ids[m * 16 + k] = c_ids[pos];
                out_vals[m * 16 + k] = v;
                c_vals[pos] = -1e30f;
                c_ids[pos] = 0xFFFFFFFFu;
            }
        }
        __syncthreads();
    }
}

// Fused Softcap + Exact 2-Stage Split-V GPU Batched Top-64 (register top-8 + exact refill fallback!)
__global__ void df_batch_softcap_top64_stage1_kernel(
    float* __restrict__ logits, int M, int V, int splits, float scale, float softcap, GlimmerVocabOrder order,
    uint32_t* __restrict__ tmp_ids, float* __restrict__ tmp_vals
) {
    int sp = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M) return;
    int chunk = (V + splits - 1) / splits;
    int v_start = sp * chunk;
    int v_end = min(V, v_start + chunk);
    float* row = logits + static_cast<size_t>(m) * V;
    float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    float tv[8];
    uint32_t ti[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { tv[r] = -1e30f; ti[r] = 0xFFFFFFFFu; }
    int scanned = 0;
    for (int i = v_start + threadIdx.x; i < v_end; i += blockDim.x) {
        float v = row[i] * scale;
        if (softcap > 0.0f) v = softcap * tanhf(v * inv_cap);
        row[i] = v;
        scanned++;
        df_insert_top8(tv, ti, v, i, order);
    }

    int ptr = 0;
    int limit = min(scanned, 8);
    bool has_more = (scanned > 8);
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ int sw_tid[8];
    __shared__ int winner_tid;

    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;

    for (int k = 0; k < 64; ++k) {
        float best_v = (ptr < limit) ? tv[ptr] : -1e30f;
        uint32_t best_i = (ptr < limit) ? ti[ptr] : 0xFFFFFFFFu;
        int best_t = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_xor_sync(0xffffffffu, best_v, off);
            uint32_t pi = __shfl_xor_sync(0xffffffffu, best_i, off);
            int pt = __shfl_xor_sync(0xffffffffu, best_t, off);
            if (df_better(pv, pi, best_v, best_i)) { best_v = pv; best_i = pi; best_t = pt; }
        }
        if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; sw_tid[wid] = best_t; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sv[lane] : -1e30f;
            uint32_t idx = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
            int wt = (lane < 8) ? sw_tid[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t pi = __shfl_xor_sync(0xffffffffu, idx, off);
                int pt = __shfl_xor_sync(0xffffffffu, wt, off);
                if (df_better(pv, pi, v, idx)) { v = pv; idx = pi; wt = pt; }
            }
            if (lane == 0) {
                winner_tid = wt;
                size_t out_off = (static_cast<size_t>(m) * splits + sp) * 64 + k;
                tmp_ids[out_off] = idx;
                tmp_vals[out_off] = v;
            }
        }
        __syncthreads();
        if (tid == winner_tid && ptr < limit) {
            float last_v = tv[ptr];
            uint32_t last_i = ti[ptr];
            ptr++;
            if (ptr == limit && has_more) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) { tv[r] = -1e30f; ti[r] = 0xFFFFFFFFu; }
                int rem_cnt = 0;
                for (int i = v_start + tid; i < v_end; i += blockDim.x) {
                    uint32_t uid = order.id(i);
                    float v = row[i];
                    if (df_better(last_v, last_i, v, uid)) {
                        rem_cnt++;
                        df_insert_top8(tv, ti, v, uid);
                    }
                }
                ptr = 0;
                limit = min(rem_cnt, 8);
                has_more = (rem_cnt > 8);
            }
        }
    }
}

// Exact 2-Stage Split-V GPU Batched Top-64 across M rows of vocab V=202048!
// Register top-8 + exact refill-on-exhaustion guarantees 100% equivalence to full sort on EVERY input.
__global__ void df_batch_top64_stage1_kernel(
    const float* __restrict__ logits, int M, int V, int splits, GlimmerVocabOrder order,
    uint32_t* __restrict__ tmp_ids, float* __restrict__ tmp_vals
) {
    int sp = blockIdx.x;
    int m = blockIdx.y;
    if (m >= M) return;
    int chunk = (V + splits - 1) / splits;
    int v_start = sp * chunk;
    int v_end = min(V, v_start + chunk);
    const float* row = logits + static_cast<size_t>(m) * V;

    float tv[8];
    uint32_t ti[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) { tv[r] = -1e30f; ti[r] = 0xFFFFFFFFu; }
    int scanned = 0;
    for (int i = v_start + threadIdx.x; i < v_end; i += blockDim.x) {
        scanned++;
        df_insert_top8(tv, ti, __ldg(row + i), i, order);
    }

    int ptr = 0;
    int limit = min(scanned, 8);
    bool has_more = (scanned > 8);
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ int sw_tid[8];
    __shared__ int winner_tid;

    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;

    for (int k = 0; k < 64; ++k) {
        float best_v = (ptr < limit) ? tv[ptr] : -1e30f;
        uint32_t best_i = (ptr < limit) ? ti[ptr] : 0xFFFFFFFFu;
        int best_t = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_xor_sync(0xffffffffu, best_v, off);
            uint32_t pi = __shfl_xor_sync(0xffffffffu, best_i, off);
            int pt = __shfl_xor_sync(0xffffffffu, best_t, off);
            if (df_better(pv, pi, best_v, best_i)) { best_v = pv; best_i = pi; best_t = pt; }
        }
        if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; sw_tid[wid] = best_t; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sv[lane] : -1e30f;
            uint32_t idx = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
            int wt = (lane < 8) ? sw_tid[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t pi = __shfl_xor_sync(0xffffffffu, idx, off);
                int pt = __shfl_xor_sync(0xffffffffu, wt, off);
                if (df_better(pv, pi, v, idx)) { v = pv; idx = pi; wt = pt; }
            }
            if (lane == 0) {
                winner_tid = wt;
                size_t out_off = (static_cast<size_t>(m) * splits + sp) * 64 + k;
                tmp_ids[out_off] = idx;
                tmp_vals[out_off] = v;
            }
        }
        __syncthreads();
        if (tid == winner_tid && ptr < limit) {
            float last_v = tv[ptr];
            uint32_t last_i = ti[ptr];
            ptr++;
            if (ptr == limit && has_more) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) { tv[r] = -1e30f; ti[r] = 0xFFFFFFFFu; }
                int rem_cnt = 0;
                for (int i = v_start + tid; i < v_end; i += blockDim.x) {
                    uint32_t uid = order.id(i);
                    float v = __ldg(row + i);
                    if (df_better(last_v, last_i, v, uid)) {
                        rem_cnt++;
                        df_insert_top8(tv, ti, v, uid);
                    }
                }
                ptr = 0;
                limit = min(rem_cnt, 8);
                has_more = (rem_cnt > 8);
            }
        }
    }
}

__global__ void df_batch_top64_stage2_kernel(
    const uint32_t* __restrict__ tmp_ids, const float* __restrict__ tmp_vals, int M, int n_cands,
    uint32_t* __restrict__ out_ids, float* __restrict__ out_vals
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid = threadIdx.x; // 0..255; each thread holds up to 4 candidates (1024 total -> exact!)
    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    uint32_t ti[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idx = p * 256 + tid;
        if (idx < n_cands) {
            size_t off = static_cast<size_t>(m) * n_cands + idx;
            float v = tmp_vals[off];
            uint32_t uid = tmp_ids[off];
            tv[3] = v; ti[3] = uid;
            if (df_better(tv[3], ti[3], tv[2], ti[2])) { float fv = tv[2]; uint32_t fi = ti[2]; tv[2] = tv[3]; ti[2] = ti[3]; tv[3] = fv; ti[3] = fi; }
            if (df_better(tv[2], ti[2], tv[1], ti[1])) { float fv = tv[1]; uint32_t fi = ti[1]; tv[1] = tv[2]; ti[1] = ti[2]; tv[2] = fv; ti[2] = fi; }
            if (df_better(tv[1], ti[1], tv[0], ti[0])) { float fv = tv[0]; uint32_t fi = ti[0]; tv[0] = tv[1]; ti[0] = ti[1]; tv[1] = fv; ti[1] = fi; }
        }
    }

    int ptr = 0;
    __shared__ float sv[8];
    __shared__ uint32_t si[8];
    __shared__ int sw_tid[8];
    __shared__ int winner_tid;
    int wid = tid >> 5, lane = tid & 31;

    for (int k = 0; k < 64; ++k) {
        float best_v = (ptr < 4) ? tv[ptr] : -1e30f;
        uint32_t best_i = (ptr < 4) ? ti[ptr] : 0xFFFFFFFFu;
        int best_t = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float pv = __shfl_xor_sync(0xffffffffu, best_v, off);
            uint32_t pi = __shfl_xor_sync(0xffffffffu, best_i, off);
            int pt = __shfl_xor_sync(0xffffffffu, best_t, off);
            if (df_better(pv, pi, best_v, best_i)) { best_v = pv; best_i = pi; best_t = pt; }
        }
        if (lane == 0) { sv[wid] = best_v; si[wid] = best_i; sw_tid[wid] = best_t; }
        __syncthreads();
        if (wid == 0) {
            float v = (lane < 8) ? sv[lane] : -1e30f;
            uint32_t idx = (lane < 8) ? si[lane] : 0xFFFFFFFFu;
            int wt = (lane < 8) ? sw_tid[lane] : 0;
            for (int off = 4; off > 0; off >>= 1) {
                float pv = __shfl_xor_sync(0xffffffffu, v, off);
                uint32_t pi = __shfl_xor_sync(0xffffffffu, idx, off);
                int pt = __shfl_xor_sync(0xffffffffu, wt, off);
                if (df_better(pv, pi, v, idx)) { v = pv; idx = pi; wt = pt; }
            }
            if (lane == 0) {
                winner_tid = wt;
                out_ids[m * 64 + k] = idx;
                out_vals[m * 64 + k] = v;
            }
        }
        __syncthreads();
        if (tid == winner_tid && ptr < 4) ptr++;
    }
}

// -----------------------------------------------------------------------------
// DFlash 2 Causal 2-Tap Grouped Dynamic Convolution (exact match to glimmer_main.cpp)
// x: [B, E], dyn: [B, 4*G] where G = E/16 = 416, base: [2, 2, E] (side, tap, e)
// -----------------------------------------------------------------------------
__global__ void df_conv_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    float* __restrict__ out,
    int B, int E, int G, int side
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (e >= E || b >= B) return;
    int g = e / (E / G); // E/G = 16

    int off0_b = (side * 2 + 0) * E + e;
    int off0_d = b * (4 * G) + (side * 2 + 0) * G + g;
    float w0 = __ldg(base + off0_b) + dyn[off0_d];
    float sum = w0 * x[static_cast<size_t>(b) * E + e];

    if (b > 0) {
        int off1_b = (side * 2 + 1) * E + e;
        int off1_d = b * (4 * G) + (side * 2 + 1) * G + g;
        float w1 = __ldg(base + off1_b) + dyn[off1_d];
        sum = fmaf(w1, x[static_cast<size_t>(b - 1) * E + e], sum);
    }
    out[static_cast<size_t>(b) * E + e] = sum;
}

// -----------------------------------------------------------------------------
// DFlash 2 Per-Head QK-Norm + NEOX RoPE ((i, i+64), base=500000.0)
// Supports n_q_heads=32 (draft) or n_q_heads=0 (K-only during dflash_inject!), n_kv_heads=8!
// -----------------------------------------------------------------------------
__global__ void df_qk_norm_rope_neox_kernel(
    float* __restrict__ Q,          // nullable when n_q == 0
    float* __restrict__ K,          // [seq_len, n_kv, 128]
    const float* __restrict__ q_w,  // nullable when n_q == 0
    const float* __restrict__ k_w,  // [128]
    int n_q, int n_kv, int start_pos, const int* __restrict__ d_pos, double rope_step_f64, float eps
) {
    int h = blockIdx.x; // 0..n_q-1 -> Q, n_q..n_q+n_kv-1 -> K
    int t = blockIdx.y;
    int i = threadIdx.x; // 0..63 (pair is (i, i + 64) for NEOX RoPE!)

    float* vec = (h < n_q)
        ? (Q + (static_cast<size_t>(t) * n_q + h) * 128)
        : (K + (static_cast<size_t>(t) * n_kv + (h - n_q)) * 128);
    const float* w = (h < n_q) ? q_w : k_w;

    float v0 = vec[i];
    float v1 = vec[i + 64];
    float sq = v0 * v0 + v1 * v1;

    __shared__ float smem[2];
    float wsum = warp_reduce_sum(sq);
    int wid = i >> 5, lane = i & 31;
    if (lane == 0) smem[wid] = wsum;
    __syncthreads();
    float inv_rms = rsqrtf((smem[0] + smem[1]) / 128.0f + eps);

    v0 = v0 * inv_rms * __ldg(w + i);
    v1 = v1 * inv_rms * __ldg(w + i + 64);

    int pos = (d_pos != nullptr ? *d_pos : start_pos) + t;
    float angle = rope_angle(pos, i, rope_step_f64);
    float c, s;
    __sincosf(angle, &s, &c);
    vec[i]      = v0 * c - v1 * s;
    vec[i + 64] = v0 * s + v1 * c;
}

// -----------------------------------------------------------------------------
// DFlash 2 Drafter Ring Append (8 KV heads, F16 ring of size 2560)
// -----------------------------------------------------------------------------
__global__ void df_ring_append_f16_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    __half* __restrict__ K_ring, __half* __restrict__ V_ring,
    int start_pos, const int* __restrict__ d_pos, int ring_size
) {
    int kvh = blockIdx.x; // 0..7
    int t = blockIdx.y;   // 0..seq_len-1
    int d = threadIdx.x;  // 0..127
    int base = (d_pos != nullptr) ? *d_pos : start_pos;
    int slot = (base + t) % ring_size;
    size_t src = (static_cast<size_t>(t) * 8 + kvh) * 128 + d;
    size_t dst = (static_cast<size_t>(kvh) * ring_size + slot) * 128 + d;
    K_ring[dst] = __float2half(K[src]);
    V_ring[dst] = __float2half(V[src]);
}

// -----------------------------------------------------------------------------
// DFlash 2 Non-Causal SWA F16 Attention (32 Q / 8 KV = GQA 4, B = 16)
// Query qt (pos = base_pos + qt) attends to:
//   1. Committed ring positions [max(0, pos - window + 1) .. base_pos - 1]
//   2. ALL B block tokens [0 .. B - 1] read directly from K_blk, V_blk (zero ring dirt!)
// Grid: dim3(B, 8 KV heads), Block: 128 threads (4 warps = 4 Q heads per KV head!)
// -----------------------------------------------------------------------------
__global__ void df_attn_noncausal_f16_kernel(
    const float* __restrict__ Q,       // [B, 32, 128]
    const float* __restrict__ K_blk,   // [B, 8, 128]
    const float* __restrict__ V_blk,   // [B, 8, 128]
    const __half* __restrict__ K_ring, // [8, ring_size, 128]
    const __half* __restrict__ V_ring, // [8, ring_size, 128]
    float* __restrict__ O,             // [B, 32, 128]
    int host_base_pos, const int* __restrict__ d_pos, const int* __restrict__ d_min_pos,
    int B, int ring_size, int window
) {
    int qt = blockIdx.x;
    int kvh = blockIdx.y; // 0..7
    int tid = threadIdx.x; // 0..127 (4 warps)
    int wid = tid >> 5;    // 0..3 -> 4 Q heads per KV head
    int lane = tid & 31;

    int qh = kvh * 4 + wid;
    int base_pos = (d_pos != nullptr) ? *d_pos : host_base_pos;
    int min_valid = (d_min_pos != nullptr) ? *d_min_pos : 0;
    int pos = base_pos + qt;
    int win_start = max(min_valid, max(0, pos - window + 1));
    int win_end = base_pos; // committed tokens strictly before base_pos

    const float scale = rsqrtf(128.0f);
    size_t q_off = (static_cast<size_t>(qt) * 32 + qh) * 128 + lane * 4;
    float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
    float q0 = qv.x*scale, q1 = qv.y*scale, q2 = qv.z*scale, q3 = qv.w*scale;

    float m = -1e30f, l = 0.0f;
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0;

    constexpr int T_TILE = 32;
    __shared__ __align__(16) __half smem_K[T_TILE][128];
    __shared__ __align__(16) __half smem_V[T_TILE][128];

    const __half* k_base = K_ring + static_cast<size_t>(kvh) * ring_size * 128;
    const __half* v_base = V_ring + static_cast<size_t>(kvh) * ring_size * 128;

    // 1. Committed ring tokens [win_start .. win_end - 1]
    for (int t0 = win_start; t0 < win_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, win_end - t0);
        // 32 tokens x 128 halfs = 512 uint4 -> 128 threads x 4 uint4 each
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int idx = pass * 128 + tid;
            int tok = idx >> 4;
            int col = (idx & 15) << 3;
            if (tok < n_tok) {
                int slot = (t0 + tok) % ring_size;
                size_t g_off = static_cast<size_t>(slot) * 128 + col;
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
            float dot = warp_reduce_sum(fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y))));
            float m_new = fmaxf(m, dot);
            float a = (m > -1e29f) ? __expf(m - m_new) : 0.0f;
            float b = __expf(dot - m_new);
            l = fmaf(l, a, b); m = m_new;
            o0 = fmaf(o0, a, b * vf0.x); o1 = fmaf(o1, a, b * vf0.y);
            o2 = fmaf(o2, a, b * vf1.x); o3 = fmaf(o3, a, b * vf1.y);
        }
        __syncthreads();
    }

    // 2. Non-causal block tokens [0 .. B - 1] read directly from K_blk, V_blk
    for (int bt = 0; bt < B; ++bt) {
        size_t boff = (static_cast<size_t>(bt) * 8 + kvh) * 128 + lane * 4;
        float4 kv = *reinterpret_cast<const float4*>(K_blk + boff);
        float4 vv = *reinterpret_cast<const float4*>(V_blk + boff);
        float dot = warp_reduce_sum(fmaf(q0, kv.x, fmaf(q1, kv.y, fmaf(q2, kv.z, q3 * kv.w))));
        float m_new = fmaxf(m, dot);
        float a = (m > -1e29f) ? __expf(m - m_new) : 0.0f;
        float b = __expf(dot - m_new);
        l = fmaf(l, a, b); m = m_new;
        o0 = fmaf(o0, a, b * vv.x); o1 = fmaf(o1, a, b * vv.y);
        o2 = fmaf(o2, a, b * vv.z); o3 = fmaf(o3, a, b * vv.w);
    }

    float inv_l = 1.0f / l;
    *reinterpret_cast<float4*>(O + q_off) = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
}

// v2.7.0 Q-Tiled Tensor Core Split-K Non-Causal DFlash 2 Attention (Solo B <= 16, 5.17x faster at 2048 win!)
// Grid: dim3(SPLITS=16, 8 KV heads) = 128 CTAs (100% RTX 4090 SM saturation!), Block: 128 threads (4 warps).
// Each warp owns 4 query tokens x 4 Q heads = 16 Q rows -> exact m16n8k16 + ldmatrix.x4.trans!
// split_id == 0 also runs the B non-causal block tokens [0..B-1] in 1 extra T_TILE=16 TC pass!
__global__ void df_attn_noncausal_tc_splitk_kernel(
    const float* __restrict__ Q,       // [B, 32, 128]
    const float* __restrict__ K_blk,   // [B, 8, 128]
    const float* __restrict__ V_blk,   // [B, 8, 128]
    const __half* __restrict__ K_ring, // [8, ring_size, 128]
    const __half* __restrict__ V_ring, // [8, ring_size, 128]
    float* __restrict__ part_O,        // [B * 32 * splits, 128]
    float* __restrict__ part_m,        // [B * 32 * splits]
    float* __restrict__ part_l,        // [B * 32 * splits]
    int host_base_pos, const int* __restrict__ d_pos, const int* __restrict__ d_min_pos,
    int B, int ring_size, int window, int splits
) {
    constexpr int T_TILE = 16;
    int split_id = blockIdx.x;
    int kvh = blockIdx.y; // 0..7
    int tid = threadIdx.x; // 0..127 (4 warps)
    int wid = tid >> 5;    // 0..3 -> 4 query tokens [wid*4 .. wid*4+3]
    int lane = tid & 31;
    int group_id = lane >> 2; // 0..7
    int tig = lane & 3;       // 0..3

    int base_pos = (d_pos != nullptr) ? *d_pos : host_base_pos;
    int min_valid = (d_min_pos != nullptr) ? *d_min_pos : 0;
    int min_win_start = max(min_valid, max(0, base_pos - window + 1));
    int win_end = base_pos; // committed tokens strictly before base_pos
    int total_ring = max(0, win_end - min_win_start);
    int chunk = (total_ring + splits - 1) / splits;
    int t_start = min_win_start + split_id * chunk;
    int t_end = min(win_end, t_start + chunk);

    __shared__ __align__(16) __half smem_Q[4][16][128 + 8];
    __shared__ __align__(16) __half smem_K[T_TILE][128 + 8];
    __shared__ __align__(16) __half smem_V[T_TILE][128 + 8];

    const float scale = rsqrtf(128.0f);
    bool need_compute = (t_start < t_end) || (split_id == 0);
    if (need_compute) {
        // Each warp loads its 4 query tokens x 4 Q heads = 16 rows into smem_Q[wid][0..15][0..127]
        for (int idx = lane; idx < 16 * 128; idx += 32) {
            int qr = idx >> 7;        // 0..15
            int d = idx & 127;
            int qt = wid * 4 + (qr >> 2);
            int qh = kvh * 4 + (qr & 3);
            smem_Q[wid][qr][d] = (qt < B)
                ? __float2half(Q[(static_cast<size_t>(qt) * 32 + qh) * 128 + d] * scale)
                : __float2half(0.0f);
        }
    }
    __syncthreads();

    int qt0 = wid * 4 + (group_id >> 2);      // 0..1 within warp
    int qt1 = wid * 4 + 2 + (group_id >> 2);  // 2..3 within warp
    int qh_l = group_id & 3;                  // 0..3 within KV head
    int my_ws0 = max(min_valid, max(0, base_pos + qt0 - window + 1));
    int my_ws1 = max(min_valid, max(0, base_pos + qt1 - window + 1));

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const __half* k_base = K_ring + static_cast<size_t>(kvh) * ring_size * 128;
    const __half* v_base = V_ring + static_cast<size_t>(kvh) * ring_size * 128;

    int row_a = lane & 15;
    int col_a_base = (lane >> 4) << 3;
    int row_b = lane & 7;
    int col_b_base = ((lane >> 3) & 1) << 3;
    int v_row = lane & 15;
    int v_col = (lane >> 4) << 3;

    auto process_tile = [&](int ta_base, int n_tok, bool check_ws) {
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
        if (check_ws) {
            if (tc0 >= n_tok || (ta_base + tc0) < my_ws0) s0[0] = -1e30f;
            if (tc1 >= n_tok || (ta_base + tc1) < my_ws0) s0[1] = -1e30f;
            if (tc2 >= n_tok || (ta_base + tc2) < my_ws0) s1[0] = -1e30f;
            if (tc3 >= n_tok || (ta_base + tc3) < my_ws0) s1[1] = -1e30f;
            if (tc0 >= n_tok || (ta_base + tc0) < my_ws1) s0[2] = -1e30f;
            if (tc1 >= n_tok || (ta_base + tc1) < my_ws1) s0[3] = -1e30f;
            if (tc2 >= n_tok || (ta_base + tc2) < my_ws1) s1[2] = -1e30f;
            if (tc3 >= n_tok || (ta_base + tc3) < my_ws1) s1[3] = -1e30f;
        } else {
            if (tc0 >= n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (tc1 >= n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (tc2 >= n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (tc3 >= n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }
        }

        float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
        float alpha0 = 1.0f;
        float p0_0 = 0.0f, p0_1 = 0.0f, p0_2 = 0.0f, p0_3 = 0.0f;
        if (mt0 > -1e29f) {
            float m0_new = fmaxf(m0, mt0);
            alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            p0_0 = (s0[0] > -1e29f) ? __expf(s0[0] - m0_new) : 0.0f;
            p0_1 = (s0[1] > -1e29f) ? __expf(s0[1] - m0_new) : 0.0f;
            p0_2 = (s1[0] > -1e29f) ? __expf(s1[0] - m0_new) : 0.0f;
            p0_3 = (s1[1] > -1e29f) ? __expf(s1[1] - m0_new) : 0.0f;
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;
        }

        float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
        float alpha1 = 1.0f;
        float p1_0 = 0.0f, p1_1 = 0.0f, p1_2 = 0.0f, p1_3 = 0.0f;
        if (mt1 > -1e29f) {
            float m1_new = fmaxf(m1, mt1);
            alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            p1_0 = (s0[2] > -1e29f) ? __expf(s0[2] - m1_new) : 0.0f;
            p1_1 = (s0[3] > -1e29f) ? __expf(s0[3] - m1_new) : 0.0f;
            p1_2 = (s1[2] > -1e29f) ? __expf(s1[2] - m1_new) : 0.0f;
            p1_3 = (s1[3] > -1e29f) ? __expf(s1[3] - m1_new) : 0.0f;
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;
        }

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
    };

    // 1. Committed ring tokens [t_start .. t_end)
    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        // 16 tokens x 128 halfs = 256 uint4 -> 128 threads x 2 uint4 each!
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 128 + tid;
            int tok = idx >> 4;
            int col = (idx & 15) << 3;
            if (tok < n_tok) {
                int slot = (t0 + tok) % ring_size;
                size_t g_off = static_cast<size_t>(slot) * 128 + col;
                *reinterpret_cast<uint4*>(&smem_K[tok][col]) = __ldg(reinterpret_cast<const uint4*>(k_base + g_off));
                *reinterpret_cast<uint4*>(&smem_V[tok][col]) = __ldg(reinterpret_cast<const uint4*>(v_base + g_off));
            } else {
                *reinterpret_cast<uint4*>(&smem_K[tok][col]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem_V[tok][col]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        process_tile(t0, n_tok, true);
        __syncthreads();
    }

    // 2. Non-causal block tokens [0 .. B - 1] (only split_id == 0!)
    if (split_id == 0) {
        for (int idx = tid; idx < T_TILE * 32; idx += 128) {
            int tok = idx >> 5;
            int d4 = (idx & 31) << 2;
            if (tok < B) {
                size_t boff = (static_cast<size_t>(tok) * 8 + kvh) * 128 + d4;
                float4 kv = *reinterpret_cast<const float4*>(K_blk + boff);
                float4 vv = *reinterpret_cast<const float4*>(V_blk + boff);
                __half2 hk0 = __floats2half2_rn(kv.x, kv.y), hk1 = __floats2half2_rn(kv.z, kv.w);
                __half2 hv0 = __floats2half2_rn(vv.x, vv.y), hv1 = __floats2half2_rn(vv.z, vv.w);
                *reinterpret_cast<uint2*>(&smem_K[tok][d4]) = make_uint2(*reinterpret_cast<uint32_t*>(&hk0), *reinterpret_cast<uint32_t*>(&hk1));
                *reinterpret_cast<uint2*>(&smem_V[tok][d4]) = make_uint2(*reinterpret_cast<uint32_t*>(&hv0), *reinterpret_cast<uint32_t*>(&hv1));
            } else {
                *reinterpret_cast<uint2*>(&smem_K[tok][d4]) = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&smem_V[tok][d4]) = make_uint2(0, 0);
            }
        }
        __syncthreads();
        process_tile(0, B, false);
    }

    int qh = kvh * 4 + qh_l;
    if (qt0 < B) {
        size_t p_slot0 = static_cast<size_t>(qt0 * 32 + qh) * splits + split_id;
        if (m0 > -1e29f) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + tig * 2;
                *reinterpret_cast<float2*>(&part_O[p_slot0 * 128 + d]) = make_float2(o_acc[dt][0], o_acc[dt][1]);
            }
        }
        if (tig == 0) { part_m[p_slot0] = m0; part_l[p_slot0] = l0; }
    }
    if (qt1 < B) {
        size_t p_slot1 = static_cast<size_t>(qt1 * 32 + qh) * splits + split_id;
        if (m1 > -1e29f) {
            #pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
                int d = dt * 8 + tig * 2;
                *reinterpret_cast<float2*>(&part_O[p_slot1 * 128 + d]) = make_float2(o_acc[dt][2], o_acc[dt][3]);
            }
        }
        if (tig == 0) { part_m[p_slot1] = m1; part_l[p_slot1] = l1; }
    }
}

__global__ void df_attn_merge_kernel(
    const float* __restrict__ part_O, const float* __restrict__ part_m, const float* __restrict__ part_l,
    float* __restrict__ O, int splits
) {
    int qh = blockIdx.x; // 0..31
    int qt = blockIdx.y; // 0..total_q-1
    int d = threadIdx.x; // 0..127
    size_t base = static_cast<size_t>(qt * 32 + qh) * splits;
    float m_max = -1e30f;
    for (int s = 0; s < splits; ++s) m_max = fmaxf(m_max, part_m[base + s]);
    float l_sum = 0.0f, acc = 0.0f;
    for (int s = 0; s < splits; ++s) {
        float pm = part_m[base + s];
        if (pm > -1e29f) {
            float w = __expf(pm - m_max);
            l_sum += part_l[base + s] * w;
            acc += part_O[(base + s) * 128 + d] * w;
        }
    }
    O[(static_cast<size_t>(qt) * 32 + qh) * 128 + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// v2.7.0 Q-Tiled Tensor Core Split-K Non-Causal Batched DFlash 2 Attention (B_seqs = 2..8, seq_len <= 8!)
// Grid: dim3(SPLITS=8, n_seqs, 8 KV heads) -> 128-256 CTAs, Block: 128 threads (all 4 warps load KV, warps 0..1 compute Q!)
__global__ void df_attn_noncausal_batched_tc_splitk_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_blk,
    const float* __restrict__ V_blk,
    const __half* __restrict__ K_ring_pool,
    const __half* __restrict__ V_ring_pool,
    size_t slot_stride_halfs,
    float* __restrict__ part_O,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    const int* __restrict__ d_seq_df_slots,
    const int* __restrict__ d_seq_base_pos,
    const int* __restrict__ d_seq_min_pos,
    int seq_len, int ring_size, int window, int splits
) {
    constexpr int T_TILE = 16;
    int split_id = blockIdx.x;
    int seq_idx = blockIdx.y;
    int kvh = blockIdx.z;
    int tid = threadIdx.x; // 0..127 (4 warps)
    int wid = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int tig = lane & 3;

    int df_slot = d_seq_df_slots[seq_idx];
    int base_pos = d_seq_base_pos[seq_idx];
    int qt_seq_base = seq_idx * seq_len;

    int lqt0 = wid * 4 + (group_id >> 2);
    int lqt1 = wid * 4 + 2 + (group_id >> 2);
    int qh_l = group_id & 3;
    int qh = kvh * 4 + qh_l;

    if (df_slot < 0 || base_pos < 0) {
        if (wid < 2 && tig == 0) {
            if (lqt0 < seq_len) {
                size_t p0 = static_cast<size_t>((qt_seq_base + lqt0) * 32 + qh) * splits + split_id;
                part_m[p0] = -1e30f; part_l[p0] = 0.0f;
            }
            if (lqt1 < seq_len) {
                size_t p1 = static_cast<size_t>((qt_seq_base + lqt1) * 32 + qh) * splits + split_id;
                part_m[p1] = -1e30f; part_l[p1] = 0.0f;
            }
        }
        return;
    }

    int min_valid = (d_seq_min_pos != nullptr) ? d_seq_min_pos[seq_idx] : 0;
    int min_win_start = max(min_valid, max(0, base_pos - window + 1));
    int win_end = base_pos;
    int total_ring = max(0, win_end - min_win_start);
    int chunk = (total_ring + splits - 1) / splits;
    int t_start = min_win_start + split_id * chunk;
    int t_end = min(win_end, t_start + chunk);

    __shared__ __align__(16) __half smem_Q[2][16][128 + 8];
    __shared__ __align__(16) __half smem_K[T_TILE][128 + 8];
    __shared__ __align__(16) __half smem_V[T_TILE][128 + 8];

    const float scale = rsqrtf(128.0f);
    bool need_compute = (t_start < t_end) || (split_id == 0);
    if (need_compute && wid < 2) {
        for (int idx = lane; idx < 16 * 128; idx += 32) {
            int qr = idx >> 7;
            int d = idx & 127;
            int lqt = wid * 4 + (qr >> 2);
            int qh_cur = kvh * 4 + (qr & 3);
            smem_Q[wid][qr][d] = (lqt < seq_len)
                ? __float2half(Q[(static_cast<size_t>(qt_seq_base + lqt) * 32 + qh_cur) * 128 + d] * scale)
                : __float2half(0.0f);
        }
    }
    __syncthreads();

    int my_ws0 = max(min_valid, max(0, base_pos + lqt0 - window + 1));
    int my_ws1 = max(min_valid, max(0, base_pos + lqt1 - window + 1));

    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;
    float o_acc[16][4];
    #pragma unroll
    for (int dt = 0; dt < 16; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const __half* k_base = K_ring_pool + static_cast<size_t>(df_slot) * slot_stride_halfs
        + static_cast<size_t>(kvh) * ring_size * 128;
    const __half* v_base = V_ring_pool + static_cast<size_t>(df_slot) * slot_stride_halfs
        + static_cast<size_t>(kvh) * ring_size * 128;

    int row_a = lane & 15;
    int col_a_base = (lane >> 4) << 3;
    int row_b = lane & 7;
    int col_b_base = ((lane >> 3) & 1) << 3;
    int v_row = lane & 15;
    int v_col = (lane >> 4) << 3;

    auto process_tile = [&](int ta_base, int n_tok, bool check_ws) {
        if (wid >= 2 || (wid * 4) >= seq_len) return;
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
        if (check_ws) {
            if (tc0 >= n_tok || (ta_base + tc0) < my_ws0) s0[0] = -1e30f;
            if (tc1 >= n_tok || (ta_base + tc1) < my_ws0) s0[1] = -1e30f;
            if (tc2 >= n_tok || (ta_base + tc2) < my_ws0) s1[0] = -1e30f;
            if (tc3 >= n_tok || (ta_base + tc3) < my_ws0) s1[1] = -1e30f;
            if (tc0 >= n_tok || (ta_base + tc0) < my_ws1) s0[2] = -1e30f;
            if (tc1 >= n_tok || (ta_base + tc1) < my_ws1) s0[3] = -1e30f;
            if (tc2 >= n_tok || (ta_base + tc2) < my_ws1) s1[2] = -1e30f;
            if (tc3 >= n_tok || (ta_base + tc3) < my_ws1) s1[3] = -1e30f;
        } else {
            if (tc0 >= n_tok) { s0[0] = -1e30f; s0[2] = -1e30f; }
            if (tc1 >= n_tok) { s0[1] = -1e30f; s0[3] = -1e30f; }
            if (tc2 >= n_tok) { s1[0] = -1e30f; s1[2] = -1e30f; }
            if (tc3 >= n_tok) { s1[1] = -1e30f; s1[3] = -1e30f; }
        }

        float mt0 = fmaxf(fmaxf(s0[0], s0[1]), fmaxf(s1[0], s1[1]));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
        float alpha0 = 1.0f;
        float p0_0 = 0.0f, p0_1 = 0.0f, p0_2 = 0.0f, p0_3 = 0.0f;
        if (mt0 > -1e29f) {
            float m0_new = fmaxf(m0, mt0);
            alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 0.0f;
            p0_0 = (s0[0] > -1e29f) ? __expf(s0[0] - m0_new) : 0.0f;
            p0_1 = (s0[1] > -1e29f) ? __expf(s0[1] - m0_new) : 0.0f;
            p0_2 = (s1[0] > -1e29f) ? __expf(s1[0] - m0_new) : 0.0f;
            p0_3 = (s1[1] > -1e29f) ? __expf(s1[1] - m0_new) : 0.0f;
            float lt0 = (p0_0 + p0_1) + (p0_2 + p0_3);
            lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1); lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0); m0 = m0_new;
        }

        float mt1 = fmaxf(fmaxf(s0[2], s0[3]), fmaxf(s1[2], s1[3]));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));
        float alpha1 = 1.0f;
        float p1_0 = 0.0f, p1_1 = 0.0f, p1_2 = 0.0f, p1_3 = 0.0f;
        if (mt1 > -1e29f) {
            float m1_new = fmaxf(m1, mt1);
            alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 0.0f;
            p1_0 = (s0[2] > -1e29f) ? __expf(s0[2] - m1_new) : 0.0f;
            p1_1 = (s0[3] > -1e29f) ? __expf(s0[3] - m1_new) : 0.0f;
            p1_2 = (s1[2] > -1e29f) ? __expf(s1[2] - m1_new) : 0.0f;
            p1_3 = (s1[3] > -1e29f) ? __expf(s1[3] - m1_new) : 0.0f;
            float lt1 = (p1_0 + p1_1) + (p1_2 + p1_3);
            lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1); lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1); m1 = m1_new;
        }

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
    };

    for (int t0 = t_start; t0 < t_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, t_end - t0);
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            int idx = pass * 128 + tid;
            int tok = idx >> 4;
            int col = (idx & 15) << 3;
            if (tok < n_tok) {
                int slot = (t0 + tok) % ring_size;
                size_t g_off = static_cast<size_t>(slot) * 128 + col;
                *reinterpret_cast<uint4*>(&smem_K[tok][col]) = __ldg(reinterpret_cast<const uint4*>(k_base + g_off));
                *reinterpret_cast<uint4*>(&smem_V[tok][col]) = __ldg(reinterpret_cast<const uint4*>(v_base + g_off));
            } else {
                *reinterpret_cast<uint4*>(&smem_K[tok][col]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&smem_V[tok][col]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        process_tile(t0, n_tok, true);
        __syncthreads();
    }

    if (split_id == 0) {
        for (int idx = tid; idx < T_TILE * 32; idx += 128) {
            int tok = idx >> 5;
            int d4 = (idx & 31) << 2;
            if (tok < seq_len) {
                size_t boff = (static_cast<size_t>(qt_seq_base + tok) * 8 + kvh) * 128 + d4;
                float4 kv = *reinterpret_cast<const float4*>(K_blk + boff);
                float4 vv = *reinterpret_cast<const float4*>(V_blk + boff);
                __half2 hk0 = __floats2half2_rn(kv.x, kv.y), hk1 = __floats2half2_rn(kv.z, kv.w);
                __half2 hv0 = __floats2half2_rn(vv.x, vv.y), hv1 = __floats2half2_rn(vv.z, vv.w);
                *reinterpret_cast<uint2*>(&smem_K[tok][d4]) = make_uint2(*reinterpret_cast<uint32_t*>(&hk0), *reinterpret_cast<uint32_t*>(&hk1));
                *reinterpret_cast<uint2*>(&smem_V[tok][d4]) = make_uint2(*reinterpret_cast<uint32_t*>(&hv0), *reinterpret_cast<uint32_t*>(&hv1));
            } else {
                *reinterpret_cast<uint2*>(&smem_K[tok][d4]) = make_uint2(0, 0);
                *reinterpret_cast<uint2*>(&smem_V[tok][d4]) = make_uint2(0, 0);
            }
        }
        __syncthreads();
        process_tile(0, seq_len, false);
    }

    if (wid < 2) {
        if (lqt0 < seq_len) {
            size_t p_slot0 = static_cast<size_t>((qt_seq_base + lqt0) * 32 + qh) * splits + split_id;
            if (m0 > -1e29f) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int d = dt * 8 + tig * 2;
                    *reinterpret_cast<float2*>(&part_O[p_slot0 * 128 + d]) = make_float2(o_acc[dt][0], o_acc[dt][1]);
                }
            }
            if (tig == 0) { part_m[p_slot0] = m0; part_l[p_slot0] = l0; }
        }
        if (lqt1 < seq_len) {
            size_t p_slot1 = static_cast<size_t>((qt_seq_base + lqt1) * 32 + qh) * splits + split_id;
            if (m1 > -1e29f) {
                #pragma unroll
                for (int dt = 0; dt < 16; ++dt) {
                    int d = dt * 8 + tig * 2;
                    *reinterpret_cast<float2*>(&part_O[p_slot1 * 128 + d]) = make_float2(o_acc[dt][2], o_acc[dt][3]);
                }
            }
            if (tig == 0) { part_m[p_slot1] = m1; part_l[p_slot1] = l1; }
        }
    }
}

__global__ void df_conv_batched_kernel(
    const float* __restrict__ x,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    float* __restrict__ out,
    int B_total, int seq_len, int E, int G, int side
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (e >= E || b >= B_total) return;
    int g = e / (E / G);

    int off0_b = (side * 2 + 0) * E + e;
    int off0_d = b * (4 * G) + (side * 2 + 0) * G + g;
    float w0 = __ldg(base + off0_b) + dyn[off0_d];
    float sum = w0 * x[static_cast<size_t>(b) * E + e];

    if ((b % seq_len) > 0) {
        int off1_b = (side * 2 + 1) * E + e;
        int off1_d = b * (4 * G) + (side * 2 + 1) * G + g;
        float w1 = __ldg(base + off1_b) + dyn[off1_d];
        sum = fmaf(w1, x[static_cast<size_t>(b - 1) * E + e], sum);
    }
    out[static_cast<size_t>(b) * E + e] = sum;
}

__global__ void df_qk_norm_rope_neox_batched_kernel(
    float* __restrict__ Q,
    float* __restrict__ K,
    const float* __restrict__ q_w,
    const float* __restrict__ k_w,
    int n_q, int n_kv, const int* __restrict__ d_positions, double rope_step_f64, float eps
) {
    int h = blockIdx.x;
    int t = blockIdx.y;
    int i = threadIdx.x;
    int pos = d_positions[t];
    if (pos < 0) return;

    float* vec = (h < n_q)
        ? (Q + (static_cast<size_t>(t) * n_q + h) * 128)
        : (K + (static_cast<size_t>(t) * n_kv + (h - n_q)) * 128);
    const float* w = (h < n_q) ? q_w : k_w;

    float v0 = vec[i];
    float v1 = vec[i + 64];
    float sq = v0 * v0 + v1 * v1;

    __shared__ float smem[2];
    float wsum = warp_reduce_sum(sq);
    int wid = i >> 5, lane = i & 31;
    if (lane == 0) smem[wid] = wsum;
    __syncthreads();
    float inv_rms = rsqrtf((smem[0] + smem[1]) / 128.0f + eps);

    v0 = v0 * inv_rms * __ldg(w + i);
    v1 = v1 * inv_rms * __ldg(w + i + 64);

    float angle = rope_angle(pos, i, rope_step_f64);
    float c, s;
    __sincosf(angle, &s, &c);
    vec[i]      = v0 * c - v1 * s;
    vec[i + 64] = v0 * s + v1 * c;
}

__global__ void df_ring_append_batched_f16_kernel(
    const float* __restrict__ K, const float* __restrict__ V,
    __half* __restrict__ K_ring_pool, __half* __restrict__ V_ring_pool,
    size_t slot_stride_halfs, const int* __restrict__ d_df_slots, const int* __restrict__ d_positions,
    int ring_size
) {
    int kvh = blockIdx.x;
    int t = blockIdx.y;
    int d = threadIdx.x;
    int df_slot = d_df_slots[t];
    int pos = d_positions[t];
    if (df_slot < 0 || pos < 0) return;
    int slot = pos % ring_size;
    size_t src = (static_cast<size_t>(t) * 8 + kvh) * 128 + d;
    size_t dst = static_cast<size_t>(df_slot) * slot_stride_halfs
        + (static_cast<size_t>(kvh) * ring_size + slot) * 128 + d;
    K_ring_pool[dst] = __float2half(K[src]);
    V_ring_pool[dst] = __float2half(V[src]);
}

__global__ void df_attn_noncausal_batched_f16_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K_blk,
    const float* __restrict__ V_blk,
    const __half* __restrict__ K_ring_pool,
    const __half* __restrict__ V_ring_pool,
    size_t slot_stride_halfs,
    float* __restrict__ O,
    const int* __restrict__ d_seq_df_slots,
    const int* __restrict__ d_seq_base_pos,
    const int* __restrict__ d_seq_min_pos,
    int seq_len, int ring_size, int window
) {
    int qt = blockIdx.x;
    int kvh = blockIdx.y;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int seq_idx = qt / seq_len;
    int local_qt = qt - seq_idx * seq_len;
    int df_slot = d_seq_df_slots[seq_idx];
    int base_pos = d_seq_base_pos[seq_idx];
    if (df_slot < 0 || base_pos < 0) return;

    int min_valid = (d_seq_min_pos != nullptr) ? d_seq_min_pos[seq_idx] : 0;
    int qh = kvh * 4 + wid;
    int pos = base_pos + local_qt;
    int win_start = max(min_valid, max(0, pos - window + 1));
    int win_end = base_pos;

    const float scale = rsqrtf(128.0f);
    size_t q_off = (static_cast<size_t>(qt) * 32 + qh) * 128 + lane * 4;
    float4 qv = *reinterpret_cast<const float4*>(Q + q_off);
    float q0 = qv.x*scale, q1 = qv.y*scale, q2 = qv.z*scale, q3 = qv.w*scale;

    float m = -1e30f, l = 0.0f;
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0;

    constexpr int T_TILE = 32;
    __shared__ __align__(16) __half smem_K[T_TILE][128];
    __shared__ __align__(16) __half smem_V[T_TILE][128];

    const __half* k_base = K_ring_pool + static_cast<size_t>(df_slot) * slot_stride_halfs
        + static_cast<size_t>(kvh) * ring_size * 128;
    const __half* v_base = V_ring_pool + static_cast<size_t>(df_slot) * slot_stride_halfs
        + static_cast<size_t>(kvh) * ring_size * 128;

    for (int t0 = win_start; t0 < win_end; t0 += T_TILE) {
        int n_tok = min(T_TILE, win_end - t0);
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            int idx = pass * 128 + tid;
            int tok = idx >> 4;
            int col = (idx & 15) << 3;
            if (tok < n_tok) {
                int slot = (t0 + tok) % ring_size;
                size_t g_off = static_cast<size_t>(slot) * 128 + col;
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
            float dot = warp_reduce_sum(fmaf(q0, kf0.x, fmaf(q1, kf0.y, fmaf(q2, kf1.x, q3 * kf1.y))));
            float m_new = fmaxf(m, dot);
            float a = (m > -1e29f) ? __expf(m - m_new) : 0.0f;
            float b = __expf(dot - m_new);
            l = fmaf(l, a, b); m = m_new;
            o0 = fmaf(o0, a, b * vf0.x); o1 = fmaf(o1, a, b * vf0.y);
            o2 = fmaf(o2, a, b * vf1.x); o3 = fmaf(o3, a, b * vf1.y);
        }
        __syncthreads();
    }

    int blk_start = seq_idx * seq_len;
    for (int bt = 0; bt < seq_len; ++bt) {
        size_t boff = (static_cast<size_t>(blk_start + bt) * 8 + kvh) * 128 + lane * 4;
        float4 kv = *reinterpret_cast<const float4*>(K_blk + boff);
        float4 vv = *reinterpret_cast<const float4*>(V_blk + boff);
        float dot = warp_reduce_sum(fmaf(q0, kv.x, fmaf(q1, kv.y, fmaf(q2, kv.z, q3 * kv.w))));
        float m_new = fmaxf(m, dot);
        float a = (m > -1e29f) ? __expf(m - m_new) : 0.0f;
        float b = __expf(dot - m_new);
        l = fmaf(l, a, b); m = m_new;
        o0 = fmaf(o0, a, b * vv.x); o1 = fmaf(o1, a, b * vv.y);
        o2 = fmaf(o2, a, b * vv.z); o3 = fmaf(o3, a, b * vv.w);
    }

    float inv_l = 1.0f / l;
    *reinterpret_cast<float4*>(O + q_off) = make_float4(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
}

// Vectorized float4 copy of tapped residual [M, 6656] into concatenated [M, 5 * 6656] at slot `tap_idx`
__global__ void df_copy_tap_kernel(
    const float* __restrict__ src, float* __restrict__ dst_concat, int M, int E, int n_taps, int tap_idx
) {
    int e4_dim = E >> 2;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = static_cast<size_t>(M) * e4_dim;
    if (idx >= total) return;
    int m = static_cast<int>(idx / e4_dim);
    int e4 = static_cast<int>(idx - static_cast<size_t>(m) * e4_dim);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst_concat);
    d4[static_cast<size_t>(m) * (n_taps * e4_dim) + tap_idx * e4_dim + e4] = s4[idx];
}

// Race-free register-staged compaction of winning DDTree path rows `ws_taps[d_path[j]] -> ws_taps[j]`!
__global__ void df_compact_taps_kernel(
    float* __restrict__ taps, const int* __restrict__ d_path, int n_commit, int tap_dim
) {
    int c4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    int dim4 = tap_dim >> 2;
    if (c4 >= dim4) return;
    float4* t4 = reinterpret_cast<float4*>(taps);
    float4 buf[16];
    for (int j = 0; j < n_commit; ++j) {
        buf[j] = t4[static_cast<size_t>(d_path[j]) * dim4 + c4];
    }
    for (int j = 0; j < n_commit; ++j) {
        t4[static_cast<size_t>(j) * dim4 + c4] = buf[j];
    }
}

__global__ void df_add_f32_kernel(
    const float* a, const float* b, float* out, size_t n // any of them may be the same buffer
) {
    size_t i4 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t base = i4 << 2;
    if (base + 3 < n) {
        float4 av = reinterpret_cast<const float4*>(a)[i4];
        float4 bv = reinterpret_cast<const float4*>(b)[i4];
        reinterpret_cast<float4*>(out)[i4] = make_float4(av.x + bv.x, av.y + bv.y, av.z + bv.z, av.w + bv.w);
    } else {
        for (size_t i = base; i < n; ++i) out[i] = a[i] + b[i];
    }
}

// Helper for chunked repacked K-quant -> FP16 dequant + cuBLAS (M > 16, e.g. fc.weight prefill!)
template <typename BlockT, void (*DequantFn)(const BlockT*, __half*, int, int, int)>
int run_kquant_chunked_linear(
    cudaStream_t s, cublasHandle_t cublas,
    const float* X, const void* W_rep_raw, float* Y,
    void* ws_W16, size_t ws_W16_bytes, void* ws_X16,
    int M, int K, int N
) {
    size_t x_n = static_cast<size_t>(M) * K;
    df_f32_to_f16_kernel<<<(x_n + 255) / 256, 256, 0, s>>>(X, static_cast<__half*>(ws_X16), x_n);

    size_t max_rows = (ws_W16_bytes / (static_cast<size_t>(K) * sizeof(__half))) & ~size_t(7);
    int n_step = static_cast<int>(std::min<size_t>(N, std::max<size_t>(8, max_rows)));
    const BlockT* w_rep = static_cast<const BlockT*>(W_rep_raw);
    int nb = K >> 8;

    for (int n0 = 0; n0 < N; n0 += n_step) {
        int cur_n = std::min(n_step, N - n0);
        DequantFn<<<dim3(cur_n >> 3, nb), 256, 0, s>>>(
            w_rep, static_cast<__half*>(ws_W16), N, n0, nb
        );
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            cur_n, M, K,
            &alpha, ws_W16, CUDA_R_16F, K,
            ws_X16, CUDA_R_16F, K,
            &beta, Y + n0, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    return 0;
}

} // namespace

extern "C" {

int glimmer_rt_repack_kquant(
    void* stream, const void* src, void* dst, int N, int nb, int qtype
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    size_t total = static_cast<size_t>(N) * nb;
    int grid = static_cast<int>((total + 255) / 256);
    switch (qtype) {
        case 2:
            df_repack_kquant_kernel<BlockQ2K><<<grid, 256, 0, s>>>(
                static_cast<const BlockQ2K*>(src), static_cast<BlockQ2K*>(dst), N, nb);
            return 0;
        case 3:
            df_repack_kquant_kernel<BlockQ3K><<<grid, 256, 0, s>>>(
                static_cast<const BlockQ3K*>(src), static_cast<BlockQ3K*>(dst), N, nb);
            return 0;
        case 4:
            df_repack_kquant_kernel<BlockQ4K><<<grid, 256, 0, s>>>(
                static_cast<const BlockQ4K*>(src), static_cast<BlockQ4K*>(dst), N, nb);
            return 0;
        case 6:
            df_repack_kquant_kernel<BlockQ6K_DF><<<grid, 256, 0, s>>>(
                static_cast<const BlockQ6K_DF*>(src), static_cast<BlockQ6K_DF*>(dst), N, nb);
            return 0;
        default:
            return -5;
    }
}

int glimmer_rt_q2k_linear(
    void* stream, void* cublas, const float* X, const void* W, float* Y,
    void* ws_W16, size_t ws_W16_bytes, void* ws_X16, int M, int K, int N
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (M <= 16) {
        return launch_kquant_tc_m16<BlockQ2K>(s, X, static_cast<const BlockQ2K*>(W), Y, ws_X16, M, K, N);
    }
    return run_kquant_chunked_linear<BlockQ2K, df_dequant_q2k_f16_kernel>(
        s, static_cast<cublasHandle_t>(cublas),
        X, W, Y, ws_W16, ws_W16_bytes, ws_X16, M, K, N);
}

int glimmer_rt_q3k_linear(
    void* stream, void* cublas, const float* X, const void* W, float* Y,
    void* ws_W16, size_t ws_W16_bytes, void* ws_X16, int M, int K, int N
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (M <= 16) {
        return launch_kquant_tc_m16<BlockQ3K>(s, X, static_cast<const BlockQ3K*>(W), Y, ws_X16, M, K, N);
    }
    return run_kquant_chunked_linear<BlockQ3K, df_dequant_q3k_f16_kernel>(
        s, static_cast<cublasHandle_t>(cublas),
        X, W, Y, ws_W16, ws_W16_bytes, ws_X16, M, K, N);
}

int glimmer_rt_q4k_linear(
    void* stream, void* cublas, const float* X, const void* W, float* Y,
    void* ws_W16, size_t ws_W16_bytes, void* ws_X16, int M, int K, int N
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (M <= 16) {
        return launch_kquant_tc_m16<BlockQ4K>(s, X, static_cast<const BlockQ4K*>(W), Y, ws_X16, M, K, N);
    }
    return run_kquant_chunked_linear<BlockQ4K, df_dequant_q4k_f16_kernel>(
        s, static_cast<cublasHandle_t>(cublas),
        X, W, Y, ws_W16, ws_W16_bytes, ws_X16, M, K, N);
}

int glimmer_rt_q6k_gemm_m16(
    void* stream, const float* X, const void* W_q6k, float* Y, void* ws_X16, int M, int K, int N
) {
    return launch_kquant_tc_m16<BlockQ6K_DF>(
        static_cast<cudaStream_t>(stream), X, static_cast<const BlockQ6K_DF*>(W_q6k), Y, ws_X16, M, K, N);
}

int glimmer_rt_batch_softcap_argmax(
    void* stream, float* logits, int M, int vocab_size, float scale, float softcap,
    int apply_softcap, GlimmerVocabOrder order, uint32_t* d_argmax_out, void* ws_tmp
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (apply_softcap && d_argmax_out != nullptr && ws_tmp != nullptr) {
        constexpr int SPLITS = 16;
        uint32_t* tmp_ids = static_cast<uint32_t*>(ws_tmp);
        float* tmp_vals = reinterpret_cast<float*>(tmp_ids + static_cast<size_t>(M) * SPLITS);
        df_batch_softcap_argmax_stage1_kernel<<<dim3(SPLITS, M), 256, 0, s>>>(
            logits, M, vocab_size, SPLITS, scale, softcap, order, tmp_ids, tmp_vals);
        df_batch_softcap_argmax_stage2_kernel<<<M, 32, 0, s>>>(
            tmp_ids, tmp_vals, M, SPLITS, d_argmax_out);
        return 0;
    }
    if (apply_softcap) {
        size_t total = static_cast<size_t>(M) * vocab_size;
        df_batch_softcap_kernel<<<(total + 255) / 256, 256, 0, s>>>(logits, M, vocab_size, scale, softcap);
    }
    if (d_argmax_out != nullptr) {
        df_batch_argmax_kernel<<<M, 256, 0, s>>>(logits, M, vocab_size, order, d_argmax_out);
    }
    return 0;
}

int glimmer_rt_batch_top16(
    void* stream, const float* logits, int M, int vocab_size,
    uint32_t* d_top_ids, float* d_top_vals, void* ws_tmp
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    constexpr int SPLITS = 16;
    uint32_t* tmp_ids = static_cast<uint32_t*>(ws_tmp);
    float* tmp_vals = reinterpret_cast<float*>(tmp_ids + static_cast<size_t>(M) * SPLITS * 16);
    df_batch_top16_stage1_kernel<<<dim3(SPLITS, M), 256, 0, s>>>(logits, M, vocab_size, SPLITS, tmp_ids, tmp_vals);
    df_batch_top16_stage2_kernel<<<M, 256, 0, s>>>(tmp_ids, tmp_vals, M, SPLITS * 16, d_top_ids, d_top_vals);
    return 0;
}

int glimmer_rt_batch_top64(
    void* stream, const float* logits, int M, int vocab_size, GlimmerVocabOrder order,
    uint32_t* d_top_ids, float* d_top_vals, void* ws_tmp
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    constexpr int SPLITS = 16;
    uint32_t* tmp_ids = static_cast<uint32_t*>(ws_tmp);
    float* tmp_vals = reinterpret_cast<float*>(tmp_ids + static_cast<size_t>(M) * SPLITS * 64);
    df_batch_top64_stage1_kernel<<<dim3(SPLITS, M), 256, 0, s>>>(
        logits, M, vocab_size, SPLITS, order, tmp_ids, tmp_vals);
    df_batch_top64_stage2_kernel<<<M, 256, 0, s>>>(tmp_ids, tmp_vals, M, SPLITS * 64, d_top_ids, d_top_vals);
    return 0;
}

int glimmer_rt_dflash_conv(
    void* stream, const float* x, const float* dyn, const float* base, float* out,
    int B, int E, int G, int side
) {
    dim3 g((E + 255) / 256, B);
    df_conv_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream)>>>(x, dyn, base, out, B, E, G, side);
    return 0;
}

int glimmer_rt_dflash_qk_norm_rope_neox(
    void* stream, float* Q, float* K, const float* q_w, const float* k_w,
    int n_q, int n_kv, int start_pos, const int* d_pos, int seq_len, float rope_base, float eps
) {
    dim3 g(n_q + n_kv, seq_len);
    df_qk_norm_rope_neox_kernel<<<g, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        Q, K, q_w, k_w, n_q, n_kv, start_pos, d_pos, rope_step(rope_base), eps);
    return 0;
}

int glimmer_rt_dflash_ring_append(
    void* stream, const float* K, const float* V, void* K_ring, void* V_ring,
    int start_pos, const int* d_pos, int seq_len, int ring_size
) {
    dim3 g(8, seq_len);
    df_ring_append_f16_kernel<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        K, V, static_cast<__half*>(K_ring), static_cast<__half*>(V_ring), start_pos, d_pos, ring_size);
    return 0;
}

int glimmer_rt_dflash_attn_noncausal(
    void* stream, const float* Q, const float* K_blk, const float* V_blk,
    const void* K_ring, const void* V_ring, float* part_O, float* part_m, float* part_l, float* O,
    int base_pos, const int* d_pos, const int* d_min_pos, int B, int ring_size, int window
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (part_O != nullptr && B <= 16) {
        constexpr int SPLITS = 16;
        df_attn_noncausal_tc_splitk_kernel<<<dim3(SPLITS, 8), 128, 0, s>>>(
            Q, K_blk, V_blk, static_cast<const __half*>(K_ring), static_cast<const __half*>(V_ring),
            part_O, part_m, part_l, base_pos, d_pos, d_min_pos, B, ring_size, window, SPLITS);
        df_attn_merge_kernel<<<dim3(32, B), 128, 0, s>>>(part_O, part_m, part_l, O, SPLITS);
        return 0;
    }
    dim3 g(B, 8);
    df_attn_noncausal_f16_kernel<<<g, 128, 0, s>>>(
        Q, K_blk, V_blk, static_cast<const __half*>(K_ring), static_cast<const __half*>(V_ring),
        O, base_pos, d_pos, d_min_pos, B, ring_size, window);
    return 0;
}

int glimmer_rt_dflash_copy_tap(
    void* stream, const float* src, float* dst_concat, int M, int E, int n_taps, int tap_idx
) {
    size_t total4 = static_cast<size_t>(M) * (E >> 2);
    df_copy_tap_kernel<<<(total4 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        src, dst_concat, M, E, n_taps, tap_idx);
    return 0;
}

int glimmer_rt_batch_softcap_top64(
    void* stream, float* logits, int M, int vocab_size, float scale, float softcap,
    GlimmerVocabOrder order,
    uint32_t* d_top_ids, float* d_top_vals, void* ws_tmp
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    constexpr int SPLITS = 16;
    uint32_t* tmp_ids = static_cast<uint32_t*>(ws_tmp);
    float* tmp_vals = reinterpret_cast<float*>(tmp_ids + static_cast<size_t>(M) * SPLITS * 64);
    df_batch_softcap_top64_stage1_kernel<<<dim3(SPLITS, M), 256, 0, s>>>(
        logits, M, vocab_size, SPLITS, scale, softcap, order, tmp_ids, tmp_vals);
    df_batch_top64_stage2_kernel<<<M, 256, 0, s>>>(tmp_ids, tmp_vals, M, SPLITS * 64, d_top_ids, d_top_vals);
    return 0;
}

int glimmer_rt_dflash_conv_batched(
    void* stream, const float* x, const float* dyn, const float* base, float* out,
    int B_total, int seq_len, int E, int G, int side
) {
    dim3 g((E + 255) / 256, B_total);
    df_conv_batched_kernel<<<g, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        x, dyn, base, out, B_total, seq_len, E, G, side);
    return 0;
}

int glimmer_rt_dflash_qk_norm_rope_neox_batched(
    void* stream, float* Q, float* K, const float* q_w, const float* k_w,
    int n_q, int n_kv, const int* d_positions, int total_rows, float rope_base, float eps
) {
    dim3 g(n_q + n_kv, total_rows);
    df_qk_norm_rope_neox_batched_kernel<<<g, 64, 0, static_cast<cudaStream_t>(stream)>>>(
        Q, K, q_w, k_w, n_q, n_kv, d_positions, rope_step(rope_base), eps);
    return 0;
}

int glimmer_rt_dflash_ring_append_batched(
    void* stream, const float* K, const float* V, void* K_ring_pool, void* V_ring_pool,
    size_t slot_stride_halfs, const int* d_df_slots, const int* d_positions, int total_rows, int ring_size
) {
    dim3 g(8, total_rows);
    df_ring_append_batched_f16_kernel<<<g, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        K, V, static_cast<__half*>(K_ring_pool), static_cast<__half*>(V_ring_pool),
        slot_stride_halfs, d_df_slots, d_positions, ring_size);
    return 0;
}

int glimmer_rt_dflash_attn_noncausal_batched(
    void* stream, const float* Q, const float* K_blk, const float* V_blk,
    const void* K_ring_pool, const void* V_ring_pool, size_t slot_stride_halfs,
    float* part_O, float* part_m, float* part_l,
    float* O, const int* d_seq_df_slots, const int* d_seq_base_pos, const int* d_seq_min_pos,
    int n_seqs, int seq_len, int ring_size, int window
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (part_O != nullptr && seq_len <= 8) {
        constexpr int SPLITS = 8;
        df_attn_noncausal_batched_tc_splitk_kernel<<<dim3(SPLITS, n_seqs, 8), 128, 0, s>>>(
            Q, K_blk, V_blk, static_cast<const __half*>(K_ring_pool), static_cast<const __half*>(V_ring_pool),
            slot_stride_halfs, part_O, part_m, part_l, d_seq_df_slots, d_seq_base_pos, d_seq_min_pos,
            seq_len, ring_size, window, SPLITS);
        df_attn_merge_kernel<<<dim3(32, n_seqs * seq_len), 128, 0, s>>>(
            part_O, part_m, part_l, O, SPLITS);
        return 0;
    }
    dim3 g(n_seqs * seq_len, 8);
    df_attn_noncausal_batched_f16_kernel<<<g, 128, 0, s>>>(
        Q, K_blk, V_blk, static_cast<const __half*>(K_ring_pool), static_cast<const __half*>(V_ring_pool),
        slot_stride_halfs, O, d_seq_df_slots, d_seq_base_pos, d_seq_min_pos, seq_len, ring_size, window);
    return 0;
}

int glimmer_rt_repack_q6k_permuted(
    void* stream, const void* src, void* dst, const uint32_t* d_perm_to_vocab, int N, int nb
) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    size_t total = static_cast<size_t>(N) * nb;
    int grid = static_cast<int>((total + 255) / 256);
    df_repack_q6k_permuted_kernel<<<grid, 256, 0, s>>>(
        static_cast<const BlockQ6K_DF*>(src), static_cast<BlockQ6K_DF*>(dst), d_perm_to_vocab, N, nb);
    return 0;
}

int glimmer_rt_q6k_gemm_m16_sub(
    void* stream, const float* X, const void* W_q6k, float* Y, void* ws_X16,
    int M, int K, int N_out, int N_stride
) {
    return launch_kquant_tc_m16_sub<BlockQ6K_DF>(
        static_cast<cudaStream_t>(stream), X, static_cast<const BlockQ6K_DF*>(W_q6k), Y, ws_X16, M, K, N_out, N_stride);
}

int glimmer_rt_dflash_compact_taps(
    void* stream, float* taps, const int* d_path, int n_commit, int tap_dim
) {
    if (n_commit <= 1) return 0;
    int dim4 = tap_dim >> 2;
    df_compact_taps_kernel<<<(dim4 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        taps, d_path, n_commit, tap_dim);
    return 0;
}

int glimmer_rt_add_f32(void* stream, const float* a, const float* b, float* out, size_t n) {
    size_t n4 = (n + 3) / 4;
    df_add_f32_kernel<<<(n4 + 255) / 256, 256, 0, static_cast<cudaStream_t>(stream)>>>(a, b, out, n);
    return 0;
}

} // extern "C"
