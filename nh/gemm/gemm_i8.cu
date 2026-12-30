// gemm_i8.cu - the products of gemm_i8.h: mma.sync m16n8k32 s8 x s8 -> s32, the weights rounded in registers straight
// from the R8 bytes in shared memory, 128 rows x 128 outputs a block, 128 inputs a stage (the tile of the 8-bit float
// form, gemm.cu). A conversion to float costs as much as the products it follows; here there is one per output, at the end.
#include "nh/gemm/gemm_i8.h"
#include "nh/gemm/tile.cuh"

#include <algorithm>
#include <cstring>

namespace fp4::nh {

namespace {

namespace i8 {
using namespace f8;
constexpr int kMB = BM * 8, kStageI = kXB + kWB + kSB + kMB, kSmemI = kStageI * ST;   // two steps a row and stage
static_assert(BM * 4 * BN <= kSmemI && BK == 2 * kI8Group);
__device__ __forceinline__ int steps_of(int k) { return (k + 2 * kI8Group - 1) / (2 * kI8Group) * 2; }
}  // namespace i8
using i8::steps_of;

struct PI : P8 {   // q: the codes, y: outputs or the codes of the next product, sy: their steps
    const int* m;
    const uint8_t* top;   // dense
};

__device__ __forceinline__ void cp8(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
template <bool kU>
__device__ __forceinline__ void mma_i8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (kU)
        asm("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// A group's sum times its row's multiplier. An ordinary product and a shift: mad.hi.s32, which needs no shift, runs at a
// fraction of their rate and made the whole product half as fast.
__device__ __forceinline__ int scaled(int sum, int m) { return (sum * m) >> kI8Shift; }
// Two numbers a * b rounded to eighths, as whole numbers in the low bytes of the halves: one rounding, no conversion
// (192 + n / 8 has n in its low mantissa bits for |n| < 256).
__device__ __forceinline__ uint32_t eighths2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(0x5A005A00u));
    return d;
}
// The factor of a row whose largest scale is `top` (E4M3), as f16 bits; 0 for a row of zeros.
__device__ __forceinline__ uint32_t row_factor(uint8_t top) {
    if (top == 0) return 0;
    const float t = __half2float(__ushort_as_half(static_cast<uint16_t>(top << 7))) * 256.0f;
    return __half_as_ushort(__float2half_rz(fminf(127.0f * 32.0f / 6.0f / t, 65504.0f)));
}
// One R8 word -> the B fragments of rows q (lo) and q + 4 (hi), 4 inputs each: dequant()'s bits are code * 2^-14, the
// factor sf <= 65504.
__device__ __forceinline__ void weights_i8(uint32_t w, uint32_t slo, uint32_t shi, uint32_t& lo, uint32_t& hi) {
    const uint32_t t0 = prmt(w, 0, 0x4140), t1 = prmt(w, 0, 0x4342);
    const uint32_t l0 = ((t0 << 12) & 0x80008000u) | ((t0 << 9) & 0x0E000E00u);
    const uint32_t l1 = ((t1 << 12) & 0x80008000u) | ((t1 << 9) & 0x0E000E00u);
    const uint32_t h0 = ((t0 << 8) & 0x80008000u) | ((t0 << 5) & 0x0E000E00u);
    const uint32_t h1 = ((t1 << 8) & 0x80008000u) | ((t1 << 5) & 0x0E000E00u);
    lo = prmt(eighths2(l0, slo), eighths2(l1, slo), 0x6420);
    hi = prmt(eighths2(h0, shi), eighths2(h1, shi), 0x6420);
}

// What a block writes: values (GemmEpi), the rows of the next product, or outputs as codes with a step per 16 of them.
enum class Codes { none, rows, outputs };

template <GemmEpi E, bool kGrouped, bool kU, Codes kQ>
__global__ void __launch_bounds__(f8::kThreads, 1) gemm_i8_kernel(const PI p) {
    using namespace i8;
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5, g = lane >> 2, t = lane & 3;
    const uint8_t* nib = p.nib;
    const uint8_t* scl = p.scl;
    const uint8_t* top = p.top;
    float gscale = p.gscale;
    int r0 = blockIdx.y * BM, cnt = min(BM, p.rows - r0);
    if constexpr (kGrouped) {
        const int* tl = p.tiles + 3 * blockIdx.y;
        cnt = tl[2];
        if (cnt <= 0) return;
        r0 = tl[1];
        const GemmGroup gr = p.groups[tl[0]];
        nib = gr.nib;
        scl = gr.scl;
        gscale = gr.gscale;
        top = gr.top;
    }
    const int KB = p.k / 16, KT = (p.k + BK - 1) / BK, NG = p.n / 8, KS = steps_of(p.k), KM = KS + 2;
    const int gbase = blockIdx.x * (BN / 8);

    // The load plan, as gemm_f8_kernel's
    const uint8_t* xsrc[kXC];
    uint32_t xdst[kXC];
    int xcol[kXC];
    bool xok[kXC];
#pragma unroll
    for (int i = 0; i < kXC; ++i) {
        const int idx = tid + i * kThreads, r = idx >> 3, c = idx & 7;
        xok[i] = r < cnt;
        int row = r0 + (xok[i] ? r : 0);
        if (p.gather) row = p.gather[row];
        xsrc[i] = p.q + static_cast<size_t>(row) * p.k + c * 16;
        xdst[i] = r * BK + ((c ^ (r & 7)) * 16);
        xcol[i] = c * 16;
    }
    const uint8_t* wsrc[kWC];
    uint32_t wdst[kWC];
    int wblk[kWC];
    bool wok[kWC];
#pragma unroll
    for (int i = 0; i < kWC; ++i) {
        const int idx = tid + i * kThreads, gi = idx / (BKB * 4), rem = idx % (BKB * 4);
        wok[i] = gbase + gi < NG;
        wsrc[i] = nib + static_cast<size_t>(wok[i] ? gbase + gi : 0) * KB * kR8Block + rem * 16;
        wdst[i] = (((gi >> 1) * BKB + (rem >> 2)) * 2 + (gi & 1)) * 64 + (rem & 3) * 16;
        wblk[i] = rem >> 2;
    }
    const int sgi = tid / (BKB / 2), sh = tid % (BKB / 2);
    const bool sok = tid < kSC && gbase + sgi < NG;
    const uint8_t* ssrc = scl + static_cast<size_t>(sok ? gbase + sgi : 0) * KB * kR8Scales + sh * 16;
    const uint32_t sdst = sgi * BKB * 8 + sh * 16;
    const bool mok = tid < cnt;
    int mrow = r0 + (mok ? tid : 0);
    if (p.gather && tid < BM) mrow = p.gather[mrow];
    const int* msrc = p.m + static_cast<size_t>(mrow) * KM;

    const uint32_t sbase = smem_addr(smem);
    auto load_stage = [&](int slot, int kt) {
        const uint32_t xs = sbase + slot * kStageI, ws = xs + kXB, ss = ws + kWB, ms = ss + kSB;
        const int k0 = kt * BK, b0 = kt * BKB;
#pragma unroll
        for (int i = 0; i < kXC; ++i) cp16(xs + xdst[i], xsrc[i] + k0, xok[i] && k0 + xcol[i] < p.k ? 16 : 0);
#pragma unroll
        for (int i = 0; i < kWC; ++i) cp16(ws + wdst[i], wsrc[i] + b0 * kR8Block, wok[i] && b0 + wblk[i] < KB ? 16 : 0);
        if (tid < kSC) cp16(ss + sdst, ssrc + b0 * kR8Scales, sok && b0 + 2 * sh < KB ? 16 : 0);
        if (tid < BM) cp8(ms + tid * 8, msrc + 2 * kt, mok ? 8 : 0);
    };

    int sum[MT][2][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) sum[i][h][0] = sum[i][h][1] = sum[i][h][2] = sum[i][h][3] = 0;
    uint32_t aoff[BK / 32];
#pragma unroll
    for (int kk = 0; kk < BK / 32; ++kk)
        aoff[kk] = ((lane & 7) + 8 * ((lane >> 3) & 1)) * BK + (((2 * kk + (lane >> 4)) ^ (lane & 7)) * 16);
    const uint32_t ssel = (g & 3) * 0x0101u + 0x4040u;
    const int woff = wn * BKB * 128 + (g >> 2) * 64 + 16 * t + 4 * (g & 3);
    const int soff = wn * 2 * BKB * 8 + (g >> 2) * BKB * 8;
    // the factors of the two weight rows this lane rounds
    const int wg = gbase + 2 * wn + (g >> 2), wr = 8 * wg + (g & 3);
    const uint32_t flo = wg < NG ? row_factor(top[wr]) * 0x10001u : 0u, fhi = wg < NG ? row_factor(top[wr + 4]) * 0x10001u : 0u;

#pragma unroll
    for (int st = 0; st < ST - 1; ++st) {
        if (st < KT) load_stage(st, st);
        cp_commit();
    }
    for (int kt = 0; kt < KT; ++kt) {
        cp_wait<ST - 2>();
        __syncthreads();
        if (kt + ST - 1 < KT) load_stage((kt + ST - 1) % ST, kt + ST - 1);
        cp_commit();
        const uint32_t xs = sbase + (kt % ST) * kStageI;
        const uint8_t* ws = smem + (kt % ST) * kStageI + kXB;
        const uint8_t* ss = ws + kWB;
        const int* ms = reinterpret_cast<const int*>(ss + kSB);
#pragma unroll
        for (int gp = 0; gp < BK / kI8Group; ++gp) {
            uint32_t bl[2][2], bh[2][2];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int kb = 4 * gp + b;
                const uint32_t w = *reinterpret_cast<const uint32_t*>(ws + woff + kb * 128);
                const uint2 sw = *reinterpret_cast<const uint2*>(ss + soff + kb * 8);
                const uint32_t slo = hmul2(hmul2(prmt(sw.x, 0, ssel) << 7, 0x74007400u), flo);
                const uint32_t shi = hmul2(hmul2(prmt(sw.y, 0, ssel) << 7, 0x74007400u), fhi);
                weights_i8(w, slo, shi, bl[b >> 1][b & 1], bh[b >> 1][b & 1]);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                if (16 * mt >= cnt) break;   // a small expert's tile: no products for rows that are not there
                int cl[4] = {0, 0, 0, 0}, ch[4] = {0, 0, 0, 0};
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    uint32_t a[4];
                    ldsm4(a, xs + aoff[2 * gp + kk] + mt * 16 * BK);
                    mma_i8<kU>(cl, a, bl[kk][0], bl[kk][1]);
                    mma_i8<kU>(ch, a, bh[kk][0], bh[kk][1]);
                }
                const int ma = ms[2 * (mt * 16 + g) + gp], mb = ms[2 * (mt * 16 + g + 8) + gp];
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    sum[mt][0][e] = sum[mt][0][e] + scaled(cl[e], e < 2 ? ma : mb);
                    sum[mt][1][e] = sum[mt][1][e] + scaled(ch[e], e < 2 ? ma : mb);
                }
            }
        }
    }
    cp_wait<0>();

    // lane (g, t): per m16 tile rows g and g+8; half h: outputs n, n+1 of group 2 wn + t/2
    const int grp = gbase + 2 * wn + (t >> 1);
    float acc[MT][2][4], rs[2][2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const float f = grp < NG ? __half2float(__ushort_as_half(row_factor(top[8 * grp + 4 * h + 2 * (t & 1) + e]))) : 0.0f;
            rs[h][e] = f > 0.0f ? 32.0f / f * gscale : 0.0f;
        }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        float ur[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = mt * 16 + g + 8 * j;
            int row = r0 + (r < cnt ? r : 0);
            if (p.gather) row = p.gather[row];
            ur[j] = r < cnt ? __int_as_float(p.m[static_cast<size_t>(row) * KM + KS]) : 0.0f;
        }
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[mt][h][e] = static_cast<float>(sum[mt][h][e]) * rs[h][e & 1] * ur[e >> 1];
    }
    if constexpr (kQ != Codes::none) {
        // The next product's rows: relu2 rounded as relu2_f16, then in steps of a 255th of the largest of each 64 outputs of a
        // row (warps 0..3 hold the block's first 64, warps 4..7 the second). Outputs for combine_rows_i8: steps of a 127th
        // of the largest of each 16, which one warp holds.
        __syncthreads();   // every warp is done with the stages
        float* red = reinterpret_cast<float*>(smem);   // rows: [warp][row]; then [8 + half][row]: 255 / largest
        __half* const stp = reinterpret_cast<__half*>(smem);   // outputs: [row][warp] the steps
        float own[MT][2];                                      // outputs: 1 / step
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if constexpr (kQ == Codes::rows) {
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float v = fmaxf(acc[mt][h][e], 0.0f);
                        acc[mt][h][e] = __half2float(__float2half_rn(fminf(v * v, 65504.0f)));
                    }
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const auto size = [](float v) { return kQ == Codes::rows ? v : fabsf(v); };
                float m = fmaxf(fmaxf(size(acc[mt][0][2 * j]), size(acc[mt][0][2 * j + 1])), fmaxf(size(acc[mt][1][2 * j]), size(acc[mt][1][2 * j + 1])));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                const int row = mt * 16 + g + 8 * j;
                if constexpr (kQ == Codes::rows) {
                    if (t == 0) red[wn * BM + row] = m;
                } else {
                    // rounded up: no code beyond 127
                    const __half st = __float2half_ru(fminf(m / 127.0f, 65504.0f));
                    const float sf = __half2float(st);
                    own[mt][j] = sf > 0.0f ? 1.0f / sf : 0.0f;
                    if (t == 0) stp[row * 8 + wn] = st;
                }
            }
        }
        if constexpr (kQ == Codes::rows) {
            __syncthreads();
            const int half = tid >> 7, row = tid & 127, KN = steps_of(p.n);
            float m = red[4 * half * BM + row];
#pragma unroll
            for (int w = 1; w < 4; ++w) m = fmaxf(m, red[(4 * half + w) * BM + row]);
            red[(8 + half) * BM + row] = m > 0.0f ? 255.0f / m : 0.0f;
            if (row < cnt && 2 * static_cast<int>(blockIdx.x) + half < KN)
                p.sy[static_cast<size_t>(r0 + row) * (KN + 2) + 2 * blockIdx.x + half] = m / 255.0f;
            __syncthreads();
        }
        // the codes through shared memory, as the 8-bit float form's (gemm.cu)
        const float* up = red + (8 + (wn >> 2)) * BM;
        uint8_t* const stg = smem + kQStage;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int nl = 16 * wn + 8 * (t >> 1) + 4 * h + 2 * (t & 1);
            const int col = (((nl >> 4) ^ g) << 4) + (nl & 15);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int ra = mt * 16 + g + 8 * j;
                    // v + 1.5 * 2^23 has rint(v) in its low bits
                    const float ups = kQ == Codes::rows ? up[ra] : own[mt][j];
                    const uint32_t a = __float_as_uint(__fmaf_rn(acc[mt][h][2 * j], ups, 12582912.0f));
                    const uint32_t b = __float_as_uint(__fmaf_rn(acc[mt][h][2 * j + 1], ups, 12582912.0f));
                    *reinterpret_cast<uint16_t*>(stg + ra * BN + col) = static_cast<uint16_t>((a & 255u) | ((b & 255u) << 8));
                }
        }
        __syncthreads();
        uint8_t* const qy = static_cast<uint8_t*>(p.y) + static_cast<size_t>(blockIdx.x) * BN;
        const int nb = p.n - blockIdx.x * BN;
#pragma unroll
        for (int i = 0; i < BM * (BN / 16) / kThreads; ++i) {
            const int idx = tid + i * kThreads, rw = idx >> 3, c = idx & 7;
            if (rw < cnt && c * 16 < nb)
                *reinterpret_cast<uint4*>(qy + static_cast<size_t>(r0 + rw) * p.ldy + c * 16) =
                    *reinterpret_cast<const uint4*>(stg + rw * BN + ((c ^ (rw & 7)) << 4));
        }
        if (kQ == Codes::outputs && tid < cnt)
            *reinterpret_cast<uint4*>(reinterpret_cast<__half*>(p.sy) + static_cast<size_t>(r0 + tid) * (p.n / 16) + blockIdx.x * (BN / 16)) =
                *reinterpret_cast<const uint4*>(stp + tid * 8);
    } else {
        f8_out<E, kGrouped>(p, acc, smem, 1.0f, r0, cnt);
    }
}

// A warp per (row, 64 inputs), 4 inputs in each of 16 lanes: codes, and the step as a float in m's place.
__global__ void quant_i8_kernel(const __half* __restrict__ x, int ldx, int rows, int k, uint8_t* __restrict__ q,
                                float* __restrict__ step) {
    const int ks = steps_of(k), i = blockIdx.x * blockDim.x + threadIdx.x, w = i >> 4, lane = i & 15;   // two groups a warp
    const int r = w / ks, gi = w % ks, c = gi * kI8Group + 4 * lane;
    if (r >= rows || c >= k) {   // the pad of an odd number of steps; the warp's other half may have work: take part in its shuffles
        float m = 0.0f;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (r < rows && lane == 0) step[static_cast<size_t>(r) * (ks + 2) + gi] = 0.0f;
        return;
    }
    const uint2 v = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(r) * ldx + c);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    float m = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(b.x), fabsf(b.y)));
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) step[static_cast<size_t>(r) * (ks + 2) + gi] = m / 127.0f;
    const float up = m > 0.0f ? 127.0f / m : 0.0f;
    const auto code = [up](float f) { return __float_as_uint(__fmaf_rn(f, up, 12582912.0f)) & 255u; };
    *reinterpret_cast<uint32_t*>(q + static_cast<size_t>(r) * k + c) =
        code(a.x) | (code(a.y) << 8) | (code(b.x) << 16) | (code(b.y) << 24);
}

// A warp per row, two steps a lane.
__global__ void finish_steps_kernel(int* __restrict__ m, int rows, int ks, float most) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, r = i >> 5, lane = i & 31;
    if (r >= rows) return;
    int* const mr = m + static_cast<size_t>(r) * (ks + 2);
    float st[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) st[j] = lane + 32 * j < ks ? __int_as_float(mr[lane + 32 * j]) : 0.0f;
    float big = fmaxf(st[0], st[1]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) big = fmaxf(big, __shfl_xor_sync(0xffffffffu, big, o));
#pragma unroll
    for (int j = 0; j < 2; ++j)
        if (lane + 32 * j < ks) mr[lane + 32 * j] = big > 0.0f ? static_cast<int>(rintf(st[j] / big * most)) : 0;
    if (lane == 0) *reinterpret_cast<int2*>(mr + ks) = make_int2(__float_as_int(big / most * (1 << kI8Shift)), 0);
}

// A warp per output row; the scales of a group of 8 rows lie together, 8 bytes per 16 inputs.
__global__ void tops_kernel(const uint8_t* __restrict__ scl, int kb, uint8_t* __restrict__ top) {
    const int row = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t* p = scl + static_cast<size_t>(blockIdx.x) * kb * kR8Scales + row;
    uint32_t t = 0;
    for (int b = lane; b < kb; b += 32) t = max(t, static_cast<uint32_t>(p[static_cast<size_t>(b) * kR8Scales]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) t = max(t, __shfl_xor_sync(0xffffffffu, t, o));
    if (lane == 0) top[8 * blockIdx.x + row] = static_cast<uint8_t>(t);
}

template <GemmEpi E, bool kGrouped, bool kU, Codes kQ>
void run(const PI& p, dim3 grid, cudaStream_t s) {
    static const bool once = [] {
        cudaFuncSetAttribute(gemm_i8_kernel<E, kGrouped, kU, kQ>, cudaFuncAttributeMaxDynamicSharedMemorySize, i8::kSmemI);
        return true;
    }();
    (void)once;
    gemm_i8_kernel<E, kGrouped, kU, kQ><<<grid, f8::kThreads, i8::kSmemI, s>>>(p);
}
template <bool kGrouped, bool kU>
void run_epi(const PI& p, dim3 grid, GemmEpi epi, cudaStream_t s) {
    switch (epi) {
    case GemmEpi::store_f32: run<GemmEpi::store_f32, kGrouped, kU, Codes::none>(p, grid, s); break;
    case GemmEpi::store_f16: run<GemmEpi::store_f16, kGrouped, kU, Codes::none>(p, grid, s); break;
    case GemmEpi::add_f32: run<GemmEpi::add_f32, kGrouped, kU, Codes::none>(p, grid, s); break;
    case GemmEpi::relu2_f16: run<GemmEpi::relu2_f16, kGrouped, kU, Codes::none>(p, grid, s); break;
    }
}
template <bool kGrouped>
void run_any(const PI& p, dim3 grid, GemmEpi epi, bool unsigned_q, cudaStream_t s) {
    if (unsigned_q) run_epi<kGrouped, true>(p, grid, epi, s);
    else run_epi<kGrouped, false>(p, grid, epi, s);
}

PI params(const I8Rows& x, int n, int k, void* y, int ldy) {
    PI p{};
    p.q = x.q;
    p.m = x.m;
    p.n = n;
    p.k = k;
    p.y = y;
    p.ldy = ldy;
    p.stage16 = p.stage32 = true;
    return p;
}
PI dense(const R8& w, const I8Rows& x, int rows, void* y, int ldy) {
    PI p = params(x, w.n, w.k, y, ldy);
    p.nib = w.nib;
    p.scl = w.scl;
    p.gscale = w.gscale;
    p.top = w.top;
    p.rows = rows;
    return p;
}
PI grouped(const GemmGroup* groups, int n, int k, const int* tiles, const I8Rows& x, const int* gather, void* y, int ldy) {
    PI p = params(x, n, k, y, ldy);
    p.groups = groups;
    p.tiles = tiles;
    p.gather = gather;
    return p;
}
dim3 dense_grid(int n, int rows) { return dim3((n + f8::BN - 1) / f8::BN, (rows + f8::BM - 1) / f8::BM); }

}  // namespace

void row_tops(const uint8_t* scl, int n, int k, uint8_t* top) {
    const int kb = k / 16;
    static_assert(kR8Scales == 8);
    for (int g = 0; g < n / 8; ++g) {
        uint8_t t[8] = {};
        const uint8_t* p = scl + static_cast<size_t>(g) * kb * kR8Scales;
        for (int b = 0; b < kb; ++b)
            for (int r = 0; r < 8; ++r) t[r] = std::max(t[r], p[8 * b + r]);
        std::memcpy(top + 8 * g, t, 8);
    }
}
void row_tops_gpu(const uint8_t* scl, int n, int k, uint8_t* top, cudaStream_t s) {
    tops_kernel<<<n / 8, 256, 0, s>>>(scl, k / 16, top);
}

void gemm_quant_i8(const __half* x, int ldx, int rows, int k, const I8Rows& out, cudaStream_t s) {
    if (rows <= 0) return;
    quant_i8_kernel<<<(rows * i8_steps(k) + 15) / 16, 256, 0, s>>>(x, ldx, rows, k, out.q, reinterpret_cast<float*>(out.m));
    gemm_i8_finish_steps(out, rows, k, s);
}

void gemm_i8_finish_steps(const I8Rows& r, int rows, int k, cudaStream_t s) {
    if (rows > 0) finish_steps_kernel<<<(rows + 7) / 8, 256, 0, s>>>(r.m, rows, i8_steps(k), i8_most(r.unsigned_q));
}

void gemm_r8_i8(const R8& w, const I8Rows& x, int rows, void* y, int ldy, GemmEpi epi, cudaStream_t s) {
    if (rows > 0) run_any<false>(dense(w, x, rows, y, ldy), dense_grid(w.n, rows), epi, x.unsigned_q, s);
}

void gemm_r8_i8_split(const R8& w, const I8Rows& x, int rows, __half* y, int ldy, int nsplit, float* y2, int ldy2,
                      cudaStream_t s) {
    if (rows <= 0) return;
    PI p = dense(w, x, rows, y, ldy);
    p.y2 = y2;
    p.ldy2 = ldy2;
    p.nsplit = nsplit;
    run<GemmEpi::store_f16, false, false, Codes::none>(p, dense_grid(w.n, rows), s);
}

void gemm_r8_i8_q(const R8& w, const I8Rows& x, int rows, const I8Rows& out, cudaStream_t s) {
    if (rows <= 0) return;
    PI p = dense(w, x, rows, out.q, w.n);
    p.sy = reinterpret_cast<float*>(out.m);
    run<GemmEpi::relu2_f16, false, false, Codes::rows>(p, dense_grid(w.n, rows), s);
    gemm_i8_finish_steps(out, rows, w.n, s);
}

void gemm_r8_grouped_i8(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const I8Rows& x,
                        const int* gather_dev, void* y, int ldy, GemmEpi epi, cudaStream_t s) {
    if (ntiles > 0)
        run_any<true>(grouped(groups_dev, n, k, tiles_dev, x, gather_dev, y, ldy), dim3((n + f8::BN - 1) / f8::BN, ntiles), epi,
                      x.unsigned_q, s);
}

void gemm_r8_grouped_i8_q(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const I8Rows& x,
                          const int* gather_dev, int rows, const I8Rows& out, cudaStream_t s) {
    if (ntiles <= 0) return;
    PI p = grouped(groups_dev, n, k, tiles_dev, x, gather_dev, out.q, n);
    p.sy = reinterpret_cast<float*>(out.m);
    run<GemmEpi::relu2_f16, true, false, Codes::rows>(p, dim3((n + f8::BN - 1) / f8::BN, ntiles), s);
    gemm_i8_finish_steps(out, rows, n, s);
}

void gemm_r8_grouped_i8_out(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const I8Rows& x,
                            int8_t* y, __half* sy, cudaStream_t s) {
    if (ntiles <= 0) return;
    PI p = grouped(groups_dev, n, k, tiles_dev, x, nullptr, y, n);
    p.sy = reinterpret_cast<float*>(sy);
    const dim3 grid(n / f8::BN, ntiles);
    if (x.unsigned_q) run<GemmEpi::store_f32, true, true, Codes::outputs>(p, grid, s);
    else run<GemmEpi::store_f32, true, false, Codes::outputs>(p, grid, s);
}

}  // namespace fp4::nh
