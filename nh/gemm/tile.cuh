// tile.cuh - what the prompt path's product kernels share (gemm.cu, gemm_i8.cu): the tensor cores' instructions, copies
// into shared memory, and the 128 x 128 tile of both 8-bit forms with the way its sums leave the block.
#pragma once

#include "nh/gemm/gemm.h"

#pragma nv_diag_suppress 128   // a loop after a branch that returns in some forms of a template

namespace fp4::nh {

namespace {

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// 16 bytes global -> shared without registers; bytes = 0 fills the 16 bytes with zeros (rows past the end).
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ void cp4(uint32_t dst, const void* src, uint32_t bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
// two f16 pairs -> 4 e4m3 bytes (rounded to nearest, saturating), a.lo a.hi b.lo b.hi from the low byte up
__device__ __forceinline__ uint32_t f8pack(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("{ .reg .b16 l, h;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 l, %1;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 h, %2;\n"
        "  mov.b32 %0, {l, h}; }\n"
        : "=r"(d) : "r"(a), "r"(b));
    return d;
}
__device__ __forceinline__ void mma8(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_h(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <GemmEpi E>
__device__ __forceinline__ void store2(void* y, size_t off, float v0, float v1) {
    if constexpr (E == GemmEpi::store_f32) {
        *reinterpret_cast<float2*>(static_cast<float*>(y) + off) = make_float2(v0, v1);
    } else if constexpr (E == GemmEpi::add_f32) {
        float2* p = reinterpret_cast<float2*>(static_cast<float*>(y) + off);
        const float2 o = *p;
        *p = make_float2(o.x + v0, o.y + v1);
    } else if constexpr (E == GemmEpi::store_f16) {
        *reinterpret_cast<__half2*>(static_cast<__half*>(y) + off) = __floats2half2_rn(v0, v1);
    } else {
        v0 = fmaxf(v0, 0.0f);
        v1 = fmaxf(v1, 0.0f);
        *reinterpret_cast<__half2*>(static_cast<__half*>(y) + off) =
            __floats2half2_rn(fminf(v0 * v0, 65504.0f), fminf(v1 * v1, 65504.0f));
    }
}

namespace f8 {
constexpr int BM = 128, BN = 128, BK = 128, ST = 3, kThreads = 256, MT = BM / 16, BKB = BK / 16, FL = 128;
constexpr int kXB = BM * BK, kWB = (BN / 8) * BKB * 64, kSB = (BN / 8) * BKB * 8, kQB = BM * 4;
constexpr int kStage = kXB + kWB + kSB + kQB, kSmem = kStage * ST;
static_assert(BM * 4 * BN <= kSmem);
constexpr int kQStage = 8192;   // kQ: the e4m3 tile's staging rows, past the row maxima ((kThreads / 32 + 1) * BM floats)
static_assert((kThreads / 32 + 1) * BM * 4 <= kQStage && kQStage + BM * BN <= kSmem);
constexpr int kXC = BM * (BK / 16) / kThreads, kWC = (BN / 8) * BKB * 4 / kThreads, kSC = (BN / 8) * BKB / 2;
static_assert(kXC * kThreads == BM * (BK / 16) && kWC * kThreads == (BN / 8) * BKB * 4 && kSC <= kThreads);
static_assert(BM <= kThreads && BK == FL && BM == kGemmTileRowsF8);
}  // namespace f8

struct P8 {
    const uint8_t* nib;   // dense: the matrix
    const uint8_t* scl;
    float gscale;
    const GemmGroup* groups;   // grouped: the matrices and the tile list
    const int* tiles;
    const int* gather;
    const uint8_t* q;   // X e4m3 [.][k]
    const float* sx;    // [.][ceil(k / 128)]
    void* y;
    float* sy;   // kQ: the e4m3 Y's scales [.][ceil(n / 128)]
    int ldy, n, k, rows;
    float* y2;   // store_f16 with y2: outputs n >= nsplit (a multiple of BN) as f32 to y2[.][n - nsplit]
    int ldy2, nsplit;
    bool stage16;   // fp16 outputs through shared memory (CASCADE3_NO_STAGE16=1: from the fragments, to compare)
    bool stage32;   // add_f32 through shared memory (CASCADE3_NO_STAGE32=1: from the fragments, to compare)
};

// The sums of a block to its outputs: acc[m16 tile][half][4] of lane (g, t), times sc. Every thread of the block calls
// it, after its last use of the stages in shared memory.
template <GemmEpi E, bool kGrouped>
__device__ __forceinline__ void f8_out(const P8& p, float (&acc)[f8::MT][2][4], uint8_t* smem, float sc, int r0, int cnt) {
    using namespace f8;
    const int tid = threadIdx.x, lane = tid & 31, wn = tid >> 5, g = lane >> 2, t = lane & 3;
    const int NG = p.n / 8, grp = blockIdx.x * (BN / 8) + 2 * wn + (t >> 1);
    if constexpr (E == GemmEpi::store_f16 || E == GemmEpi::relu2_f16) {
        // fp16 rows through shared memory too, as whole 16-byte pieces (as kQ above): rows of 256 bytes, chunk c
        // of row r at c ^ 2 (r & 7), so a store's 8 rows x 2 chunks and a row's 8 chunks the copy reads spread
        // over the banks. The condition is the same for the whole CTA (the barriers).
        const bool to_y2 = !kGrouped && E == GemmEpi::store_f16 && p.y2 && blockIdx.x * BN >= p.nsplit;
        if (p.stage16 && !to_y2 && (p.ldy & 7) == 0 && (reinterpret_cast<uintptr_t>(p.y) & 15) == 0) {
            __syncthreads();   // every warp is done with the stages
            uint8_t* const stg = smem;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int nl = 16 * wn + 8 * (t >> 1) + 4 * h + 2 * (t & 1);   // the output in the CTA's 128
                const int col = ((((nl >> 3) ^ (2 * g))) << 4) + (nl & 7) * 2;   // rows ra and ra + 8: ra & 7 == g
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int ra = mt * 16 + g;
                    float v[4] = {acc[mt][h][0] * sc, acc[mt][h][1] * sc, acc[mt][h][2] * sc, acc[mt][h][3] * sc};
                    if constexpr (E == GemmEpi::relu2_f16) {
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float r = fmaxf(v[e], 0.0f);
                            v[e] = fminf(r * r, 65504.0f);
                        }
                    }
                    *reinterpret_cast<__half2*>(stg + ra * (2 * BN) + col) = __floats2half2_rn(v[0], v[1]);
                    *reinterpret_cast<__half2*>(stg + (ra + 8) * (2 * BN) + col) = __floats2half2_rn(v[2], v[3]);
                }
            }
            __syncthreads();
            __half* const y = static_cast<__half*>(p.y) + static_cast<size_t>(blockIdx.x) * BN;
            const int nb = p.n - blockIdx.x * BN;   // this CTA's outputs (n is a multiple of 8)
#pragma unroll
            for (int i = 0; i < BM * (BN / 8) / kThreads; ++i) {
                const int idx = tid + i * kThreads, row = idx >> 4, c = idx & 15;
                if (row < cnt && c * 8 < nb)
                    *reinterpret_cast<uint4*>(y + static_cast<size_t>(r0 + row) * p.ldy + c * 8) =
                        *reinterpret_cast<const uint4*>(stg + row * (2 * BN) + ((c ^ (2 * (row & 7))) << 4));
            }
            return;
        }
    }
    if constexpr (E == GemmEpi::add_f32) {   // before the return below: the barriers need every thread
        if (p.stage32 && (p.ldy & 3) == 0 && (reinterpret_cast<uintptr_t>(p.y) & 15) == 0) {
            // The sums (unscaled) through shared memory, then each thread adds whole 16-byte pieces of rows: Y loaded
            // and stored as 16 bytes a lane, 512 bytes a row, instead of 8-byte pieces from the fragments. Rows of
            // 512 bytes, chunk c of row r at c ^ (r & 7). y + sum * sc rounded as the fragment form rounds it, the
            // product first (an fma moves the logits: KL 8.9e-3 over a text of 43.5K tokens).
            __syncthreads();   // every warp is done with the stages
            float* const stg = reinterpret_cast<float*>(smem);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int nl = 16 * wn + 8 * (t >> 1) + 4 * h + 2 * (t & 1);   // the output in the CTA's 128
                const int col = (((nl >> 2) ^ g) << 2) + (nl & 3);              // rows ra and ra + 8: ra & 7 == g
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int ra = mt * 16 + g;
                    *reinterpret_cast<float2*>(stg + ra * BN + col) = make_float2(acc[mt][h][0], acc[mt][h][1]);
                    *reinterpret_cast<float2*>(stg + (ra + 8) * BN + col) = make_float2(acc[mt][h][2], acc[mt][h][3]);
                }
            }
            __syncthreads();
            float* const y = static_cast<float*>(p.y) + static_cast<size_t>(blockIdx.x) * BN;
            const int nb = p.n - blockIdx.x * BN;   // this CTA's outputs (n is a multiple of 4)
            constexpr int kPer = BM * (BN / 4) / kThreads, kBatch = 8;
#pragma unroll
            for (int i0 = 0; i0 < kPer; i0 += kBatch) {
                float4 o[kBatch];
#pragma unroll
                for (int i = 0; i < kBatch; ++i) {   // the loads of a batch first: they do not wait on each other
                    const int idx = tid + (i0 + i) * kThreads, row = idx >> 5, c = idx & 31;
                    o[i] = row < cnt && c * 4 < nb
                               ? *reinterpret_cast<const float4*>(y + static_cast<size_t>(r0 + row) * p.ldy + c * 4)
                               : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
#pragma unroll
                for (int i = 0; i < kBatch; ++i) {
                    const int idx = tid + (i0 + i) * kThreads, row = idx >> 5, c = idx & 31;
                    if (row < cnt && c * 4 < nb) {
                        const float4 a = *reinterpret_cast<const float4*>(stg + row * BN + ((c ^ (row & 7)) << 2));
                        *reinterpret_cast<float4*>(y + static_cast<size_t>(r0 + row) * p.ldy + c * 4) =
                            make_float4(o[i].x + __fmul_rn(a.x, sc), o[i].y + __fmul_rn(a.y, sc),
                                        o[i].z + __fmul_rn(a.z, sc), o[i].w + __fmul_rn(a.w, sc));
                    }
                }
            }
            return;
        }
    }
    if (grp >= NG) return;
    if constexpr (E == GemmEpi::store_f16 && !kGrouped) {
        if (p.y2 && blockIdx.x * BN >= p.nsplit) {   // the CTA's outputs are all past the split
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int n = 8 * grp + 4 * h + 2 * (t & 1) - p.nsplit;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const int ra = mt * 16 + g;
                    if (ra < cnt)
                        store2<GemmEpi::store_f32>(p.y2, static_cast<size_t>(r0 + ra) * p.ldy2 + n, acc[mt][h][0] * sc,
                                                   acc[mt][h][1] * sc);
                    if (ra + 8 < cnt)
                        store2<GemmEpi::store_f32>(p.y2, static_cast<size_t>(r0 + ra + 8) * p.ldy2 + n,
                                                   acc[mt][h][2] * sc, acc[mt][h][3] * sc);
                }
            }
            return;
        }
    }
    if constexpr (E == GemmEpi::add_f32) {
        // All of a half's old values first, then the sums: through store2 each load would wait for the store before it
        // (y may alias), 32 memory round trips in a row per thread with one CTA per SM (2688x4096 at 16K rows: 71.6
        // TFLOPS against 83.6 for store_f32).
        float* const y = static_cast<float*>(p.y);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int n = 8 * grp + 4 * h + 2 * (t & 1);
            float2 o[MT][2];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ra = mt * 16 + g;
                o[mt][0] = ra < cnt ? *reinterpret_cast<const float2*>(y + static_cast<size_t>(r0 + ra) * p.ldy + n)
                                    : make_float2(0.0f, 0.0f);
                o[mt][1] = ra + 8 < cnt
                               ? *reinterpret_cast<const float2*>(y + static_cast<size_t>(r0 + ra + 8) * p.ldy + n)
                               : make_float2(0.0f, 0.0f);
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int ra = mt * 16 + g;
                if (ra < cnt)
                    *reinterpret_cast<float2*>(y + static_cast<size_t>(r0 + ra) * p.ldy + n) =
                        make_float2(o[mt][0].x + acc[mt][h][0] * sc, o[mt][0].y + acc[mt][h][1] * sc);
                if (ra + 8 < cnt)
                    *reinterpret_cast<float2*>(y + static_cast<size_t>(r0 + ra + 8) * p.ldy + n) =
                        make_float2(o[mt][1].x + acc[mt][h][2] * sc, o[mt][1].y + acc[mt][h][3] * sc);
            }
        }
        return;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int n = 8 * grp + 4 * h + 2 * (t & 1);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int ra = mt * 16 + g;
            if (ra < cnt)
                store2<E>(p.y, static_cast<size_t>(r0 + ra) * p.ldy + n, acc[mt][h][0] * sc, acc[mt][h][1] * sc);
            if (ra + 8 < cnt)
                store2<E>(p.y, static_cast<size_t>(r0 + ra + 8) * p.ldy + n, acc[mt][h][2] * sc, acc[mt][h][3] * sc);
        }
    }
}

}  // namespace

}  // namespace fp4::nh
