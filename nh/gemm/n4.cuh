// n4.cuh - the prompt path's product on the N1X's 4-bit tensor instruction (mma.sync m16n8k64 mxf4nvf4: E2M1 codes
// with an E4M3 scale per 16 inputs on both sides). The weights enter as R8 stores them, only regrouped in registers;
// X enters as two NVFP4 terms (the second one the first one's residual), so a k64 step costs two instructions, the
// price of one e4m3 product, without its rounding of the weights and with a third of its error in X.
//
// X in the N4 form (gemm_n4.h): per row and 64 inputs 64 code bytes (term 0's 32, then term 1's) and 8 scale bytes
// (term 0's 4 blocks of 16, then term 1's), and one power of two per row that all its scales share, in the last four
// bytes of the row's scale record. The codes of 8 inputs i0..i7 are 4 bytes, byte j = i_j | i_(4+j) << 4: the order in
// which two R8 words give a B register without moving single codes (the sum over k does not care, as long as both
// sides agree).
#pragma once

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "nh/gemm/gemm.h"
#include "nh/gemm/gemm_n4.h"

namespace fp4::nh::n4 {

__device__ __forceinline__ uint32_t saddr(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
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
// the low nibbles of a, the high ones of b
__device__ __forceinline__ uint32_t merge(uint32_t a, uint32_t b) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 252645135, 0xE4;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}
// a value the compiler keeps in its register instead of computing it again at every use
__device__ __forceinline__ uint32_t held(uint32_t v) {
    asm volatile("" : "+r"(v));
    return v;
}
__device__ __forceinline__ void ldsm4(uint32_t (&a)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(addr));
}
__device__ __forceinline__ uint32_t lds(uint32_t addr, int off) {
    uint32_t v;
    asm volatile("ld.shared.b32 %0, [%1];" : "=r"(v) : "r"(addr + off));
    return v;
}
__device__ __forceinline__ uint4 lds4(uint32_t addr, int off) {
    uint4 v;
    asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(addr + off));
    return v;
}
// D += (A(16x64) * its scales) * (B(64x8) * its scales). kTidA 0: lanes 4g, 4g+1 give the scales of rows g, g+8; 1:
// lanes 4g+2, 4g+3. B's scales: lane 4g gives column g's.
template <int kTidA>
__device__ __forceinline__ void mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1, uint32_t sa,
                                    uint32_t sb) {
    asm("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, %12}, %11, {0, 0};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb), "n"(kTidA));
}
// four values as E2M1 codes in nibbles 0..3, to nearest, saturating
__device__ __forceinline__ uint32_t e2m1x4(float a, float b, float c, float d) {
    uint32_t r;
    asm("{ .reg .b8 x, y; .reg .b16 h; cvt.rn.satfinite.e2m1x2.f32 x, %2, %1; cvt.rn.satfinite.e2m1x2.f32 y, %4, %3; "
        "mov.b16 h, {x, y}; cvt.u32.u16 %0, h; }"
        : "=r"(r) : "f"(a), "f"(b), "f"(c), "f"(d));
    return r;
}
// the values of the two codes in the low byte of c
__device__ __forceinline__ float2 e2m1_vals(uint32_t c) {
    uint32_t d;
    asm("{ .reg .b8 lo, hi; .reg .b16 h; cvt.u16.u32 h, %1; mov.b16 {lo, hi}, h; cvt.rn.f16x2.e2m1x2 %0, lo; }"
        : "=r"(d) : "r"(c));
    return __half22float2(*reinterpret_cast<const __half2*>(&d));
}
// v0, v1 -= those values times s (exact products, one rounding)
__device__ __forceinline__ void residual2(uint32_t c, float s, float& v0, float& v1) {
    const float2 f = e2m1_vals(c);
    v0 = __fmaf_rn(-f.x, s, v0);
    v1 = __fmaf_rn(-f.y, s, v1);
}

// ---- scales of X: 8 bits, value 2^(e - 17) (1 + m / 8) for the byte e << 3 | m (e >= 1), 0 is zero ----
// Written so by every producer; e4() turns them into the E4M3 bytes the instruction reads, relative to the row's
// power of two (its largest block at E4M3 exponent 14, blocks 2^-14 below it are dropped).
inline constexpr int kE5Off = (127 - 17) << 3;
__device__ __forceinline__ uint32_t e5_of(float v) {   // v >= 0, to nearest
    const int b = static_cast<int>((__float_as_uint(v) + 0x80000u) >> 20) - kE5Off;
    return static_cast<uint32_t>(b < 8 ? 0 : b > 255 ? 255 : b);
}
__device__ __forceinline__ float e5_val(uint32_t b) { return b ? __uint_as_float((b + kE5Off) << 20) : 0.0f; }
__device__ __forceinline__ uint32_t e4_of(uint32_t b, int off) {   // off: the row's exponent shift
    const int v = static_cast<int>(b) - (off << 3);
    return static_cast<uint32_t>(b == 0u || v < 8 ? 0 : v);
}
__device__ __forceinline__ float row_factor(int off) { return __uint_as_float(static_cast<uint32_t>(127 - 10 + off) << 23); }

// 1 / s to the last bit or so: it only picks the codes, what they miss goes into the next term
__device__ __forceinline__ float rcp(float s) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s));
    return r;
}

// What a product's blocks read their inputs through: tensor maps, one for each shape of box. First in the kernel's
// parameters, where their addresses are multiples of 128 (the copy engine takes no others).
struct PN {
    CUtensorMap x[4];    // X's codes, boxes of 32, 64, 96 and 128 rows
    CUtensorMap xs;      // its scale records
    CUtensorMap w, ws;   // dense: the matrix's codes and scales
    float gscale;
    const GemmGroup* groups;   // grouped: the matrices (their maps: GemmGroup::top) and the tile list (group, first row, rows)
    const int* tiles;
    const int* gather;
    const uint8_t* q;    // X: codes [.][k], scale records [.][n4_scales(k)]
    const uint8_t* qs;
    void* y;
    uint8_t* ys;         // kQ: the output's scale records (e5 bytes; fix_kernel makes them E4M3)
    int ldy, n, k, rows;
    float* y2;
    int ldy2, nsplit;
    int gr, gn;          // the tiles: gr along the rows, gn along the outputs
    int rb;              // their order: blocks of rb along the rows; in a block the rows run first, then the outputs
    int at;              // grouped: the launch's counter in tile_next
};

// mbarriers in shared memory at address b
__device__ __forceinline__ void bar_init(uint32_t b, uint32_t n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t b) {
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(b) : "memory");
}
// ... which also waits for `bytes` more from the copy engine; the second form does not arrive itself
__device__ __forceinline__ void bar_arrive_expect(uint32_t b, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_expect(uint32_t b, uint32_t bytes) {
    asm volatile("mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [%0], %1;" ::"r"(b), "r"(bytes) : "memory");
}
// the thread arrives when every copy it has issued is in
__device__ __forceinline__ void bar_arrive_copies(uint32_t b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(b) : "memory");
}
// Every lane looks for itself: a vote and a uniform branch cost the products more than they save here.
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%0], %1;\n"
                 " @!p bra W_%=;\n}" ::"r"(b), "r"(parity) : "memory");
}
// one more has arrived at the counter; the one that gets `last` is the last one, and it starts again
__device__ __forceinline__ uint32_t count_in(uint32_t counter, uint32_t last) {
    uint32_t r;
    asm volatile("atom.acq_rel.cta.shared.inc.u32 %0, [%1], %2;" : "=r"(r) : "r"(counter), "r"(last) : "memory");
    return r;
}
// a box of tensor map m from (column, row) on, its bytes told to the mbarrier `bar`
__device__ __forceinline__ void copy_box(uint32_t dst, const CUtensorMap* m, int column, int row, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
                 "l"(m), "r"(column), "r"(row), "r"(bar) : "memory");
}

// Grouped products: the number of tiles given out so far, one counter for each stream (its launches run one after
// another). A launch leaves its counter at 0.
__device__ unsigned tile_next[kStreamNumbers];

// 128 rows (64 a warp row) x 256 outputs (64 a warp column) are one tile; k64 stages, ST of them in shared memory. A block
// works through many tiles and its ring of stages runs on over the tile borders: the first stages of a tile load while
// the last products of the one before run. As many stages as fit: X's one-term form takes less room.
template <int kTerms>
struct Ring {
    static constexpr int R = 128, N = 256, GN = 32, kWarps = 8, kThreads = 256, ST = kTerms == 1 ? 6 : 5;
    // a stage: X's codes [row][32 * terms], the weights' codes [inputs 0-31 / 32-63][group][128], their scales [group][32]
    static constexpr int kXR = 32 * kTerms, kXB = R * kXR, kWB = GN * 256, kWS = GN * 32, kStage = kXB + kWB + kWS;
    // the scales of X come 4 stages (32 bytes a row, one sector) at a time, into a ring of their own
    static constexpr int kSB = 3, kXS = R * 32;
    // then a "filled" and a "left" for each stage, and the tiles to come with their barrier
    static constexpr int kOffScales = kStage * ST, kOffFilled = kOffScales + kXS * kSB, kOffLeft = kOffFilled + 8 * ST;
    static constexpr int kOffTold = kOffLeft + 8 * ST, kOffTiles = kOffTold + 8;
    static constexpr int kSmem = kOffTiles + 16 + 896;   // its start is a multiple of 1024 (boxes with a swizzle), the block's of 128
};

// kTerms: 2, or 1 to leave the second term of X out (half the products, X with a plain NVFP4 error); a kQ product then
// writes one term too. kGather: the rows of X are where p.gather says; without it they lie in a row.
//
// The inputs come as the copy engine's boxes (rows picked one by one as plain 16-byte pieces), and no barrier stops the
// block: a stage's "filled" says that its data are in, its "left" that all eight warps have loaded what they need of it
// into registers, and the last of them sends for the stage that takes its place. A warp waits only for data, so the
// warps of a tile may be a ring apart, and one with fewer rows or outputs runs ahead.
template <GemmEpi E, bool kGrouped, bool kQ, int kTerms, bool kGather>
__global__ void __launch_bounds__(Ring<kTerms>::kThreads, 1) kernel(const __grid_constant__ PN p) {
    using C = Ring<kTerms>;
    constexpr int GN = C::GN, ST = C::ST, kThreads = C::kThreads;
    constexpr int kOT = E == GemmEpi::relu2_f16 ? kTerms : 2;   // kQ: the terms written
    extern __shared__ __align__(128) uint8_t smem[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
    // the warps of a warp row on schedulers 0-3 and of the next one on 2, 3, 0, 1: a tile with one row or with half its
    // columns or fewer has one warp on each of them and takes half the time
    const int wr = warp / 4, wc = (warp + 2 * wr) % 4;
    const int KT = p.k / 64, total = p.gr * p.gn;
    const uint32_t sbase = held((saddr(smem) + 1023u) & ~1023u), sxbase = sbase + C::kOffScales;
    const uint32_t filled = sbase + C::kOffFilled, left = sbase + C::kOffLeft, told = sbase + C::kOffTold;
    uint8_t* const ring = smem + (sbase - saddr(smem));
    int* const tiles_in = reinterpret_cast<int*>(ring + C::kOffTiles);
    if (tid == 0) {
        bar_init(told, 1);
        for (int i = 0; i < ST; ++i) {
            bar_init(filled + 8 * i, kGather ? kThreads : 1);
            if constexpr (kGather) bar_init(left + 8 * i, C::kWarps);
            else *reinterpret_cast<uint32_t*>(ring + C::kOffLeft + 8 * i) = 0;
        }
    }
    __syncthreads();

    // ---- the tiles. Dense: every 48th of them. Grouped: a block starts with its own number and asks the counter for the
    // others, one tile ahead, until it gets one past the end: `total` questions in all, and the last one clears it.
    struct Tile {
        const CUtensorMap* w;   // the codes' map, the scales' behind it
        float gscale;
        int r0, cnt, gbase;
    };
    auto tile_of = [&](int idx) {
        const int blk = idx / (p.rb * p.gn), in = idx - blk * p.rb * p.gn, bs = min(p.rb, p.gr - blk * p.rb);
        const int bn = in / bs, br = blk * p.rb + in - bn * bs;
        Tile a;
        a.gbase = bn * GN;
        if constexpr (kGrouped) {
            const int* const tl = p.tiles + 3 * br;
            const GemmGroup* const gr = p.groups + tl[0];
            a.r0 = tl[1], a.cnt = tl[2];
            a.w = reinterpret_cast<const CUtensorMap*>(gr->top), a.gscale = gr->gscale;
        } else {
            a.w = &p.w, a.gscale = p.gscale;
            a.r0 = br * C::R;
            a.cnt = min(C::R, p.rows - a.r0);
        }
        return a;
    };
    auto ask = [&]() {
        const int v = static_cast<int>(atomicAdd(&tile_next[p.at], 1u));
        if (v == total - 1) tile_next[p.at] = 0;
        return v + static_cast<int>(gridDim.x);
    };

    // ---- the copies of stage k of tile a into place `slot` of the ring; sb: the place of X's scales
    constexpr int kXP = 2 * kTerms, kXC = kGather ? C::R * kXP / kThreads : 1;   // kGather: 16-byte pieces of X's codes a row, a thread's
    const uint8_t *xsrc[kXC], *xssrc = nullptr;
    const int xr = tid / kXP, xp = tid % kXP;
    // Rows lie in shared memory as the boxes' swizzle leaves them: the 8 rows of an ldmatrix fall in 8 banks.
    const uint32_t xdst = kGather ? held(sbase + xr * C::kXR + ((xp ^ (kTerms == 2 ? (xr >> 1) & 3 : (xr >> 2) & 1)) << 4)) : 0u;
    auto send_w = [&](const Tile& a, int k, int slot) {
        const uint32_t to = sbase + slot * C::kStage + C::kXB, bar = filled + 8 * slot;
        copy_box(to, a.w, k * 64, a.gbase, bar);
        copy_box(to + C::kWB / 2, a.w, k * 64 + 32, a.gbase, bar);
        copy_box(to + C::kWB, a.w + 1, k * 8, a.gbase, bar);
    };
    auto send = [&](const Tile& a, int k, int slot, int sb) {   // by one thread
        const uint32_t bar = filled + 8 * slot;
        const int h = (max(a.cnt, 1) - 1) >> 5;
        const bool scales = (k & 3) == 0;
        bar_arrive_expect(bar, (h + 1) * 32 * C::kXR + C::kWB + C::kWS + (scales ? C::kXS : 0));
        copy_box(sbase + slot * C::kStage, &p.x[h], k * 16, a.r0, bar);
        if (scales) copy_box(sxbase + sb * C::kXS, &p.xs, k * 2, a.r0, bar);
        send_w(a, k, slot);
    };
    auto rows_of = [&](const Tile& a) {   // kGather: where the thread's pieces come from
#pragma unroll
        for (int i = 0; i < kXC; ++i) {
            const int r = xr + i * (kThreads / kXP);
            xsrc[i] = p.q + static_cast<size_t>(p.gather[a.r0 + (r < a.cnt ? r : 0)]) * p.k + xp * 16;
        }
        const int r = tid >> 1;
        xssrc = p.qs + static_cast<size_t>(p.gather[a.r0 + (r < a.cnt ? r : 0)]) * n4_scales(p.k) + (tid & 1) * 16;
    };
    auto fetch = [&](const Tile& a, int k, int slot, int sb) {   // kGather: by all threads
        const uint32_t bar = filled + 8 * slot;
        if (tid == 0) bar_expect(bar, C::kWB + C::kWS), send_w(a, k, slot);
#pragma unroll
        for (int i = 0; i < kXC; ++i)
            cp16(xdst + slot * C::kStage + i * (kThreads / kXP * C::kXR), xsrc[i] + k * 64, xr + i * (kThreads / kXP) < a.cnt ? 16 : 0);
        if ((k & 3) == 0) cp16(sxbase + sb * C::kXS + tid * 16, xssrc + k * 8, (tid >> 1) < a.cnt ? 16 : 0);
        bar_arrive_copies(bar);
    };

    const int mine = (total - static_cast<int>(blockIdx.x) + static_cast<int>(gridDim.x) - 1) / static_cast<int>(gridDim.x);   // dense
    Tile cur = tile_of(blockIdx.x), nxt = cur;
    if constexpr (kGather) {
        rows_of(cur);
        for (int i = 0; i < ST; ++i) fetch(cur, i, i, i >> 2);
    } else if (tid == 0) {
        for (int i = 0; i < ST; ++i) send(cur, i, i, i >> 2);
    }
    if (kGrouped && tid == 0) tiles_in[1] = ask(), bar_arrive(told);

    float acc[4][4][2][4];
    auto clear = [&](int np) {
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) acc[i][np][h][0] = acc[i][np][h][1] = acc[i][np][h][2] = acc[i][np][h][3] = 0.0f;
    };
#pragma unroll
    for (int np = 0; np < 4; ++np) clear(np);

    // ldmatrix: lane l addresses row (l & 7) + 8 ((l >> 3) & 1) of an m16 tile, piece l >> 4 of a term
    const int lr = (lane & 7) + 8 * ((lane >> 3) & 1), lp = lane >> 4, lsw = kTerms == 2 ? (lr >> 1) & 3 : (lr >> 2) & 1;
    const uint32_t a0off = held(sbase + (wr * 64 + lr) * C::kXR + ((lp ^ lsw) << 4));
    const uint32_t a1off = kTerms == 2 ? held(sbase + (wr * 64 + lr) * C::kXR + (((2 + lp) ^ lsw) << 4)) : 0u;
    const uint32_t soff = held(sxbase + (wr * 64 + g + 8 * (t & 1)) * 32 + (t >> 1) * 4);
    const uint32_t woff = held(sbase + C::kXB + (wc * 8 + (g >> 2)) * 128 + ((t >> 1) * 4 + 2 * (t & 1)) * 16 + (g & 3) * 4);
    const uint32_t wsoff = held(sbase + C::kXB + C::kWB + (wc * 8 + (g >> 2)) * 32);
    const uint32_t bsel = held(static_cast<uint32_t>(g & 3) | static_cast<uint32_t>(4 + (g & 3)) << 4);
    struct B {
        uint32_t c[2][2], s[2];   // [outputs 0-7 / 8-15 of the pair]: codes, scales
    };
    auto fetch_b = [&](int np, int slot) {
        const uint32_t sp = woff + slot * C::kStage, ss = wsoff + slot * C::kStage;
        B b;
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
            const uint32_t w0 = lds(sp, hb * (C::kWB / 2) + np * 256), w1 = lds(sp, hb * (C::kWB / 2) + np * 256 + 16);
            b.c[0][hb] = merge(w0, w1 << 4);
            b.c[1][hb] = merge(w0 >> 4, w1);
        }
        const uint4 x = lds4(ss, np * 64), y = lds4(ss, np * 64 + 16);
        b.s[0] = prmt(prmt(x.x, x.z, bsel), prmt(y.x, y.z, bsel), 0x5410);
        b.s[1] = prmt(prmt(x.y, x.w, bsel), prmt(y.y, y.w, bsel), 0x5410);
        return b;
    };
    float fr[4][2];   // gscale * the row factors of the lane's 8 rows, for the tile's end
    // the outputs of pairs np0, np0 + 1 leave (kQ: all four, a block of 64 inputs of the next product)
    auto emit = [&](int np0) {
        // lane (g, t): rows g and g + 8 of an m16 tile; pair np, half h: outputs n, n + 1 with
        // n = 8 (2 pair + t / 2) + 4 h + 2 (t & 1). A swap with lane t ^ 1 gives every lane 4 outputs in a row.
        const int colp = (cur.gbase >> 1) + wc * 4;   // the warp's first pair of groups
        const bool odd = t & 1;
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            const int ra = wr * 64 + mt * 16 + g;
            const int row[2] = {cur.r0 + (ra < cur.cnt ? ra : 0), cur.r0 + (ra + 8 < cur.cnt ? ra + 8 : 0)};
            const bool ok[2] = {ra < cur.cnt, ra + 8 < cur.cnt};
            const float* const f = fr[mt];
            if constexpr (kQ) {
                // rows quantised to the N4 form here (relu2: the next product's X): pair np is one block of 16
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    uint32_t hw[2][4];
                    uint32_t sw[2] = {0u, 0u};
#pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        float v[4] = {acc[mt][np][0][2 * r], acc[mt][np][0][2 * r + 1], acc[mt][np][1][2 * r], acc[mt][np][1][2 * r + 1]};
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float u = v[e] * f[r], up = fmaxf(u, 0.0f);
                            v[e] = E == GemmEpi::relu2_f16 ? fminf(up * up, 65504.0f) : u;
                        }
#pragma unroll
                        for (int tm = 0; tm < kOT; ++tm) {
                            float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
                            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
                            const uint32_t sc = e5_of(m * (1.0f / 6.0f));
                            const float s = e5_val(sc), inv = sc ? rcp(s) : 0.0f;
                            const uint32_t c = e2m1x4(v[0] * inv, v[2] * inv, v[1] * inv, v[3] * inv);
                            hw[tm][np] = c;
                            sw[tm] |= sc << (8 * np);
                            if (tm + 1 < kOT) {
                                residual2(c, s, v[0], v[2]);
                                residual2(c >> 8, s, v[1], v[3]);
                            }
                        }
                    }
                    const int step = (colp >> 2);
                    uint8_t* const qy = static_cast<uint8_t*>(p.y) + static_cast<size_t>(row[r]) * p.ldy + step * 64;
                    const bool put = ok[r] && step * 64 < p.n;
#pragma unroll
                    for (int tm = 0; tm < kOT; ++tm) {
                        // 4 x 4 transpose of half-words over the quad: lane t gets block t's 8 code bytes
                        const uint32_t s0 = odd ? (hw[tm][0] | hw[tm][2] << 16) : (hw[tm][1] | hw[tm][3] << 16);
                        const uint32_t k0 = odd ? (hw[tm][1] | hw[tm][3] << 16) : (hw[tm][0] | hw[tm][2] << 16);
                        const uint32_t o0 = __shfl_xor_sync(0xffffffffu, s0, 1);
                        const uint32_t e0 = odd ? o0 : k0, e1 = odd ? k0 : o0;   // from lanes (t & 2), (t & 2) + 1
                        const uint32_t lo = prmt(e0, e1, 0x5410), hi = prmt(e0, e1, 0x7632);   // blocks (t & 1), 2 + (t & 1)
                        const uint32_t o1 = __shfl_xor_sync(0xffffffffu, (t & 2) ? lo : hi, 2);
                        const uint2 w = (t & 2) ? make_uint2(o1, hi) : make_uint2(lo, o1);
                        if (put) *reinterpret_cast<uint2*>(qy + tm * 32 + t * 8) = w;
                    }
                    if (put && t == 0)
                        *reinterpret_cast<uint2*>(p.ys + static_cast<size_t>(row[r]) * n4_scales(p.ldy) + step * 8) = make_uint2(sw[0], sw[1]);
                }
            } else if constexpr (E == GemmEpi::store_f16) {
                const bool f32 = p.y2 && !kGrouped && colp * 16 >= p.nsplit;   // the last outputs in fp32 beside them
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (f32) {
#pragma unroll
                        for (int np = np0; np < np0 + 2; ++np) {
                            const int n = (colp + np) * 16;
                            if (!ok[r] || n >= p.n) continue;
                            float2* const q = reinterpret_cast<float2*>(p.y2 + static_cast<size_t>(row[r]) * p.ldy2 + n - p.nsplit +
                                                                        8 * (t >> 1) + 2 * (t & 1));
                            q[0] = make_float2(acc[mt][np][0][2 * r] * f[r], acc[mt][np][0][2 * r + 1] * f[r]);
                            q[2] = make_float2(acc[mt][np][1][2 * r] * f[r], acc[mt][np][1][2 * r + 1] * f[r]);
                        }
                        continue;
                    }
                    // lanes t, t ^ 1 hold the same 8 outputs of both pairs of two: each takes the 8 of one pair
                    {
                        const int np = np0;
                        uint32_t u[2][2];
#pragma unroll
                        for (int j = 0; j < 2; ++j)
#pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const __half2 v = __floats2half2_rn(acc[mt][np + j][h][2 * r] * f[r], acc[mt][np + j][h][2 * r + 1] * f[r]);
                                u[j][h] = *reinterpret_cast<const uint32_t*>(&v);
                            }
                        const uint32_t o0 = __shfl_xor_sync(0xffffffffu, odd ? u[0][0] : u[1][0], 1);
                        const uint32_t o1 = __shfl_xor_sync(0xffffffffu, odd ? u[0][1] : u[1][1], 1);
                        const uint4 w = odd ? make_uint4(o0, u[1][0], o1, u[1][1]) : make_uint4(u[0][0], o0, u[0][1], o1);
                        const int n = (colp + np + (t & 1)) * 16 + 8 * (t >> 1);
                        if (ok[r] && n < p.n)
                            *reinterpret_cast<uint4*>(static_cast<__half*>(p.y) + static_cast<size_t>(row[r]) * p.ldy + n) = w;
                    }
                }
            } else {
                // the old values of 16 rows first: the loads do not wait on each other
                float4 old[2][2];
                if constexpr (E == GemmEpi::add_f32) {
#pragma unroll
                    for (int r = 0; r < 2; ++r)
#pragma unroll
                        for (int np = np0; np < np0 + 2; ++np) {
                            const int n = (colp + np) * 16 + 4 * t;
                            old[r][np - np0] = ok[r] && n < p.n ? *reinterpret_cast<const float4*>(static_cast<const float*>(p.y) +
                                                                                           static_cast<size_t>(row[r]) * p.ldy + n)
                                                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        }
                }
#pragma unroll
                for (int r = 0; r < 2; ++r)
#pragma unroll
                    for (int np = np0; np < np0 + 2; ++np) {
                        const int n = (colp + np) * 16 + 4 * t;
                        const float u[4] = {acc[mt][np][0][2 * r], acc[mt][np][0][2 * r + 1], acc[mt][np][1][2 * r], acc[mt][np][1][2 * r + 1]};
                        const float ox = __shfl_xor_sync(0xffffffffu, odd ? u[0] : u[2], 1);
                        const float oy = __shfl_xor_sync(0xffffffffu, odd ? u[1] : u[3], 1);
                        float4 v = odd ? make_float4(ox, oy, u[2], u[3]) : make_float4(u[0], u[1], ox, oy);
                        v.x *= f[r], v.y *= f[r], v.z *= f[r], v.w *= f[r];
                        if constexpr (E == GemmEpi::add_f32)
                            v.x += old[r][np - np0].x, v.y += old[r][np - np0].y, v.z += old[r][np - np0].z, v.w += old[r][np - np0].w;
                        if (ok[r] && n < p.n)
                            *reinterpret_cast<float4*>(static_cast<float*>(p.y) + static_cast<size_t>(row[r]) * p.ldy + n) = v;
                    }
            }
        }
        clear(np0);
        clear(np0 + 1);
        if (kQ) clear(2), clear(3);
    };

    // the place in the ring, the parity of its phase, the place of X's scales; ti: tiles done
    int slot = 0, par = 0, scb = 0, ti = 0;
    auto next_scb = [](int b) { return b == C::kSB - 1 ? 0 : b + 1; };
    while (true) {
        bool more;    // a tile after this one, nxt
        int asked = 0;   // thread 0: the one after that
        if constexpr (kGrouped) {
            bar_wait(told, ti & 1);
            const int i = tiles_in[(ti + 1) & 3];
            more = i < total;
            if (more) nxt = tile_of(i);
            if (tid == 0 && more) asked = ask();
        } else {
            more = ti + 1 < mine;
            if (more) nxt = tile_of(blockIdx.x + (ti + 1) * gridDim.x);
        }
        // Told at stage ST: its data are in, so every warp has left stage 0 and read what was told before.
        auto tell = [&](int k) {
            if (kGrouped && k == ST && tid == 0 && more) tiles_in[(ti + 2) & 3] = asked, bar_arrive(told);
        };
        // where the scales of stage c - counted on over the tile's end - go, seen from stage k
        auto scales_at = [&](int k, int c) {
            return c < KT ? (scb + (c >> 2) - (k >> 2)) % C::kSB : (scb + ((KT - 1) >> 2) - (k >> 2) + 1 + ((c - KT) >> 2)) % C::kSB;
        };
        // the warp has what it needs of stage k; the last one sends for the stage ST further on
        auto leave = [&](int k) {
            __syncwarp();
            if constexpr (kGather) {
                if (lane == 0) bar_arrive(left + 8 * slot);
            } else if (lane == 0 && count_in(left + 8 * slot, C::kWarps - 1) == C::kWarps - 1) {
                const int c = k + ST;
                if (c < KT) send(cur, c, slot, scales_at(k, c));
                else if (more) send(nxt, c - KT, slot, scales_at(k, c));
            }
        };
        // kGather, in stage k: all threads, for the place of the stage before
        auto load_ahead = [&](int k) {
            if constexpr (kGather) {
                if (ti == 0 && k == 0) return;
                const int s = slot ? slot - 1 : ST - 1, c = k + ST - 1;
                if (c >= KT && !more) return;
                if (c == KT) rows_of(nxt);
                bar_wait(left + 8 * s, slot ? par : par ^ 1);
                if (c < KT) fetch(cur, c, s, scales_at(k, c));
                else fetch(nxt, c - KT, s, scales_at(k, c));
            }
        };
        auto advance = [&]() {
            if (++slot == ST) slot = 0, par ^= 1;
        };
        // the tile with NM of the warp's four m16 tiles: missing rows cost no products
        auto run = [&](auto nm) {
            constexpr int NM = decltype(nm)::value;
            uint32_t a[NM][kTerms][4], a2[NM][kTerms][4], sa[NM], sa2[NM];
            auto load_a = [&](uint32_t (&x)[NM][kTerms][4], uint32_t (&s)[NM], int k, int sb) {
#pragma unroll
                for (int mt = 0; mt < NM; ++mt) {
                    ldsm4(x[mt][0], slot * C::kStage + a0off + mt * 16 * C::kXR);
                    if constexpr (kTerms == 2) ldsm4(x[mt][1], slot * C::kStage + a1off + mt * 16 * C::kXR);
                    s[mt] = lds(soff + sb * C::kXS + (k & 3) * 8, mt * 512);
                }
            };
            bar_wait(filled + 8 * slot, par);
            load_a(a, sa, 0, scb);
            B b = fetch_b(0, slot), b2;
            auto products = [&](int np) {
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int tm = 0; tm < kTerms; ++tm)
#pragma unroll
                        for (int mt = 0; mt < NM; ++mt) {
                            if (tm == 0) mma<0>(acc[mt][np][h], a[mt][0], b.c[h][0], b.c[h][1], sa[mt], b.s[h]);
                            else mma<1>(acc[mt][np][h], a[mt][kTerms - 1], b.c[h][0], b.c[h][1], sa[mt], b.s[h]);
                        }
            };
            // The operands of the products to come are loaded before those of the pair at hand start: two warps share a
            // scheduler, and what they do between the products is lost only when both do it at once. So a warp leaves a
            // stage a quarter of it early, and asks for the next one before its last products.
            auto stage = [&](int k, auto ahead) {
                constexpr bool kAhead = decltype(ahead)::value;   // the tile has a stage after this one
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    if (np < 3) {
                        b2 = fetch_b(np + 1, slot);
                        if (np == 2) leave(k);
                    } else {
                        advance();
                        if constexpr (kAhead) {
                            bar_wait(filled + 8 * slot, par);
                            load_a(a2, sa2, k + 1, (k & 3) == 3 ? next_scb(scb) : scb);
                            b2 = fetch_b(0, slot);
                        }
                    }
                    products(np);
                    b = b2;
                    if (np == 0) load_ahead(k);
                    if (np == 1) tell(k);
                }
                if constexpr (kAhead) {
                    if ((k & 3) == 3) scb = next_scb(scb);
#pragma unroll
                    for (int mt = 0; mt < NM; ++mt) {
                        sa[mt] = sa2[mt];
#pragma unroll
                        for (int tm = 0; tm < kTerms; ++tm)
#pragma unroll
                            for (int e = 0; e < 4; ++e) a[mt][tm][e] = a2[mt][tm][e];
                    }
                }
            };
#pragma unroll 1
            for (int k = 0; k < KT - 1; ++k) stage(k, std::true_type{});
            stage(KT - 1, std::false_type{});
        };
        const bool on = cur.gbase * 8 + wc * 64 < p.n;
        const int nm = on ? min(4, max(0, (cur.cnt - wr * 64 + 15) >> 4)) : 0;
        switch (nm) {
        case 4: run(std::integral_constant<int, 4>{}); break;
        case 3: run(std::integral_constant<int, 3>{}); break;
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 1: run(std::integral_constant<int, 1>{}); break;
        default:   // none of the tile's rows or outputs: the warp only keeps the ring going
#pragma unroll 1
            for (int k = 0; k < KT; ++k) {
                bar_wait(filled + 8 * slot, par);
                leave(k);
                load_ahead(k);
                tell(k);
                advance();
                if ((k & 3) == 3 && k < KT - 1) scb = next_scb(scb);
            }
        }
        if (nm) {
            // the rows' factors: the last word of a scale record, which came with the last scales unless those fill it
#pragma unroll
            for (int m = 0; m < 4; ++m)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int ra = wr * 64 + m * 16 + g + 8 * r;
                    if ((p.k & 255) != 0) {
                        fr[m][r] = cur.gscale * *reinterpret_cast<const float*>(ring + C::kOffScales + scb * C::kXS + ra * 32 + 28);
                    } else {
                        const int row = cur.r0 + (ra < cur.cnt ? ra : 0);
                        fr[m][r] = cur.gscale * *reinterpret_cast<const float*>(
                            p.qs + (static_cast<size_t>(kGather ? p.gather[row] : row) + 1) * n4_scales(p.k) - 4);
                    }
                }
            emit(0);
            if (!kQ) emit(2);
        }
        scb = next_scb(scb);
        if (!more) break;
        ++ti;
        cur = nxt;
    }
}

// ---- producers of N4 rows: lane t of a quad holds inputs 4 t .. 4 t + 3 of a block of 16 --------------------------
// The exponent shift of a row whose largest |value| is m, and its factor (row_factor).
__device__ __forceinline__ int row_off(float m) { return static_cast<int>(e5_of(m * (1.0f / 6.0f)) >> 3) - 14; }
// Writes the lane's 4 code bytes and, lanes 0 and 1, the scale byte of term t; q64, s64: the codes and scales of the
// block's 64 inputs, blk its place in them. v is used up. kTerms 1: only term 0, the other scales 0.
template <int kTerms = 2>
__device__ __forceinline__ void put_quad(float (&v)[4], int off, int t, uint8_t* q64, uint8_t* s64, int blk) {
    uint32_t c[2] = {0u, 0u}, sc[2] = {0u, 0u};
#pragma unroll
    for (int tm = 0; tm < kTerms; ++tm) {
        float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const uint32_t e5 = e5_of(m * (1.0f / 6.0f));
        const float s = e5_val(e5), inv = e5 ? rcp(s) : 0.0f;
        const uint32_t lo = e2m1x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv);   // a code a nibble
        if (tm + 1 < kTerms) {
            residual2(lo, s, v[0], v[1]);
            residual2(lo >> 8, s, v[2], v[3]);
        }
        c[tm] = (lo & 0xfu) | (lo & 0xf0u) << 4 | (lo & 0xf00u) << 8 | (lo & 0xf000u) << 12;   // a code a byte
        sc[tm] = e4_of(e5, off);
    }
    if (t < 2) s64[4 * t + blk] = static_cast<uint8_t>(sc[t]);
    if constexpr (kTerms == 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, c[0], 1);
        if (!(t & 1)) *reinterpret_cast<uint32_t*>(q64 + 8 * blk + 4 * (t >> 1)) = c[0] | o << 4;
        return;
    }
    // lane 2 w holds the low nibbles of word w of both terms, lane 2 w + 1 the high ones: each takes one term
    const uint32_t o = __shfl_xor_sync(0xffffffffu, (t & 1) ? c[0] : c[1], 1);
    const uint32_t w = (t & 1) ? (o | c[1] << 4) : (c[0] | o << 4);
    *reinterpret_cast<uint32_t*>(q64 + 32 * (t & 1) + 8 * blk + 4 * (t >> 1)) = w;
}

}  // namespace fp4::nh::n4
