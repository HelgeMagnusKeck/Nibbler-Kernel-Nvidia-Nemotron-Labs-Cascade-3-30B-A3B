// gemm_n4.cu - launchers of the N1X's 4-bit prompt product (gemm_n4.h, kernels in n4.cuh), the quantiser of fp16 rows
// and the pass that finishes the scale records of a product written in the N4 form.
#include "nh/gemm/gemm_n4.h"

#include <cudaTypedefs.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

#include "nh/gemm/n4.cuh"
#include "nh/machine.h"

namespace fp4::nh {
namespace {

using Tile = n4::Ring<2>;   // the size of a tile (n4.cuh)
constexpr int kRowBlock = 8;   // tiles along the rows that run together (n4::PN::rb): 48 blocks share few weights and few rows

// A warp a row, a lane a quarter of a block: rows of at most 32 * 4 * kBlocks inputs
__global__ void __launch_bounds__(256) quant_rows_kernel(const __half* __restrict__ x, int ldx, int rows, int k,
                                                         uint8_t* __restrict__ q, uint8_t* __restrict__ s) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    const uint2* xr = reinterpret_cast<const uint2*>(x + static_cast<size_t>(row) * ldx) + lane;
    const int nj = k / 128, tail = k % 128 / 4;   // k % 64 == 0: the last half group belongs to lanes 0-15
    uint2 v[32];
    float m = 0.0f;
    auto val = [](uint2 u, float (&f)[4]) {
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&u.x));
        const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
        f[0] = a.x, f[1] = a.y, f[2] = b.x, f[3] = b.y;
    };
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        v[j] = make_uint2(0u, 0u);
        if (j < nj || (j == nj && lane < tail)) v[j] = xr[j * 32];
        float f[4];
        val(v[j], f);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))));
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
    const int off = n4::row_off(m);
    uint8_t* const qr = q + static_cast<size_t>(row) * k;
    uint8_t* const sr = s + static_cast<size_t>(row) * n4_scales(k);
#pragma unroll   // v stays in registers
    for (int j = 0; j < 32; ++j) {
        const int g = 2 * j + (lane >> 4);
        if (g * 64 >= k) continue;
        float f[4];
        val(v[j], f);
        n4::put_quad(f, off, lane & 3, qr + g * 64, sr + g * 8, (lane >> 2) & 3);
    }
    if (lane == 0) *reinterpret_cast<float*>(sr + n4_scales(k) - 4) = n4::row_factor(off);
}

// The scale records of a product's own N4 rows: every warp of the product wrote its blocks' scales as e5 bytes; the
// row's largest one is known only now. A warp a row.
__global__ void __launch_bounds__(256) fix_kernel(uint8_t* s, int rows, int k) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31, words = k / 32;
    if (row >= rows) return;
    uint32_t* const sr = reinterpret_cast<uint32_t*>(s + static_cast<size_t>(row) * n4_scales(k));
    uint32_t v[4], e = 0;   // k <= 4096: at most 128 words
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = j * 32 + lane;
        v[j] = i < words ? sr[i] : 0u;
#pragma unroll
        for (int b = 0; b < 4; ++b) e = max(e, (v[j] >> (8 * b + 3)) & 31u);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) e = max(e, __shfl_xor_sync(0xffffffffu, e, d));
    const int off = static_cast<int>(e) - 14;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int i = j * 32 + lane;
        uint32_t o = 0;
#pragma unroll
        for (int b = 0; b < 4; ++b) o |= n4::e4_of((v[j] >> (8 * b)) & 255u, off) << (8 * b);
        if (i < words) sr[i] = o;
    }
    if (lane == 0) *reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sr) + n4_scales(k) - 4) = n4::row_factor(off);
}

// A tensor map is the driver's to write. A driver without that call cannot run the 4-bit tensor instruction either.
PFN_cuTensorMapEncodeTiled_v12000 encoder() {
    static const PFN_cuTensorMapEncodeTiled_v12000 f = [] {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult r{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &r) != cudaSuccess ||
            r != cudaDriverEntryPointSuccess || !p) {
            std::fprintf(stderr, "gemm_n4: the driver has no cuTensorMapEncodeTiled\n");
            std::abort();
        }
        return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    }();
    return f;
}
// Rows `stride` bytes apart, `width` words of 4 bytes in each; a box is box_w words of box_h rows. What a box holds
// outside of them comes as zeros.
void make_map(CUtensorMap* m, const void* p, int width, int rows, size_t stride, int box_w, int box_h, CUtensorMapSwizzle swizzle) {
    const cuuint64_t dim[2] = {static_cast<cuuint64_t>(width), static_cast<cuuint64_t>(rows)}, strides[1] = {stride};
    const cuuint32_t box[2] = {static_cast<cuuint32_t>(box_w), static_cast<cuuint32_t>(box_h)}, step[2] = {1, 1};
    const CUresult r = encoder()(m, CU_TENSOR_MAP_DATA_TYPE_UINT32, 2, const_cast<void*>(p), dim, strides, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                 swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        std::fprintf(stderr, "gemm_n4: cuTensorMapEncodeTiled: %d (%d words, %d rows, %zu bytes apart)\n", static_cast<int>(r), width, rows, stride);
        std::abort();
    }
}
// a stage's weights: codes [group][64 inputs][4], in two halves; scales [group][32]
void matrix_maps(CUtensorMap* codes, CUtensorMap* scales, const uint8_t* nib, const uint8_t* scl, int n, int k) {
    make_map(codes, nib, k, n / 8, static_cast<size_t>(k) * 4, 32, Tile::GN, CU_TENSOR_MAP_SWIZZLE_NONE);
    make_map(scales, scl, k / 8, n / 8, static_cast<size_t>(k) / 2, 8, Tile::GN, CU_TENSOR_MAP_SWIZZLE_NONE);
}

template <GemmEpi E, bool kGrouped, bool kQ, int kTerms, bool kGather>
void launch_terms(const n4::PN& p, cudaStream_t st) {
    using C = n4::Ring<kTerms>;
    static const cudaError_t once = cudaFuncSetAttribute(n4::kernel<E, kGrouped, kQ, kTerms, kGather>,
                                                         cudaFuncAttributeMaxDynamicSharedMemorySize, C::kSmem);
    (void)once;
    n4::kernel<E, kGrouped, kQ, kTerms, kGather><<<std::min(p.gr * p.gn, kSMs), C::kThreads, C::kSmem, st>>>(p);
}
// rows: the rows of X that a tile's box may reach (kGather: unused)
template <GemmEpi E, bool kGrouped, bool kQ, bool kGather = false>
void launch(n4::PN& p, int gr, int rows, int terms, cudaStream_t st) {
    p.gr = gr, p.gn = (p.n + Tile::N - 1) / Tile::N, p.rb = kRowBlock, p.rows = rows;
    if (kGrouped) p.at = stream_number(st);
    if (!kGather) {
        for (int h = 0; h < 4; ++h)
            make_map(&p.x[h], p.q, p.k / 4, rows, p.k, terms * 8, 32 * (h + 1), terms == 2 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B);
        make_map(&p.xs, p.qs, n4_scales(p.k) / 4, rows, n4_scales(p.k), 8, Tile::R, CU_TENSOR_MAP_SWIZZLE_NONE);
    }
    if (terms == 1) launch_terms<E, kGrouped, kQ, 1, kGather>(p, st);
    else launch_terms<E, kGrouped, kQ, 2, kGather>(p, st);
}

n4::PN dense(const R8& w, const uint8_t* q, const uint8_t* s, void* y, int ldy) {
    n4::PN p{};
    matrix_maps(&p.w, &p.ws, w.nib, w.scl, w.n, w.k);
    p.gscale = w.gscale, p.q = q, p.qs = s, p.y = y, p.ldy = ldy;
    p.n = w.n, p.k = w.k;
    return p;
}
n4::PN grouped(const GemmGroup* groups, int n, int k, const int* tiles, const uint8_t* q, const uint8_t* s, const int* gather) {
    n4::PN p{};
    p.groups = groups, p.tiles = tiles, p.gather = gather, p.q = q, p.qs = s, p.n = n, p.k = k;
    return p;
}
int row_tiles(int rows) { return (rows + Tile::R - 1) / Tile::R; }

}  // namespace

void n4_maps(const uint8_t* nib, const uint8_t* scl, int n, int k, N4Maps* to) {
    static_assert(sizeof(N4Maps) == 2 * sizeof(CUtensorMap));
    CUtensorMap* const m = reinterpret_cast<CUtensorMap*>(to);
    matrix_maps(m, m + 1, nib, scl, n, k);
}

int stream_number(cudaStream_t st) {
    static std::atomic<cudaStream_t> seen[kStreamNumbers];
    for (int i = 1; i < kStreamNumbers && st; ++i) {   // 0: the default stream
        cudaStream_t e = nullptr;
        if (seen[i].compare_exchange_strong(e, st) || e == st) return i;
    }
    return 0;
}

// Experts with many tiles cost a block of row tiles (n4::PN::rb) one matrix from memory, experts with one tile eight, and
// the small ones came in runs: whole blocks of them, which all SMs then read at memory's pace, and others with no copies
// to wait for. So every block gets its share of the small ones, whole, and is filled up with a piece of a large one.
void n4_order_tiles(std::vector<int>& tiles) {
    struct Expert {
        int first, n;
    };
    static thread_local std::vector<Expert> ex;
    static thread_local std::vector<int> out;
    ex.clear(), out.clear();
    const int total = static_cast<int>(tiles.size()) / 3;
    for (int i = 0; i < total; ++i) {
        if (i && tiles[3 * i] == tiles[3 * i - 3]) ++ex.back().n;
        else ex.push_back({i, 1});
    }
    std::stable_sort(ex.begin(), ex.end(), [](const Expert& a, const Expert& b) { return a.n > b.n; });
    const int blocks = (total + kRowBlock - 1) / kRowBlock;
    size_t lo = 0, hi = ex.size();   // the largest and, behind it, the smallest that are left
    int done = 0;
    const int all = static_cast<int>(ex.size());
    auto take = [&](Expert& e, int n) {
        out.insert(out.end(), tiles.begin() + 3 * e.first, tiles.begin() + 3 * (e.first + n));
        e.first += n, e.n -= n;
        return n;
    };
    for (int b = 0; b < blocks; ++b) {
        int room = std::min(kRowBlock, total - b * kRowBlock);
        for (; hi > lo + 1 && (done + 1) * blocks <= all * (b + 1) && ex[hi - 1].n < room; ++done) {
            --hi;
            room -= take(ex[hi], ex[hi].n);
        }
        while (room > 0 && lo < hi) {
            room -= take(ex[lo], std::min(room, ex[lo].n));
            if (ex[lo].n == 0) ++lo, ++done;
        }
    }
    tiles = out;
}

void n4_quant_rows(const __half* x, int ldx, int rows, int k, uint8_t* q, uint8_t* s, cudaStream_t st) {
    quant_rows_kernel<<<(rows + 7) / 8, 256, 0, st>>>(x, ldx, rows, k, q, s);
}

void gemm_r8_n4(const R8& w, const uint8_t* q, const uint8_t* s, int rows, void* y, int ldy, GemmEpi epi, cudaStream_t st,
                int terms) {
    if (rows <= 0) return;
    n4::PN p = dense(w, q, s, y, ldy);
    if (epi == GemmEpi::store_f16) launch<GemmEpi::store_f16, false, false>(p, row_tiles(rows), rows, terms, st);
    else if (epi == GemmEpi::add_f32) launch<GemmEpi::add_f32, false, false>(p, row_tiles(rows), rows, terms, st);
    else launch<GemmEpi::store_f32, false, false>(p, row_tiles(rows), rows, terms, st);
}

void gemm_r8_n4_q(const R8& w, const uint8_t* q, const uint8_t* s, int rows, uint8_t* q_out, uint8_t* s_out, cudaStream_t st,
                  int terms) {
    if (rows <= 0) return;
    n4::PN p = dense(w, q, s, q_out, w.n);
    p.ys = s_out;
    launch<GemmEpi::relu2_f16, false, true>(p, row_tiles(rows), rows, terms, st);
    fix_kernel<<<(rows + 7) / 8, 256, 0, st>>>(s_out, rows, w.n);
}

void gemm_r8_n4_out(const R8& w, const uint8_t* q, const uint8_t* s, int rows, uint8_t* q_out, uint8_t* s_out, cudaStream_t st,
                    int terms) {
    if (rows <= 0) return;
    n4::PN p = dense(w, q, s, q_out, w.n);
    p.ys = s_out;
    launch<GemmEpi::store_f16, false, true>(p, row_tiles(rows), rows, terms, st);
}

void gemm_r8_n4_split(const R8& w, const uint8_t* q, const uint8_t* s, int rows, __half* y, int ldy, int nsplit, float* y2,
                      int ldy2, cudaStream_t st, int terms) {
    if (rows <= 0) return;
    n4::PN p = dense(w, q, s, y, ldy);
    p.y2 = y2, p.ldy2 = ldy2, p.nsplit = nsplit;
    launch<GemmEpi::store_f16, false, false>(p, row_tiles(rows), rows, terms, st);
}

void gemm_r8_grouped_n4(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const uint8_t* q,
                        const uint8_t* s, const int* gather_dev, __half* y, int ldy, cudaStream_t st, int terms) {
    if (ntiles <= 0) return;
    n4::PN p = grouped(groups_dev, n, k, tiles_dev, q, s, gather_dev);
    p.y = y, p.ldy = ldy;
    launch<GemmEpi::store_f16, true, false, true>(p, ntiles, 0, terms, st);
}

void gemm_r8_grouped_n4_q(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const uint8_t* q,
                          const uint8_t* s, const int* gather_dev, int rows, uint8_t* q_out, uint8_t* s_out,
                          cudaStream_t st, int terms) {
    if (ntiles <= 0) return;
    n4::PN p = grouped(groups_dev, n, k, tiles_dev, q, s, gather_dev);
    p.y = q_out, p.ys = s_out, p.ldy = n;
    launch<GemmEpi::relu2_f16, true, true, true>(p, ntiles, 0, terms, st);
    fix_kernel<<<(rows + 7) / 8, 256, 0, st>>>(s_out, rows, n);
}

void gemm_r8_grouped_n4_out(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const uint8_t* q,
                            const uint8_t* s, int rows, uint8_t* q_out, uint8_t* s_out, cudaStream_t st, int terms) {
    if (ntiles <= 0) return;
    n4::PN p = grouped(groups_dev, n, k, tiles_dev, q, s, nullptr);
    p.y = q_out, p.ys = s_out, p.ldy = n;
    launch<GemmEpi::store_f16, true, true>(p, ntiles, rows, terms, st);
}

}  // namespace fp4::nh
