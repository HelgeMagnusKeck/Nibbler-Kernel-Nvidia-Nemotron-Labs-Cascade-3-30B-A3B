// screen.cu - the kernels of screen_k.h.
#include "nh/dflash/screen_k.h"

#include <cmath>

#include "nh/dflash/dflash.cuh"

namespace fp4::nh::df {

namespace {

__global__ void inputs_kernel(const float* __restrict__ y, uint16_t* __restrict__ x) {
    const size_t r = static_cast<size_t>(blockIdx.x) * kDDims, split = static_cast<size_t>(gridDim.x) * kDDims;
    for (int i = threadIdx.x; i < kDDims; i += blockDim.x) {
        float v = 0.0f;
#pragma unroll
        for (int s = 0; s < kDSplitsDims; ++s) v += y[s * split + r + i];
        x[r + i] = half_bits(v);
    }
}

// prod8_kernel's product for a matrix of few inputs: a warp has 64 outputs with all of theirs, so nothing is left to add
// up. A step's weights lie side by side (screen_k.h): with the groups one after the other, as R8 has them, all warps read
// at the same place of every 2 KB and the same product took 180 to 300 us instead of 144, by where the memory lay. Blocks
// of one warp, because the 256 blocks of eight there would be do not fill 48 SMs evenly (180 us).
template <int S>
__global__ void __launch_bounds__(32) screen_kernel(const uint8_t* __restrict__ nib, const uint8_t* __restrict__ scl,
                                                    const uint16_t* __restrict__ x, float* __restrict__ y) {
    const int lane = threadIdx.x, g = lane >> 2, c = lane & 3;
    const uint4* pn = reinterpret_cast<const uint4*>(nib + static_cast<size_t>(blockIdx.x) * kDTile * kDSteps * kR8Block + g * kR8Block) + c;
    const uint2* ps = reinterpret_cast<const uint2*>(scl + static_cast<size_t>(blockIdx.x) * kDTile * kDSteps * kR8Scales) + g;
    const uint2* px = reinterpret_cast<const uint2*>(x + static_cast<size_t>(g) * kDDims) + c;
    float acc[S][4][4];
#pragma unroll
    for (int i = 0; i < S; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
#pragma unroll (S < 4 ? 1 : 4)
    for (int b = 0; b < kDSteps; ++b) {
        const uint4 v = __ldg(pn + kDTile * 4 * b);
        const uint2 s = __ldg(ps + kDTile * b);
        uint2 xv[S];
#pragma unroll
        for (int i = 0; i < S; ++i) xv[i] = __ldg(px + 2 * i * kDDims + 4 * b);   // 8 rows further, in steps of 4 values
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t l0, h0, l1, h1;
            r8_words(word(v, j), s, j, l0, h0, l1, h1);
#pragma unroll
            for (int i = 0; i < S; ++i) mma(acc[i][j], l0, h0, l1, h1, xv[i].x, xv[i].y);
        }
    }
#pragma unroll
    for (int i = 0; i < S; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e)   // output 8 g + j + 4 h, row 2 c + (e & 1)
                y[static_cast<size_t>(8 * i + 2 * c + (e & 1)) * kVocab + blockIdx.x * 64 + g * 8 + j + 4 * (e >> 1)] = acc[i][j][e];
}

// grid (chunks, rows): two warps for each id that is tried, a block of 16 inputs a lane
__global__ void __launch_bounds__(256) try_kernel(const float* __restrict__ y, const Prod head, const uint16_t* __restrict__ h,
                                                  float* __restrict__ cv, int* __restrict__ ci) {
    __shared__ float sv[8], best[kDEach], half[8];
    __shared__ int si[8], at[kDEach];
    static_assert(2 * kDEach == 8);
    const int ch = blockIdx.x, r = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if ((r & 7) == 0) return;
    constexpr int kPer = kDChunk / 256;
    {
        float v[kPer];
        int row[kPer];
        const float* l = y + static_cast<size_t>(r) * kVocab + ch * kDChunk;
#pragma unroll
        for (int i = 0; i < kPer; ++i) row[i] = i * 256 + threadIdx.x, v[i] = l[row[i]];
        block_top<256, kPer, kDEach>(v, row, sv, si, best, at);
    }
    // an idle block's rows may hold no numbers at all: then no row was found
    const int id = min(at[warp >> 1], kDChunk - 1) * kDTurns + ch, q = id & 7;
    constexpr int kb = kHidden / 16;
    const uint8_t* nib = head.nib + static_cast<size_t>(id >> 3) * kb * kR8Block;
    const uint8_t* scl = head.scl + static_cast<size_t>(id >> 3) * kb * kR8Scales + q;
    const uint16_t* x = h + static_cast<size_t>(r) * kHidden;
    float sum = 0.0f;
    for (int b = 2 * lane + (warp & 1); b < kb; b += 64) {
        float part = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {   // four inputs a word: row j's codes in the low halves of its bytes, row j + 4's in the high
            const uint32_t w = *reinterpret_cast<const uint32_t*>(nib + b * kR8Block + 16 * c + 4 * (q & 3)) >> (q & 4);
            const uint2 xv = *reinterpret_cast<const uint2*>(x + 16 * b + 4 * c);
            part = fmaf(half_f(code_bits(w)), half_f(xv.x & 0xffff), part);
            part = fmaf(half_f(code_bits(w >> 8)), half_f(xv.x >> 16), part);
            part = fmaf(half_f(code_bits(w >> 16)), half_f(xv.y & 0xffff), part);
            part = fmaf(half_f(code_bits(w >> 24)), half_f(xv.y >> 16), part);
        }
        sum = fmaf(half_f(scl[b * kR8Scales] << 7), part, sum);
    }
    sum = warp_sum(sum);
    if (lane == 0) half[warp] = sum;
    __syncthreads();
    if (threadIdx.x < kDEach) {
        const size_t to = static_cast<size_t>(r) * kDTried + ch * kDEach + threadIdx.x;
        cv[to] = (half[2 * threadIdx.x] + half[2 * threadIdx.x + 1]) * (head.gscale * 4194304.0f);   // 2^14 of the codes, 2^8 of the scales
        ci[to] = min(at[threadIdx.x], kDChunk - 1) * kDTurns + ch;
    }
}

__global__ void __launch_bounds__(kDTried) top_kernel(const float* __restrict__ cv, const int* __restrict__ ci,
                                                      float* __restrict__ val, int* __restrict__ idx) {
    __shared__ float sv[kDTried / 32];
    __shared__ int si[kDTried / 32];
    const int r = blockIdx.x;
    if ((r & 7) == 0) return;
    float v[1] = {cv[r * kDTried + threadIdx.x]};
    const int id[1] = {ci[r * kDTried + threadIdx.x]};
    block_top<kDTried, 1, kDTop>(v, id, sv, si, val + r * kDTop, idx + r * kDTop);
}

}  // namespace

void screen_inputs(const float* y, uint16_t* x, int blocks, cudaStream_t s) { inputs_kernel<<<8 * blocks, 256, 0, s>>>(y, x); }
void screen(const uint8_t* nib, const uint8_t* scl, const uint16_t* x, float* y, int blocks, cudaStream_t s) {
    constexpr int kGrid = kVocab / (8 * kDTile);
    if (blocks == 1) screen_kernel<1><<<kGrid, 32, 0, s>>>(nib, scl, x, y);
    else if (blocks == 2) screen_kernel<2><<<kGrid, 32, 0, s>>>(nib, scl, x, y);
    else if (blocks == 4) screen_kernel<4><<<kGrid, 32, 0, s>>>(nib, scl, x, y);
    else screen_kernel<8><<<kGrid, 32, 0, s>>>(nib, scl, x, y);
}
void screen_try(const float* y, const Prod& head, const uint16_t* h, float* cv, int* ci, int blocks, cudaStream_t s) {
    try_kernel<<<dim3(kDTurns, 8 * blocks), 256, 0, s>>>(y, head, h, cv, ci);
}
void screen_top(const float* cv, const int* ci, float* val, int* id, int blocks, cudaStream_t s) {
    top_kernel<<<8 * blocks, kDTried, 0, s>>>(cv, ci, val, id);
}

}  // namespace fp4::nh::df
