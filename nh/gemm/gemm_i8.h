// gemm_i8.h - the prompt path's products in whole numbers of 8 bits (laptop): both factors are rounded to 8 bits, and
// from there to the end of a sum nothing is rounded but a shift by 6 bits, always the same, so every tile, order and number
// of rows gives a row the same bits. Nearly as fast on the tensor cores as 8-bit floats, with a third of their error.
//
// The numbers. A weight c * s (code times block scale, nh.h) of a row whose largest scale is t becomes
//     w = rint(c * sf / 2048),   sf = f16(64 s * f),   f = f16(127 * 32 / (6 t)),   |w| <= 127
// (6 is the largest code, which every block reaches): c * s = w * 32 / f, nearly. 64 inputs share a step:
//     x = q * step,   step = largest |x| of the 64 / 127  (/ 255 where no input is negative: q is then unsigned).
// A row keeps them as m = rint(step / largest step * most), most = 2,047 (1,023), and u = largest step / most * 64. An
// output is
//     y = float(sum over groups of (m * sum of 64 q w) >> 6) * (32 / f * gscale) * u.
// 64 * 127 * 127 * 2,047 and 64 * 255 * 127 * 1,023 are below 2^31, and so are 64 groups of a 64th of it: nothing overflows
// for k <= 4,096.
#pragma once

#include "nh/gemm/gemm.h"

namespace fp4::nh {

inline constexpr int kI8Group = 64;   // inputs that share a step
inline constexpr int kI8Shift = 6;
constexpr float i8_most(bool unsigned_q) { return unsigned_q ? 1023.0f : 2047.0f; }
// Steps a row, an even number (the kernels copy two at a time, and 8 bytes must be aligned): the last may be unused, 0.
constexpr int i8_steps(int k) { return (k + 2 * kI8Group - 1) / (2 * kI8Group) * 2; }
// Numbers of 4 bytes a row in I8Rows::m: the steps, u as a float, a pad.
constexpr int i8_stride(int k) { return i8_steps(k) + 2; }

// The largest scale of each row as its E4M3 byte (R8::top, GemmGroup::top) from the scales of a matrix: on the host, and on
// the GPU for one that is there.
void row_tops(const uint8_t* scl, int n, int k, uint8_t* top);
void row_tops_gpu(const uint8_t* scl, int n, int k, uint8_t* top, cudaStream_t s);

// Rows as the products read them: q [rows][k] (16-byte aligned), m [rows][i8_stride(k)] (8-byte aligned). k % 64 == 0.
struct I8Rows {
    uint8_t* q = nullptr;
    int* m = nullptr;
    bool unsigned_q = false;   // no input is negative: q is 0..255
};
// X fp16 [rows][ldx] (ldx % 4 == 0) -> its rows; signed.
void gemm_quant_i8(const __half* x, int ldx, int rows, int k, const I8Rows& out, cudaStream_t s);
// Writers of rows that do not see a whole one (gated_norm_rows_i8) leave each step as a float in m's place and no u: this
// turns them into m and u. The rows are ready for a product only after it.
void gemm_i8_finish_steps(const I8Rows& r, int rows, int k, cudaStream_t s);

// Y[t][n] = epi(gscale * sum_k W[n][k] * X[t][k]). w.top and the groups' top are set. As gemm_r8_f8 and its relatives
// (gemm.h): dense, dense with relu2 as the next product's rows (unsigned), dense with two outputs, grouped, grouped with
// rows (`rows` of them in all). Tiles of at most kGemmTileRowsF8 rows.
void gemm_r8_i8(const R8& w, const I8Rows& x, int rows, void* y, int ldy, GemmEpi epi, cudaStream_t s);
void gemm_r8_i8_q(const R8& w, const I8Rows& x, int rows, const I8Rows& out, cudaStream_t s);
void gemm_r8_i8_split(const R8& w, const I8Rows& x, int rows, __half* y, int ldy, int nsplit, float* y2, int ldy2,
                      cudaStream_t s);
void gemm_r8_grouped_i8(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const I8Rows& x,
                        const int* gather_dev, void* y, int ldy, GemmEpi epi, cudaStream_t s);
void gemm_r8_grouped_i8_q(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const I8Rows& x,
                          const int* gather_dev, int rows, const I8Rows& out, cudaStream_t s);
// Grouped, the outputs as whole numbers: Y[c][n] = y [c][n] * sy [c][n / 16], sy the largest |Y| of the 16 / 127 rounded up
// to fp16. n % 128 == 0; y and sy 16-byte aligned. Half the bytes of fp16 for combine_rows_i8 to read (prefill.h).
void gemm_r8_grouped_i8_out(const GemmGroup* groups_dev, int n, int k, const int* tiles_dev, int ntiles, const I8Rows& x,
                            int8_t* y, __half* sy, cudaStream_t s);

}  // namespace fp4::nh
