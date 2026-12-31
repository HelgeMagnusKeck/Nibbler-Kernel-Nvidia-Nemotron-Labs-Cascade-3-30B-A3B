// gemm_tests.cu - nh_gemm_tests: cascade3_nh_gemm against a CPU double sum over r8_value (nh/quant.h) on random R8
// matrices (quant_bf16_r8 of random BF16 data, with tiny blocks for subnormal E4M3 scales and zero blocks) and random
// FP16 X: every epilogue, partial row and column tiles, odd row counts, strides, gather, empty groups and padded
// tile lists, and that nothing outside the output is written; all of it with f32 sums and with f16 sums per stage
// (GemmAcc). Then the FP8 form: gemm_quant_x8 against a CPU copy of its rounding, the products against a double sum
// over the same e4m3 operands (bound: f16 sums, four roundings per 128 inputs) and their RMS error against the
// unquantised sum, and gemm_r8_f8_q / gemm_r8_grouped_f8_q byte for byte against relu2_f16 + gemm_quant_x8. On the
// N1X then the 4-bit form (gemm_n4.h): its X decoded on the CPU, the products against a double sum over that X, the
// rows they write as the next product's X, and their RMS error against the unquantised sum. On the laptop the form in
// 8-bit whole numbers (gemm_i8.h), bit for bit against the same arithmetic on the CPU. Prints the worst error per
// case; exits 0 or 1.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

#include "nh/gemm/gemm.h"
#ifdef CASCADE3_N1X
#include "nh/gemm/gemm_n4.h"
#include "nh/prefill.h"
#else
#include "nh/gemm/gemm_i8.h"
#include "nh/prefill.h"
#endif
#include "nh/quant.h"

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));        \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

using namespace fp4::nh;

namespace {

struct Rng {
    uint64_t s;
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double uni() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }
    double gauss() {
        const double u1 = uni() + 1e-300, u2 = uni();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
    int below(int n) { return static_cast<int>((next() >> 20) % static_cast<uint64_t>(n)); }
};

uint16_t f_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fff + ((u >> 16) & 1);
    return static_cast<uint16_t>(u >> 16);
}

template <class F>
void parallel_for(int n, F&& f) {
    const int nt = std::max(1, std::min<int>(n, static_cast<int>(std::thread::hardware_concurrency())));
    std::vector<std::thread> th;
    for (int i = 0; i < nt; ++i)
        th.emplace_back([&, i] {
            for (int j = i; j < n; j += nt) f(j);
        });
    for (auto& t : th) t.join();
}

// A random R8 matrix (eight: in 8 bits, nh.h r8_rest), its dequantised values (row-major, gscale applied) and its device copy.
struct Mat {
    int n = 0, k = 0;
    float gscale = 0;
    std::vector<uint8_t> nib, scl, rest;
    std::vector<float> w;
    double error = 0;   // RMS, of the values quantised
    uint8_t* dnib = nullptr;
    uint8_t* dscl = nullptr;
    uint8_t* drest = nullptr;
    R8 r8() const { return R8{dnib, dscl, gscale, n, k, nullptr, drest}; }
};

Mat make_mat(Rng& rng, int n, int k, bool eight = false) {
    Mat m;
    m.n = n;
    m.k = k;
    std::vector<uint16_t> bf(static_cast<size_t>(n) * k);
    for (int r = 0; r < n; ++r) {
        const double rowscale = std::exp(rng.gauss());   // rows of different size: a spread of E4M3 scales
        for (int b = 0; b < k / 16; ++b) {
            double bs = rowscale;
            const int kind = rng.below(64);
            if (kind == 0) bs *= 1e-5;   // a tiny block: a subnormal E4M3 scale
            if (kind == 1) bs = 0;       // an all-zero block: scale 0
            for (int i = 0; i < 16; ++i)
                bf[static_cast<size_t>(r) * k + 16 * b + i] = f_to_bf16(static_cast<float>(rng.gauss() * bs * 0.02));
        }
    }
    m.gscale = nvfp4_gscale(bf16_absmax(bf.data(), static_cast<int64_t>(bf.size())));
    m.nib.resize(r8_nib_bytes(n, k));
    m.scl.resize(r8_scl_bytes(n, k));
    if (eight) {
        m.rest.resize(m.nib.size());
        quant_bf16_r8x2(bf.data(), k, m.gscale, 0, n, m.nib.data(), m.scl.data(), m.rest.data());
    } else {
        quant_bf16_r8(bf.data(), n, k, m.gscale, 0, n, m.nib.data(), m.scl.data());
    }
    m.w.resize(static_cast<size_t>(n) * k);
    std::vector<double> err(n), sum(n);
    parallel_for(n, [&](int r) {
        for (int c = 0; c < k; ++c) {
            const size_t i = static_cast<size_t>(r) * k + c;
            m.w[i] = r8_value(m.nib.data(), m.scl.data(), m.gscale, k, r, c);
            if (eight) m.w[i] += r8_value(m.rest.data(), m.scl.data(), m.gscale * kR8Rest, k, r, c);
            const double v = bf16_to_f32(bf[i]);
            err[r] += (m.w[i] - v) * (m.w[i] - v), sum[r] += v * v;
        }
    });
    double e = 0, all = 0;
    for (int r = 0; r < n; ++r) e += err[r], all += sum[r];
    m.error = std::sqrt(e / all);
    CK(cudaMalloc(&m.dnib, m.nib.size()));
    CK(cudaMalloc(&m.dscl, m.scl.size()));
    CK(cudaMemcpy(m.dnib, m.nib.data(), m.nib.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(m.dscl, m.scl.data(), m.scl.size(), cudaMemcpyHostToDevice));
    if (eight) {
        CK(cudaMalloc(&m.drest, m.rest.size()));
        CK(cudaMemcpy(m.drest, m.rest.data(), m.rest.size(), cudaMemcpyHostToDevice));
    }
    return m;
}

void free_mat(Mat& m) {
    CK(cudaFree(m.dnib));
    CK(cudaFree(m.dscl));
    CK(cudaFree(m.drest));
}

// Random FP16 X [rows][ldx]; xf holds the same values as floats. Some rows are 30x larger.
struct Act {
    int rows = 0, ldx = 0;
    std::vector<__half> h;
    std::vector<float> f;
    __half* d = nullptr;
};

Act make_act(Rng& rng, int rows, int k, int ldx) {
    Act a;
    a.rows = rows;
    a.ldx = ldx;
    a.h.resize(static_cast<size_t>(rows) * ldx);
    a.f.resize(a.h.size());
    for (int r = 0; r < rows; ++r) {
        const double rs = rng.below(8) == 0 ? 30.0 : 1.0;
        for (int c = 0; c < ldx; ++c) {
            const float v = c < k ? static_cast<float>(rng.gauss() * rs) : 0.0f;
            a.h[static_cast<size_t>(r) * ldx + c] = __float2half_rn(v);
            a.f[static_cast<size_t>(r) * ldx + c] = __half2float(a.h[static_cast<size_t>(r) * ldx + c]);
        }
    }
    CK(cudaMalloc(&a.d, a.h.size() * sizeof(__half)));
    CK(cudaMemcpy(a.d, a.h.data(), a.h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    return a;
}

const char* epi_name(GemmEpi e) {
    switch (e) {
    case GemmEpi::store_f32: return "store_f32";
    case GemmEpi::store_f16: return "store_f16";
    case GemmEpi::add_f32: return "add_f32";
    case GemmEpi::relu2_f16: return "relu2_f16";
    }
    return "?";
}
bool is_f16(GemmEpi e) { return e == GemmEpi::store_f16 || e == GemmEpi::relu2_f16; }

// The output buffer: [yrows][ldy] of fp32 or fp16, filled with a sentinel (or random values for add_f32) before the
// run; ref[i][n] / abssum[i][n] the double results for the rows that are written (wrow[i] = Y row, or -1).
struct Check {
    double worst = 0;      // max |gpu - ref| / tolerance
    double maxrel = 0;     // max |gpu - ref| / max(|ref|, sum |w x|) (fp32 outputs) or / |ref| (fp16, |ref| > 1e-3)
    double e2 = 0, r2 = 0;   // sums of err^2 and ref^2: the RMS relative error
    bool untouched = true;
};

const uint32_t kSentinel32 = 0x7fbadbadu;   // a NaN payload no product writes
const uint16_t kSentinel16 = 0x7dbdu;       // an fp16 NaN

int failures = 0;
GemmAcc g_acc = GemmAcc::f32;   // the sums of the pass

void report(const char* name, const Check& c) {
    const bool ok = c.worst <= 1.0 && c.untouched;
    if (!ok) ++failures;
    std::printf("%-58s max rel err %.3e  worst/tol %.3f  %s%s\n", name, c.maxrel, c.worst, c.untouched ? "" : "WROTE OUTSIDE ",
                ok ? "PASS" : "FAIL");
}

// Compares one output against r = sum_k w x (double) with abssum = sum_k |w x|, y0 = the value before (add_f32).
void compare(GemmEpi e, double r, double abssum, double y0, double gpu, Check& c) {
    double ref, tol;
    // f32 accumulation on the tensor cores; f16 sums: four roundings per stage of 64 inputs, each at most 2^-11 of the
    // stage's sum |w x| (gemm.h)
    const double acc_tol = (g_acc == GemmAcc::f16 ? std::ldexp(1.0, -9) + 2e-6 : 2e-6) * abssum + 1e-30;
    switch (e) {
    case GemmEpi::store_f32: ref = r; tol = acc_tol; break;
    case GemmEpi::add_f32: ref = y0 + r; tol = acc_tol + 1.2e-7 * std::fabs(y0 + r); break;
    case GemmEpi::store_f16:
        ref = r;
        tol = acc_tol + std::ldexp(1.0, -11) * std::fabs(r) + 6e-8;
        break;
    default: {
        const double v = std::max(r, 0.0);
        ref = std::min(v * v, 65504.0);
        tol = 2 * v * acc_tol + acc_tol * acc_tol + std::ldexp(1.0, -11) * ref + 6e-8;
    }
    }
    const double err = std::fabs(gpu - ref);
    if (!(err <= tol * 1e30)) {   // NaN
        c.worst = 1e30;
        return;
    }
    c.worst = std::max(c.worst, err / tol);
    c.e2 += err * err;
    c.r2 += (e == GemmEpi::add_f32 ? r * r : ref * ref);
    if (is_f16(e)) {
        if (std::fabs(ref) > 1e-3) c.maxrel = std::max(c.maxrel, err / std::fabs(ref));
    } else {
        c.maxrel = std::max(c.maxrel, err / std::max(std::fabs(ref), abssum));
    }
}

float load_out(const std::vector<uint8_t>& buf, GemmEpi e, size_t idx) {
    if (is_f16(e)) {
        __half h;
        std::memcpy(&h, buf.data() + idx * 2, 2);
        return __half2float(h);
    }
    float f;
    std::memcpy(&f, buf.data() + idx * 4, 4);
    return f;
}
bool is_sentinel(const std::vector<uint8_t>& buf, GemmEpi e, size_t idx) {
    if (is_f16(e)) {
        uint16_t u;
        std::memcpy(&u, buf.data() + idx * 2, 2);
        return u == kSentinel16;
    }
    uint32_t u;
    std::memcpy(&u, buf.data() + idx * 4, 4);
    return u == kSentinel32;
}

// One product check. xrow[i]: the X row of output row i (-1: row i of Y is not written). mat[i]: its matrix.
Check run_check(GemmEpi e, int yrows, int ldy, int n, int k, const Act& x, const std::vector<int>& xrow,
                const std::vector<const Mat*>& mat, Rng& rng, const std::function<void(void*)>& launch) {
    const size_t es = is_f16(e) ? 2 : 4, count = static_cast<size_t>(yrows) * ldy;
    std::vector<uint8_t> init(count * es);
    std::vector<float> y0(count, 0.0f);
    for (size_t i = 0; i < count; ++i) {
        if (e == GemmEpi::add_f32) {
            const float v = static_cast<float>(rng.gauss());
            y0[i] = v;
            std::memcpy(init.data() + 4 * i, &v, 4);
        } else if (es == 4) {
            std::memcpy(init.data() + 4 * i, &kSentinel32, 4);
        } else {
            std::memcpy(init.data() + 2 * i, &kSentinel16, 2);
        }
    }
    void* d;
    CK(cudaMalloc(&d, init.size()));
    CK(cudaMemcpy(d, init.data(), init.size(), cudaMemcpyHostToDevice));
    launch(d);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> out(init.size());
    CK(cudaMemcpy(out.data(), d, out.size(), cudaMemcpyDeviceToHost));
    CK(cudaFree(d));

    std::vector<Check> per(yrows);
    parallel_for(yrows, [&](int i) {
        Check& c = per[i];
        for (int col = 0; col < ldy; ++col) {
            const size_t idx = static_cast<size_t>(i) * ldy + col;
            if (xrow[i] < 0 || col >= n) {   // must be untouched
                if (e == GemmEpi::add_f32) {
                    float f;
                    std::memcpy(&f, out.data() + 4 * idx, 4);
                    if (std::memcmp(&f, &y0[idx], 4) != 0) c.untouched = false;
                } else if (!is_sentinel(out, e, idx)) {
                    c.untouched = false;
                }
                continue;
            }
            const float* xr = x.f.data() + static_cast<size_t>(xrow[i]) * x.ldx;
            const float* wr = mat[i]->w.data() + static_cast<size_t>(col) * k;
            double s = 0, a = 0;
            for (int j = 0; j < k; ++j) {
                const double p = static_cast<double>(wr[j]) * xr[j];
                s += p;
                a += std::fabs(p);
            }
            compare(e, s, a, y0[idx], load_out(out, e, idx), c);
        }
    });
    Check all;
    for (const Check& c : per) {
        all.worst = std::max(all.worst, c.worst);
        all.maxrel = std::max(all.maxrel, c.maxrel);
        all.e2 += c.e2;
        all.r2 += c.r2;
        all.untouched = all.untouched && c.untouched;
    }
    return all;
}

void dense_case(Rng& rng, int n, int k, int rows, int ldx_extra, int ldy_extra, std::initializer_list<GemmEpi> epis,
                bool eight = false) {
    Mat m = make_mat(rng, n, k, eight);
    Act x = make_act(rng, rows, k, k + ldx_extra);
    const int ldy = n + ldy_extra, yrows = rows + 3;   // 3 rows past the end must stay untouched
    std::vector<int> xrow(yrows, -1);
    std::vector<const Mat*> mat(yrows, &m);
    for (int i = 0; i < rows; ++i) xrow[i] = i;
    for (GemmEpi e : epis) {
        const Check c = run_check(e, yrows, ldy, n, k, x, xrow, mat, rng, [&](void* y) {
            gemm_r8(m.r8(), x.d, x.ldx, rows, y, ldy, e, nullptr, g_acc);
        });
        char name[128];
        std::snprintf(name, sizeof name, "dense %5dx%-5d rows %4d ldx+%d ldy+%d %s%s", n, k, rows, ldx_extra, ldy_extra,
                      epi_name(e), eight ? " 8 bits" : "");
        report(name, c);
    }
    if (eight) {   // sixteen normal values in 4 bits are off by some 9 %
        const bool ok = m.error < 0.012;
        failures += ok ? 0 : 1;
        std::printf("%-58s RMS error %.4f  %s\n", "the matrix in 8 bits", m.error, ok ? "PASS" : "FAIL");
    }
    CK(cudaFree(x.d));
    free_mat(m);
}

// Grouped: groups with the given row counts, each its own matrix; X has xrows rows and compact row i reads
// X row gather[i] (random, repeats allowed like routing) or row i when use_gather is false. pad: empty tiles added.
void grouped_case(Rng& rng, int n, int k, const std::vector<int>& counts, bool use_gather, int pad,
                  std::initializer_list<GemmEpi> epis) {
    const int ng = static_cast<int>(counts.size());
    std::vector<Mat> mats;
    mats.reserve(ng);
    for (int i = 0; i < ng; ++i) mats.push_back(make_mat(rng, n, k));
    std::vector<GemmGroup> groups(ng);
    int total = 0;
    for (int i = 0; i < ng; ++i) {
        groups[i] = GemmGroup{mats[i].dnib, mats[i].dscl, mats[i].gscale, total, counts[i]};
        total += counts[i];
    }
    const int xrows = use_gather ? std::max(1, total / 3 + 5) : std::max(total, 1);
    Act x = make_act(rng, xrows, k, k);
    std::vector<int> gather(std::max(total, 1));
    for (int i = 0; i < total; ++i) gather[i] = use_gather ? rng.below(xrows) : i;
    std::vector<int> tiles;
    int ntiles = gemm_grouped_tiles(groups.data(), ng, tiles);
    for (int i = 0; i < pad; ++i) {   // empty tiles: skipped
        tiles.push_back(0);
        tiles.push_back(0);
        tiles.push_back(0);
        ++ntiles;
    }
    GemmGroup* dgroups;
    int *dtiles, *dgather;
    CK(cudaMalloc(&dgroups, groups.size() * sizeof(GemmGroup)));
    CK(cudaMalloc(&dtiles, std::max<size_t>(tiles.size(), 1) * sizeof(int)));
    CK(cudaMalloc(&dgather, gather.size() * sizeof(int)));
    CK(cudaMemcpy(dgroups, groups.data(), groups.size() * sizeof(GemmGroup), cudaMemcpyHostToDevice));
    if (!tiles.empty()) CK(cudaMemcpy(dtiles, tiles.data(), tiles.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dgather, gather.data(), gather.size() * sizeof(int), cudaMemcpyHostToDevice));

    const int ldy = n, yrows = total + 2;
    std::vector<int> xrow(yrows, -1);
    std::vector<const Mat*> mat(yrows, &mats[0]);
    for (int gi = 0; gi < ng; ++gi)
        for (int r = 0; r < counts[gi]; ++r) {
            xrow[groups[gi].row0 + r] = gather[groups[gi].row0 + r];
            mat[groups[gi].row0 + r] = &mats[gi];
        }
    for (GemmEpi e : epis) {
        const Check c = run_check(e, yrows, ldy, n, k, x, xrow, mat, rng, [&](void* y) {
            gemm_r8_grouped(dgroups, n, k, dtiles, ntiles, x.d, x.ldx, use_gather ? dgather : nullptr, y, ldy, e, nullptr, g_acc);
        });
        char name[160];
        std::snprintf(name, sizeof name, "grouped %4dx%-4d %2d groups %4d rows %3d tiles%s %s", n, k, ng, total, ntiles,
                      use_gather ? " gather" : "", epi_name(e));
        report(name, c);
    }
    CK(cudaFree(dgroups));
    CK(cudaFree(dtiles));
    CK(cudaFree(dgather));
    CK(cudaFree(x.d));
    for (Mat& m : mats) free_mat(m);
}

// ---- the FP8 form ----

uint8_t e4m3_signed(float v) {
    return std::signbit(v) ? static_cast<uint8_t>(0x80 | f32_to_e4m3(-v)) : f32_to_e4m3(v);
}
float e4m3_value(uint8_t b) {
    const float v = e4m3_to_f32(static_cast<uint8_t>(b & 0x7f));
    return (b & 0x80) ? -v : v;
}

// gemm_quant_x8 on the CPU: a power-of-two scale per row and 128 inputs, |x| < 2^e -> x * 2^(5 - e) as e4m3.
void quant_x8_cpu(const Act& x, int k, std::vector<uint8_t>& q, std::vector<float>& sx) {
    const int ks = (k + 127) / 128;
    q.assign(static_cast<size_t>(x.rows) * k, 0);
    sx.assign(static_cast<size_t>(x.rows) * ks, 0.0f);
    for (int r = 0; r < x.rows; ++r)
        for (int gi = 0; gi < ks; ++gi) {
            const float* xr = x.f.data() + static_cast<size_t>(r) * x.ldx;
            const int c1 = std::min(k, (gi + 1) * 128);
            float m = 0.0f;
            for (int c = gi * 128; c < c1; ++c) m = std::max(m, std::fabs(xr[c]));
            int e = 0;
            if (m > 0.0f) (void)std::frexp(m, &e);
            const float up = std::ldexp(1.0f, 5 - e);
            sx[static_cast<size_t>(r) * ks + gi] = m > 0.0f ? std::ldexp(1.0f, e - 5) : 0.0f;
            for (int c = gi * 128; c < c1; ++c) q[static_cast<size_t>(r) * k + c] = e4m3_signed(xr[c] * up);
        }
}

// X as the FP8 products read it (no device copy).
Act f8_act(const Act& x, int k, const std::vector<uint8_t>& q, const std::vector<float>& sx) {
    const int ks = (k + 127) / 128;
    Act a;
    a.rows = x.rows;
    a.ldx = k;
    a.f.resize(static_cast<size_t>(x.rows) * k);
    for (int r = 0; r < x.rows; ++r)
        for (int c = 0; c < k; ++c)
            a.f[static_cast<size_t>(r) * k + c] =
                e4m3_value(q[static_cast<size_t>(r) * k + c]) * sx[static_cast<size_t>(r) * ks + c / 128];
    return a;
}

// The weights as the FP8 products read them: e4m3(e2m1 * s / 256) * 256 * gscale (same device copy).
Mat f8_mat(const Mat& m) {
    Mat f = m;
    parallel_for(m.n, [&](int r) {
        for (int c = 0; c < m.k; ++c)
            f.w[static_cast<size_t>(r) * m.k + c] =
                e4m3_value(e4m3_signed(r8_value(m.nib.data(), m.scl.data(), 1.0f, m.k, r, c) / 256.0f)) * 256.0f *
                m.gscale;
    });
    return f;
}

// gemm_quant_x8 of x into fresh device buffers, checked against quant_x8_cpu.
void f8_quant(const Act& x, int k, uint8_t** dq, float** dsx, std::vector<uint8_t>& q, std::vector<float>& sx) {
    quant_x8_cpu(x, k, q, sx);
    CK(cudaMalloc(dq, q.size()));
    CK(cudaMalloc(dsx, sx.size() * 4));
    gemm_quant_x8(x.d, x.ldx, x.rows, k, *dq, *dsx, nullptr);
    CK(cudaGetLastError());
    std::vector<uint8_t> gq(q.size());
    std::vector<float> gs(sx.size());
    CK(cudaMemcpy(gq.data(), *dq, gq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(gs.data(), *dsx, gs.size() * 4, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < q.size(); ++i) bad += e4m3_value(gq[i]) != e4m3_value(q[i]);
    for (size_t i = 0; i < sx.size(); ++i) bad += std::memcmp(&gs[i], &sx[i], 4) != 0;
    if (bad) ++failures;
    std::printf("%-58s %zu of %zu values differ  %s\n", "", bad, q.size() + sx.size(), bad ? "FAIL" : "PASS");
}

// One FP8 product: against the e4m3 operands (bound) and against the exact ones (RMS error under 6 %).
void f8_check(const char* name, GemmEpi e, int yrows, int ldy, int n, int k, const Act& x, const Act& xe,
              const std::vector<int>& xrow, const std::vector<const Mat*>& mat, const std::vector<const Mat*>& mate,
              Rng& rng, const std::function<void(void*)>& launch) {
    g_acc = GemmAcc::f16;
    const Check c = run_check(e, yrows, ldy, n, k, xe, xrow, mate, rng, launch);
    report(name, c);
    const Check cx = run_check(e, yrows, ldy, n, k, x, xrow, mat, rng, launch);
    const double rms = std::sqrt(cx.e2 / std::max(cx.r2, 1e-300));
    const bool ok = rms < 0.06 && cx.untouched;
    if (!ok) ++failures;
    std::printf("%-58s RMS error against the unquantised sum %.4f  %s\n", "", rms, ok ? "PASS" : "FAIL");
}

// The fused relu2 -> e4m3 output (fused(q, sx)) against relu2_f16 (ref(rh)) + gemm_quant_x8 over `rows` rows, byte
// for byte, and nothing written in the yrows - rows rows past them.
template <class R, class F>
void fused_compare(int rows, int yrows, int n, R&& ref, F&& fused) {
    const int ks = (n + 127) / 128;
    const size_t qn = static_cast<size_t>(yrows) * n, sn = static_cast<size_t>(yrows) * ks;
    __half* rh;
    uint8_t *qa, *qb;
    float *sa, *sb;
    CK(cudaMalloc(&rh, static_cast<size_t>(rows) * n * 2));
    CK(cudaMalloc(&qa, qn));
    CK(cudaMalloc(&qb, qn));
    CK(cudaMalloc(&sa, sn * 4));
    CK(cudaMalloc(&sb, sn * 4));
    CK(cudaMemset(qb, 0xa5, qn));
    CK(cudaMemset(sb, 0xa5, sn * 4));
    ref(rh);
    gemm_quant_x8(rh, n, rows, n, qa, sa, nullptr);
    fused(qb, sb);
    CK(cudaGetLastError());
    std::vector<uint8_t> ha(qn), hb(qn);
    std::vector<float> fa(sn), fb(sn);
    CK(cudaMemcpy(ha.data(), qa, qn, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hb.data(), qb, qn, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(fa.data(), sa, sn * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(fb.data(), sb, sn * 4, cudaMemcpyDeviceToHost));
    const size_t qt = static_cast<size_t>(rows) * n, st = static_cast<size_t>(rows) * ks;
    size_t bad = 0, outside = 0;
    for (size_t i = 0; i < qt; ++i) bad += ha[i] != hb[i];
    for (size_t i = 0; i < st; ++i) bad += std::memcmp(&fa[i], &fb[i], 4) != 0;
    for (size_t i = qt; i < qn; ++i) outside += hb[i] != 0xa5;
    for (size_t i = st; i < sn; ++i) {
        uint32_t u;
        std::memcpy(&u, &fb[i], 4);
        outside += u != 0xa5a5a5a5u;
    }
    const bool ok = bad == 0 && outside == 0;
    if (!ok) ++failures;
    std::printf("%-58s %zu of %zu bytes and scales differ, %zu written outside  %s\n",
                "  fused relu2 -> e4m3 against relu2_f16 + gemm_quant_x8", bad, qt + st, outside, ok ? "PASS" : "FAIL");
    CK(cudaFree(rh));
    CK(cudaFree(qa));
    CK(cudaFree(qb));
    CK(cudaFree(sa));
    CK(cudaFree(sb));
}

// fused: gemm_r8_f8_q (n % 128 == 0) checked by fused_compare.
void f8_dense_case(Rng& rng, int n, int k, int rows, std::initializer_list<GemmEpi> epis, bool fused = false) {
    Mat m = make_mat(rng, n, k);
    const Mat me = f8_mat(m);
    Act x = make_act(rng, rows, k, k);
    std::vector<uint8_t> q;
    std::vector<float> sx;
    uint8_t* dq;
    float* dsx;
    std::printf("f8 dense %5dx%-5d rows %4d: gemm_quant_x8\n", n, k, rows);
    f8_quant(x, k, &dq, &dsx, q, sx);
    const Act xe = f8_act(x, k, q, sx);
    const int ldy = n, yrows = rows + 3;
    std::vector<int> xrow(yrows, -1);
    for (int i = 0; i < rows; ++i) xrow[i] = i;
    const std::vector<const Mat*> mat(yrows, &m), mate(yrows, &me);
    for (GemmEpi e : epis) {
        char name[128];
        std::snprintf(name, sizeof name, "f8 dense %5dx%-5d rows %4d %s", n, k, rows, epi_name(e));
        f8_check(name, e, yrows, ldy, n, k, x, xe, xrow, mat, mate, rng,
                 [&](void* y) { gemm_r8_f8(m.r8(), dq, dsx, rows, y, ldy, e, nullptr); });
    }
    if (fused)
        fused_compare(
            rows, yrows, n, [&](__half* rh) { gemm_r8_f8(m.r8(), dq, dsx, rows, rh, n, GemmEpi::relu2_f16, nullptr); },
            [&](uint8_t* qo, float* so) { gemm_r8_f8_q(m.r8(), dq, dsx, rows, qo, so, nullptr); });
    CK(cudaFree(dq));
    CK(cudaFree(dsx));
    CK(cudaFree(x.d));
    free_mat(m);
}

// Grouped with gather (compact row i reads X row gather[i]); then the fused relu2 -> e4m3 output against
// relu2_f16 + gemm_quant_x8, byte for byte, and nothing written past the last row.
void f8_grouped_case(Rng& rng, int n, int k, const std::vector<int>& counts, int pad,
                     std::initializer_list<GemmEpi> epis, bool fused) {
    const int ng = static_cast<int>(counts.size());
    std::vector<Mat> mats, matse;
    mats.reserve(ng);
    matse.reserve(ng);
    for (int i = 0; i < ng; ++i) {
        mats.push_back(make_mat(rng, n, k));
        matse.push_back(f8_mat(mats.back()));
    }
    std::vector<GemmGroup> groups(ng);
    int total = 0;
    for (int i = 0; i < ng; ++i) {
        groups[i] = GemmGroup{mats[i].dnib, mats[i].dscl, mats[i].gscale, total, counts[i]};
        total += counts[i];
    }
    const int xrows = std::max(1, total / 3 + 5);
    Act x = make_act(rng, xrows, k, k);
    std::vector<uint8_t> q;
    std::vector<float> sx;
    uint8_t* dq;
    float* dsx;
    std::printf("f8 grouped %4dx%-4d %2d groups %4d rows: gemm_quant_x8 of %d rows\n", n, k, ng, total, xrows);
    f8_quant(x, k, &dq, &dsx, q, sx);
    const Act xe = f8_act(x, k, q, sx);
    std::vector<int> gather(std::max(total, 1));
    for (int i = 0; i < total; ++i) gather[i] = rng.below(xrows);
    std::vector<int> tiles;
    int ntiles = gemm_grouped_tiles(groups.data(), ng, tiles, kGemmTileRowsF8);
    for (int i = 0; i < pad; ++i) {
        tiles.push_back(0);
        tiles.push_back(0);
        tiles.push_back(0);
        ++ntiles;
    }
    GemmGroup* dgroups;
    int *dtiles, *dgather;
    CK(cudaMalloc(&dgroups, groups.size() * sizeof(GemmGroup)));
    CK(cudaMalloc(&dtiles, std::max<size_t>(tiles.size(), 1) * sizeof(int)));
    CK(cudaMalloc(&dgather, gather.size() * sizeof(int)));
    CK(cudaMemcpy(dgroups, groups.data(), groups.size() * sizeof(GemmGroup), cudaMemcpyHostToDevice));
    if (!tiles.empty()) CK(cudaMemcpy(dtiles, tiles.data(), tiles.size() * sizeof(int), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dgather, gather.data(), gather.size() * sizeof(int), cudaMemcpyHostToDevice));

    const int ldy = n, yrows = total + 2;
    std::vector<int> xrow(yrows, -1);
    std::vector<const Mat*> mat(yrows, &mats[0]), mate(yrows, &matse[0]);
    for (int gi = 0; gi < ng; ++gi)
        for (int r = 0; r < counts[gi]; ++r) {
            xrow[groups[gi].row0 + r] = gather[groups[gi].row0 + r];
            mat[groups[gi].row0 + r] = &mats[gi];
            mate[groups[gi].row0 + r] = &matse[gi];
        }
    for (GemmEpi e : epis) {
        char name[160];
        std::snprintf(name, sizeof name, "f8 grouped %4dx%-4d %2d groups %4d rows %3d tiles %s", n, k, ng, total, ntiles,
                      epi_name(e));
        f8_check(name, e, yrows, ldy, n, k, x, xe, xrow, mat, mate, rng, [&](void* y) {
            gemm_r8_grouped_f8(dgroups, n, k, dtiles, ntiles, dq, dsx, dgather, y, ldy, e, nullptr);
        });
    }
    if (fused && total > 0)
        fused_compare(
            total, yrows, n,
            [&](__half* rh) {
                gemm_r8_grouped_f8(dgroups, n, k, dtiles, ntiles, dq, dsx, dgather, rh, n, GemmEpi::relu2_f16, nullptr);
            },
            [&](uint8_t* qo, float* so) {
                gemm_r8_grouped_f8_q(dgroups, n, k, dtiles, ntiles, dq, dsx, dgather, qo, so, nullptr);
            });
    CK(cudaFree(dgroups));
    CK(cudaFree(dtiles));
    CK(cudaFree(dgather));
    CK(cudaFree(dq));
    CK(cudaFree(dsx));
    CK(cudaFree(x.d));
    for (Mat& m : mats) free_mat(m);
}

#ifdef CASCADE3_N1X
// ---- the N1X's 4-bit form ----

// X as the products read it: the first `terms` terms of the codes, decoded (gemm_n4.h). e5: the scales as
// gemm_r8_grouped_n4_out leaves them (n4.cuh e5_val), no row factor.
Act n4_act(int rows, int k, const std::vector<uint8_t>& q, const std::vector<uint8_t>& s, int terms, bool e5 = false) {
    static const float kVal[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    Act a;
    a.rows = rows;
    a.ldx = k;
    a.f.assign(static_cast<size_t>(rows) * k, 0.0f);
    parallel_for(rows, [&](int r) {
        const uint8_t* const sr = s.data() + static_cast<size_t>(r) * n4_scales(k);
        float factor = 1.0f;
        if (!e5) std::memcpy(&factor, sr + n4_scales(k) - 4, 4);
        auto scale = [&](uint8_t b) {
            return !e5 ? e4m3_to_f32(b) : b == 0 ? 0.0f : std::ldexp(1.0f + static_cast<float>(b & 7) / 8.0f, (b >> 3) - 17);
        };
        for (int c = 0; c < k; ++c)
            for (int t = 0; t < terms; ++t) {
                const int g = c / 64, b = c % 64 / 16, i = c % 16;
                const uint8_t two = q[static_cast<size_t>(r) * k + g * 64 + t * 32 + b * 8 + i / 8 * 4 + i % 4];
                const int code = i % 8 >= 4 ? two >> 4 : two & 15;
                a.f[static_cast<size_t>(r) * k + c] += (code & 8 ? -1.0f : 1.0f) * kVal[code & 7] *
                                                          scale(sr[g * 8 + t * 4 + b]) * factor;
            }
    });
    return a;
}

// Rows in the N4 form against the values they stand for (ref [rows][k]): the first term leaves at most a sixth of a
// block's largest value (half the step between the two largest codes, 4 and 6), the second a sixth of that, both a
// little more with their scales rounded to 3 bits; blocks far below the row's largest may be lost.
void n4_rows_check(const char* what, int rows, int k, const std::vector<uint8_t>& q, const std::vector<uint8_t>& s,
                   const std::vector<double>& ref, int terms, bool e5 = false) {
    const Act a = n4_act(rows, k, q, s, terms, e5);
    double worst = 0, e2 = 0, r2 = 0;
    for (int r = 0; r < rows; ++r) {
        double rm = 0;
        for (int c = 0; c < k; ++c) rm = std::max(rm, std::fabs(ref[static_cast<size_t>(r) * k + c]));
        for (int b = 0; b < k; b += 16) {
            double m = 0;
            for (int c = b; c < b + 16; ++c) m = std::max(m, std::fabs(ref[static_cast<size_t>(r) * k + c]));
            for (int c = b; c < b + 16; ++c) {
                const double v = ref[static_cast<size_t>(r) * k + c], e = std::fabs(a.f[static_cast<size_t>(r) * k + c] - v);
                worst = std::max(worst, e / (m / (terms == 2 ? 18 : 4) + rm * 1e-3 + 1e-30));
                e2 += e * e, r2 += v * v;
            }
        }
    }
    const double rms = std::sqrt(e2 / std::max(r2, 1e-300));
    const bool ok = worst <= 1.0 && rms < (terms == 2 ? 0.012 : 0.12);
    if (!ok) ++failures;
    std::printf("%-58s worst/bound %.3f, RMS error %.4f  %s\n", what, worst, rms, ok ? "PASS" : "FAIL");
}

// n4_order_tiles: every tile still there once, each expert's in their order.
void order_check(const std::vector<int>& tiles) {
    std::vector<int> o = tiles;
    n4_order_tiles(o);
    bool ok = o.size() == tiles.size();
    std::vector<std::array<int, 3>> a, b;
    for (size_t i = 0; ok && i < tiles.size(); i += 3) {
        a.push_back({tiles[i], tiles[i + 1], tiles[i + 2]}), b.push_back({o[i], o[i + 1], o[i + 2]});
        for (size_t j = 0; j < i; j += 3) ok &= o[j] != o[i] || o[j + 1] < o[i + 1];
    }
    std::sort(a.begin(), a.end()), std::sort(b.begin(), b.end());
    ok &= a == b;
    if (!ok) ++failures;
    std::printf("n4_order_tiles, %zu tiles  %s\n", tiles.size() / 3, ok ? "PASS" : "FAIL");
}

// Dense (counts empty) or grouped with gather; terms 1 and 2; nsplit > 0: the split form too; fused: the _q form.
void n4_case(Rng& rng, int n, int k, int dense_rows, const std::vector<int>& counts, int pad, std::initializer_list<GemmEpi> epis,
             bool fused, int nsplit = 0) {
    const bool group = !counts.empty();
    const int ng = group ? static_cast<int>(counts.size()) : 1;
    std::vector<Mat> mats;
    mats.reserve(ng);
    for (int i = 0; i < ng; ++i) mats.push_back(make_mat(rng, n, k));
    std::vector<GemmGroup> groups(ng);
    int total = group ? 0 : dense_rows;
    if (group)
        for (int i = 0; i < ng; ++i) groups[i] = GemmGroup{mats[i].dnib, mats[i].dscl, mats[i].gscale, total, counts[i]}, total += counts[i];
    const int xrows = group ? std::max(1, total / 3 + 5) : dense_rows;
    Act x = make_act(rng, xrows, k, k);
    const size_t qn = static_cast<size_t>(xrows) * k, sn = static_cast<size_t>(xrows) * n4_scales(k);
    uint8_t *dq, *ds;
    CK(cudaMalloc(&dq, qn));
    CK(cudaMalloc(&ds, sn));
    n4_quant_rows(x.d, x.ldx, xrows, k, dq, ds, nullptr);
    CK(cudaGetLastError());
    std::vector<uint8_t> q(qn), s(sn);
    CK(cudaMemcpy(q.data(), dq, qn, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s.data(), ds, sn, cudaMemcpyDeviceToHost));
    char name[160];
    std::snprintf(name, sizeof name, "n4 %s %5dx%-5d %4d rows: n4_quant_rows", group ? "grouped" : "dense", n, k, total);
    n4_rows_check(name, xrows, k, q, s, std::vector<double>(x.f.begin(), x.f.end()), 2);

    std::vector<int> gather(std::max(total, 1)), tiles;
    int ntiles = group ? gemm_grouped_tiles(groups.data(), ng, tiles, kGemmTileRowsF8) : 0;
    if (group) order_check(tiles);
    for (int i = 0; i < 3 * pad; ++i) tiles.push_back(0);
    ntiles += pad;
    GemmGroup* dgroups = nullptr;
    N4Maps* dmaps = nullptr;
    uint8_t *cq = nullptr, *cs = nullptr;   // the compact rows' X in a row, as the _out form takes it
    int *dtiles = nullptr, *dgather = nullptr;
    const int yrows = total + 2;
    std::vector<int> xrow(yrows, -1);
    std::vector<const Mat*> mat(yrows, &mats[0]);
    if (group) {
        std::vector<N4Maps> maps(ng);
        CK(cudaMalloc(&dmaps, ng * sizeof(N4Maps)));
        for (int i = 0; i < ng; ++i) {
            n4_maps(mats[i].dnib, mats[i].dscl, n, k, &maps[i]);
            groups[i].top = reinterpret_cast<const uint8_t*>(dmaps + i);
        }
        CK(cudaMemcpy(dmaps, maps.data(), ng * sizeof(N4Maps), cudaMemcpyHostToDevice));
        for (int i = 0; i < total; ++i) gather[i] = rng.below(xrows);
        CK(cudaMalloc(&dgroups, groups.size() * sizeof(GemmGroup)));
        CK(cudaMalloc(&dtiles, tiles.size() * sizeof(int)));
        CK(cudaMalloc(&dgather, gather.size() * sizeof(int)));
        CK(cudaMemcpy(dgroups, groups.data(), groups.size() * sizeof(GemmGroup), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dtiles, tiles.data(), tiles.size() * sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dgather, gather.data(), gather.size() * sizeof(int), cudaMemcpyHostToDevice));
        for (int gi = 0; gi < ng; ++gi)
            for (int r = groups[gi].row0; r < groups[gi].row0 + counts[gi]; ++r) xrow[r] = gather[r], mat[r] = &mats[gi];
        const size_t sr = n4_scales(k);
        std::vector<uint8_t> hq(static_cast<size_t>(total) * k), hs(total * sr);
        for (int r = 0; r < total; ++r) {
            std::memcpy(&hq[static_cast<size_t>(r) * k], &q[static_cast<size_t>(gather[r]) * k], k);
            std::memcpy(&hs[r * sr], &s[gather[r] * sr], sr);
        }
        CK(cudaMalloc(&cq, hq.size()));
        CK(cudaMalloc(&cs, hs.size()));
        CK(cudaMemcpy(cq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(cs, hs.data(), hs.size(), cudaMemcpyHostToDevice));
    } else {
        for (int r = 0; r < total; ++r) xrow[r] = r;
    }
    g_acc = GemmAcc::f32;
    for (int terms = 2; terms >= 1; --terms) {
        const Act xe = n4_act(xrows, k, q, s, terms);
        auto check = [&](GemmEpi e, const char* what, int cols, const std::function<void(void*)>& launch) {
            std::snprintf(name, sizeof name, "n4 %s %5dx%-5d %4d rows, %d term%s %s", group ? "grouped" : "dense", n, k, total,
                          terms, terms > 1 ? "s" : "", what);
            report(name, run_check(e, yrows, cols, cols, k, xe, xrow, mat, rng, launch));
        };
        for (GemmEpi e : epis) {
            check(e, epi_name(e), n, [&](void* y) {
                if (group) gemm_r8_grouped_n4(dgroups, n, k, dtiles, ntiles, dq, ds, dgather, static_cast<__half*>(y), n, nullptr, terms);
                else gemm_r8_n4(mats[0].r8(), dq, ds, total, y, n, e, nullptr, terms);
            });
        }
        if (epis.size() > 0) {   // against the unquantised sum
            const GemmEpi e = *epis.begin();
            const Check cx = run_check(e, yrows, n, n, k, x, xrow, mat, rng, [&](void* y) {
                if (group) gemm_r8_grouped_n4(dgroups, n, k, dtiles, ntiles, dq, ds, dgather, static_cast<__half*>(y), n, nullptr, terms);
                else gemm_r8_n4(mats[0].r8(), dq, ds, total, y, n, e, nullptr, terms);
            });
            const double rms = std::sqrt(cx.e2 / std::max(cx.r2, 1e-300));
            const bool ok = rms < (terms == 2 ? 0.015 : total == 1 ? 0.2 : 0.12);   // one row is one draw of its X's error
            if (!ok) ++failures;
            std::printf("%-58s RMS error against the unquantised sum %.4f  %s\n", "", rms, ok ? "PASS" : "FAIL");
        }
        if (nsplit) {   // both halves in one buffer each: the other one is thrown away
            __half* y16;
            float* y32;
            CK(cudaMalloc(&y16, static_cast<size_t>(total) * nsplit * 2));
            CK(cudaMalloc(&y32, static_cast<size_t>(total) * (n - nsplit) * 4));
            check(GemmEpi::store_f16, "split, fp16 part", nsplit, [&](void* y) {
                gemm_r8_n4_split(mats[0].r8(), dq, ds, total, static_cast<__half*>(y), nsplit, nsplit, y32, n - nsplit, nullptr, terms);
            });
            Mat tail = mats[0];   // the outputs past nsplit
            tail.w.erase(tail.w.begin(), tail.w.begin() + static_cast<size_t>(nsplit) * k);
            const std::vector<const Mat*> tm(yrows, &tail);
            std::snprintf(name, sizeof name, "n4 dense %5dx%-5d %4d rows, %d terms split, fp32 part", n, k, total, terms);
            report(name, run_check(GemmEpi::store_f32, yrows, n - nsplit, n - nsplit, k, xe, xrow, tm, rng, [&](void* y) {
                gemm_r8_n4_split(mats[0].r8(), dq, ds, total, y16, nsplit, nsplit, static_cast<float*>(y), n - nsplit, nullptr, terms);
            }));
            CK(cudaFree(y16));
            CK(cudaFree(y32));
        }
        if (fused) {   // relu2 rows as the next product's X
            const size_t on = static_cast<size_t>(yrows) * n, osn = static_cast<size_t>(yrows) * n4_scales(n);
            uint8_t *oq, *os;
            CK(cudaMalloc(&oq, on));
            CK(cudaMalloc(&os, osn));
            CK(cudaMemset(oq, 0xa5, on));
            CK(cudaMemset(os, 0xa5, osn));
            if (group) gemm_r8_grouped_n4_q(dgroups, n, k, dtiles, ntiles, dq, ds, dgather, total, oq, os, nullptr, terms);
            else gemm_r8_n4_q(mats[0].r8(), dq, ds, total, oq, os, nullptr, terms);
            CK(cudaGetLastError());
            std::vector<uint8_t> hq(on), hs(osn);
            CK(cudaMemcpy(hq.data(), oq, on, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs.data(), os, osn, cudaMemcpyDeviceToHost));
            std::vector<double> ref(static_cast<size_t>(total) * n);
            parallel_for(total, [&](int i) {
                const float* xr = xe.f.data() + static_cast<size_t>(xrow[i]) * k;
                for (int c = 0; c < n; ++c) {
                    const float* wr = mat[i]->w.data() + static_cast<size_t>(c) * k;
                    double v = 0;
                    for (int j = 0; j < k; ++j) v += static_cast<double>(wr[j]) * xr[j];
                    v = std::max(v, 0.0);
                    ref[static_cast<size_t>(i) * n + c] = std::min(v * v, 65504.0);
                }
            });
            std::snprintf(name, sizeof name, "n4 %s %5dx%-5d %4d rows, %d terms: relu2 rows", group ? "grouped" : "dense", n, k, total, terms);
            n4_rows_check(name, total, n, hq, hs, ref, terms);
            size_t outside = 0;
            for (size_t i = static_cast<size_t>(total) * n; i < on; ++i) outside += hq[i] != 0xa5;
            for (size_t i = static_cast<size_t>(total) * n4_scales(n); i < osn; ++i) outside += hs[i] != 0xa5;
            if (outside) ++failures, std::printf("%-58s %zu bytes written outside  FAIL\n", "", outside);
            {   // the plain outputs in the same form
                if (group) gemm_r8_grouped_n4_out(dgroups, n, k, dtiles, ntiles, cq, cs, total, oq, os, nullptr, terms);
                else gemm_r8_n4_out(mats[0].r8(), dq, ds, total, oq, os, nullptr, terms);
                CK(cudaGetLastError());
                CK(cudaMemcpy(hq.data(), oq, on, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hs.data(), os, osn, cudaMemcpyDeviceToHost));
                parallel_for(total, [&](int i) {
                    const float* xr = xe.f.data() + static_cast<size_t>(xrow[i]) * k;
                    for (int c = 0; c < n; ++c) {
                        const float* wr = mat[i]->w.data() + static_cast<size_t>(c) * k;
                        double v = 0;
                        for (int j = 0; j < k; ++j) v += static_cast<double>(wr[j]) * xr[j];
                        ref[static_cast<size_t>(i) * n + c] = v;
                    }
                });
                std::snprintf(name, sizeof name, "n4 %s %5dx%-5d %4d rows, %d terms: 4-bit outputs", group ? "grouped" : "dense", n, k, total, terms);
                n4_rows_check(name, total, n, hq, hs, ref, 2, true);
            }
            CK(cudaFree(oq));
            CK(cudaFree(os));
        }
    }
    if (group) {
        CK(cudaFree(dgroups));
        CK(cudaFree(dtiles));
        CK(cudaFree(dgather));
        CK(cudaFree(dmaps));
        CK(cudaFree(cq));
        CK(cudaFree(cs));
    }
    CK(cudaFree(dq));
    CK(cudaFree(ds));
    CK(cudaFree(x.d));
    for (Mat& m : mats) free_mat(m);
}

// combine_norm_rows_n4: x against a double sum of the decoded rows, and the next layer's X against rmsnorm_rows_n4 of
// that x (the same but for the last bit of a row's 1 / rms, whose sum runs in another order). Then the norm with the
// router on its rows against the two apart, byte for byte, with 1 and 2 terms.
void combine_norm_case(Rng& rng, int n) {
    const int crows = 6 * n, c0 = n, c1 = crows - n / 2;   // some experts' rows belong to another batch
    const size_t xn = static_cast<size_t>(n) * kHidden, sc = n4_scales(kHidden);
    auto uf = [&](float a, float b) { return a + (b - a) * static_cast<float>(rng.uni()); };
    auto up = [&](const auto& v) {
        void* d;
        CK(cudaMalloc(&d, v.size() * sizeof(v[0])));
        CK(cudaMemcpy(d, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice));
        return d;
    };
    std::vector<float> x(xn), w(kHidden), wts(6 * n);
    for (float& v : x) v = uf(-2.0f, 2.0f) * uf(0.0f, 1.0f);
    for (float& v : w) v = uf(0.2f, 1.5f);
    for (float& v : wts) v = uf(0.0f, 0.6f);
    std::vector<int> inv(6 * n);
    for (int i = 0; i < 6 * n; ++i) inv[i] = i;
    for (int i = 6 * n - 1; i > 0; --i) std::swap(inv[i], inv[rng.below(i + 1)]);
    auto rows = [&](int r) {   // N4 rows with e5 scales, about 0.1 .. 1
        std::vector<uint8_t> q(static_cast<size_t>(r) * kHidden), s(static_cast<size_t>(r) * sc);
        for (uint8_t& b : q) b = static_cast<uint8_t>(rng.below(256));
        for (uint8_t& b : s) b = static_cast<uint8_t>((13 + rng.below(3)) * 8 + rng.below(8));
        return std::pair(q, s);
    };
    const auto [oq, os] = rows(c1 - c0);
    const auto [yq, ys] = rows(n);
    const Act oa = n4_act(c1 - c0, kHidden, oq, os, 2, true), ya = n4_act(n, kHidden, yq, ys, 2, true);
    std::vector<double> want(xn);
    for (int t = 0; t < n; ++t)
        for (int i = 0; i < kHidden; ++i) {
            double v = static_cast<double>(x[static_cast<size_t>(t) * kHidden + i]) + ya.f[static_cast<size_t>(t) * kHidden + i];
            for (int k = 0; k < 6; ++k) {
                const int c = inv[t * 6 + k];
                if (c >= c0 && c < c1) v += static_cast<double>(wts[t * 6 + k]) * oa.f[static_cast<size_t>(c - c0) * kHidden + i];
            }
            want[static_cast<size_t>(t) * kHidden + i] = v;
        }
    float* const dx = static_cast<float*>(up(x));
    void *dw = up(w), *dwt = up(wts), *di = up(inv), *doq = up(oq), *dos = up(os), *dyq = up(yq), *dys = up(ys);
    std::vector<uint8_t> q1(xn, 0xa5), s1(static_cast<size_t>(n) * sc, 0xa5), q2 = q1, s2 = s1;
    std::vector<float> gx(xn);
    uint8_t *dq1 = static_cast<uint8_t*>(up(q1)), *ds1 = static_cast<uint8_t*>(up(s1)), *dq2 = static_cast<uint8_t*>(up(q2)),
            *ds2 = static_cast<uint8_t*>(up(s2));
    combine_norm_rows_n4(CombineNorm{dx, static_cast<int*>(di), static_cast<float*>(dwt), static_cast<uint8_t*>(doq), static_cast<uint8_t*>(dos),
                                     c0, c1, static_cast<uint8_t*>(dyq), static_cast<uint8_t*>(dys), static_cast<float*>(dw), dq1, ds1},
                         n, nullptr);
    rmsnorm_rows_n4(dx, static_cast<float*>(dw), n, dq2, ds2, nullptr);
    CK(cudaGetLastError());
    CK(cudaMemcpy(gx.data(), dx, xn * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(q1.data(), dq1, q1.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(q2.data(), dq2, q2.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s1.data(), ds1, s1.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(s2.data(), ds2, s2.size(), cudaMemcpyDeviceToHost));
    double worst = 0;
    for (size_t i = 0; i < xn; ++i) worst = std::max(worst, std::fabs(gx[i] - want[i]));
    size_t dq = 0, ds = 0;
    for (size_t i = 0; i < q1.size(); ++i) dq += q1[i] != q2[i];
    for (size_t i = 0; i < s1.size(); ++i) ds += s1[i] != s2[i];
    // a last bit of 1 / rms moves a value over a rounding border now and then
    const bool ok = worst < 1e-5 && dq <= q1.size() / 2000 && ds <= s1.size() / 2000;
    if (!ok) ++failures;
    std::printf("combine and the next norm, %5d rows: x worst error %.1e; of the norm's codes %zu, scales %zu differ from the norm alone  %s\n",
                n, worst, dq, ds, ok ? "PASS" : "FAIL");
    // the router
    std::vector<uint16_t> rw(static_cast<size_t>(kExperts) * kHidden);
    for (uint16_t& v : rw) {
        const float f = uf(-0.2f, 0.2f);
        uint32_t u;
        std::memcpy(&u, &f, 4);
        v = static_cast<uint16_t>(u >> 16);
    }
    std::vector<float> l1(static_cast<size_t>(n) * kExperts), l2 = l1, ri(n);
    void* const drw = up(rw);
    float *dl1 = static_cast<float*>(up(l1)), *dl2 = static_cast<float*>(up(l2)), *dri = static_cast<float*>(up(ri));
    std::vector<uint8_t> e8(xn);
    std::vector<float> es(static_cast<size_t>(n) * kHidden / 128);
    uint8_t* const de8 = static_cast<uint8_t*>(up(e8));
    float* const des = static_cast<float*>(up(es));
    rmsnorm_rows_q8w(dx, static_cast<float*>(dw), n, de8, des, dri, nullptr);   // for its 1 / rms
    router_rows_x(static_cast<uint16_t*>(drw), dx, dri, static_cast<float*>(dw), n, dl2, nullptr);
    CK(cudaMemcpy(l2.data(), dl2, l2.size() * 4, cudaMemcpyDeviceToHost));
    for (int terms = 1; terms <= 2; ++terms) {
        // One term leaves the second one's codes as they are (its scales are 0): from the check above they may differ
        for (uint8_t* d : {dq1, dq2}) CK(cudaMemset(d, 0xa5, q1.size()));
        for (uint8_t* d : {ds1, ds2}) CK(cudaMemset(d, 0xa5, s1.size()));
        rmsnorm_rows_n4(dx, static_cast<float*>(dw), n, dq2, ds2, nullptr, terms);
        rmsnorm_router_rows_n4(dx, static_cast<float*>(dw), static_cast<uint16_t*>(drw), n, dq1, ds1, dl1, nullptr, terms);
        CK(cudaGetLastError());
        CK(cudaMemcpy(q1.data(), dq1, q1.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(q2.data(), dq2, q2.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s1.data(), ds1, s1.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s2.data(), ds2, s2.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(l1.data(), dl1, l1.size() * 4, cudaMemcpyDeviceToHost));
        size_t bits = 0;
        double far = 0, big = 0;
        for (size_t i = 0; i < l1.size(); ++i)
            bits += l1[i] != l2[i], far = std::max(far, std::fabs(static_cast<double>(l1[i]) - l2[i])), big = std::max(big, std::fabs(static_cast<double>(l2[i])));
        const bool same = q1 == q2 && s1 == s2 && bits == 0;
        if (!same) ++failures;
        std::printf("norm and router, %5d rows, %d term%s: rows %s, logits (up to %.1f) %zu of %zu not bit-equal, by up to %.1e  %s\n", n, terms,
                    terms > 1 ? "s" : "", q1 == q2 && s1 == s2 ? "equal" : "DIFFER", big, bits, l1.size(), far, same ? "PASS" : "FAIL");
    }
    for (void* d : {drw, static_cast<void*>(dl1), static_cast<void*>(dl2), static_cast<void*>(dri), static_cast<void*>(de8), static_cast<void*>(des)})
        CK(cudaFree(d));
    for (void* d : {static_cast<void*>(dx), dw, dwt, di, doq, dos, dyq, dys, static_cast<void*>(dq1), static_cast<void*>(ds1),
                    static_cast<void*>(dq2), static_cast<void*>(ds2)})
        CK(cudaFree(d));
}
#endif

#ifndef CASCADE3_N1X
// ---- the whole-number form (gemm_i8.h): every output bit for bit against the same arithmetic on the CPU ----

float f16_rn(float f) { return __half2float(__float2half_rn(f)); }

struct I8Mat {
    std::vector<int8_t> w;       // [n][k]
    std::vector<float> scale;    // [n]: an output's factor
    uint8_t* dtop = nullptr;
};

// The weights as gemm_i8.h defines them, from the code and the block scale of each. The largest scales of the host and of
// the GPU must be the same bytes, and the largest weight of a row 127, or just below it.
I8Mat i8_mat(const Mat& m) {
    I8Mat r;
    r.w.resize(static_cast<size_t>(m.n) * m.k);
    r.scale.resize(m.n);
    std::vector<uint8_t> t(m.n), g(m.n);
    row_tops(m.scl.data(), m.n, m.k, t.data());
    CK(cudaMalloc(&r.dtop, t.size()));
    row_tops_gpu(m.dscl, m.n, m.k, r.dtop, nullptr);
    CK(cudaMemcpy(g.data(), r.dtop, g.size(), cudaMemcpyDeviceToHost));
    std::vector<int> top(m.n, 0);
    parallel_for(m.n, [&](int n) {
        const float big = e4m3_to_f32(t[n]);
        const float f = big > 0.0f ? __half2float(__float2half_rz(std::min(127.0f * 32.0f / 6.0f / big, 65504.0f))) : 0.0f;
        r.scale[n] = f > 0.0f ? 32.0f / f * m.gscale : 0.0f;
        for (int c = 0; c < m.k; ++c) {
            const float s = e4m3_to_f32(m.scl[(static_cast<size_t>(n / 8) * (m.k / 16) + c / 16) * kR8Scales + n % 8]);
            const float code = s > 0.0f ? r8_value(m.nib.data(), m.scl.data(), 1.0f, m.k, n, c) / s : 0.0f;
            const int w = static_cast<int>(std::nearbyint(static_cast<double>(code) * f16_rn(s * 64.0f * f) / 2048.0));
            top[n] = std::max(top[n], std::abs(w));
            r.w[static_cast<size_t>(n) * m.k + c] = static_cast<int8_t>(w);
        }
    });
    int lo = 127, hi = 0;
    for (int n = 0; n < m.n; ++n)
        if (t[n]) lo = std::min(lo, top[n]), hi = std::max(hi, top[n]);
    const bool ok = g == t && hi <= 127 && lo >= 80;   // (80: a block whose scale was rounded up may not reach code 6)
    if (!ok) ++failures;
    if (!ok) std::printf("i8 weights: host and GPU %s, a row's largest %d..%d  FAIL\n", g == t ? "equal" : "DIFFER", lo, hi);
    return r;
}

// Rows on the CPU as I8Rows holds them.
struct I8Act {
    std::vector<int16_t> q;
    std::vector<float> step;
    std::vector<int> m;
    std::vector<float> u;
};
// x [rows][ldx] in steps of `top`ths of the largest of 64.
I8Act i8_act(const float* x, int ldx, int rows, int k, float top) {
    const int ks = i8_steps(k);
    const float most = i8_most(top > 127.0f);
    I8Act a;
    a.q.resize(static_cast<size_t>(rows) * k);
    a.step.resize(static_cast<size_t>(rows) * ks);
    a.m.resize(a.step.size());
    a.u.resize(rows);
    parallel_for(rows, [&](int r) {
        const float* v = x + static_cast<size_t>(r) * ldx;
        float* st = a.step.data() + static_cast<size_t>(r) * ks;
        float big = 0.0f;
        for (int g = 0; g < ks; ++g) {
            float m = 0.0f;
            for (int c = 64 * g; c < std::min(k, 64 * (g + 1)); ++c) m = std::max(m, std::fabs(v[c]));
            st[g] = m / top;
            big = std::max(big, st[g]);
            const float up = m > 0.0f ? top / m : 0.0f;
            for (int c = 64 * g; c < std::min(k, 64 * (g + 1)); ++c)
                a.q[static_cast<size_t>(r) * k + c] = static_cast<int16_t>(std::nearbyint(static_cast<double>(v[c]) * up));
        }
        a.u[r] = big / most * 64.0f;
        for (int g = 0; g < ks; ++g)
            a.m[static_cast<size_t>(r) * ks + g] = big > 0.0f ? static_cast<int>(std::nearbyint(st[g] / big * most)) : 0;
    });
    return a;
}

struct I8Dev : I8Rows {
    size_t nq, nm;
    I8Dev(int rows, int k, bool uns) : nq(static_cast<size_t>(rows) * k), nm(static_cast<size_t>(rows) * i8_stride(k)) {
        CK(cudaMalloc(&q, nq));
        CK(cudaMalloc(&m, nm * 4));
        CK(cudaMemset(q, 0xa5, nq));
        CK(cudaMemset(m, 0xa5, nm * 4));
        unsigned_q = uns;
    }
    void release() {
        CK(cudaFree(q));
        CK(cudaFree(m));
    }
};
// The first rows on the GPU against `a`, the rest untouched.
void i8_same(const char* what, const I8Dev& d, const I8Act& a, int k) {
    std::vector<uint8_t> q(d.nq);
    std::vector<uint32_t> m(d.nm);
    CK(cudaMemcpy(q.data(), d.q, d.nq, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(m.data(), d.m, d.nm * 4, cudaMemcpyDeviceToHost));
    const int ks = i8_steps(k), stride = i8_stride(k);
    size_t bad = 0, outside = 0;
    for (size_t i = 0; i < d.nq; ++i) i < a.q.size() ? bad += q[i] != static_cast<uint8_t>(a.q[i]) : outside += q[i] != 0xa5;
    for (size_t i = 0; i < d.nm; ++i) {
        const size_t r = i / stride;
        const int g = static_cast<int>(i % stride);
        uint32_t want = 0;
        if (r < a.u.size()) {
            if (g < ks) want = static_cast<uint32_t>(a.m[r * ks + g]);
            else if (g == ks) std::memcpy(&want, &a.u[r], 4);
            bad += m[i] != want;
        } else {
            outside += m[i] != 0xa5a5a5a5u;
        }
    }
    const bool ok = bad == 0 && outside == 0;
    if (!ok) ++failures;
    std::printf("  %-56s %zu codes and steps differ, %zu written outside  %s\n", what, bad, outside, ok ? "PASS" : "FAIL");
}

// combine_rows_i8 on `rows` outputs of kHidden (q, st: the GPU's dq, ds): 40 tokens, each with up to 6 of them.
void combine_case(Rng& rng, const int8_t* dq, const __half* ds, const std::vector<int8_t>& q, const std::vector<uint16_t>& st, int rows) {
    constexpr int kT = 40;
    const int c0 = 3, c1 = rows + 1;   // not all rows wait
    std::vector<int> inv(kT * kTopK);
    std::vector<float> wts(kT * kTopK), x(static_cast<size_t>(kT) * kHidden), want, got(x.size());
    for (int& i : inv) i = rng.below(rows + 40) - 8;
    for (int k = 0; k < kTopK; ++k) inv[k] = -1;   // a token without any
    for (float& w : wts) w = std::fabs(static_cast<float>(rng.gauss()));
    for (float& v : x) v = static_cast<float>(rng.gauss());
    want = x;
    for (int t = 0; t < kT; ++t)
        for (int i = 0; i < kHidden; ++i) {
            float acc = 0.0f;
            for (int k = 0; k < kTopK; ++k) {
                const int c = inv[t * kTopK + k];
                if (c < c0 || c >= c1) continue;
                __half s;
                std::memcpy(&s, &st[(static_cast<size_t>(c - c0) * kHidden + i) / 16], 2);
                const float w = wts[t * kTopK + k] * __half2float(s);
                acc = std::fma(w, static_cast<float>(q[static_cast<size_t>(c - c0) * kHidden + i]), acc);
            }
            want[static_cast<size_t>(t) * kHidden + i] += acc;
        }
    float *dx, *dw;
    int* di;
    CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&dw, wts.size() * 4));
    CK(cudaMalloc(&di, inv.size() * 4));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dw, wts.data(), wts.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(di, inv.data(), inv.size() * 4, cudaMemcpyHostToDevice));
    combine_rows_i8(dx, di, dw, kT, dq, ds, c0, c1, nullptr);
    CK(cudaGetLastError());
    CK(cudaMemcpy(got.data(), dx, got.size() * 4, cudaMemcpyDeviceToHost));
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) bad += std::memcmp(&got[i], &want[i], 4) != 0;
    if (bad) ++failures;
    std::printf("  %-56s %zu of %zu values differ  %s\n", "combine_rows_i8 of these", bad, got.size(), bad ? "FAIL" : "PASS");
    for (void* v : {static_cast<void*>(dx), static_cast<void*>(dw), static_cast<void*>(di)}) CK(cudaFree(v));
}

// Dense (counts empty: rows of X in order) or grouped with gather, padded tiles and empty groups. `epis` over signed rows; then,
// fused, relu2 written as rows, and a product (back to `k` outputs, n % 64 == 0) that reads those: unsigned.
void i8_case(Rng& rng, int n, int k, int rows, const std::vector<int>& counts, int pad, std::initializer_list<GemmEpi> epis,
             bool fused, int nsplit = 0) {
    const bool group = !counts.empty();
    const int ng = group ? static_cast<int>(counts.size()) : 1;
    int total = 0;
    std::vector<Mat> mats, back;
    std::vector<I8Mat> im, ib;
    std::vector<GemmGroup> gr, gb;
    for (int i = 0; i < ng; ++i) {
        mats.push_back(make_mat(rng, n, k));
        im.push_back(i8_mat(mats[i]));
        const int c = group ? counts[i] : rows;
        gr.push_back(GemmGroup{mats[i].dnib, mats[i].dscl, mats[i].gscale, total, c, im[i].dtop});
        if (fused) {
            back.push_back(make_mat(rng, k, n));
            ib.push_back(i8_mat(back[i]));
            gb.push_back(GemmGroup{back[i].dnib, back[i].dscl, back[i].gscale, total, c, ib[i].dtop});
        }
        total += c;
    }
    const int xrows = group ? std::max(1, total / 3 + 5) : rows, yrows = total + 2;
    Act x = make_act(rng, xrows, k, k + (group ? 0 : 8));
    std::vector<int> gather(total), of(total), tiles;
    for (int i = 0; i < total; ++i) gather[i] = group ? rng.below(xrows) : i;
    for (int g = 0; g < ng; ++g)
        for (int i = 0; i < gr[g].rows; ++i) of[gr[g].row0 + i] = g;
    int nt = gemm_grouped_tiles(gr.data(), ng, tiles, kGemmTileRowsF8) + pad;
    tiles.resize(3 * nt, 0);
    GemmGroup *dgr, *dgb;
    int *dt, *dg;
    CK(cudaMalloc(&dgr, ng * sizeof(GemmGroup)));
    CK(cudaMalloc(&dgb, ng * sizeof(GemmGroup)));
    CK(cudaMalloc(&dt, tiles.size() * 4 + 4));
    CK(cudaMalloc(&dg, gather.size() * 4 + 4));
    CK(cudaMemcpy(dgr, gr.data(), ng * sizeof(GemmGroup), cudaMemcpyHostToDevice));
    if (fused) CK(cudaMemcpy(dgb, gb.data(), ng * sizeof(GemmGroup), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dt, tiles.data(), tiles.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dg, gather.data(), gather.size() * 4, cudaMemcpyHostToDevice));
    std::printf("i8 %s %5dx%-5d %4d rows, %d matrices\n", group ? "grouped" : "dense  ", n, k, total, ng);

    const I8Act a = i8_act(x.f.data(), x.ldx, xrows, k, 127.0f);
    I8Dev d(xrows + 1, k, false);
    gemm_quant_i8(x.d, x.ldx, xrows, k, d, nullptr);
    CK(cudaGetLastError());
    i8_same("gemm_quant_i8", d, a, k);

    // Y [total][nn] on the CPU
    const auto product = [&](const std::vector<I8Mat>& w, const I8Act& in, int nn, int kk, bool gathered) {
        std::vector<float> y(static_cast<size_t>(total) * nn);
        parallel_for(total, [&](int r) {
            const I8Mat& mt = w[of[r]];
            const size_t xr = gathered ? gather[r] : r;
            const int ks = i8_steps(kk);
            for (int o = 0; o < nn; ++o) {
                const int8_t* wr = mt.w.data() + static_cast<size_t>(o) * kk;
                const int16_t* q = in.q.data() + xr * kk;
                int sum = 0;
                for (int g = 0; g < ks; ++g) {
                    int t = 0;
                    for (int c = 64 * g; c < std::min(kk, 64 * (g + 1)); ++c) t += q[c] * wr[c];
                    const int64_t p = static_cast<int64_t>(t) * in.m[xr * ks + g];
                    if (p != static_cast<int>(p)) std::printf("a group's sum does not fit 32 bits\n"), std::exit(1);
                    sum += static_cast<int>(p >> 6);
                }
                y[static_cast<size_t>(r) * nn + o] = static_cast<float>(sum) * mt.scale[o] * in.u[xr];
            }
        });
        return y;
    };
    const std::vector<float> y = product(im, a, n, k, true);

    // the values against the exact product: the error this form is about
    {
        double e2 = 0, r2 = 0;
        for (int r = 0; r < std::min(total, 24); ++r)
            for (int o = 0; o < n; o += 7) {
                double s = 0;
                for (int c = 0; c < k; ++c)
                    s += static_cast<double>(mats[of[r]].w[static_cast<size_t>(o) * k + c]) * x.f[static_cast<size_t>(gather[r]) * x.ldx + c];
                const double e = y[static_cast<size_t>(r) * n + o] - s;
                e2 += e * e, r2 += s * s;
            }
        const double rms = std::sqrt(e2 / std::max(r2, 1e-300));
        if (rms > 0.02) ++failures;
        std::printf("  %-56s RMS %.4f  %s\n", "error against the unquantised product", rms, rms > 0.02 ? "FAIL" : "PASS");
    }

    const auto check = [&](GemmEpi e, const std::vector<float>& ref, int nn, const std::function<void(void*)>& launch, const char* what,
                           int from, int to) {   // columns from..to of ref
        const int w = to - from, es = is_f16(e) ? 2 : 4;
        const size_t cells = static_cast<size_t>(yrows) * w;
        std::vector<uint8_t> h(cells * es), want;
        for (size_t i = 0; i < cells; ++i) {
            const float v = static_cast<float>(rng.gauss());
            const __half hv = __float2half_rn(v);
            es == 2 ? std::memcpy(&h[2 * i], &hv, 2) : std::memcpy(&h[4 * i], &v, 4);
        }
        want = h;
        for (int r = 0; r < total; ++r)
            for (int o = 0; o < w; ++o) {
                const size_t i = static_cast<size_t>(r) * w + o;
                float v = ref[static_cast<size_t>(r) * nn + from + o], old;
                if (e == GemmEpi::add_f32) std::memcpy(&old, &h[4 * i], 4), v = old + v;
                if (e == GemmEpi::relu2_f16) v = std::max(v, 0.0f), v = std::min(v * v, 65504.0f);
                const __half hv = __float2half_rn(v);
                es == 2 ? std::memcpy(&want[2 * i], &hv, 2) : std::memcpy(&want[4 * i], &v, 4);
            }
        void* dy;
        CK(cudaMalloc(&dy, h.size()));
        CK(cudaMemcpy(dy, h.data(), h.size(), cudaMemcpyHostToDevice));
        launch(dy);
        CK(cudaGetLastError());
        CK(cudaMemcpy(h.data(), dy, h.size(), cudaMemcpyDeviceToHost));
        CK(cudaFree(dy));
        size_t bad = 0;
        for (size_t i = 0; i < cells; ++i) bad += std::memcmp(&h[i * es], &want[i * es], es) != 0;
        if (bad) ++failures;
        std::printf("  %-56s %zu of %zu values differ  %s\n", what, bad, cells, bad ? "FAIL" : "PASS");
    };
    R8 w = mats[0].r8();
    w.top = im[0].dtop;
    for (GemmEpi e : epis)
        check(e, y, n, [&](void* o) {
            if (group) gemm_r8_grouped_i8(dgr, n, k, dt, nt, d, dg, o, n, e, nullptr);
            else gemm_r8_i8(w, d, total, o, n, e, nullptr);
        }, epi_name(e), 0, n);
    if (nsplit) {
        __half* o1;
        float* o2;
        CK(cudaMalloc(&o1, static_cast<size_t>(yrows) * n * 2));
        CK(cudaMalloc(&o2, static_cast<size_t>(yrows) * n * 4));
        check(GemmEpi::store_f16, y, n, [&](void* o) {
            gemm_r8_i8_split(w, d, total, static_cast<__half*>(o), nsplit, nsplit, o2, n - nsplit, nullptr); }, "split, first part", 0, nsplit);
        check(GemmEpi::store_f32, y, n, [&](void* o) {
            gemm_r8_i8_split(w, d, total, o1, nsplit, nsplit, static_cast<float*>(o), n - nsplit, nullptr); }, "split, second part", nsplit, n);
        CK(cudaFree(o1));
        CK(cudaFree(o2));
    }
    if (fused) {
        std::vector<float> r2(y.size());
        for (size_t i = 0; i < y.size(); ++i) {
            const float v = std::max(y[i], 0.0f);
            r2[i] = f16_rn(std::min(v * v, 65504.0f));
        }
        const I8Act b = i8_act(r2.data(), n, total, n, 255.0f);
        I8Dev o(yrows, n, true);
        if (group) gemm_r8_grouped_i8_q(dgr, n, k, dt, nt, d, dg, total, o, nullptr);
        else gemm_r8_i8_q(w, d, total, o, nullptr);
        CK(cudaGetLastError());
        i8_same("relu2 as rows", o, b, n);
        const std::vector<float> z = product(ib, b, k, n, false);
        R8 wb = back[0].r8();
        wb.top = ib[0].dtop;
        for (GemmEpi e : {GemmEpi::store_f16, GemmEpi::add_f32})
            check(e, z, k, [&](void* out) {
                if (group) gemm_r8_grouped_i8(dgb, k, n, dt, nt, o, nullptr, out, k, e, nullptr);
                else gemm_r8_i8(wb, o, total, out, k, e, nullptr);
            }, e == GemmEpi::add_f32 ? "the next product, unsigned, add_f32" : "the next product, unsigned, store_f16", 0, k);
        if (group && k % 128 == 0) {   // the same outputs as codes with a step per 16
            const size_t nc = static_cast<size_t>(yrows) * k, ns = nc / 16;
            std::vector<int8_t> q(nc), qw(nc, int8_t(0x5a));
            std::vector<uint16_t> t(ns), tw(ns, 0x5a5a);
            for (size_t i = 0; i < static_cast<size_t>(total) * k / 16; ++i) {
                float m = 0.0f;
                for (int c = 0; c < 16; ++c) m = std::max(m, std::fabs(z[16 * i + c]));
                const __half st = __float2half_ru(std::min(m / 127.0f, 65504.0f));
                std::memcpy(&tw[i], &st, 2);
                const float up = __half2float(st) > 0.0f ? 1.0f / __half2float(st) : 0.0f;
                for (int c = 0; c < 16; ++c) qw[16 * i + c] = static_cast<int8_t>(std::nearbyint(static_cast<double>(z[16 * i + c]) * up));
            }
            int8_t* dq;
            __half* ds;
            CK(cudaMalloc(&dq, nc));
            CK(cudaMalloc(&ds, ns * 2));
            CK(cudaMemset(dq, 0x5a, nc));
            CK(cudaMemset(ds, 0x5a, ns * 2));
            gemm_r8_grouped_i8_out(dgb, k, n, dt, nt, o, dq, ds, nullptr);
            CK(cudaGetLastError());
            CK(cudaMemcpy(q.data(), dq, nc, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(t.data(), ds, ns * 2, cudaMemcpyDeviceToHost));
            size_t bad = 0;
            for (size_t i = 0; i < nc; ++i) bad += q[i] != qw[i];
            for (size_t i = 0; i < ns; ++i) bad += t[i] != tw[i];
            if (bad) ++failures;
            std::printf("  %-56s %zu of %zu values differ  %s\n", "the next product, outputs as codes", bad, nc + ns, bad ? "FAIL" : "PASS");
            combine_case(rng, dq, ds, q, t, total);
            CK(cudaFree(dq));
            CK(cudaFree(ds));
        }
        o.release();
    }
    d.release();
    for (void* v : {static_cast<void*>(dgr), static_cast<void*>(dgb), static_cast<void*>(dt), static_cast<void*>(dg), static_cast<void*>(x.d)})
        CK(cudaFree(v));
    for (Mat& m : mats) free_mat(m);
    for (Mat& m : back) free_mat(m);
    for (I8Mat& m : im) CK(cudaFree(m.dtop));
    for (I8Mat& m : ib) CK(cudaFree(m.dtop));
}
#endif

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    for (const GemmAcc acc : {GemmAcc::f32, GemmAcc::f16}) {
    g_acc = acc;
    std::printf("%s sums\n", acc == GemmAcc::f32 ? "f32" : "f16");
    Rng rng{0x9e3779b97f4a7c15ull};
    const auto all = {GemmEpi::store_f32, GemmEpi::store_f16, GemmEpi::add_f32, GemmEpi::relu2_f16};
    // Partial column tile (192 = 128 + 64), K of 5 stages, single and odd row counts, every epilogue.
    dense_case(rng, 192, 320, 1, 0, 0, all);
    dense_case(rng, 192, 320, 77, 0, 0, all);
    // One stage of K only (fewer stages than the pipeline holds), rows one past a tile.
    dense_case(rng, 256, 64, 129, 0, 0, {GemmEpi::store_f32, GemmEpi::add_f32});
    // Strided X and Y.
    dense_case(rng, 320, 448, 200, 24, 6, {GemmEpi::store_f32, GemmEpi::relu2_f16});
    // Real shapes: Mamba out_proj 2688x4096, the shared expert's up 3712x2688 and in_proj's odd width 10304.
    dense_case(rng, 2688, 4096, 67, 0, 0, {GemmEpi::add_f32});
    dense_case(rng, 2688, 4096, 66, 0, 0, {GemmEpi::add_f32}, true);
    dense_case(rng, 3712, 2688, 131, 0, 0, {GemmEpi::relu2_f16});
    dense_case(rng, 10304, 2688, 33, 0, 0, {GemmEpi::store_f32});
    // Grids of >= 144 tiles of 128 x 128 (gemm_r8's large-tile configuration; the cases above use 64-row tiles):
    // a partial last row tile, and in_proj's width with its half column tile.
    dense_case(rng, 2688, 256, 900, 0, 0, {GemmEpi::store_f32, GemmEpi::relu2_f16});
    dense_case(rng, 10304, 128, 300, 8, 2, {GemmEpi::add_f32, GemmEpi::store_f16});
    // Grouped: empty groups, 1 row, around the tile height (128), a group of several tiles; with and without gather.
    grouped_case(rng, 320, 256, {0, 1, 63, 127, 128, 129, 0, 7, 257, 2}, true, 0, all);
    grouped_case(rng, 192, 128, {5, 0, 128, 300}, false, 3, {GemmEpi::store_f32, GemmEpi::add_f32});
    // Real expert shapes: up 1856x2688 (relu2_f16), down 2688x1856 (store_f32), 6 experts.
    grouped_case(rng, 1856, 2688, {40, 0, 3, 97, 64, 12}, true, 2, {GemmEpi::relu2_f16});
    grouped_case(rng, 2688, 1856, {40, 0, 3, 97, 64, 12}, false, 0, {GemmEpi::store_f32});
    }
    std::printf("fp8 form\n");
    Rng rng{0x2545f4914f6cdd1dull};
    // A partial last stage (k = 320, 1856: 64 mod 128) and column tile (192), one row, odd rows, several row tiles.
    f8_dense_case(rng, 192, 320, 1, {GemmEpi::store_f32, GemmEpi::add_f32, GemmEpi::store_f16});
    f8_dense_case(rng, 192, 320, 77, {GemmEpi::store_f32, GemmEpi::store_f16});
    // The engine's shapes: in_proj 10304x2688, Mamba out_proj 2688x4096, shared down 2688x3712, expert down's k.
    f8_dense_case(rng, 10304, 2688, 33, {GemmEpi::store_f32});
    f8_dense_case(rng, 2688, 4096, 300, {GemmEpi::add_f32});
    f8_dense_case(rng, 2688, 3712, 130, {GemmEpi::add_f32});
    f8_dense_case(rng, 2688, 1856, 129, {GemmEpi::store_f32});
    // The shared expert's up 3712x2688 with the fused output (the prompt path runs it over whole chunks).
    f8_dense_case(rng, 3712, 2688, 333, {GemmEpi::relu2_f16}, true);
    // Grouped: empty groups and padded tiles, 1 row, around the tile height (128), several tiles; then the experts'
    // up 1856x2688 (fused output: the last column tile holds 64 outputs) and down 2688x1856.
    f8_grouped_case(rng, 192, 320, {0, 1, 63, 127, 128, 129, 0, 7, 257, 2}, 2, {GemmEpi::store_f32}, true);
    f8_grouped_case(rng, 1856, 2688, {40, 0, 3, 97, 130, 12, 300}, 1, {GemmEpi::relu2_f16}, true);
    f8_grouped_case(rng, 2688, 1856, {40, 0, 3, 97, 130, 12}, 0, {GemmEpi::store_f32}, false);
#ifdef CASCADE3_N1X
    std::printf("4-bit form\n");
    // One stage of K, partial tiles both ways, one row, odd rows; then the engine's shapes, in_proj with its split.
    n4_case(rng, 192, 640, 1, {}, 0, {GemmEpi::store_f32, GemmEpi::add_f32, GemmEpi::store_f16}, true);
    n4_case(rng, 320, 384, 77, {}, 0, {GemmEpi::store_f32, GemmEpi::store_f16}, true);
    n4_case(rng, 10304, 2688, 37, {}, 0, {GemmEpi::store_f16}, false, 10240);
    n4_case(rng, 2688, 4096, 300, {}, 0, {GemmEpi::add_f32}, false);
    n4_case(rng, 3712, 2688, 333, {}, 0, {}, true);
    // Grouped: empty groups and padded tiles, around the tile height, several tiles; the experts' up and down.
    n4_case(rng, 192, 512, 0, {0, 1, 63, 127, 128, 129, 0, 7, 257, 2}, 2, {GemmEpi::store_f16}, true);
    n4_case(rng, 1856, 2688, 0, {40, 0, 3, 97, 130, 12, 300}, 1, {}, true);
    n4_case(rng, 2688, 1856, 0, {40, 0, 3, 97, 130, 12}, 0, {GemmEpi::store_f16}, true);
    combine_norm_case(rng, 1);
    combine_norm_case(rng, 333);
#endif
#ifndef CASCADE3_N1X
    std::printf("whole-number form\n");
    const auto every = {GemmEpi::store_f32, GemmEpi::store_f16, GemmEpi::add_f32, GemmEpi::relu2_f16};
    // One stage of inputs and part of one, one row, odd rows; then the engine's shapes, in_proj with its split; then groups:
    // empty ones, padded tiles, around the tile height, several tiles; the experts' pair.
    i8_case(rng, 192, 320, 1, {}, 0, every, true);
    i8_case(rng, 320, 64, 77, {}, 0, every, true);
    i8_case(rng, 10304, 2688, 37, {}, 0, {GemmEpi::store_f32}, false, 10240);
    i8_case(rng, 2688, 4096, 200, {}, 0, {GemmEpi::add_f32}, false);
    i8_case(rng, 3712, 2688, 133, {}, 0, {}, true);
    i8_case(rng, 192, 320, 0, {0, 1, 63, 127, 128, 129, 0, 7, 257, 2}, 2, every, true);
    i8_case(rng, 1856, 2688, 0, {40, 0, 3, 97, 130, 12}, 1, {}, true);
#endif
    std::printf("%s (%d failed)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
