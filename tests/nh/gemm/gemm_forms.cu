// gemm_forms.cu - cascade3_nh_gemm_forms: forms of the N1X's prompt product side by side in one process (n4.cuh's tiles against
// the FP8 form), interleaved, with the tensor pipe's peak measured in between as the yardstick: the clock moves with
// whatever else the machine does, the share of the peak does not.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "nh/gemm/gemm.h"
#include "nh/gemm/gemm_n4.h"
#include "nh/gemm/n4.cuh"
#include "nh/nh.h"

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

__global__ void __launch_bounds__(256) peak_kernel(int iters, uint32_t z, float* out) {
    float acc[8][4] = {};
    const uint32_t a0 = z * threadIdx.x, a1 = a0 + z, a2 = a1 + z, a3 = a2 + z, b0 = a0 ^ z, b1 = a1 ^ z;
    const uint32_t a[4] = {a0, a1, a2, a3};
    for (int i = 0; i < iters; ++i)
#pragma unroll
        for (int c = 0; c < 8; ++c) n4::mma<0>(acc[c], a, b0, b1, z, z);
    float s = 0;
#pragma unroll
    for (int c = 0; c < 8; ++c) s += acc[c][0] + acc[c][1] + acc[c][2] + acc[c][3];
    if (s != 0.0f) out[threadIdx.x] = s;
}

__global__ void fill_bytes(uint8_t* p, size_t n, uint32_t seed, uint32_t mask, uint32_t add) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        h ^= h >> 15, h *= 2246822519u, h ^= h >> 13;
        p[i] = static_cast<uint8_t>((h & mask) + add);
    }
}
__global__ void fill_half(__half* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        uint32_t h = static_cast<uint32_t>(i) * 2654435761u ^ seed;
        h ^= h >> 15, h *= 2246822519u, h ^= h >> 13;
        const float u = static_cast<float>(static_cast<int>(h & 255) - 128) / 64.0f;
        p[i] = __float2half(u * u * u * 0.3f);
    }
}
R8 random_r8(int n, int k, uint32_t seed) {
    uint8_t *nib, *scl;
    CK(cudaMalloc(&nib, r8_nib_bytes(n, k)));
    CK(cudaMalloc(&scl, r8_scl_bytes(n, k)));
    fill_bytes<<<256, 256>>>(nib, r8_nib_bytes(n, k), seed, 0xff, 0);
    fill_bytes<<<256, 256>>>(scl, r8_scl_bytes(n, k), seed + 1, 0x0f, 0x30);
    CK(cudaGetLastError());
    return R8{nib, scl, 1e-3f, n, k};
}

struct Form {
    std::string name;
    std::function<void()> run;
    std::vector<double> ms;
};

double once_ms(const std::function<void()>& fn, int reps) {
    static cudaEvent_t a, b;
    if (!a) {
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
    }
    CK(cudaEventRecord(a));
    for (int i = 0; i < reps; ++i) fn();
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float t;
    CK(cudaEventElapsedTime(&t, a, b));
    return t / reps;
}

double rms_diff(const float* a, const float* b, size_t n) {
    double e = 0, r = 0;
    for (size_t i = 0; i < n; ++i) e += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]), r += static_cast<double>(b[i]) * b[i];
    return std::sqrt(e / r);
}

// The routed experts' two products on a batch of a prompt chunk as they run there: `batch` pairs of `chunk` tokens and
// 128 experts. Even or uneven experts, their rows scattered over the chunk's X (as tokens choose them) or in a row.
void experts(int rounds) {
    constexpr int kE = 128, kChunk = 16384, kBatch = 49152, kUp = kInter, kHid = kHidden;
    std::vector<R8> up, down;
    for (int e = 0; e < kE; ++e) up.push_back(random_r8(kUp, kHid, 100 + e)), down.push_back(random_r8(kHid, kUp, 300 + e));
    __half* x;
    uint8_t *q, *qs, *h, *hs, *o, *os;
    int *gather, *dtiles;
    GemmGroup* dg;
    float* dummy;
    CK(cudaMalloc(&x, static_cast<size_t>(kChunk) * kHid * 2));
    CK(cudaMalloc(&q, static_cast<size_t>(kChunk) * kHid));
    CK(cudaMalloc(&qs, static_cast<size_t>(kChunk) * n4_scales(kHid)));
    CK(cudaMalloc(&h, static_cast<size_t>(kBatch) * kUp));
    CK(cudaMalloc(&hs, static_cast<size_t>(kBatch) * n4_scales(kUp)));
    CK(cudaMalloc(&o, static_cast<size_t>(kBatch) * kHid));
    CK(cudaMalloc(&os, static_cast<size_t>(kBatch) * n4_scales(kHid)));
    CK(cudaMalloc(&gather, kBatch * 4));
    CK(cudaMalloc(&dtiles, 1 << 20));
    CK(cudaMalloc(&dg, 2 * kE * sizeof(GemmGroup)));
    CK(cudaMalloc(&dummy, 4096));
    N4Maps* dm;
    std::vector<N4Maps> maps(2 * kE);
    CK(cudaMalloc(&dm, maps.size() * sizeof(N4Maps)));
    for (int e = 0; e < kE; ++e) n4_maps(up[e].nib, up[e].scl, kUp, kHid, &maps[e]), n4_maps(down[e].nib, down[e].scl, kHid, kUp, &maps[kE + e]);
    CK(cudaMemcpy(dm, maps.data(), maps.size() * sizeof(N4Maps), cudaMemcpyHostToDevice));
    fill_half<<<1024, 256>>>(x, static_cast<size_t>(kChunk) * kHid, 7);
    n4_quant_rows(x, kHid, kChunk, kHid, q, qs, nullptr);
    struct Case { const char* what; int experts; bool uneven, scattered; };
    for (const Case c : {Case{"one matrix, rows in a row", 1, false, false}, Case{"one matrix, scattered", 1, false, true},
                         Case{"128 even, rows in a row", kE, false, false}, Case{"128 even, scattered", kE, false, true},
                         Case{"128 uneven, scattered", kE, true, true}}) {
        std::vector<int> n(c.experts, kBatch / c.experts);
        if (c.uneven) {   // expert e gets a share of 1 / (e + 6)
            double sum = 0;
            int left = kBatch;
            for (int e = 0; e < c.experts; ++e) sum += 1.0 / (e + 6);
            for (int e = 0; e < c.experts; ++e) n[e] = static_cast<int>(kBatch / sum / (e + 6)), left -= n[e];
            n[0] += left;
        }
        std::vector<int> g(kBatch), tiles;
        std::vector<GemmGroup> gr(2 * kE);
        uint32_t z = 5;
        for (int e = 0, r = 0; e < c.experts; ++e) {
            gr[e] = {up[e].nib, up[e].scl, up[e].gscale, r, n[e], reinterpret_cast<const uint8_t*>(dm + e)};
            gr[kE + e] = {down[e].nib, down[e].scl, down[e].gscale, r, n[e], reinterpret_cast<const uint8_t*>(dm + kE + e)};
            for (int i = 0; i < n[e]; ++i) {   // ascending, as assign_rows leaves them
                z = z * 1664525u + 1013904223u;
                g[r + i] = c.scattered ? static_cast<int>((static_cast<uint64_t>(i) * kChunk + (z >> 18)) / n[e]) % kChunk : (r + i) % kChunk;
            }
            r += n[e];
        }
        const int nt = gemm_grouped_tiles(gr.data(), c.experts, tiles, kGemmTileRowsF8);
        n4_order_tiles(tiles);
        CK(cudaMemcpy(gather, g.data(), kBatch * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dtiles, tiles.data(), tiles.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dg, gr.data(), gr.size() * sizeof(GemmGroup), cudaMemcpyHostToDevice));
        auto a = [&] { gemm_r8_grouped_n4_q(dg, kUp, kHid, dtiles, nt, q, qs, gather, kBatch, h, hs, nullptr); };
        auto b = [&] { gemm_r8_grouped_n4_out(dg + kE, kHid, kUp, dtiles, nt, h, hs, kBatch, o, os, nullptr); };
        once_ms(a, 8), once_ms(b, 8);
        std::vector<double> ma, mb, pk;
        for (int r = 0; r < rounds; ++r) {
            ma.push_back(once_ms(a, 12)), mb.push_back(once_ms(b, 12));
            const double tp = once_ms([&] { peak_kernel<<<96, 256>>>(1500, 0, dummy); }, 1);
            pk.push_back(2.0 * 96 * 8 * 1500 * 8 * (16 * 8 * 64) / (tp * 1e-3) / 1e12 / 2);
        }
        CK(cudaGetLastError());
        for (auto* v : {&ma, &mb, &pk}) std::sort(v->begin(), v->end());
        const double fl = 2.0 * kBatch * kUp * kHid / 1e9, peak = pk[pk.size() / 2];
        const double ta = ma[ma.size() / 2], tb = mb[mb.size() / 2];
        std::printf("experts, %-26s %4d tiles: up %6.3f ms (%4.1f %% of peak), down %6.3f ms (%4.1f %%)\n", c.what, nt, ta,
                    100 * fl / ta / peak, tb, 100 * fl / tb / peak);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 4096;
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 7;
    const char* const only = argc > 3 ? argv[3] : "";
    if (!std::strcmp(only, "experts")) return experts(rounds), 0;
    const int kMaxK = 4096;
    __half* x;
    uint8_t *q8, *q, *qs;
    float* sx8;
    void* y;
    uint8_t* ys;
    CK(cudaMalloc(&x, static_cast<size_t>(rows) * kMaxK * 2));
    CK(cudaMalloc(&q8, static_cast<size_t>(rows) * kMaxK));
    CK(cudaMalloc(&sx8, static_cast<size_t>(rows) * 32 * 4));
    CK(cudaMalloc(&q, static_cast<size_t>(rows) * kMaxK));
    CK(cudaMalloc(&qs, static_cast<size_t>(rows) * n4_scales(kMaxK)));
    CK(cudaMalloc(&y, static_cast<size_t>(rows) * 10304 * 4));
    CK(cudaMalloc(&ys, static_cast<size_t>(rows) * 1288));
    fill_half<<<1024, 256>>>(x, static_cast<size_t>(rows) * kMaxK, 7);
    float* dummy;
    CK(cudaMalloc(&dummy, 4096));

    struct Shape { const char* what; int n, k; GemmEpi epi; bool q; };
    const Shape shapes[] = {{"in_proj", 10304, 2688, GemmEpi::store_f16, false},
                            {"out_proj", 2688, 4096, GemmEpi::add_f32, false},
                            {"shared up", 3712, 2688, GemmEpi::relu2_f16, true}};
    for (const Shape& sh : shapes) {
        if (!std::strstr(sh.what, only)) continue;
        R8 w = random_r8(sh.n, sh.k, 11);
        gemm_quant_x8(x, sh.k, rows, sh.k, q8, sx8, nullptr);
        n4_quant_rows(x, sh.k, rows, sh.k, q, qs, nullptr);
        CK(cudaDeviceSynchronize());
        {   // the values: against the f32-sum product of the f16 rows
            const int nr = std::min(rows, 300);
            float *e, *o;
            CK(cudaMalloc(&e, static_cast<size_t>(nr) * sh.n * 4));
            CK(cudaMalloc(&o, static_cast<size_t>(nr) * sh.n * 4));
            std::vector<float> he(static_cast<size_t>(nr) * sh.n), ho(he.size());
            gemm_r8(w, x, sh.k, nr, e, sh.n, GemmEpi::store_f32, nullptr, GemmAcc::f32);
            CK(cudaMemcpy(he.data(), e, he.size() * 4, cudaMemcpyDeviceToHost));
            gemm_r8_f8(w, q8, sx8, nr, o, sh.n, GemmEpi::store_f32, nullptr);
            CK(cudaMemcpy(ho.data(), o, ho.size() * 4, cudaMemcpyDeviceToHost));
            const double d8 = rms_diff(ho.data(), he.data(), he.size());
            gemm_r8_n4(w, q, qs, nr, o, sh.n, GemmEpi::store_f32, nullptr);
            CK(cudaMemcpy(ho.data(), o, ho.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaGetLastError());
            const double d2 = rms_diff(ho.data(), he.data(), he.size());
            gemm_r8_n4(w, q, qs, nr, o, sh.n, GemmEpi::store_f32, nullptr, 1);
            CK(cudaMemcpy(ho.data(), o, ho.size() * 4, cudaMemcpyDeviceToHost));
            std::printf("%s: RMS error FP8 %.2e, N4 %.2e, one term %.2e\n", sh.what, d8, d2, rms_diff(ho.data(), he.data(), he.size()));
            CK(cudaFree(e));
            CK(cudaFree(o));
        }
        std::vector<Form> fs;
        if (sh.q) {
            fs.push_back({"FP8 form", [&] { gemm_r8_f8_q(w, q8, sx8, rows, static_cast<uint8_t*>(y), reinterpret_cast<float*>(ys), nullptr); }, {}});
            fs.push_back({"N4 form", [&] { gemm_r8_n4_q(w, q, qs, rows, static_cast<uint8_t*>(y), ys, nullptr); }, {}});
            fs.push_back({"N4 one term", [&] { gemm_r8_n4_q(w, q, qs, rows, static_cast<uint8_t*>(y), ys, nullptr, 1); }, {}});
        } else {
            fs.push_back({"FP8 form", [&] { gemm_r8_f8(w, q8, sx8, rows, y, sh.n, sh.epi, nullptr); }, {}});
            fs.push_back({"N4 form", [&] { gemm_r8_n4(w, q, qs, rows, y, sh.n, sh.epi, nullptr); }, {}});
            fs.push_back({"N4 one term", [&] { gemm_r8_n4(w, q, qs, rows, y, sh.n, sh.epi, nullptr, 1); }, {}});
        }
        // blocks of kBlockMs a form, the order turned round every time: under load the chip holds its power by its
        // clock, so a form that moves fewer bytes shows its worth only over a while
        constexpr double kBlockMs = 160;
        std::vector<double> pk;
        for (Form& f : fs) once_ms(f.run, std::max(1, static_cast<int>(kBlockMs / 2 / once_ms(f.run, 2))));   // warm
        for (int r = 0; r < rounds; ++r)
            for (size_t i = 0; i < fs.size(); ++i) {
                Form& f = fs[r & 1 ? fs.size() - 1 - i : i];
                const double one = once_ms(f.run, 1);
                f.ms.push_back(once_ms(f.run, std::max(1, static_cast<int>(kBlockMs / one))));
                const double tp = once_ms([&] { peak_kernel<<<96, 256>>>(1500, 0, dummy); }, 1);
                pk.push_back(2.0 * 96 * 8 * 1500 * 8 * (16 * 8 * 64) / (tp * 1e-3) / 1e12 / 2);
            }
        CK(cudaGetLastError());
        std::sort(pk.begin(), pk.end());
        const double peak = pk[pk.size() / 2];
        std::printf("%s %dx%d, %d rows; the pipe's peak for this form %.0f TFLOPS (%.0f..%.0f)\n", sh.what, sh.n, sh.k, rows, peak, pk.front(), pk.back());
        for (Form& f : fs) {
            std::sort(f.ms.begin(), f.ms.end());
            const double fl = 2.0 * sh.n * sh.k * rows, med = f.ms[f.ms.size() / 2];
            std::printf("  %-26s median %7.3f ms %6.1f TFLOPS (%4.1f %% of peak), %7.3f..%7.3f ms\n", f.name.c_str(), med,
                        fl / med / 1e9, 100 * fl / med / 1e9 / peak, f.ms.front(), f.ms.back());
        }
        CK(cudaFree(const_cast<uint8_t*>(w.nib)));
        CK(cudaFree(const_cast<uint8_t*>(w.scl)));
    }
    return 0;
}
