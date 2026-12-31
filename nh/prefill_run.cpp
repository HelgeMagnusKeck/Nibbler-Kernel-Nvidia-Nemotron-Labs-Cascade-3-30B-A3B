// prefill_run.cpp - the prompt path's schedule (prefill_run.h). A chunk holds up to max_rows rows: the MoE layers run
// over all of them, so each streamed expert crosses PCIe once per chunk, while Mamba, attention, the norms, the router
// and the shared expert run in sub-chunks of sub_rows (1024), so only the residual (fp32), its normalised fp16 form and
// the router's per-row results are kept for the whole chunk (chunks of 1024 / 2048 / 4096 rows read an 8K prompt at
// 1,030 / 1,769 / 2,729 tok/s, each chunk costing about one pass over the cold experts).
// Per MoE layer the host reads the 128 expert counts once (the GPU runs the shared expert meanwhile), then cuts the
// experts, in index order, into batches of at most max_batch_rows compact rows (an expert's rows split where they do
// not fit) and slots/2 streamed experts, so the copy stream fills the other half of the ring while a batch computes.
// Streamed experts are copied in one fixed order
// for the whole chunk; a slot is reused only after the batch that read it recorded its event.
// On the N1X every expert is in GPU memory: a chunk has 16384 rows, a sub-chunk 8192, a layer's experts are one or two
// batches, and where a sub-chunk is the whole chunk the last combine also normalises x for the next layer.
#include "nh/prefill_run.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <string>
#include <thread>
#include <vector>

#include "engine/log.h"
#include "nh/cpu_moe.h"
#include "nh/dflash/dflash.h"
#include "nh/fattn/fattn.h"
#include "nh/gemm/gemm.h"
#include "nh/machine.h"
#include "nh/prefill.h"
#ifdef CASCADE3_N1X
#include "nh/gemm/gemm_n4.h"
#else
#include "nh/gemm/gemm_i8.h"
#endif

namespace fp4::nh {

namespace {

Result<void> ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) return fail("{}: {}", what, cudaGetErrorString(e));
    return {};
}
#define CK(x) FP4_TRY(ck((x), #x))

constexpr uint64_t al(uint64_t b) { return (b + 255) & ~uint64_t(255); }
constexpr size_t kPinnedArena = 8u << 20;
constexpr int kMaxTileInts = 1 << 16;

// CASCADE3_PREFILL_PROF=1: stream time per phase, from events recorded between the phases (report()).
enum Phase { ph_embed, ph_norm, ph_in, ph_conv, ph_scan, ph_gn, ph_out, ph_qkv, ph_attn, ph_o, ph_router, ph_quant,
             ph_topk, ph_shared, ph_hostwait, ph_assign, ph_up, ph_down, ph_combine, ph_cpuwait, ph_cpuadd, ph_count };
constexpr const char* kPhaseName[ph_count] = {"embed", "norm", "in_proj", "conv", "scan", "gated_norm", "out_proj",
                                               "qkv", "attention", "o_proj", "norm+router", "rows to cores", "topk",
                                               "shared", "counts wait", "assign", "experts up", "experts down",
                                               "combine", "cores wait", "cores add"};
constexpr int kMaxEvents = 1 << 15;

// Attention in its 8-bit form (Sizes::attn4), on both machines.
struct AttnForm {
    bool drift = std::getenv("CASCADE3_NO_ATTN_DRIFT") == nullptr;   // false: a barrier a tile, to compare
    // Positions p0 .. p1 - 1 of V brought into its form, in `v`, and the attention of n rows from p0 on
    void x_attn_v(const uint8_t* v8, const uint16_t* vs, int max_ctx, int p0, int p1, uint8_t* v, cudaStream_t s) {
        v4_decode_rows(v8, vs, p0, p1, v, reinterpret_cast<float*>(v + v4_bytes(max_ctx)), s);
    }
    void x_attn(const __half* qkv, const uint8_t* k8, const uint16_t* ks, const uint8_t* v, int max_ctx, int p0, int n, __half* out,
                void* scratch, cudaStream_t s) {
        attn_prefill_e4(qkv, kQKV, k8, ks, v, reinterpret_cast<const float*>(v + v4_bytes(max_ctx)), p0, n, out, kQDim, scratch, s, drift);
    }
};

// The form of a product's X where Sizes::f8 is on: codes [rows][k] and, per row, x_scales(k) bytes of scales. On the N1X two
// 4-bit terms with a scale per 16 (gemm_n4.h), or one where the caller says so (Sizes::moe4). On the laptop e4m3 with a
// scale per 128 inputs (gemm.h), or 8-bit whole numbers with a step per 64 (gemm_i8.h, Sizes::i8).
#ifdef CASCADE3_N1X
constexpr bool kN4 = true;
constexpr bool kAttnF16 = true;   // attention on decoded K and V: the FP16 products cost no more than int8's here (fattn.cu)
struct XForm : AttnForm {
    static constexpr uint64_t x_scales(int k) { return static_cast<uint64_t>(n4_scales(k)); }
    void x_quant(const __half* in, int ldx, int r, int k, uint8_t* q, uint8_t* sx, cudaStream_t s) { n4_quant_rows(in, ldx, r, k, q, sx, s); }
    void x_norm(const float* x, const float* w, int r, uint8_t* q, uint8_t* sx, cudaStream_t s) { rmsnorm_rows_n4(x, w, r, q, sx, s); }
    void x_norm_router(const float* x, const float* w, const uint16_t* router, int r, uint8_t* q, uint8_t* sx, float*, float* logits,
                       cudaStream_t s, int terms) {
        rmsnorm_router_rows_n4(x, w, router, r, q, sx, logits, s, terms);
    }
    void x_conv_scan(const MambaW& w, const __half* z, const float* dt, int r, float* conv, __half* xbc, float* ssm, cudaStream_t s) {
        mamba_conv_ssd_rows(w, z, dt, kMHeads, r, conv, xbc, ssm, s);
    }
    // (no cores on the N1X, and its norms and router run over the whole chunk: only parts computed exactly come here)
    void x_norm_values(const float* x, const float* w, int r, float* y32, __half* y16, uint8_t* q, uint8_t* sx, cudaStream_t s) {
        rmsnorm_rows_q8(x, w, r, y32, y16, q, reinterpret_cast<float*>(sx), s);
    }
    template <class T, class Y>
    void x_gated(const MambaW& w, const T* z, const Y* xbc, int r, uint8_t* q, uint8_t* sx, cudaStream_t s) {
        if constexpr (sizeof(T) + sizeof(Y) == 4) gated_norm_rows_n4(w, z, xbc, r, q, sx, s);   // fp32 rows: forms that are off here
    }
    void x_product(const R8& w, const uint8_t* q, const uint8_t* sx, int r, void* y, int ldy, GemmEpi epi, cudaStream_t s,
                   int terms = 2, bool = false) {
        gemm_r8_n4(w, q, sx, r, y, ldy, epi, s, terms);
    }
    void x_product_q(const R8& w, const uint8_t* q, const uint8_t* sx, int r, uint8_t* q_out, uint8_t* sx_out, cudaStream_t s,
                     int terms) {
        gemm_r8_n4_q(w, q, sx, r, q_out, sx_out, s, terms);
    }
    void x_split(const R8& w, const uint8_t* q, const uint8_t* sx, int r, __half* y, int ldy, int nsplit, float* y2, int ldy2, cudaStream_t s) {
        gemm_r8_n4_split(w, q, sx, r, y, ldy, nsplit, y2, ldy2, s);
    }
    // The experts' outputs on their way to combine: out_row() and out_scales() bytes a row, in the N4 form too
    static constexpr uint64_t out_row() { return kHidden; }
    static constexpr uint64_t out_scales() { return static_cast<uint64_t>(n4_scales(kHidden)); }
    void x_grouped_out(const GemmGroup* g, int n, int k, const int* tiles, int nt, const uint8_t* q, const uint8_t* sx, int rows,
                       uint8_t* y, uint8_t* ys, cudaStream_t s, int terms) {
        gemm_r8_grouped_n4_out(g, n, k, tiles, nt, q, sx, rows, y, ys, s, terms);
    }
    void x_order(std::vector<int>& tiles) { n4_order_tiles(tiles); }
    // The experts' N4Maps in a table on the GPU, [MoE layer * 128 + expert][up's, down's]: an expert's are made when its
    // weights are seen at a new place, and go up with the next batch.
    N4Maps* maps = nullptr;
    std::vector<N4Maps> maps_h;
    std::vector<const uint8_t*> maps_of;   // the place each pair was made for
    int maps_lo = 0, maps_hi = 0;          // the experts whose maps wait for their copy
    static constexpr uint64_t kMapsBytes = 2ull * kMoeLayers * kExperts * sizeof(N4Maps);
    static constexpr uint64_t kTopDown = sizeof(N4Maps);   // GemmGroup::top: from an expert's up product to its down
    const uint8_t* x_top(int li, const R8Dev& up, const R8Dev& down) {
        if (maps_h.empty()) maps_h.resize(kMapsBytes / sizeof(N4Maps)), maps_of.resize(kMoeLayers * kExperts);
        if (maps_of[li] != up.nib) {   // an expert's matrices move together
            maps_of[li] = up.nib;
            n4_maps(up.nib, up.scl, kInter, kHidden, &maps_h[2 * li]);
            n4_maps(down.nib, down.scl, kHidden, kInter, &maps_h[2 * li + 1]);
            if (maps_lo == maps_hi) maps_lo = li, maps_hi = li + 1;
            else maps_lo = std::min(maps_lo, li), maps_hi = std::max(maps_hi, li + 1);
        }
        return reinterpret_cast<const uint8_t*>(maps + 2 * li);
    }
    struct MapCopy {
        const void* from;
        void* to;
        size_t bytes;
    };
    void x_maps_at(uint8_t* gpu) { maps = reinterpret_cast<N4Maps*>(gpu); }
    MapCopy x_maps_copy() {
        const MapCopy m{maps_h.data() + 2 * maps_lo, maps + 2 * maps_lo, 2 * sizeof(N4Maps) * (maps_hi - maps_lo)};
        maps_lo = maps_hi = 0;
        return m;
    }
    void x_combine(float* x, const int* inv, const float* wts, int m, const uint8_t* out, const uint8_t* outs, int c0, int c1, cudaStream_t s) {
        combine_rows_n4(x, inv, wts, m, out, outs, c0, c1, s);
    }
    // The shared expert's output on its way to the last combine of the layer, which also does the next layer's norm
    void x_product_out(const R8& w, const uint8_t* q, const uint8_t* sx, int r, uint8_t* y, uint8_t* ys, cudaStream_t s, int terms) {
        gemm_r8_n4_out(w, q, sx, r, y, ys, s, terms);
    }
    void x_combine_norm(float* x, const int* inv, const float* wts, int m, const uint8_t* out, const uint8_t* outs, int c0, int c1,
                        const uint8_t* y, const uint8_t* ys, const float* w, uint8_t* q, uint8_t* sx, cudaStream_t s) {
        combine_norm_rows_n4(CombineNorm{x, inv, wts, out, outs, c0, c1, y, ys, w, q, sx}, m, s);
    }
    void x_grouped_q(const GemmGroup* g, int n, int k, const int* tiles, int nt, const uint8_t* q, const uint8_t* sx, const int* gather,
                     int rows, uint8_t* q_out, uint8_t* sx_out, cudaStream_t s, int terms) {
        gemm_r8_grouped_n4_q(g, n, k, tiles, nt, q, sx, gather, rows, q_out, sx_out, s, terms);
    }
};
#else
constexpr bool kN4 = false;
constexpr bool kAttnF16 = false;
struct XForm : AttnForm {
    bool i8 = false;
    static float* fl(uint8_t* p) { return reinterpret_cast<float*>(p); }
    static const float* fl(const uint8_t* p) { return reinterpret_cast<const float*>(p); }
    // rows in whole numbers: their steps are where the scales are; relu: relu2 made them, no input is negative
    static I8Rows rows(const uint8_t* q, const uint8_t* sx, bool relu = false) {
        return {const_cast<uint8_t*>(q), reinterpret_cast<int*>(const_cast<uint8_t*>(sx)), relu};
    }
    uint64_t x_scales(int k) const { return i8 ? static_cast<uint64_t>(i8_stride(k)) * 4 : static_cast<uint64_t>((k + 127) / 128) * 4; }
    void x_quant(const __half* in, int ldx, int r, int k, uint8_t* q, uint8_t* sx, cudaStream_t s) const {
        if (i8) gemm_quant_i8(in, ldx, r, k, rows(q, sx), s);
        else gemm_quant_x8(in, ldx, r, k, q, fl(sx), s);
    }
    void x_norm(const float* x, const float* w, int r, uint8_t* q, uint8_t* sx, cudaStream_t s) const {
        if (i8) rmsnorm_rows_i8(x, w, r, rows(q, sx), nullptr, s);
        else rmsnorm_rows_q8w(x, w, r, q, fl(sx), nullptr, s);
    }
    void x_norm_router(const float* x, const float* w, const uint16_t* router, int r, uint8_t* q, uint8_t* sx, float* rinv, float* logits,
                       cudaStream_t s, int) const {
        if (i8) rmsnorm_rows_i8(x, w, r, rows(q, sx), rinv, s);
        else rmsnorm_rows_q8w(x, w, r, q, fl(sx), rinv, s);
        router_rows_x(router, x, rinv, w, r, logits, s);
    }
    // the norm with its values too: y32, and y16, which whole numbers need (e4m3: null where nobody reads it)
    void x_norm_values(const float* x, const float* w, int r, float* y32, __half* y16, uint8_t* q, uint8_t* sx, cudaStream_t s) const {
        if (!i8) return rmsnorm_rows_q8(x, w, r, y32, y16, q, fl(sx), s);
        rmsnorm_rows(x, w, r, y32, y16, s);
        gemm_quant_i8(y16, kHidden, r, kHidden, rows(q, sx), s);
    }
    void x_conv_scan(const MambaW& w, const __half* z, const float* dt, int r, float* conv, __half* xbc, float* ssm, cudaStream_t s) const {
        mamba_conv_rows(w, z, r, conv, xbc, s);
        mamba_ssd_rows(w, dt, kMHeads, xbc, r, ssm, s);
    }
    template <class T, class Y>
    void x_gated(const MambaW& w, const T* z, const Y* xbc, int r, uint8_t* q, uint8_t* sx, cudaStream_t s) const {
        if (i8) gated_norm_rows_i8(w, z, xbc, r, rows(q, sx), s);
        else gated_norm_rows_q8(w, z, xbc, r, q, fl(sx), s);
    }
    void x_product(const R8& w, const uint8_t* q, const uint8_t* sx, int r, void* y, int ldy, GemmEpi epi, cudaStream_t s,
                   int = 2, bool relu = false) const {
        if (i8) gemm_r8_i8(w, rows(q, sx, relu), r, y, ldy, epi, s);
        else gemm_r8_f8(w, q, fl(sx), r, y, ldy, epi, s);
    }
    void x_product_q(const R8& w, const uint8_t* q, const uint8_t* sx, int r, uint8_t* q_out, uint8_t* sx_out, cudaStream_t s, int) const {
        if (i8) gemm_r8_i8_q(w, rows(q, sx), r, rows(q_out, sx_out, true), s);
        else gemm_r8_f8_q(w, q, fl(sx), r, q_out, fl(sx_out), s);
    }
    void x_split(const R8& w, const uint8_t* q, const uint8_t* sx, int r, __half* y, int ldy, int nsplit, float* y2, int ldy2, cudaStream_t s) const {
        if (i8) gemm_r8_i8_split(w, rows(q, sx), r, y, ldy, nsplit, y2, ldy2, s);
        else gemm_r8_f8_split(w, q, fl(sx), r, y, ldy, nsplit, y2, ldy2, s);
    }
    // Outputs on their way to combine: fp16, or whole numbers of 8 bits with an fp16 step per 16 (Sizes::i8)
    uint64_t out_row() const { return i8 ? kHidden : kHidden * 2; }
    uint64_t out_scales() const { return i8 ? kHidden / 16 * 2 : 0; }
    void x_grouped_out(const GemmGroup* g, int n, int k, const int* tiles, int nt, const uint8_t* q, const uint8_t* sx, int,
                       uint8_t* y, uint8_t* ys, cudaStream_t s, int) const {
        if (i8) gemm_r8_grouped_i8_out(g, n, k, tiles, nt, rows(q, sx, true), reinterpret_cast<int8_t*>(y), reinterpret_cast<__half*>(ys), s);
        else gemm_r8_grouped_f8(g, n, k, tiles, nt, q, fl(sx), nullptr, y, n, GemmEpi::store_f16, s);
    }
    void x_combine(float* x, const int* inv, const float* wts, int m, const uint8_t* out, const uint8_t* outs, int c0, int c1, cudaStream_t s) const {
        if (i8) combine_rows_i8(x, inv, wts, m, reinterpret_cast<const int8_t*>(out), reinterpret_cast<const __half*>(outs), c0, c1, s);
        else combine_rows(x, inv, wts, m, reinterpret_cast<const __half*>(out), c0, c1, s);
    }
    void x_product_out(const R8&, const uint8_t*, const uint8_t*, int, uint8_t*, uint8_t*, cudaStream_t, int) {}   // the N1X's (fuse)
    void x_combine_norm(float*, const int*, const float*, int, const uint8_t*, const uint8_t*, int, int, const uint8_t*, const uint8_t*,
                        const float*, uint8_t*, uint8_t*, cudaStream_t) {}
    void x_grouped_q(const GemmGroup* g, int n, int k, const int* tiles, int nt, const uint8_t* q, const uint8_t* sx, const int* gather,
                     int r, uint8_t* q_out, uint8_t* sx_out, cudaStream_t s, int) const {
        if (i8) gemm_r8_grouped_i8_q(g, n, k, tiles, nt, rows(q, sx), gather, r, rows(q_out, sx_out, true), s);
        else gemm_r8_grouped_f8_q(g, n, k, tiles, nt, q, fl(sx), gather, q_out, fl(sx_out), s);
    }
    // the N1X's tensor maps (N4Maps): none here
    void x_order(std::vector<int>&) {}
    void x_maps_at(uint8_t*) {}
    static constexpr uint64_t kMapsBytes = 0, kTopDown = kInter;
    static const uint8_t* x_top(int, const R8Dev&, const R8Dev&) { return nullptr; }
    struct MapCopy {
        const void* from;
        void* to;
        size_t bytes;
    };
    static MapCopy x_maps_copy() { return {}; }
};
#endif

// Sizes::i8: a byte an output of the largest matrix a layer can have in every dense place, and of every expert, wherever
// it is (experts change places while the model writes; their bytes stay): 13.4 MB, two and a half experts.
constexpr uint64_t kTopsDense = al(static_cast<uint64_t>(kLayers) * (kMInProj + kHidden));
constexpr uint64_t kTopsExpert = kInter + kHidden, kTopsExperts = static_cast<uint64_t>(kMoeLayers) * kExperts * kTopsExpert;

struct Layout {
    uint64_t x, xh, logits, ids6, wts6, inv, gather, cmap, counts, offsets, groups, tiles, u, staging, scratch, zx_keep, maps, total;
    uint64_t rinv;   // 1 / rms per row of the MoE norm (rmsnorm_rows_q8w -> router_rows_x)
    // the products' X (Sizes::f8): the MoE input of the whole chunk, a sub-chunk's dense input, a batch's down input
    uint64_t q8, sx8, q8s, sxs, q8r, sxr;
    uint64_t tops;   // Sizes::i8: the weights' largest scales (R8::top), the dense matrices' and every expert's
    uint64_t sy, sys;   // the N1X: the shared expert's output of the chunk (x_product_out)
    // inside u (never live at the same time): Mamba zx | xbc | y16; attention qkv16 | att16; the router's xn; the
    // shared expert's sh16; a batch's rh16 | out32
    uint64_t u_xbc, u_y16, u_att16, u_out32, u_kvt;
    int combine;   // batches whose outputs (x_grouped_out) out32 holds (Sizes::combine_batches, more where u has room)
    uint64_t u_bytes;
};

// Attention reads K as the kv8 codes.
bool k8_codes(const PrefillRunner::Sizes& sz) { return sz.kv8 && sz.k8 && sz.pv16 && !kAttnF16; }

// The normalised fp16 rows of one sub-chunk are enough: nothing but the products of the 8-bit forms reads a whole chunk's.
bool sub_xh(const PrefillRunner::Sizes& sz) { return sz.f8 && !(sz.exact & 12); }

// Sizes::i8 as the helpers know it.
XForm form([[maybe_unused]] const PrefillRunner::Sizes& sz) {
    XForm f;
#ifndef CASCADE3_N1X
    f.i8 = sz.i8;
#endif
    return f;
}

Layout layout(const PrefillRunner::Sizes& sz, int max_ctx) {
    const XForm f = form(sz);
    const uint64_t m = static_cast<uint64_t>(sz.max_rows);
    const uint64_t q = static_cast<uint64_t>(sz.sub_rows);
    const uint64_t r = static_cast<uint64_t>(sz.max_batch_rows);
    Layout l{};
    uint64_t at = 0;
    auto take = [&](uint64_t bytes) { const uint64_t p = at; at += al(bytes); return p; };
    l.x = take(m * kHidden * 4);
    l.xh = take((sub_xh(sz) ? q : m) * kHidden * 2);   // the FP8 form keeps a sub-chunk's rows only (q8 holds the chunk)
    l.logits = take(m * kExperts * 4);
    l.ids6 = take(m * kTopK * 4);
    l.wts6 = take(m * kTopK * 4);
    l.inv = take(m * kTopK * 4);
    l.gather = take(m * kTopK * 4);
    l.cmap = take(m * kTopK * 4);
    l.rinv = take(m * 4);
    l.counts = take(kExperts * 4);
    l.offsets = take((kExperts + 1) * 4);
    l.groups = take(2 * kExperts * sizeof(GemmGroup));
    l.tiles = take(kMaxTileInts * 4);
    // With the N1X's X every sub-chunk but a verify step's few rows has z and xBC in fp16 (dt beside them in fp32).
    const bool half = kN4 && sz.f8 && q >= 2 * kMaxRows;
    l.u_xbc = half ? al(q * kMInProj * 2) + al(q * kMHeads * 4) : al(q * kMInProj * 4);
    l.u_y16 = l.u_xbc + al(q * kMConv * (half ? 2 : 4));
    const uint64_t u_mamba = l.u_y16 + al(q * kMInner * 2);
    l.u_att16 = al(q * kQKV * 2);
    l.u_kvt = l.u_att16 + al(q * kQDim * 2);   // kv8: an attention layer's K (not with k8), V decoded (FP16 [max_ctx][256])
    const int kvt = sz.kv8 ? (k8_codes(sz) ? 1 : 2) : 0;
    const uint64_t u_attn = l.u_kvt + kvt * al(static_cast<uint64_t>(max_ctx) * kKVDim * 2);
    // the FP8 form: rh16 and f32 outputs only for a verify step's rows (the batches write e4m3 and fp16)
    const uint64_t vr = static_cast<uint64_t>(kMaxRows) * kTopK;
    const bool f8x = sz.f8 && !(sz.exact & 8);
    l.u_out32 = al((f8x ? vr : r) * kInter * 2);
    // the FP8 form: combine_batches batches of outputs (x_grouped_out), or as many as Mamba's or attention's part of u leaves
    // room for (attention's decoded V grows with max_ctx)
    const uint64_t ob = r * (f.out_row() + f.out_scales()), u_dense = std::max(u_mamba, u_attn);
    const uint64_t room = u_dense > l.u_out32 ? (u_dense - l.u_out32) / ob : 0;
    // (as many as fit where that many batches of fp16 outputs would)
    const uint64_t most = kN4 ? static_cast<uint64_t>(std::max(1, sz.combine_batches))
                              : static_cast<uint64_t>(std::max(1, sz.combine_batches)) * r * kHidden * 2 / ob;
    l.combine = sz.f8 ? static_cast<int>(std::max(most, room)) : 1;
    const uint64_t u_out = std::max(sz.f8 ? al(l.combine * ob) : 0, al((f8x ? vr : r) * kHidden * 4));
    const uint64_t u_moe = std::max({l.u_out32 + u_out, al(q * kHidden * 4), al(q * kSharedInter * 2)});
    l.u_bytes = std::max({u_mamba, u_attn, u_moe});
    l.u = take(l.u_bytes);
    l.staging = take(static_cast<uint64_t>(sz.slots) * kExpertBytes);
    l.scratch = take(attn_prefill_scratch(sz.sub_rows, max_ctx));
    l.zx_keep = take(static_cast<uint64_t>(kMambaLayers) * kMaxRows * kMInProj * 4);
    l.maps = take(XForm::kMapsBytes);   // kept between chunks: outside idle_ranges()
    if (sz.f8) {
        constexpr int kWide = std::max({kMInner, kQDim, kSharedInter});
        l.q8 = take(m * kHidden);
        l.sx8 = take(m * f.x_scales(kHidden));
        l.q8s = take(q * kWide);
        l.sxs = take(q * f.x_scales(kWide));
        l.q8r = take(r * kInter);
        l.sxr = take(r * f.x_scales(kInter));
        l.sy = take(kN4 ? m * kHidden : 0);
        l.sys = take(kN4 ? m * f.x_scales(kHidden) : 0);
        l.tops = take(sz.i8 ? kTopsDense + kTopsExperts : 0);
    }
    l.total = at;
    return l;
}

// The cores' share of a chunk (plan_rows) is planned by rows: each cold expert's rows predicted from this runner's own
// recent chunks (decayed counts, calibration as the prior), the cores taking the experts with the fewest until their
// time (kCoreExpUs per expert plus the measured time per row) meets the PCIe time of the experts still streamed. A
// fixed share of the experts, those least chosen in calibration, does not do: tuned on one text (0.55 streamed) it gives
// the cores three times the rows on another (C++ headers after a 9.8K prefix: 49 an expert instead of 23).
// The fixed costs fit three cores' jobs (28 experts / 651 rows 12.6 ms, 40.6 / 1,051 20.6 ms, 40 / 1,950 36.5 ms):
// 49 us an expert and 17.7 us a row. An expert no row chooses costs the cores nothing but is copied all the same when
// streamed: the per-expert part is weighted by the chance of a row (1 - e^-rows; 80 experts of 1-2 rows 6.4-6.9 ms,
// ~84 us each, RAM-bound). The cores' rows come out above the prediction (the experts with the fewest predicted are
// taken, regression to the mean): a factor learnt per chunk (row_bias). Against the best fixed shares, the same prompt
// again: 256 tokens 0.24-0.25 s against 0.27, 1024 0.44-0.49 against 0.52-0.55, 1369 0.52-0.57 against 0.60-0.66,
// 48-57 tokens level. The first request after a start has only the calibration prior: its total is right (32,237 rows
// against 32,323) but a layer pays for the slower of its two sides, so with uncertain predictions the cores must take
// less than the balance. 2,139 tokens right after a start: 0.86 s at the balance, 0.86 / 0.76 / 0.79 with margins of
// 0.3 / 0.6 / 1.0, 0.78 with the best fixed share.
constexpr double kStreamBytesPerS = 12.5e9;   // PCIe 4.0 x8, measured
constexpr double kCoreExpUs = 49.0;           // the cores' cost per expert beside its rows
constexpr double kCoreRowUs = 17.7;           // per row and expert: the start, then measured (RowsJob::took)
constexpr double kHistHalfTokens = 4096.0;    // the predictor forgets a chunk's counts over this many tokens
constexpr double kPriorTokens = 1024.0;       // calibration's weight in the predictor, as so many tokens of counts
constexpr double kRowBias0 = 1.2;             // the cores' rows over the prediction before any was measured
constexpr double kThinTokens = 1024.0;        // with this little history the cores keep a margin (kThinMargin)
constexpr double kThinMargin = 0.6;           // the cores' budget 1/(1+0.6) of the stream time with no history

}  // namespace

constexpr uint64_t kConvBytes = static_cast<uint64_t>(kMambaLayers) * kMConv * 3 * 4;
constexpr uint64_t kSsmBytes = static_cast<uint64_t>(kMambaLayers) * kMHeads * kMHeadDim * kMState * 4;
constexpr int kWideKeep = kMConv + kMHeads;   // what conv and scan read of an in_proj output

struct PrefillRunner::Impl : XForm {
    PrefillCtx c;
    std::vector<LayerW> own_layers;    // Sizes::i8: c.layers with R8::top
    const uint8_t* top_exp = nullptr;  // Sizes::i8: [MoE layer * 128 + expert][up's outputs, down's]
    Sizes sz;
    Stats st;
    cudaStream_t cs = nullptr;   // copies of streamed experts

    // whole chunk
    float *x = nullptr, *logits = nullptr, *wts6 = nullptr;
    __half* xh = nullptr;
    int *ids6 = nullptr, *inv = nullptr, *gather = nullptr, *counts = nullptr, *offsets = nullptr, *tiles = nullptr;
    // one sub-chunk, or one batch (the union region)
    float *zx = nullptr, *xbc = nullptr, *xn = nullptr, *out32 = nullptr;
    float* rinv = nullptr;
    // The FP8 form's norms as a warp per row (rmsnorm_rows_q8w) and, in the MoE layers, the router reading x and
    // 1 / rms instead of the normalised rows (xn): CASCADE3_NORM_BLOCKS=1 for the 896-thread kernel and xn, to compare.
    // (These switches choose among forms the N1X's 4-bit X does not have: there they stay on.)
    bool norm_w = kN4 || std::getenv("CASCADE3_NORM_BLOCKS") == nullptr;
    int combine = 1;   // Layout::combine
    // The FP8 form's shared expert: sh_rows rows a pass (as many as u holds, up to the chunk), its up product writing
    // relu2 as the down product's e4m3 X (shq, shs).
    int sh_rows = 0;
    uint8_t* shq = nullptr;
    uint8_t* shs = nullptr;
    // The N1X: the shared expert's output waits here (N4 form) for the layer's last combine, which writes the next
    // layer's normalised X too: x_ready is the layer whose X the chunk's q8 and sx8 hold.
    uint8_t *sy = nullptr, *sys = nullptr;
    int x_ready = -1;
    bool sh_sub = !kN4 && std::getenv("CASCADE3_SHARED_SUB") != nullptr;   // sub-chunks of sub_rows, relu2_f16 and gemm_quant_x8, to compare
    __half *y16 = nullptr, *qkv16 = nullptr, *att16 = nullptr, *sh16 = nullptr, *rh16 = nullptr;
    __half *tk = nullptr, *tv = nullptr;   // kv8: the attention layer's K, V decoded (in the union region)
    GemmGroup* groups = nullptr;
    uint8_t* staging = nullptr;
    void* scratch = nullptr;
    float* zx_keep = nullptr;    // verify steps: [Mamba layer][kMaxRows][10304] in_proj outputs for rollback()
    uint8_t *q8 = nullptr, *q8s = nullptr, *q8r = nullptr;   // Sizes::f8: the products' X (layout()) ...
    uint8_t *sx8 = nullptr, *sxs = nullptr, *sxr = nullptr;   // ... and its scales, x_scales(k) bytes a row
    bool f8on() const { return q8 && !small && !wide; }
    // Parts of the FP8 form computed exactly instead (exact_parts()): 1 Mamba, 2 attention, 4 the shared expert, 8 the
    // routed experts; 32 the time steps in Mamba's input product; 64 Mamba's output product, 128 attention's
    // (Sizes::kExactOutputs); 16: the exact products' sums in f32. 4 and 8 read xh, which
    // holds one sub-chunk unless Sizes::exact names them: else only for chunks that fit in one.
    int exact = 0;
    bool half_out = std::getenv("CASCADE3_NO_HALF_OUT") == nullptr;   // moe(): ex16
    bool dense_exact = false;    // dense(): this layer's part is one of them
    // run_wide(): in this chunk every product is exact and the scans' inputs are kept
    bool wide = false;
    int wide_cap = 0;            // the most rows of such a chunk
    uint8_t* wide_state = nullptr;   // the Mamba states before it
    float* wide_keep = nullptr;      // [Mamba layer][wide_cap][kWideKeep]: xBC and dt of each in_proj output
    uint64_t u_bytes = 0;
    GemmAcc sums() const { return wide || (exact & 16) ? GemmAcc::f32 : acc; }
    int moe_terms() const { return kN4 && sz.moe4 ? 1 : 2; }   // the terms of X in the MoE layers' products
    // a sub-chunk's normalised rows: in the FP8 form xh holds one sub-chunk (a verify step fits in one)
    __half* xrow(int r0) const { return sub_xh(sz) ? xh : xh + static_cast<size_t>(r0) * kHidden; }
    // a dense product, in the FP8 form when it is on for this chunk (X through the sub-chunk scratch q8s)
    // CASCADE3_NO_NORMQ8=1: the norms write fp16 rows and gemm_quant_x8 reads them (to compare)
    bool normq8 = kN4 || std::getenv("CASCADE3_NO_NORMQ8") == nullptr;
    // with normq8: in_proj writes zx in fp16 (CASCADE3_NO_ZX16=1: fp32, to compare)
    bool zx16 = kN4 || std::getenv("CASCADE3_NO_ZX16") == nullptr;
    // with zx16: the chunked scan on the tensor cores (CASCADE3_ROW_SCAN=1: the row scan, the decode kernel's update)
    bool ssd = kN4 || std::getenv("CASCADE3_ROW_SCAN") == nullptr;
    // with ssd: the conv writes xBC in fp16, the scan reads it and writes y in fp16, the gated norm reads that
    // (CASCADE3_SSD_F32=1: all in fp32, to compare)
    bool ssd16 = kN4 || std::getenv("CASCADE3_SSD_F32") == nullptr;
    // with zx16: dt in the same product as z and xBC (CASCADE3_DT_APART=1: a product of its own, 8 blocks, to compare)
    bool dtsplit = kN4 || std::getenv("CASCADE3_DT_APART") == nullptr;
    void dense(const R8& w, const __half* in, int ldx, int r, void* y, int ldy, GemmEpi epi, cudaStream_t s) {
        if (f8on() && !dense_exact) {
            x_quant(in, ldx, r, w.k, q8s, sxs, s);
            x_product(w, q8s, sxs, r, y, ldy, epi, s);
            if (w.rest) x_product(r8_rest(w), q8s, sxs, r, y, ldy, GemmEpi::add_f32, s);
        } else {
            gemm_r8(w, in, ldx, r, y, ldy, epi, s, sums());
        }
    }
    // to += w in for the sub-chunk's inputs in q8s: an output matrix, whose second nibbles (ModelOptions::out8) are a
    // product of their own
    void add_out(const R8& w, int r, float* to, cudaStream_t s) {
        x_product(w, q8s, sxs, r, to, kHidden, GemmEpi::add_f32, s);
        if (w.rest) x_product(r8_rest(w), q8s, sxs, r, to, kHidden, GemmEpi::add_f32, s);
    }
    bool small = false;          // this chunk is a verify step (cold experts on the cores)

    uint8_t* parena = nullptr;   // pinned: uploads of offsets, groups, tiles; the counts read back
    size_t pused = 0;
    int* counts_host = nullptr;
    std::vector<cudaEvent_t> ready, freed;
    cudaEvent_t ev_counts = nullptr;
    cudaEvent_t ev_embed = nullptr;   // the chunk's embedding rows are in (the expert copies wait for it)

    std::vector<int> copy_list;  // streamed experts (MoE layer * 128 + expert) in copy order
    std::vector<int> cold_pos;   // their index in copy_list, -1 for the GPU's own
    size_t copy_next = 0, consumed = 0;
    std::vector<int> tiles_host;
    std::vector<int> used_slots;

    // the cores' share (PrefillCtx::cpu): per chunk which cold experts are theirs; pinned buffers, the mapped ones
    // also by their device addresses
    int* cmap = nullptr;                  // device [max_rows * 6]: 1 where the row is the cores'
    bool cpu_on = false;
    std::vector<uint8_t> on_cpu;          // [23 * 128] this chunk
    int8_t *rq = nullptr, *rq_d = nullptr;
    int32_t *rc = nullptr, *rc_d = nullptr;
    float *rs = nullptr, *rs_d = nullptr, *ry = nullptr, *ry_d = nullptr;
    uint32_t *rdone = nullptr, *rdone_d = nullptr;
    int *ids_h = nullptr, *cmap_h = nullptr;
    float* wts_h = nullptr;
    std::vector<int> rtok, rtoks, rpos;
    std::vector<float> rw;
    RowsJob rjob;
    uint32_t rseq = 0;
    // plan_rows: decayed rows per (MoE layer, expert) from this runner's chunks and the tokens behind them, the
    // calibration share of each layer's choices, and the cores' measured time per row (from the jobs' RowsJob::took)
    std::vector<float> hist, pcal;
    double hist_tokens = 0;
    volatile double took = 0;
    int took_rows = 0, took_exp = 0;   // the last posted job's, 0 once accounted
    double row_us = kCoreRowUs;
    // The cores' experts are those predicted to have the fewest rows, so their rows come out above the prediction
    // (and above it again on a text unlike the calibration's): actual over predicted, learnt once per chunk (per
    // layer job, 23 corrections a chunk, it swings between 0.5 and 4 from chunk to chunk).
    double row_bias = kRowBias0;
    double pred_rows[kMoeLayers] = {};
    double chunk_pred = 0, chunk_rows = 0;   // the last planned chunk's, summed over its layer jobs
    bool trace = std::getenv("CASCADE3_SHARE_TRACE") != nullptr;   // per chunk the plan and how it came out

    GemmAcc acc = GemmAcc::f16;
    bool prof = false;
    std::vector<cudaEvent_t> evs;
    std::vector<int> evph;
    size_t evn = 0;
    double ph_ms[ph_count] = {};
    // Ends the current phase (the stream time since the previous mark counts to ph).
    void mark(int ph) {
        if (!prof || evn >= evs.size()) return;
        cudaEventRecord(evs[evn], c.stream);
        evph[evn++] = ph;
    }
    void collect() {
        if (!prof || evn == 0) return;
        cudaEventSynchronize(evs[evn - 1]);
        for (size_t i = 1; i < evn; ++i) {
            float ms = 0;
            cudaEventElapsedTime(&ms, evs[i - 1], evs[i]);
            ph_ms[evph[i]] += ms;
        }
        evn = 0;
    }

    ~Impl() {
        if (cs) cudaStreamSynchronize(cs);
        for (void* p : {static_cast<void*>(rq), static_cast<void*>(rc), static_cast<void*>(rs), static_cast<void*>(ry),
                        static_cast<void*>(rdone), static_cast<void*>(ids_h), static_cast<void*>(cmap_h),
                        static_cast<void*>(wts_h)})
            if (p) cudaFreeHost(p);
        for (auto e : evs) cudaEventDestroy(e);
        for (auto e : ready) cudaEventDestroy(e);
        for (auto e : freed) cudaEventDestroy(e);
        if (ev_counts) cudaEventDestroy(ev_counts);
        if (ev_embed) cudaEventDestroy(ev_embed);
        if (cs) cudaStreamDestroy(cs);
        if (parena) cudaFreeHost(parena);
    }

    template <class T> T* pin(size_t count) {
        const size_t bytes = al(count * sizeof(T));
        if (pused + bytes > kPinnedArena) return nullptr;
        T* p = reinterpret_cast<T*>(parena + pused);
        pused += bytes;
        return p;
    }

    // The largest scale of every row of weights (gemm_i8.h): the dense matrices' and the GPU's own experts' found there,
    // those of the experts in system RAM by the host (an eighth of an expert's bytes are read).
    Result<void> fill_tops([[maybe_unused]] uint8_t* at) {
#ifndef CASCADE3_N1X
        cudaStream_t s = c.stream;
        own_layers.assign(c.layers, c.layers + kLayers);
        uint8_t* p = at;
        for (LayerW& L : own_layers)
            for (R8* w : {&L.in_proj, &L.out_proj, &L.qkv, &L.o_proj, &L.sh_up, &L.sh_down}) {
                if (!w->nib) continue;
                if (p + w->n > at + kTopsDense) return fail("prefill: no room for the dense weights' scales");
                row_tops_gpu(w->scl, w->n, w->k, p, s);
                w->top = p;
                p += w->n;
            }
        c.layers = own_layers.data();
        uint8_t* const e = at + kTopsDense;
        top_exp = e;
        std::vector<uint8_t> host(kTopsExperts);
        std::vector<std::thread> pool;
        const int threads = static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
        for (int t = 0; t < threads; ++t)
            pool.emplace_back([&, t] {
                for (int li = t; li < kMoeLayers * kExperts; li += threads) {
                    if (c.slot[li] >= 0) continue;
                    const uint8_t* b = c.cold[li];
                    uint8_t* h = host.data() + static_cast<size_t>(li) * kTopsExpert;
                    row_tops(b + r8_nib_bytes(kInter, kHidden), kInter, kHidden, h);
                    row_tops(b + kExpertUpBytes + r8_nib_bytes(kHidden, kInter), kHidden, kInter, h + kInter);
                }
            });
        for (auto& t : pool) t.join();
        CK(cudaMemcpyAsync(e, host.data(), host.size(), cudaMemcpyHostToDevice, s));
        for (int li = 0; li < kMoeLayers * kExperts; ++li) {
            if (c.slot[li] < 0) continue;
            row_tops_gpu(c.hot_up[c.slot[li]].scl, kInter, kHidden, e + static_cast<size_t>(li) * kTopsExpert, s);
            row_tops_gpu(c.hot_down[c.slot[li]].scl, kHidden, kInter, e + static_cast<size_t>(li) * kTopsExpert + kInter, s);
        }
        CK(cudaStreamSynchronize(s));
        CK(cudaGetLastError());
#endif
        return {};
    }

    void pump() {
        while (copy_next < copy_list.size() && copy_next < consumed + static_cast<size_t>(sz.slots)) {
            const int slot = static_cast<int>(copy_next % sz.slots);
            cudaStreamWaitEvent(cs, freed[slot], 0);
            cudaMemcpyAsync(staging + static_cast<size_t>(slot) * kExpertBytes, c.cold[copy_list[copy_next]], kExpertBytes,
                            cudaMemcpyHostToDevice, cs);
            cudaEventRecord(ready[slot], cs);
            ++copy_next;
            st.copy_gb += kExpertBytes / 1e9;
        }
    }

    // The cores' job for MoE layer ms from the chunk's routing (ids_h, wts_h, read back with the counts): their rows
    // expert by expert in token order, cmap_h for the GPU. Posts it and returns true, or false when no row is theirs.
    bool post_rows(int ms, int m) {
        int cnt[kExperts] = {};
        for (int i = 0; i < m * kTopK; ++i) {
            const int e = ids_h[i];
            const bool mine = on_cpu[ms * kExperts + e] != 0;
            cmap_h[i] = mine;
            cnt[e] += mine;
        }
        RowsJob& j = rjob;
        j.layer = ms;
        j.nexp = 0;
        j.row0[0] = 0;
        rpos.assign(kExperts, -1);
        for (int e = 0; e < kExperts; ++e)
            if (cnt[e] > 0) {
                rpos[e] = j.row0[j.nexp];
                j.expert[j.nexp] = e;
                j.row0[j.nexp + 1] = j.row0[j.nexp] + cnt[e];
                ++j.nexp;
            }
        const int rows = j.row0[j.nexp];
        if (pred_rows[ms] > 0) {
            chunk_pred += pred_rows[ms];
            chunk_rows += rows;
        }
        if (rows == 0) return false;
        rtok.resize(rows);
        rw.resize(rows);
        rtoks.clear();
        for (int t = 0; t < m; ++t) {
            bool any = false;
            for (int k = 0; k < kTopK; ++k) {
                const int i = t * kTopK + k;
                if (!cmap_h[i]) continue;
                const int r = rpos[ids_h[i]]++;
                rtok[r] = t;
                rw[r] = wts_h[i];
                any = true;
            }
            if (any) rtoks.push_back(t);
        }
        j.tok = rtok.data();
        j.w = rw.data();
        j.toks = rtoks.data();
        j.ntoks = static_cast<int>(rtoks.size());
        j.xq = rq;
        j.xc = rc;
        j.xs = rs;
        j.y = ry;
        j.done = rdone;
        j.seq = ++rseq;
        account_took();
        j.took = &took;
        took_rows = rows;
        took_exp = j.nexp;
        c.cpu->post(&j);
        return true;
    }

    // The last cores' job's time per row (beside kCoreExpUs per expert) into row_us. Called once that job is done:
    // when the next one is posted (the GPU has waited for it before the counts the host synchronised on).
    void account_took() {
        if (took_rows <= 0) return;
        const double us = (took * 1e6 - kCoreExpUs * took_exp) / took_rows;
        row_us = 0.8 * row_us + 0.2 * std::clamp(us, 5.0, 100.0);
        took_rows = 0;
    }

    // Wide verify steps learn apart from prompts: their few rows cost the cores more each, and what they teach would
    // move the split of the next prompt; in the FP8 form another split gives another state.
    // They start from the prompts' counts. The stream is idle here: the last cores' job is done.
    struct Learnt { std::vector<float> hist; double hist_tokens = 0, row_us = kCoreRowUs, row_bias = kRowBias0, chunk_pred = 0, chunk_rows = 0; };
    Learnt apart;
    bool learnt_wide = false;
    void learn_apart() {
        if (wide == learnt_wide) return;
        account_took();
        if (wide) apart.hist = hist, apart.hist_tokens = hist_tokens;
        std::swap(hist, apart.hist);
        std::swap(hist_tokens, apart.hist_tokens);
        std::swap(row_us, apart.row_us);
        std::swap(row_bias, apart.row_bias);
        std::swap(chunk_pred, apart.chunk_pred);
        std::swap(chunk_rows, apart.chunk_rows);
        learnt_wide = wide;
    }

    // Per layer, the cold experts the cores take for a chunk of m rows: those predicted to have the fewest rows, as
    // long as the cores' time stays below the PCIe time of the experts left to stream. Returns the streamed share.
    double plan_rows(int m) {
        const double stream_ms = kExpertBytes / kStreamBytesPerS * 1e3;
        int streamed = 0, cold = 0;
        std::pair<double, int> cand[kExperts];
        const double budget = 1.0 / (1.0 + kThinMargin * std::exp(-hist_tokens / kThinTokens));
        for (int l = 0; l < kMoeLayers; ++l) {
            int n = 0;
            for (int e = 0; e < kExperts; ++e) {
                const int li = l * kExperts + e;
                on_cpu[li] = 0;
                if (c.slot[li] >= 0) continue;
                const double per_token = (hist[li] + kPriorTokens * kTopK * pcal[li]) / (hist_tokens + kPriorTokens);
                cand[n++] = {m * per_token * row_bias, e};
            }
            std::sort(cand, cand + n);
            double cores_ms = 0, gpu_ms = n * stream_ms;
            int k = 0;
            pred_rows[l] = 0;
            for (; k < n; ++k) {
                // an expert no row chooses costs the cores nothing (a streamed one is copied all the same)
                const double rows = cand[k].first;
                const double a = (kCoreExpUs * (1.0 - std::exp(-rows)) + rows * row_us) * 1e-3;
                if (cores_ms + a >= gpu_ms * budget) break;
                on_cpu[l * kExperts + cand[k].second] = 1;
                cores_ms += a;
                gpu_ms -= stream_ms;
                pred_rows[l] += cand[k].first;
            }
            streamed += n - k;
            cold += n;
        }
        return cold > 0 ? static_cast<double>(streamed) / cold : 1.0;
    }

    // Per chunk: which cold experts the cores take (cpu_on, on_cpu) and the copy order of the streamed ones.
    void plan_chunk(int m) {
        cpu_on = c.cpu && rq && m <= sz.cpu_max_rows && sz.stream_frac < 1.0f;
        if (cpu_on && sz.stream_frac >= 0) {   // a fixed share by calibration rank (to compare)
            int ncold[kMoeLayers] = {};
            for (int li = 0; li < kMoeLayers * kExperts; ++li) ncold[li / kExperts] += c.slot[li] < 0;
            for (int li = 0; li < kMoeLayers * kExperts; ++li) {
                const int keep = static_cast<int>(std::lround(sz.stream_frac * ncold[li / kExperts]));
                on_cpu[li] = c.slot[li] < 0 && c.cold_rank[li] >= keep;
            }
            ++st.cpu_chunks;
            st.cpu_stream_frac = sz.stream_frac;
        } else if (cpu_on) {
            if (chunk_pred > 0) {
                if (trace)
                    log_info("share: the last chunk's cores rows {:.0f} against {:.0f} predicted", chunk_rows, chunk_pred);
                row_bias = std::clamp(row_bias * std::sqrt(chunk_rows / chunk_pred), 0.7, 2.5);
            }
            chunk_pred = chunk_rows = 0;
            st.cpu_stream_frac = plan_rows(m);
            ++st.cpu_chunks;
            if (trace)
                log_info("share: chunk of {} rows streams {:.0f} %, bias {:.2f}, cores {:.1f} us a row, history {:.0f} tokens",
                         m, 100 * st.cpu_stream_frac, row_bias, row_us, hist_tokens);
        } else {
            std::fill(on_cpu.begin(), on_cpu.end(), uint8_t(0));
        }

        copy_list.clear();
        cold_pos.assign(kMoeLayers * kExperts, -1);
        for (int li = 0; li < kMoeLayers * kExperts; ++li)
            if (c.slot[li] < 0 && !on_cpu[li]) {
                cold_pos[li] = static_cast<int>(copy_list.size());
                copy_list.push_back(li);
            }
    }

    // MoE layer ms over the chunk's m rows (positions only matter to attention).
    // l: its index among all layers.
    Result<void> moe(int l, int m) {
        const LayerW& L = c.layers[l];
        const int ms = layer_slot(l);
        cudaStream_t s = c.stream;
        const int q = sz.sub_rows;
        // the norm and the router per sub-chunk (xh keeps every row's normalised input for the experts; in the FP8
        // form a sub-chunk's rows, quantised at once for the experts and the cores)
        const bool cores = cpu_on && !small;
        const size_t kSxH = x_scales(kHidden);
        // The FP8 form without the cores: the norm and the router over the whole chunk at once (no xn, no fp16 rows;
        // a 1024-row sub-chunk gives the router 16 blocks for 36 SMs)
        const bool whole = f8on() && normq8 && norm_w && !cores && !(exact & 12);
        dense_exact = (exact & 4) != 0;
        if (whole) {
            x_norm_router(x, L.norm, L.router, m, q8, sx8, rinv, logits, s, moe_terms());
            mark(ph_router);
        }
        for (int r0 = 0; r0 < m && !whole; r0 += q) {
            const int r = std::min(q, m - r0);
            __half* hr = xrow(r0);
            const bool nq = f8on() && normq8;   // the norm writes the experts' e4m3 rows (hr only for the cores)
            if (nq)
                x_norm_values(x + static_cast<size_t>(r0) * kHidden, L.norm, r, xn, cores || (exact & 12) || sz.i8 ? hr : nullptr,
                              q8 + static_cast<size_t>(r0) * kHidden, sx8 + static_cast<size_t>(r0) * kSxH, s);
            else
                rmsnorm_rows(x + static_cast<size_t>(r0) * kHidden, L.norm, r, xn, hr, s);
            router_rows(L.router, xn, r, logits + static_cast<size_t>(r0) * kExperts, s);
            mark(ph_router);
            if (f8on()) {
                if (!nq)
                    x_quant(hr, kHidden, r, kHidden, q8 + static_cast<size_t>(r0) * kHidden,
                                  sx8 + static_cast<size_t>(r0) * kSxH, s);
                if (cores)
                    quant_rows_mapped(hr, r, rq_d + static_cast<size_t>(r0) * kHidden,
                                      rc_d + static_cast<size_t>(r0) * (kHidden / 16),
                                      rs_d + static_cast<size_t>(r0) * (kHidden / 16), s);
                mark(ph_quant);
            }
        }
        if (cores && (!sz.f8 || wide)) {   // (a wide verify step's rows are one sub-chunk: all in xh)
            quant_rows_mapped(xh, m, rq_d, rc_d, rs_d, s);
            mark(ph_quant);
        }
        CK(cudaMemsetAsync(counts, 0, kExperts * 4, s));
        topk_rows(logits, L.bias, m, ids6, wts6, counts, s);
        CK(cudaMemcpyAsync(counts_host, counts, kExperts * 4, cudaMemcpyDeviceToHost, s));
        if (cores) {
            CK(cudaMemcpyAsync(ids_h, ids6, static_cast<size_t>(m) * kTopK * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaMemcpyAsync(wts_h, wts6, static_cast<size_t>(m) * kTopK * 4, cudaMemcpyDeviceToHost, s));
        }
        CK(cudaEventRecord(ev_counts, s));
        mark(ph_topk);
        // a verify step: the cores start on the cold experts now (xn holds all rows: n <= kMaxRows <= sub_rows)
        if (small && c.cpu) moe_job_rows(ids6, wts6, m, c.slot_dev + ms * kExperts, xn, ms, c.counter, c.job, s);
        // the shared expert while the host waits for the counts
        // the FP8 form: q8 holds the chunk's MoE input (the shared expert and every batch read it)
        const bool fuse = kN4 && whole && l + 1 < kLayers && layer_kind(l + 1) != Kind::moe;   // the shared expert's output and the next norm go into the last combine
        if (f8on() && !sh_sub && !dense_exact) {
            for (int r0 = 0; r0 < m; r0 += sh_rows) {
                const int r = std::min(sh_rows, m - r0);
                x_product_q(L.sh_up, q8 + static_cast<size_t>(r0) * kHidden, sx8 + static_cast<size_t>(r0) * kSxH, r,
                            shq, shs, s, moe_terms());
                if (fuse)
                    x_product_out(L.sh_down, shq, shs, r, sy + static_cast<size_t>(r0) * kHidden, sys + static_cast<size_t>(r0) * kSxH, s,
                                  moe_terms());
                else
                    x_product(L.sh_down, shq, shs, r, x + static_cast<size_t>(r0) * kHidden, kHidden, GemmEpi::add_f32, s,
                              moe_terms(), true);
            }
        } else {
            for (int r0 = 0; r0 < m; r0 += q) {
                const int r = std::min(q, m - r0);
                if (f8on() && !dense_exact)
                    x_product(L.sh_up, q8 + static_cast<size_t>(r0) * kHidden, sx8 + static_cast<size_t>(r0) * kSxH, r,
                               sh16, kSharedInter, GemmEpi::relu2_f16, s);
                else
                    gemm_r8(L.sh_up, xh + static_cast<size_t>(r0) * kHidden, kHidden, r, sh16, kSharedInter,
                            GemmEpi::relu2_f16, s, sums());
                dense(L.sh_down, sh16, kSharedInter, r, x + static_cast<size_t>(r0) * kHidden, kHidden, GemmEpi::add_f32, s);
            }
        }
        mark(ph_shared);
        const auto tw = std::chrono::steady_clock::now();
        CK(cudaEventSynchronize(ev_counts));
        if (small) st.small_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
        else
            for (int e = 0; e < kExperts; ++e) hist[ms * kExperts + e] += static_cast<float>(counts_host[e]);
        // The experts in index order, hot and streamed mixed: the copy stream then works through the whole MoE phase.
        // (The GPU's own first makes a 16K prompt 12 % slower: the 32-slot ring fills during them and the layer's
        // other copies pile up behind its end.)
        int ord[kExperts];
        for (int e = 0; e < kExperts; ++e) ord[e] = e;
        int* off = pin<int>(kExperts);   // off[e]: expert e's first compact row
        if (!off) return fail("prefill: pinned arena full");
        for (int j = 0, p = 0; j < kExperts; ++j) {
            off[ord[j]] = p;
            p += counts_host[ord[j]];
        }
        mark(ph_hostwait);
        const bool posted = cores && post_rows(ms, m);
        CK(cudaMemcpyAsync(offsets, off, kExperts * 4, cudaMemcpyHostToDevice, s));
        assign_rows(ids6, m, offsets, gather, inv, s);
        if (posted) {
            CK(cudaMemcpyAsync(cmap, cmap_h, static_cast<size_t>(m) * kTopK * 4, cudaMemcpyHostToDevice, s));
            mask_inv(inv, cmap, m, s);
        }
        mark(ph_assign);

        // Batches are runs of compact rows (experts in ord): at most max_batch_rows rows and cold_cap streamed
        // experts each; an expert whose rows do not fit is split, the rest of its rows opening the next batch (its
        // staging slot is given back after its last piece).
        const int cold_cap = small ? kExperts : std::max(1, sz.slots / 2);
        // The FP8 form: batches with contiguous compact rows write their outputs one after another and are added to x
        // together (up to combine_batches of them): [pend0, pend0 + pend) is waiting in outq, its scales in outs.
        const int pend_cap = combine * sz.max_batch_rows;
        uint8_t* const outq = reinterpret_cast<uint8_t*>(out32);
        // the FP8 form's u has a verify step's few fp16 rows before out32: a wide one's need more
        const bool ex8 = f8on() && !(exact & 8);
        // The exact form's outputs in fp16 where it runs alone: two batches' in the room of one in fp32, added to x together.
        const bool ex16 = !ex8 && (!sz.f8 || (sz.exact & 8)) && !small && !wide && half_out;
        const int cap16 = 2 * sz.max_batch_rows;
        float* const o32 = !(sz.exact & 8) && (wide || (f8on() && !ex8))
                               ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(rh16) +
                                                          al(static_cast<uint64_t>(std::min(m * kTopK, sz.max_batch_rows)) * kInter * 2))
                               : out32;
        uint8_t* const outs = outq + static_cast<size_t>(pend_cap) * out_row();
        int pend0 = 0, pend = 0;
        auto flush = [&](bool end = false) {
            if (end && fuse) {
                x_combine_norm(x, inv, wts6, m, outq, outs, pend0, pend0 + pend, sy, sys, c.layers[l + 1].norm, q8, sx8, s);
                x_ready = l + 1;
                mark(ph_combine);
            } else if (pend > 0) {
                if (ex16) combine_rows(x, inv, wts6, m, reinterpret_cast<const __half*>(out32), pend0, pend0 + pend, s);
                else x_combine(x, inv, wts6, m, outq, outs, pend0, pend0 + pend, s);
                mark(ph_combine);
            }
            pend = 0;
        };
        int j = 0, eo = 0;   // the next expert (in ord) and the rows of it already done
        while (j < kExperts) {
            GemmGroup* gu = pin<GemmGroup>(2 * kExperts);
            if (!gu) return fail("prefill: pinned arena full");
            GemmGroup* gd = gu + kExperts;
            int ng = 0, rows = 0, ncold = 0;
            const int c0 = off[ord[j]] + eo;
            used_slots.clear();
            while (j < kExperts && rows < sz.max_batch_rows) {
                const int e = ord[j];
                const int li = ms * kExperts + e;
                const bool mine = cores && on_cpu[li];   // the cores': rows in the compact order, no product, no slot
                const bool cold = c.slot[li] < 0 && !mine;
                if (cold && ncold == cold_cap) break;
                const int take = std::min(counts_host[e] - eo, sz.max_batch_rows - rows);
                int sl = -1;
                if (cold) {
                    sl = cold_pos[li] % sz.slots;
                    ++ncold;
                }
                if (take > 0 && !mine && !(cold && small)) {   // a verify step's cold rows are the cores' (out32 stays 0)
                    R8Dev up, down;
                    if (cold) {
                        CK(cudaStreamWaitEvent(s, ready[sl], 0));
                        const uint8_t* b = staging + static_cast<size_t>(sl) * kExpertBytes;
                        up = {b, b + r8_nib_bytes(kInter, kHidden), c.cold_gs_up[li]};
                        down = {b + kExpertUpBytes, b + kExpertUpBytes + r8_nib_bytes(kHidden, kInter), c.cold_gs_down[li]};
                    } else {
                        up = c.hot_up[c.slot[li]];
                        down = c.hot_down[c.slot[li]];
                    }
                    const uint8_t* const top = kN4 ? x_top(li, up, down) : top_exp ? top_exp + static_cast<size_t>(li) * kTopsExpert : nullptr;
                    gu[ng] = {up.nib, up.scl, up.gscale, rows, take, top};
                    gd[ng] = {down.nib, down.scl, down.gscale, rows, take, top ? top + kTopDown : nullptr};
                    ++ng;
                }
                rows += take;
                eo += take;
                if (eo < counts_host[e]) break;   // the batch is full in the middle of e
                if (cold) used_slots.push_back(sl);
                ++j;
                eo = 0;
            }
            const int c1 = c0 + rows;
            if (small && ng > 0) CK(cudaMemsetAsync(out32, 0, static_cast<size_t>(c1 - c0) * kHidden * 4, s));
            if (ng > 0) {
                const int nt = gemm_grouped_tiles(gu, ng, tiles_host, ex8 ? kGemmTileRowsF8 : kGemmTileRows);
                if (static_cast<int>(tiles_host.size()) > kMaxTileInts) return fail("prefill: tile list too long");
                if (ex8) x_order(tiles_host);
                if (const auto mc = x_maps_copy(); mc.bytes) {
                    uint8_t* const mp = pin<uint8_t>(mc.bytes);
                    if (!mp) return fail("prefill: pinned arena full");
                    std::memcpy(mp, mc.from, mc.bytes);
                    CK(cudaMemcpyAsync(mc.to, mp, mc.bytes, cudaMemcpyHostToDevice, s));
                }
                int* tp = pin<int>(tiles_host.size());
                if (!tp) return fail("prefill: pinned arena full");
                std::memcpy(tp, tiles_host.data(), tiles_host.size() * 4);
                CK(cudaMemcpyAsync(tiles, tp, tiles_host.size() * 4, cudaMemcpyHostToDevice, s));
                CK(cudaMemcpyAsync(groups, gu, 2 * kExperts * sizeof(GemmGroup), cudaMemcpyHostToDevice, s));
                // f16 sums only on well-filled tiles (gemm.h: slower than f32 on sparse ones)
                const GemmAcc ga = 2 * (c1 - c0) >= nt * kGemmTileRows ? sums() : GemmAcc::f32;
                if (ex8) {
                    if (pend > 0 && (pend0 + pend != c0 || c1 - pend0 > pend_cap)) flush();
                    if (pend == 0) pend0 = c0;
                    // relu2 straight into the down product's e4m3 X (the bytes of relu2_f16 + gemm_quant_x8)
                    x_grouped_q(groups, kInter, kHidden, tiles, nt, q8, sx8, gather + c0, c1 - c0, q8r, sxr, s, moe_terms());
                    mark(ph_up);
                    const size_t at = static_cast<size_t>(c0 - pend0);
                    x_grouped_out(groups + kExperts, kHidden, kInter, tiles, nt, q8r, sxr, c1 - c0, outq + at * out_row(),
                                  outs + at * out_scales(), s, moe_terms());
                    mark(ph_down);
                    pend = c1 - pend0;
                } else {
                    gemm_r8_grouped(groups, kInter, kHidden, tiles, nt, xh, kHidden, gather + c0, rh16, kInter,
                                    GemmEpi::relu2_f16, s, ga);
                    mark(ph_up);
                    if (ex16) {
                        if (pend > 0 && (pend0 + pend != c0 || c1 - pend0 > cap16)) flush();
                        if (pend == 0) pend0 = c0;
                        gemm_r8_grouped(groups + kExperts, kHidden, kInter, tiles, nt, rh16, kInter, nullptr,
                                        reinterpret_cast<__half*>(out32) + static_cast<size_t>(c0 - pend0) * kHidden, kHidden, GemmEpi::store_f16, s, ga);
                        mark(ph_down);
                        pend = c1 - pend0;
                    } else {
                        gemm_r8_grouped(groups + kExperts, kHidden, kInter, tiles, nt, rh16, kInter, nullptr, o32, kHidden,
                                        GemmEpi::store_f32, s, ga);
                        mark(ph_down);
                        combine_rows(x, inv, wts6, m, o32, c0, c1, s);
                        mark(ph_combine);
                    }
                }
            }
            for (const int sl : used_slots) {
                CK(cudaEventRecord(freed[sl], s));
                ++consumed;
            }
            if (!small) pump();
            ++st.batches;
        }
        flush(true);
        if (posted) {
            wait_word(rdone_d, rseq, s);
            mark(ph_cpuwait);
            add_cpu_rows(x, ry_d, cmap, m, s);
            mark(ph_cpuadd);
        }
        if (small && c.cpu) {
            moe_wait(c.done, c.counter, s);
            add_done_rows(x, c.done, m, s);
        }
        return {};
    }

    void tap(int l, int p0, int m) {
        if (!c.drafter) return;
        if (small) c.drafter->tap(l, x, m, c.stream);
        else c.drafter->prompt_tap(l, x, p0, m);
    }

    Result<void> chunk(int p0, int m, float* last_x) {
        cudaStream_t s = c.stream;
        const auto tw = std::chrono::steady_clock::now();
        CK(cudaStreamSynchronize(s));   // the pinned arena is reused per chunk
        if (small) st.small_wait_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count();
        collect();
        pused = 0;
        copy_next = consumed = 0;
        if (!small) {
            learn_apart();
            plan_chunk(m);
            // plan_rows' predictor forgets older chunks; this chunk's counts come in layer by layer (moe)
            const double keep = std::exp2(-m / kHistHalfTokens);
            for (float& h : hist) h = static_cast<float>(h * keep);
            hist_tokens = hist_tokens * keep + m;
        }
        const int q = sz.sub_rows;
        x_ready = -1;
        mark(ph_embed);   // the start
        embed_rows(c.emb, c.ids, p0, m, x, s);
        mark(ph_embed);
        if (!small) {
            // The expert copies start after the embedding rows: both cross PCIe, and layer 0 waits for the rows
            // (copies first leave a 16K chunk's embedding at 45 ms instead of ~8).
            CK(cudaEventRecord(ev_embed, s));
            CK(cudaStreamWaitEvent(cs, ev_embed, 0));
            pump();
        }
        for (int l = 0; l < kLayers; ++l) {
            const LayerW& L = c.layers[l];
            const Kind kind = layer_kind(l);
            const int ls = layer_slot(l);
            if (kind == Kind::moe) {
                FP4_TRY(moe(l, m));
                tap(l, p0, m);
                continue;
            }
            for (int r0 = 0; r0 < m; r0 += q) {
                const int r = std::min(q, m - r0);
                float* xr = x + static_cast<size_t>(r0) * kHidden;
                __half* hr = xrow(r0);
                // nq: the norm writes the next product's e4m3 X (q8s / sxs) and the product reads it as it is
                dense_exact = (exact & (kind == Kind::mamba ? 1 : 2)) != 0;
                const bool nq = f8on() && normq8 && !dense_exact, have = x_ready == l;   // have: the MoE layer before wrote it
                const uint8_t* const xi = have ? q8 + static_cast<size_t>(r0) * kHidden : q8s;
                const uint8_t* const xs = have ? sx8 + static_cast<size_t>(r0) * x_scales(kHidden) : sxs;
                if (have)
                    ;
                else if (nq && (norm_w || sz.i8))
                    x_norm(xr, L.norm, r, q8s, sxs, s);
                else if (nq)
                    rmsnorm_rows_q8(xr, L.norm, r, nullptr, nullptr, q8s, reinterpret_cast<float*>(sxs), s);
                else
                    rmsnorm_rows(xr, L.norm, r, nullptr, hr, s);
                mark(ph_norm);
                if (kind == Kind::mamba) {
                    float* conv = c.conv + static_cast<size_t>(ls) * kMConv * 3;
                    float* ssm = c.ssm + static_cast<size_t>(ls) * kMHeads * kMHeadDim * kMState;
                    float* z = small ? zx_keep + static_cast<size_t>(ls) * kMaxRows * kMInProj : zx;
                    if (nq && zx16) {
                        // z and xBC in fp16 (their rounding moves the logits as little as other small changes),
                        // dt in fp32: rounded, it moves every decay of the scan (one step of a 1.4K rewrite goes from
                        // 0.99 to 0.03 on dt alone). Two products over row ranges of in_proj; dt's 64 rows in the
                        // zx region's free upper half.
                        __half* zh = reinterpret_cast<__half*>(zx);
                        float* dt32 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(zx) + al(static_cast<uint64_t>(q) * kMInProj * 2));
                        R8 zw = L.in_proj, dw = L.in_proj;
                        zw.n = kMInner + kMConv;
                        dw.nib += r8_nib_bytes(zw.n, zw.k);
                        dw.scl += r8_scl_bytes(zw.n, zw.k);
                        if (dw.top) dw.top += zw.n;
                        dw.n = kMHeads;
                        static_assert((kMInner + kMConv) % 128 == 0);   // the split falls between blocks
                        if (exact & 32) {
                            x_product(zw, xi, xs, r, zh, kMInProj, GemmEpi::store_f16, s);
                            rmsnorm_rows(xr, L.norm, r, nullptr, hr, s);
                            gemm_r8(dw, hr, kHidden, r, dt32, kMHeads, GemmEpi::store_f32, s, sums());
                        } else if (dtsplit) {   // one product: dt's 64 outputs are a block of their own, written in fp32
                            x_split(L.in_proj, xi, xs, r, zh, kMInProj, zw.n, dt32, kMHeads, s);
                        } else {
                            x_product(zw, xi, xs, r, zh, kMInProj, GemmEpi::store_f16, s);
                            x_product(dw, xi, xs, r, dt32, kMHeads, GemmEpi::store_f32, s);
                        }
                        mark(ph_in);
                        if (ssd && ssd16) {
                            __half* xh16 = reinterpret_cast<__half*>(xbc);
                            x_conv_scan(L.mw, zh, dt32, r, conv, xh16, ssm, s);
                            mark(ph_scan);
                            if (exact & 64) {
                                gated_norm_rows(L.mw, zh, xh16, r, y16, s);
                                mark(ph_gn);
                                gemm_r8(L.out_proj, y16, kMInner, r, xr, kHidden, GemmEpi::add_f32, s, sums());
                                mark(ph_out);
                                continue;
                            }
                            x_gated(L.mw, zh, xh16, r, q8s, sxs, s);
                            mark(ph_gn);
                            add_out(L.out_proj, r, xr, s);
                            mark(ph_out);
                            continue;
                        }
                        mamba_conv_rows(L.mw, zh, r, conv, xbc, s);
                        mark(ph_conv);
                        if (ssd) mamba_ssd_rows(L.mw, dt32, kMHeads, xbc, r, ssm, s);
                        else mamba_scan_rows_dt(L.mw, dt32, kMHeads, xbc, r, ssm, s);
                        mark(ph_scan);
                        x_gated(L.mw, zh, xbc, r, q8s, sxs, s);
                        mark(ph_gn);
                        add_out(L.out_proj, r, xr, s);
                        mark(ph_out);
                        continue;
                    }
                    if (nq)
                        x_product(L.in_proj, xi, xs, r, z, kMInProj, GemmEpi::store_f32, s);
                    else
                        dense(L.in_proj, hr, kHidden, r, z, kMInProj, GemmEpi::store_f32, s);
                    if (wide)
                        CK(cudaMemcpy2DAsync(wide_keep + static_cast<size_t>(ls) * wide_cap * kWideKeep, kWideKeep * 4, z + kMInner,
                                             kMInProj * 4, kWideKeep * 4, static_cast<size_t>(r), cudaMemcpyDeviceToDevice, s));
                    mark(ph_in);
                    mamba_conv_rows(L.mw, z, r, conv, xbc, s);
                    mark(ph_conv);
                    mamba_scan_rows(L.mw, z, xbc, r, ssm, s);
                    mark(ph_scan);
                    if (nq)
                        x_gated(L.mw, z, xbc, r, q8s, sxs, s);
                    else
                        gated_norm_rows(L.mw, z, xbc, r, y16, s);
                    mark(ph_gn);
                    if (nq)
                        add_out(L.out_proj, r, xr, s);
                    else
                        dense(L.out_proj, y16, kMInner, r, xr, kHidden, GemmEpi::add_f32, s);
                    mark(ph_out);
                } else {
                    const size_t lo = static_cast<size_t>(ls) * c.max_ctx;
                    __half* kc = tk;   // kv8: the decoded copy the flash kernel reads (tk null with k8)
                    __half* vc = tv;
                    const bool k8 = k8_codes(sz);
                    const bool a4 = sz.attn4 && nq && (kN4 ? sz.kv8 : k8 && sz.i8);   // verify steps read the FP16 form
                    uint8_t* const v4 = reinterpret_cast<uint8_t*>(kN4 ? tk : tv);   // in the place of a decoded one
                    if (a4) {
                        if (r0 == 0 && p0) x_attn_v(c.v8 + lo * kKVDim, c.vs + lo * 4, c.max_ctx, 0, p0, v4, s);
                    } else if (sz.kv8) {
                        // the positions before the chunk once per layer (the union region held other things since)
                        if (r0 == 0) kv8_decode_rows(c.k8 + lo * kKVDim, c.v8 + lo * kKVDim, c.ks + lo * 4, c.vs + lo * 4, 0, p0, tk, tv, s);
                    } else {
                        kc = reinterpret_cast<__half*>(c.kc + lo * kKVDim);
                        vc = reinterpret_cast<__half*>(c.vc + lo * kKVDim);
                    }
                    if (nq)
                        x_product(L.qkv, xi, xs, r, qkv16, kQKV, GemmEpi::store_f16, s);
                    else
                        dense(L.qkv, hr, kHidden, r, qkv16, kQKV, GemmEpi::store_f16, s);
                    mark(ph_qkv);
                    if (sz.kv8)
                        kv8_append_rows(qkv16, kQKV, r, p0 + r0, c.k8 + lo * kKVDim, c.v8 + lo * kKVDim, c.ks + lo * 4, c.vs + lo * 4,
                                       a4 ? nullptr : tk, a4 ? nullptr : tv, s);
                    else
                        kv_append_rows(qkv16, kQKV, r, p0 + r0, kc, vc, s);
                    if (a4) {
                        x_attn_v(c.v8 + lo * kKVDim, c.vs + lo * 4, c.max_ctx, p0 + r0, p0 + r0 + r, v4, s);
                        x_attn(qkv16, c.k8 + lo * kKVDim, c.ks + lo * 4, v4, c.max_ctx, p0 + r0, r, att16, scratch, s);
                    } else if (k8)
                        attn_prefill_k8(qkv16, kQKV, c.k8 + lo * kKVDim, c.ks + lo * 4, vc, p0 + r0, r, att16, kQDim, scratch, s);
                    else if (sz.pv16 && !kAttnF16)
                        attn_prefill_pv16(qkv16, kQKV, kc, vc, p0 + r0, r, att16, kQDim, scratch, s);
                    else
                        attn_prefill(qkv16, kQKV, kc, vc, p0 + r0, r, att16, kQDim, scratch, s);
                    mark(ph_attn);
                    if (exact & 128) gemm_r8(L.o_proj, att16, kQDim, r, xr, kHidden, GemmEpi::add_f32, s, sums());
                    else dense(L.o_proj, att16, kQDim, r, xr, kHidden, GemmEpi::add_f32, s);
                    mark(ph_o);
                }
            }
            tap(l, p0, m);
        }
        if (!small) {
            // Copies of experts no row chose: no batch waited for them, and the staging slots are lent to other experts
            // and hold a verify step's state copy as soon as the stream is done. A short chunk has many: late ones
            // would write over lent experts.
            CK(cudaEventRecord(ev_embed, cs));
            CK(cudaStreamWaitEvent(s, ev_embed, 0));
        }
        if (last_x) CK(cudaMemcpyAsync(last_x, x + static_cast<size_t>(m - 1) * kHidden, kHidden * 4, cudaMemcpyDeviceToDevice, s));
        CK(cudaGetLastError());
        ++st.chunks;
        return {};
    }
};

namespace {
// Defaults filled in: sub-chunks no longer than the chunk; a batch holds the rows of the busiest expert (at most every
// row of the chunk).
PrefillRunner::Sizes normal(PrefillRunner::Sizes sz) {
    if (sz.sub_rows <= 0 || sz.sub_rows > sz.max_rows) sz.sub_rows = std::min(kPromptSubRows, sz.max_rows);
    sz.sub_rows = std::max(sz.sub_rows, kMaxRows);   // a verify step fits in one sub-chunk (xrow)
    if (sz.max_batch_rows <= 0) sz.max_batch_rows = sz.max_rows;
    if (const char* v = std::getenv("CASCADE3_COMBINE_B")) sz.combine_batches = std::atoi(v);   // to compare
    sz.combine_batches = std::max(1, sz.combine_batches);
    return sz;
}
}  // namespace

PrefillRunner::PrefillRunner() : impl_(new Impl) {}
PrefillRunner::~PrefillRunner() = default;

uint64_t PrefillRunner::bytes_needed(const Sizes& sz0, int max_ctx) {
    return layout(normal(sz0), max_ctx).total;
}

Result<std::unique_ptr<PrefillRunner>> PrefillRunner::create(const PrefillCtx& ctx, const Sizes& sz0, uint8_t* gpu,
                                                             uint64_t bytes) {
    const Sizes sz = normal(sz0);
    const Layout l = layout(sz, ctx.max_ctx);
    if (l.total > bytes) return fail("prefill: {} bytes given, {} needed", bytes, l.total);
    std::unique_ptr<PrefillRunner> r(new PrefillRunner);
    Impl& m = *r->impl_;
    m.c = ctx;
    m.sz = sz;
    m.exact = sz.exact;
    static_cast<XForm&>(m) = form(sz);
    if (sz.kv8 != (ctx.k8 != nullptr)) return fail("prefill: Sizes::kv8 and the cache's form differ");
    m.acc = sz.f16_sums ? GemmAcc::f16 : GemmAcc::f32;
    m.x = reinterpret_cast<float*>(gpu + l.x);
    m.xh = reinterpret_cast<__half*>(gpu + l.xh);
    uint8_t* u = gpu + l.u;
    m.zx = reinterpret_cast<float*>(u);
    m.xbc = reinterpret_cast<float*>(u + l.u_xbc);
    m.y16 = reinterpret_cast<__half*>(u + l.u_y16);
    m.qkv16 = reinterpret_cast<__half*>(u);
    m.att16 = reinterpret_cast<__half*>(u + l.u_att16);
    if (k8_codes(sz)) {
        m.tv = reinterpret_cast<__half*>(u + l.u_kvt);   // K is read as codes: tk stays null
    } else if (sz.kv8) {
        m.tk = reinterpret_cast<__half*>(u + l.u_kvt);
        m.tv = reinterpret_cast<__half*>(u + l.u_kvt + al(static_cast<uint64_t>(ctx.max_ctx) * kKVDim * 2));
    }
    m.xn = reinterpret_cast<float*>(u);
    m.rinv = reinterpret_cast<float*>(gpu + l.rinv);
    m.sh16 = reinterpret_cast<__half*>(u);
    m.rh16 = reinterpret_cast<__half*>(u);
    m.out32 = reinterpret_cast<float*>(u + l.u_out32);
    m.combine = l.combine;
    if (sz.f8) {
        const uint64_t kShRow = kSharedInter + m.x_scales(kSharedInter);
        static_assert(kSharedInter % 128 == 0);
        const uint64_t fit = (l.u_bytes - 512) / kShRow / 128 * 128;
        m.sh_rows = static_cast<int>(std::clamp<uint64_t>(fit, static_cast<uint64_t>(sz.sub_rows),
                                                          static_cast<uint64_t>(sz.max_rows)));
        m.shq = u;
        m.shs = u + al(static_cast<uint64_t>(m.sh_rows) * kSharedInter);
    }
    m.logits = reinterpret_cast<float*>(gpu + l.logits);
    m.ids6 = reinterpret_cast<int*>(gpu + l.ids6);
    m.wts6 = reinterpret_cast<float*>(gpu + l.wts6);
    m.inv = reinterpret_cast<int*>(gpu + l.inv);
    m.gather = reinterpret_cast<int*>(gpu + l.gather);
    m.cmap = reinterpret_cast<int*>(gpu + l.cmap);
    m.counts = reinterpret_cast<int*>(gpu + l.counts);
    m.offsets = reinterpret_cast<int*>(gpu + l.offsets);
    m.groups = reinterpret_cast<GemmGroup*>(gpu + l.groups);
    m.x_maps_at(gpu + l.maps);
    m.tiles = reinterpret_cast<int*>(gpu + l.tiles);
    m.staging = gpu + l.staging;
    m.scratch = gpu + l.scratch;
    m.zx_keep = reinterpret_cast<float*>(gpu + l.zx_keep);
    if (sz.f8) {
        m.q8 = gpu + l.q8;
        m.sx8 = gpu + l.sx8;
        m.q8s = gpu + l.q8s;
        m.sxs = gpu + l.sxs;
        m.q8r = gpu + l.q8r;
        m.sxr = gpu + l.sxr;
        m.sy = gpu + l.sy;
        m.sys = gpu + l.sys;
        if (sz.i8) FP4_TRY(m.fill_tops(gpu + l.tops));
    }
    m.u_bytes = l.u_bytes;
    if constexpr (kCopyRows > kVerifyRows) {
        // A wide verify step uses its own rows of x, xh and u. The scans' inputs go behind its rows of x, the states
        // where the FP8 form's X lies (without that form, behind its rows of xh).
        const uint64_t keep = al(static_cast<uint64_t>(kCopyRows) * kHidden * 4), row = static_cast<uint64_t>(kMambaLayers) * kWideKeep * 4, rows16 = al(static_cast<uint64_t>(kCopyRows) * kHidden * 2);
        const uint64_t moe = al(static_cast<uint64_t>(kCopyRows) * kTopK * kInter * 2) + static_cast<uint64_t>(kCopyRows) * kTopK * kHidden * 4;
        const uint64_t state = sz.f8 ? l.q8 : l.xh + rows16, state_end = sz.i8 ? l.tops : sz.f8 ? l.total : l.logits;
        if (kCopyRows <= sz.sub_rows && kCopyRows * kTopK <= sz.max_batch_rows && moe <= l.u_bytes &&
            keep + 2 * kVerifyRows * row <= l.xh - l.x &&   // (a short context has short chunks: fewer rows then)
            state + kConvBytes + kSsmBytes <= state_end) {
            m.wide_cap = static_cast<int>(std::min<uint64_t>(kCopyRows, (l.xh - l.x - keep) / row));
            m.wide_keep = reinterpret_cast<float*>(gpu + l.x + keep);
            m.wide_state = gpu + state;
        }
    }
    CK(cudaStreamCreateWithFlags(&m.cs, cudaStreamNonBlocking));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&m.parena), kPinnedArena + 4096, cudaHostAllocDefault));
    m.counts_host = reinterpret_cast<int*>(m.parena + kPinnedArena);
    m.ready.resize(sz.slots);
    m.freed.resize(sz.slots);
    for (int i = 0; i < sz.slots; ++i) {
        CK(cudaEventCreateWithFlags(&m.ready[i], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&m.freed[i], cudaEventDisableTiming));
    }
    CK(cudaEventCreateWithFlags(&m.ev_counts, cudaEventDisableTiming | cudaEventBlockingSync));
    CK(cudaEventCreateWithFlags(&m.ev_embed, cudaEventDisableTiming));
    if (const char* e = std::getenv("CASCADE3_PREFILL_PROF"); e && *e == '1') {
        m.prof = true;
        m.evs.resize(kMaxEvents);
        m.evph.resize(kMaxEvents);
        for (auto& ev : m.evs) CK(cudaEventCreate(&ev));
    }
    m.on_cpu.assign(kMoeLayers * kExperts, 0);
    m.hist.assign(kMoeLayers * kExperts, 0.0f);
    m.pcal.assign(kMoeLayers * kExperts, 1.0f / kExperts);
    if (ctx.calib)
        for (int ml = 0; ml < kMoeLayers; ++ml) {
            double sum = 0;
            for (int e = 0; e < kExperts; ++e) sum += ctx.calib[ml * kExperts + e];
            if (sum > 0)
                for (int e = 0; e < kExperts; ++e)
                    m.pcal[ml * kExperts + e] = static_cast<float>((ctx.calib[ml * kExperts + e] + 0.5) / (sum + 0.5 * kExperts));
        }
    if (ctx.cpu && ctx.cold_rank && sz.cpu_max_rows > 0) {
        const size_t t = static_cast<size_t>(std::min(sz.cpu_max_rows, sz.max_rows));
        const unsigned mapped = cudaHostAllocMapped | cudaHostAllocPortable;
        CK(cudaHostAlloc(reinterpret_cast<void**>(&m.rq), t * kHidden, mapped));
        CK(cudaHostAlloc(reinterpret_cast<void**>(&m.rc), t * (kHidden / 16) * 4, mapped));
        CK(cudaHostAlloc(reinterpret_cast<void**>(&m.rs), t * (kHidden / 16) * 4, mapped));
        CK(cudaHostAlloc(reinterpret_cast<void**>(&m.ry), t * kHidden * 4, mapped));
        CK(cudaHostAlloc(reinterpret_cast<void**>(&m.rdone), 64, mapped));
        CK(cudaHostAlloc(reinterpret_cast<void**>(&m.ids_h), t * kTopK * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc(reinterpret_cast<void**>(&m.wts_h), t * kTopK * 4, cudaHostAllocDefault));
        CK(cudaHostAlloc(reinterpret_cast<void**>(&m.cmap_h), t * kTopK * 4, cudaHostAllocDefault));
        *m.rdone = 0;
        CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m.rq_d), m.rq, 0));
        CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m.rc_d), m.rc, 0));
        CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m.rs_d), m.rs, 0));
        CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m.ry_d), m.ry, 0));
        CK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m.rdone_d), m.rdone, 0));
    }
    m.plan_chunk(sz.max_rows);   // every cold expert streamed until a chunk says otherwise
    return r;
}

uint64_t PrefillRunner::pinned_bytes(const Sizes& sz0, bool cores) {
    const Sizes sz = normal(sz0);
    uint64_t b = kPinnedArena + 4096;
    if (cores && sz.cpu_max_rows > 0)   // the cores' rows, as create() takes them
        b += static_cast<uint64_t>(std::min(sz.cpu_max_rows, sz.max_rows)) *
                 (kHidden + kHidden / 16 * 8ull + kHidden * 4ull + kTopK * 12ull) + 64;
    return b;
}

void PrefillRunner::point(const PrefillCtx& at) {
    PrefillCtx& c = impl_->c;
    c.ids = at.ids, c.conv = at.conv, c.ssm = at.ssm;
    c.kc = at.kc, c.vc = at.vc, c.k8 = at.k8, c.v8 = at.v8, c.ks = at.ks, c.vs = at.vs;
}

Result<void> PrefillRunner::run(int p0, int n, float* last_x) {
    Impl& m = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    // Equal chunks: every chunk streams all cold experts (~0.9 s), hidden behind its compute only when the chunk is
    // big enough. 8,300 tokens 2,600 tok/s against 8,192 + 108 rows' 2,440; 9.9K and 12.3K level within the noise.
    const int nchunks = (n + m.sz.max_rows - 1) / m.sz.max_rows;
    const int per = std::min(m.sz.max_rows, ((n + nchunks - 1) / nchunks + 63) / 64 * 64);
    for (int c = 0; c < n; c += per) {
        const int rows = std::min(per, n - c);
        FP4_TRY(m.chunk(p0 + c, rows, c + rows == n ? last_x : nullptr));
    }
    CK(cudaStreamSynchronize(m.c.stream));
    m.st.seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    m.collect();
    return {};
}

std::string PrefillRunner::report() const {
    const Impl& m = *impl_;
    std::string r;
    if (m.st.cpu_chunks > 0)
        r = std::format("cores' share: {} chunks, the last streamed {:.0f} % of the cold experts; cores {:.1f} us per row and "
                        "expert (measured)\n", m.st.cpu_chunks, 100 * m.st.cpu_stream_frac, m.row_us);
    if (!m.prof) return r;
    double total = 0;
    for (double v : m.ph_ms) total += v;
    r += std::format("prompt path phases (stream time, {:.1f} ms in all):\n", total);
    for (int i = 0; i < ph_count; ++i)
        if (m.ph_ms[i] > 0) r += std::format("  {:<13} {:9.1f} ms  {:5.1f} %\n", kPhaseName[i], m.ph_ms[i], 100 * m.ph_ms[i] / total);
    return r;
}

std::vector<std::pair<uint64_t, uint64_t>> PrefillRunner::idle_ranges(const Sizes& sz0, int max_ctx) {
    const Sizes sz = normal(sz0);
    const Layout l = layout(sz, max_ctx);
    std::vector<std::pair<uint64_t, uint64_t>> r;
    auto add = [&](uint64_t a, uint64_t b) {
        if (b > a) r.push_back({a, b - a});
    };
    const uint64_t xbc_end = l.u + l.u_xbc + al(static_cast<uint64_t>(kMaxRows) * kMConv * 4);   // rollback()'s rows
    add(l.x, l.u + l.u_xbc);
    add(xbc_end, l.staging);
    add(l.staging + al(kConvBytes + kSsmBytes), l.zx_keep);   // past the state copy: the slots and attention's scratch
    if (sz.f8) add(l.q8, sz.i8 ? l.tops : l.total);
    return r;
}

Result<void> PrefillRunner::run_small(int p0, int n) {
    Impl& m = *impl_;
    if (n < 1 || n > kMaxRows || !m.c.job) return fail("verify step of {} rows", n);
    if (static_cast<uint64_t>(m.sz.slots) * kExpertBytes < kConvBytes + kSsmBytes)
        return fail("verify steps need {} staging slots for the state copy", (kConvBytes + kSsmBytes + kExpertBytes - 1) / kExpertBytes);
    CK(cudaMemcpyAsync(m.staging, m.c.conv, kConvBytes, cudaMemcpyDeviceToDevice, m.c.stream));
    CK(cudaMemcpyAsync(m.staging + kConvBytes, m.c.ssm, kSsmBytes, cudaMemcpyDeviceToDevice, m.c.stream));
    const auto t0 = std::chrono::steady_clock::now();
    m.small = true;
    Result<void> r = m.chunk(p0, n, nullptr);
    m.small = false;
    ++m.st.small;
    m.st.small_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return r;
}

const float* PrefillRunner::hidden() const { return impl_->x; }
uint8_t* PrefillRunner::state_copy() const {
    return static_cast<uint64_t>(impl_->sz.slots) * kExpertBytes >= kConvBytes + kSsmBytes ? impl_->staging : nullptr;
}
float* PrefillRunner::zx_keep() const { return impl_->zx_keep; }

void PrefillRunner::rollback(int rows) {
    Impl& m = *impl_;
    cudaMemcpyAsync(m.c.conv, m.staging, kConvBytes, cudaMemcpyDeviceToDevice, m.c.stream);
    cudaMemcpyAsync(m.c.ssm, m.staging + kConvBytes, kSsmBytes, cudaMemcpyDeviceToDevice, m.c.stream);
    for (int l = 0; l < kLayers; ++l) {
        if (layer_kind(l) != Kind::mamba) continue;
        const int ls = layer_slot(l);
        const LayerW& L = m.c.layers[l];
        const float* z = m.zx_keep + static_cast<size_t>(ls) * kMaxRows * kMInProj;
        float* conv = m.c.conv + static_cast<size_t>(ls) * kMConv * 3;
        float* ssm = m.c.ssm + static_cast<size_t>(ls) * kMHeads * kMHeadDim * kMState;
        mamba_conv_rows(L.mw, z, rows, conv, m.xbc, m.c.stream);
        mamba_scan_rows(L.mw, z, m.xbc, rows, ssm, m.c.stream);
    }
}

void PrefillRunner::exact_parts(int parts) { impl_->exact = parts; }

int PrefillRunner::wide_rows() const { return impl_->wide_cap; }

Result<void> PrefillRunner::run_wide(int p0, int n) {
    Impl& m = *impl_;
    if (n < 1 || n > m.wide_cap) return fail("a wide verify step of {} rows (at most {})", n, m.wide_cap);
    CK(cudaMemcpyAsync(m.wide_state, m.c.conv, kConvBytes, cudaMemcpyDeviceToDevice, m.c.stream));
    CK(cudaMemcpyAsync(m.wide_state + kConvBytes, m.c.ssm, kSsmBytes, cudaMemcpyDeviceToDevice, m.c.stream));
    m.wide = true;
    Result<void> r = m.chunk(p0, n, nullptr);
    m.wide = false;
    return r;
}

void PrefillRunner::rollback_wide(int rows) {
    Impl& m = *impl_;
    cudaStream_t s = m.c.stream;
    cudaMemcpyAsync(m.c.conv, m.wide_state, kConvBytes, cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(m.c.ssm, m.wide_state + kConvBytes, kSsmBytes, cudaMemcpyDeviceToDevice, s);
    for (int l = 0; l < kLayers; ++l) {
        if (layer_kind(l) != Kind::mamba) continue;
        const int ls = layer_slot(l);
        const LayerW& L = m.c.layers[l];
        cudaMemcpy2DAsync(m.zx + kMInner, kMInProj * 4, m.wide_keep + static_cast<size_t>(ls) * m.wide_cap * kWideKeep, kWideKeep * 4,
                          kWideKeep * 4, static_cast<size_t>(rows), cudaMemcpyDeviceToDevice, s);
        mamba_conv_rows(L.mw, m.zx, rows, m.c.conv + static_cast<size_t>(ls) * kMConv * 3, m.xbc, s);
        mamba_scan_rows(L.mw, m.zx, m.xbc, rows, m.c.ssm + static_cast<size_t>(ls) * kMHeads * kMHeadDim * kMState, s);
    }
}

int PrefillRunner::head_rows() const {
    return static_cast<int>(std::min<uint64_t>(impl_->u_bytes / (kVocab * 4ull), static_cast<uint64_t>(impl_->wide_cap)));
}

const float* PrefillRunner::head(const float* norm, const R8& lm_head, int r0, int r) {
    Impl& m = *impl_;
    float* y = m.xn;   // the start of u
    rmsnorm_rows(m.x + static_cast<size_t>(r0) * kHidden, norm, r, nullptr, m.xh, m.c.stream);
    gemm_r8(lm_head, m.xh, kHidden, r, y, kVocab, GemmEpi::store_f32, m.c.stream, GemmAcc::f32);
    return y;
}

const PrefillRunner::Stats& PrefillRunner::stats() const { return impl_->st; }

}  // namespace fp4::nh
