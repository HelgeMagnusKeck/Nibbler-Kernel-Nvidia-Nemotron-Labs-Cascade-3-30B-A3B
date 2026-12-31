// dflash.cpp - loading a drafter and running it (dflash.h): BF16 matrices to R8 (4 bits, the target's own form; the
// drafts kept stay the same: DFlash 2 1.72 / 2.44 of 7 against 1.73 / 2.44 in BF16, DSpark 1.21 against 1.22), DSpark's
// 4-bit ones as they are, one CUDA graph per pass, and the bookkeeping of which positions the rings hold.
#include "names.h"
#include "nh/dflash/dflash.h"

#ifdef _WIN32
#include <windows.h>
#else
#include "sys/linux.h"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "sdk/json/json.h"
#include "model/model.h"
#include "nh/gemm/gemm.h"
#include "nh/machine.h"
#include "nh/quant.h"
#include "nh/dflash/screen_k.h"

namespace fp4::nh {

using namespace df;

namespace {

Result<void> ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) return fail("the drafter, {}: {}", what, cudaGetErrorString(e));
    return {};
}
#define CK(x) FP4_TRY(ck((x), #x))

constexpr int kPiece = 512;   // rows of a prompt per product

void parallel(int n, const std::function<void(int)>& fn) {
    std::atomic<int> next{0};
    std::vector<std::thread> th;
    for (int t = 0; t < std::min(n, 16); ++t)
        th.emplace_back([&] {
            for (int i; (i = next.fetch_add(1)) < n;) fn(i);
        });
    for (auto& t : th) t.join();
}

#ifdef _WIN32
struct MappedFile {
    HANDLE file = INVALID_HANDLE_VALUE, map = nullptr;
    const uint8_t* base = nullptr;
    ~MappedFile() {
        if (base) UnmapViewOfFile(base);
        if (map) CloseHandle(map);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
    bool open(const std::filesystem::path& p) {
        file = CreateFileW(p.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (map) base = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
        return base != nullptr;
    }
};
#else
using sys::MappedFile;
#endif

}  // namespace

Result<Form> DFlash::check(const std::filesystem::path& dir) {
    std::ifstream f(dir / "config.json", std::ios::binary);
    if (std::error_code ec; f && !std::filesystem::exists(dir / "model.safetensors", ec)) return fail("no model.safetensors in {}", dir.string());
    if (!f) return fail("no config.json in {}", dir.string());
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    json::Document doc;
    if (!doc.parse(text, {.max_depth = 16, .max_nodes = 1u << 14})) return fail("{}: config.json is not JSON", dir.string());
    const json::Value& c = doc.root();
    const json::Value& d = c["dflash_config"];
    auto is = [](const json::Value& v, double want) { return v.as_double() == want; };
    auto fits = [&](const Sizes& z) {
        bool ok = is(c["hidden_size"], kHidden) && is(c["num_hidden_layers"], z.layers) && is(c["intermediate_size"], z.inter) &&
                  is(c["num_attention_heads"], kQHeads) && is(c["num_key_value_heads"], kKVHeads) && is(c["head_dim"], kHeadDim) &&
                  is(c["block_size"], kDBlock) && is(c["vocab_size"], kVocab) && is(c["sliding_window"], z.window) &&
                  is(c["rope_theta"], z.theta) && is(d["mask_token_id"], kDMask) && d["target_layer_ids"].size() == kDTaps;
        for (int k = 0; ok && k < kDTaps; ++k) ok = is(d["target_layer_ids"][static_cast<size_t>(k)], kDTapLayer[k]);
        return ok;
    };
    if (fits(kSizes<Form::dflash2>) && is(d["selector_top_k"], kDTop) && is(d["selector_rank"], kSizes<Form::dflash2>.rank) &&
        is(d["conv_kernel_size"], 2) && is(d["conv_group_size"], 16))
        return Form::dflash2;
    if (fits(kSizes<Form::dspark>) && is(c["markov_rank"], kSizes<Form::dspark>.rank) && c["markov_head_type"].as_string() == "vanilla" &&
        d["causal"].as_bool() && c["attention_sink_bias"].as_bool() && !c["sample_from_anchor"].as_bool())
        return Form::dspark;
    return fail("{} is neither of the drafters this server knows (latencylabs Nemotron-Labs-Cascade-3-30B-A3B-DFlash2: 5 layers, "
                "MLP 4096; NVIDIA Nemotron-3.5-Lightning-30B-A3B-NVFP4-DSpark: 6 layers, MLP 6144)", dir.string());
}

DFlash::~DFlash() {
    for (const Slot& q : slot_) {
        if (q.pass) cudaGraphExecDestroy(q.pass);
        if (q.commit) cudaGraphExecDestroy(q.commit);
    }
    for (cudaGraphExec_t g : many_)
        if (g) cudaGraphExecDestroy(g);
    if (mem_) cudaFree(mem_);
    if (books_) cudaFreeHost(books_);
    if (in_) cudaFreeHost(in_);
    if (out_) cudaFreeHost(out_);
    if (many_in_) cudaFreeHost(many_in_);
}

// One block of memory, laid out twice: first to count (mem_ still null), then to place.
uint64_t DFlash::lay() {
    uint64_t used = 0;
    auto take = [&](auto*& p, uint64_t count) {
        using T = std::remove_reference_t<decltype(*p)>;
        if (mem_) p = reinterpret_cast<std::remove_const_t<T>*>(mem_ + used);
        used += (count * sizeof(T) + 255) & ~uint64_t(255);
    };
    auto take_r8 = [&](Prod& m, int n, int k) {
        m.n = n;
        take(m.nib, r8_nib_bytes(n, k));
        take(m.scl, r8_scl_bytes(n, k));
    };
    const bool conv = form_ == Form::dflash2;
    const int layers = z_.layers;
    for (Layer& l : std::span(l_).first(static_cast<size_t>(layers))) {
        if (conv) take_r8(l.kpa, kDDyn, kHidden);
        take_r8(l.q, kQDim, kHidden);
        take_r8(l.o, kHidden, kQDim);
        if (conv) take_r8(l.kpm, kDDyn, kHidden);
        take_r8(l.gu, 2 * z_.inter, kHidden);
        take_r8(l.down, kHidden, z_.inter);
        take(l.norm_in, kHidden);
        take(l.norm_post, kHidden);
        take(l.qn, kHeadDim);
        if (conv) {
            take(l.base_a, 4 * kHidden);
            take(l.base_m, 4 * kHidden);
        } else {
            take(l.sink, kQHeads);
        }
    }
    // fc: one matrix per tap, side by side, so a prompt can take them one at a time
    fc_.n = kHidden;
    take(fc_.nib, kDTaps * r8_nib_bytes(kHidden, kHidden));
    take(fc_.scl, kDTaps * r8_scl_bytes(kHidden, kHidden));
    take_r8(kv_all_, layers * kDKv, kHidden);
    if (conv) take_r8(hproj_, z_.rank, kHidden);
    if (kDScreen) {
        take_r8(dims_, kDDims, kHidden);
        take_r8(screen_, kVocab, kDDims);
    }
    take(norm_ctx_, kHidden);
    take(norm_, kHidden);
    take(kn_, layers * kHeadDim);
    take(freq_, kHeadDim / 2);
    take(ctl_, 1);
    take(taps_, slot_.size() * kDTapHalves);
    take(rings_, slot_.size() * slot_rings());
    // what a pass works in: 8 rows a block
    const uint64_t blocks = slot_.size() > 1 ? static_cast<uint64_t>(many_blocks(static_cast<int>(slot_.size()))) : 1;
    const uint64_t rows = blocks * kDBlock, drafts = blocks > 1 || kDScreen ? rows : kDDrafts;
    take(tab_, 1);
    take(resid_, rows * kHidden);
    if (conv) take(dyn_, kDSplitsDyn * rows * kDDyn);
    take(qf_, rows * kQDim);
    take(kvf_, rows * kDKv);
    take(o_, kDSplitsOut * rows * kHidden);
    take(part_, static_cast<uint64_t>(z_.splits()) * kKVHeads * rows * kDPart);
    take(logits_, drafts * kDHead);
    if (conv) take(g_, drafts * z_.rank);
    if (kDScreen) {
        take(dimsf_, kDSplitsDims * rows * kDDims);
        take(dimsh_, rows * kDDims);
    }
    constexpr uint64_t kTried = kDScreen ? kDTried : kDChunks * kDTop;
    take(cv_, drafts * kTried);
    take(ci_, drafts * kTried);
    take(val_, drafts * kDTop);
    take(cid_, drafts * kDTop);
    take(ctx_, kDTaps * rows * kHidden);
    take(ckv_, rows * layers * kDKv);
    take(x_, rows * kHidden);
    if (conv) take(y_, rows * kHidden);
    take(cx_, rows * kHidden);
    take(qh_, rows * kQDim);
    take(att_, rows * kQDim);
    take(act_, rows * z_.inter);
    static_assert(kDCommit == kDBlock);
    take(acc_, static_cast<uint64_t>(z_.window) * kHidden);
    take(pkv_, static_cast<uint64_t>(kPiece) * layers * kDKv);
    take(ph_, static_cast<uint64_t>(kPiece) * kHidden);
    return used;
}

uint64_t DFlash::gpu_bytes(Form f, int slots) { return DFlash(f, slots).lay(); }
uint64_t DFlash::host_bytes(Form f) {   // two bytes a value
    return (2 * static_cast<uint64_t>(sizes_of(f).rank) + (f == Form::dspark ? kHidden : 0)) * kVocab * 2;
}

// The drafter's file while it is read, and the ways its tensors go to the GPU.
struct DFlash::Files {
    std::vector<MappedFile> files;
    model::TensorIndex index;
    std::vector<uint8_t> tmp, out;

    const uint8_t* find(const std::string& name, model::DType type, int64_t count) const {
        const auto* t = index.find(name);
        return t && t->dtype == type && t->elements() == count ? files[t->file].base + t->offset : nullptr;
    }
    static Result<void> missing(const std::string& name) { return fail("the drafter's tensor {} is missing or not of the expected size and type", name); }

    // Rows of BF16 [n][k] parts -> one R8 matrix; `turns`: the parts' groups of 8 rows in turn instead of one after the
    // other.
    struct Part { std::string name; int n; };
    Result<void> put(Prod& m, const std::vector<Part>& parts, int k, bool turns) {
        std::vector<const uint16_t*> w;
        for (const Part& p : parts) {
            w.push_back(reinterpret_cast<const uint16_t*>(find(p.name, model::DType::bf16, static_cast<int64_t>(p.n) * k)));
            if (!w.back()) return missing(p.name);
        }
        float amax = 0;
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            std::vector<float> mx(16);
            parallel(16, [&](int i) {
                const int64_t total = static_cast<int64_t>(parts[pi].n) * k, a = total * i / 16, b = total * (i + 1) / 16;
                mx[static_cast<size_t>(i)] = bf16_absmax(w[pi] + a, b - a);
            });
            amax = std::max(amax, *std::max_element(mx.begin(), mx.end()));
        }
        m.gscale = nvfp4_gscale(amax);
        out.resize(r8_bytes(m.n, k));
        int base = 0;   // groups before this part
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            const int n = parts[pi].n;
            tmp.resize(r8_bytes(n, k));
            uint8_t *tn = tmp.data(), *ts = tn + r8_nib_bytes(n, k);
            parallel(n / 8, [&](int g) {
                quant_bf16_r8(w[pi], n, k, m.gscale, 8 * g, 8 * g + 8, tn, ts);
                place(m, k, g, turns ? g * static_cast<int>(parts.size()) + static_cast<int>(pi) : base + g, tn, ts);
            });
            base += n / 8;
        }
        return send(m, k);
    }
    // Stored 4-bit [n][k] parts -> one R8 matrix, their groups of 8 rows in turn; gscale: each part's own.
    Result<void> put_stored(Prod& m, const std::vector<Part>& parts, int k, float* gscale) {
        out.resize(r8_bytes(m.n, k));
        for (size_t pi = 0; pi < parts.size(); ++pi) {
            const auto [name, n] = parts[pi];
            const uint8_t *w = nullptr, *scl = nullptr;
            FP4_TRY(stored(name, n, k, w, scl, gscale[pi]));
            tmp.resize(r8_bytes(n, k));
            uint8_t *tn = tmp.data(), *ts = tn + r8_nib_bytes(n, k);
            parallel(n / 8, [&](int g) {
                const size_t r = static_cast<size_t>(8 * g);
                repack_nvfp4_r8(w + r * (static_cast<size_t>(k) / 2), scl + r * (static_cast<size_t>(k) / 16), 8, k,
                                tn + r8_nib_bytes(8 * g, k), ts + r8_scl_bytes(8 * g, k));
                place(m, k, g, g * static_cast<int>(parts.size()) + static_cast<int>(pi), tn, ts);
            });
        }
        m.gscale = gscale[0];
        return send(m, k);
    }
    // A 4-bit tensor of the file: its codes [n][k / 2], block scales [n][k / 16] and matrix scale.
    Result<void> stored(const std::string& name, int n, int k, const uint8_t*& w, const uint8_t*& scl, float& gscale) const {
        const int64_t count = static_cast<int64_t>(n) * k;
        w = find(name, model::DType::u8, count / 2);
        scl = find(name + "_scale", model::DType::f8_e4m3, count / 16);
        const uint8_t* g = find(name + "_scale_2", model::DType::f32, 1);
        if (!w || !scl || !g) return missing(name);
        std::memcpy(&gscale, g, 4);
        return {};
    }
    Result<void> put_f32(const float* dst, const std::string& name, int count) const {
        const auto* w = reinterpret_cast<const uint16_t*>(find(name, model::DType::bf16, count));
        if (!w) return missing(name);
        std::vector<float> h(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) h[static_cast<size_t>(i)] = bf16_to_f32(w[i]);
        CK(cudaMemcpy(const_cast<float*>(dst), h.data(), h.size() * 4, cudaMemcpyHostToDevice));
        return {};
    }
    Result<void> copy_bf16(uint16_t* dst, const std::string& name, int64_t count) const {
        const auto* w = reinterpret_cast<const uint16_t*>(find(name, model::DType::bf16, count));
        if (!w) return missing(name);
        parallel(16, [&](int i) {
            const int64_t a = count * i / 16, b = count * (i + 1) / 16;
            std::memcpy(dst + a, w + a, static_cast<size_t>(b - a) * 2);
        });
        return {};
    }

private:
    // Group g of a part (tn, ts) as group `to` of the matrix in `out`.
    void place(const Prod& m, int k, int g, int to, const uint8_t* tn, const uint8_t* ts) {
        const size_t gn = static_cast<size_t>(k / 16) * kR8Block, gs = static_cast<size_t>(k / 16) * kR8Scales;
        std::memcpy(out.data() + static_cast<size_t>(to) * gn, tn + static_cast<size_t>(g) * gn, gn);
        std::memcpy(out.data() + r8_nib_bytes(m.n, k) + static_cast<size_t>(to) * gs, ts + static_cast<size_t>(g) * gs, gs);
    }
    Result<void> send(const Prod& m, int k) const {
        CK(cudaMemcpy(const_cast<uint8_t*>(m.nib), out.data(), r8_nib_bytes(m.n, k), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(const_cast<uint8_t*>(m.scl), out.data() + r8_nib_bytes(m.n, k), r8_scl_bytes(m.n, k), cudaMemcpyHostToDevice));
        return {};
    }
};

Result<std::unique_ptr<DFlash>> DFlash::load(const std::filesystem::path& dir, cudaStream_t s, int slots) {
    const auto form = check(dir);
    if (!form) return std::unexpected(form.error());
    auto idx = model::TensorIndex::open(dir);
    if (!idx) return std::unexpected(idx.error());
    Files f{.files = std::vector<MappedFile>(idx->files().size()), .index = std::move(*idx)};
    for (size_t i = 0; i < f.files.size(); ++i)
        if (!f.files[i].open(f.index.files()[i])) return fail("cannot read {}", f.index.files()[i].string());

    std::unique_ptr<DFlash> d(new DFlash(*form, slots));
    d->s_ = s;
    const uint64_t bytes = d->lay();
    CK(cudaMalloc(&d->mem_, bytes));
    CK(cudaMemset(d->mem_, 0, bytes));
    d->lay();
    const int layers = d->z_.layers;

    std::vector<Files::Part> kv;
    for (int i = 0; i < layers; ++i) {   // what both have
        Layer& l = d->l_[i];
        const std::string p = "layers." + std::to_string(i) + ".";
        FP4_TRY(f.put(l.q, {{p + "self_attn.q_proj.weight", kQDim}}, kHidden, false));
        FP4_TRY(f.put(l.o, {{p + "self_attn.o_proj.weight", kHidden}}, kQDim, false));
        FP4_TRY(f.put_f32(l.norm_in, p + "input_layernorm.weight", kHidden));
        FP4_TRY(f.put_f32(l.norm_post, p + "post_attention_layernorm.weight", kHidden));
        FP4_TRY(f.put_f32(l.qn, p + "self_attn.q_norm.weight", kHeadDim));
        FP4_TRY(f.put_f32(d->kn_ + i * kHeadDim, p + "self_attn.k_norm.weight", kHeadDim));
        kv.push_back({p + "self_attn.k_proj.weight", kKVDim});
        kv.push_back({p + "self_attn.v_proj.weight", kKVDim});
    }
    FP4_TRY(f.put(d->kv_all_, kv, kHidden, false));
    for (int i = 0; i < layers; ++i) {   // the block's own keys and values: the layer's rows of kv_all
        Prod& m = d->l_[i].kv;
        m = d->kv_all_;
        m.n = kDKv;
        m.nib += r8_nib_bytes(i * kDKv, kHidden);
        m.scl += r8_scl_bytes(i * kDKv, kHidden);
    }
    FP4_TRY(f.put_f32(d->norm_ctx_, "hidden_norm.weight", kHidden));
    FP4_TRY(f.put_f32(d->norm_, "norm.weight", kHidden));
    {
        double q[kHeadDim / 2];
        for (int i = 0; i < kHeadDim / 2; ++i) q[i] = std::pow(d->z_.theta, -2.0 * i / kHeadDim);
        CK(cudaMemcpy(const_cast<double*>(d->freq_), q, sizeof q, cudaMemcpyHostToDevice));
    }
    // The tables of which a pass reads a few rows stay in system memory.
    CK(cudaHostAlloc(reinterpret_cast<void**>(&d->books_), host_bytes(*form), cudaHostAllocMapped | cudaHostAllocPortable));
    FP4_TRY(*form == Form::dflash2 ? d->load_dflash2(f) : d->load_dspark(f));

    CK(cudaHostAlloc(reinterpret_cast<void**>(&d->in_), sizeof(In), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&d->out_), kDMany * sizeof(Out), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostAlloc(reinterpret_cast<void**>(&d->many_in_), sizeof(ManyIn), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(d->in_, 0, sizeof(In));
    std::memset(d->out_, 0, kDMany * sizeof(Out));
    std::memset(d->many_in_, 0, sizeof(ManyIn));
    return d;
}

Result<void> DFlash::load_dflash2(Files& f) {
    for (int i = 0; i < z_.layers; ++i) {
        Layer& l = l_[i];
        const std::string p = "layers." + std::to_string(i) + ".";
        FP4_TRY(f.put(l.kpa, {{p + "attention_conv.kernel_projection.weight", kDDyn}}, kHidden, false));
        FP4_TRY(f.put(l.kpm, {{p + "mlp_conv.kernel_projection.weight", kDDyn}}, kHidden, false));
        FP4_TRY(f.put(l.gu, {{p + "mlp.gate_proj.weight", z_.inter}, {p + "mlp.up_proj.weight", z_.inter}}, kHidden, true));
        l.up_scale = l.gu.gscale;
        FP4_TRY(f.put(l.down, {{p + "mlp.down_proj.weight", kHidden}}, z_.inter, false));
        FP4_TRY(f.put_f32(l.base_a, p + "attention_conv.base_kernel", 4 * kHidden));
        FP4_TRY(f.put_f32(l.base_m, p + "mlp_conv.base_kernel", 4 * kHidden));
    }
    FP4_TRY(f.put(hproj_, {{"candidate_selector.hidden_projection.weight", z_.rank}}, kHidden, false));
    {   // fc [kHidden][kDTaps * kHidden]: columns of one tap at a time, one scale for all
        constexpr int64_t kCount = static_cast<int64_t>(kHidden) * kDTaps * kHidden;
        const auto* w = reinterpret_cast<const uint16_t*>(f.find("fc.weight", model::DType::bf16, kCount));
        if (!w) return Files::missing("fc.weight");
        fc_.gscale = nvfp4_gscale(bf16_absmax(w, kCount));
        std::vector<uint16_t> col(static_cast<size_t>(kHidden) * kHidden);
        const uint64_t nb = r8_nib_bytes(kHidden, kHidden), sb = r8_scl_bytes(kHidden, kHidden);
        f.out.resize(nb + sb);
        for (int k = 0; k < kDTaps; ++k) {
            parallel(kHidden / 8, [&](int g) {
                for (int r = 8 * g; r < 8 * g + 8; ++r)
                    std::memcpy(col.data() + static_cast<size_t>(r) * kHidden, w + (static_cast<size_t>(r) * kDTaps + k) * kHidden, kHidden * 2);
                quant_bf16_r8(col.data(), kHidden, kHidden, fc_.gscale, 8 * g, 8 * g + 8, f.out.data(), f.out.data() + nb);
            });
            CK(cudaMemcpy(const_cast<uint8_t*>(fc_.nib) + k * nb, f.out.data(), nb, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(const_cast<uint8_t*>(fc_.scl) + k * sb, f.out.data() + nb, sb, cudaMemcpyHostToDevice));
        }
    }
    const int64_t book = static_cast<int64_t>(kVocab) * z_.rank;   // a pass reads 7 x 17 rows of 512 bytes of their 134 MB
    FP4_TRY(f.copy_bf16(books_, "candidate_selector.predecessor_codebook", book));
    return f.copy_bf16(books_ + book, "candidate_selector.successor_codebook", book);
}

// fc, the MLPs and the pair table's right side are 4-bit in the file and stay as they are (the last as the BF16 values
// they stand for: a walk reads single rows of it).
Result<void> DFlash::load_dspark(Files& f) {
    for (int i = 0; i < z_.layers; ++i) {
        Layer& l = l_[i];
        const std::string p = "layers." + std::to_string(i) + ".";
        float two[2], one[1];
        FP4_TRY(f.put_stored(l.gu, {{p + "mlp.gate_proj.weight", z_.inter}, {p + "mlp.up_proj.weight", z_.inter}}, kHidden, two));
        l.up_scale = two[1];
        FP4_TRY(f.put_stored(l.down, {{p + "mlp.down_proj.weight", kHidden}}, z_.inter, one));
        FP4_TRY(f.put_f32(l.sink, p + "self_attn.attention_sink_bias", kQHeads));
    }
    {   // fc: columns of one tap at a time
        const uint8_t *w = nullptr, *scl = nullptr;
        FP4_TRY(f.stored("fc.weight", kHidden, kDTaps * kHidden, w, scl, fc_.gscale));
        constexpr size_t kW = kHidden / 2, kS = kHidden / 16;
        const uint64_t nb = r8_nib_bytes(kHidden, kHidden), sb = r8_scl_bytes(kHidden, kHidden);
        f.out.resize(nb + sb);
        for (size_t k = 0; k < kDTaps; ++k) {
            parallel(kHidden / 8, [&](int g) {
                uint8_t cw[8 * kW], cs[8 * kS];
                for (size_t r = 0; r < 8; ++r) {
                    const size_t part = (8 * static_cast<size_t>(g) + r) * kDTaps + k;
                    std::memcpy(cw + r * kW, w + part * kW, kW);
                    std::memcpy(cs + r * kS, scl + part * kS, kS);
                }
                repack_nvfp4_r8(cw, cs, 8, kHidden, f.out.data() + r8_nib_bytes(8 * g, kHidden), f.out.data() + nb + r8_scl_bytes(8 * g, kHidden));
            });
            CK(cudaMemcpy(const_cast<uint8_t*>(fc_.nib) + k * nb, f.out.data(), nb, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(const_cast<uint8_t*>(fc_.scl) + k * sb, f.out.data() + nb, sb, cudaMemcpyHostToDevice));
        }
    }
    const int rank = z_.rank;
    const int64_t book = static_cast<int64_t>(kVocab) * rank;   // a pass reads 7 x 17 rows of 1 KB of their 268 MB
    FP4_TRY(f.copy_bf16(books_, "markov_head.markov_w1.weight", book));
    {
        const uint8_t *w = nullptr, *scl = nullptr;
        float gscale = 0;
        FP4_TRY(f.stored("markov_head.markov_w2.weight", kVocab, rank, w, scl, gscale));
        parallel(kVocab / 1024, [&](int part) {
            for (size_t r = 1024 * static_cast<size_t>(part); r < 1024 * static_cast<size_t>(part + 1); ++r)
                for (int c = 0; c < rank; ++c) {
                    const size_t at = r * static_cast<size_t>(rank) + static_cast<size_t>(c);
                    const int code = (w[at / 2] >> (4 * (at & 1))) & 15;
                    books_[static_cast<size_t>(book) + at] = f32_to_bf16(e2m1_to_f32(static_cast<uint8_t>(code)) * e4m3_to_f32(scl[at / 16]) * gscale);
                }
        });
    }
    return f.copy_bf16(books_ + 2 * book, "embed_tokens.weight", static_cast<int64_t>(kVocab) * kHidden);   // a pass reads two rows
}

namespace {
template <class T> T* dev(T* p) {
    T* d = nullptr;
    cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), p, 0);
    return d;
}
}  // namespace

// Behind a stage's launches, when profile() captures.
void DFlash::mark(const char* what, cudaStream_t s) {
    if (!stamps_) return;
    stamp(stamps_ + stages_.size(), s);
    stages_.push_back(what);
}

const uint16_t* DFlash::embedding() const {
    return form_ == Form::dflash2 ? t_.emb : dev(books_) + 2 * static_cast<size_t>(kVocab) * z_.rank;
}

// The waiting taps' rows into every layer's ring.
void DFlash::enqueue_commit(cudaStream_t s) {
    Prod m = fc_;
    m.y = ctx_, m.ldy = kHidden;
    prod8_taps(m, taps(), ctl_, s);
    mark("commit fc", s);
    norm_rows(ctx_, norm_ctx_, kDCommit, cx_, s, kDTaps);
    mark("commit norm", s);
    m = kv_all_;
    m.y = ckv_, m.ldy = z_.layers * kDKv;
    prod8(m, nullptr, kHidden, cx_, kHidden, kDCommit, s);
    mark("commit kv", s);
    Heads h;
    h.kv = ckv_, h.ldkv = z_.layers * kDKv, h.kn = kn_, h.ring = rings(), h.layers = z_.layers, h.ctl = ctl_, h.freq = freq_;
    heads_context(h, kDCommit, s);
    mark("commit heads", s);
}

void DFlash::enqueue_pass(cudaStream_t s) {
    begin(dev(in_), ids(), t_.pos, embedding(), l_[0].norm_in, ctl_, resid_, x_, s);
    mark("begin", s);
    enqueue_commit(s);
    auto to = [](Prod m, float* y, int ldy, int splits = 1) {
        m.y = y, m.ldy = ldy, m.splits = splits;
        return m;
    };
    const bool conv = form_ == Form::dflash2;
    const uint16_t* in = conv ? y_ : x_;   // what a layer's matrices read: behind the convolution, or the normed rows
    for (int i = 0; i < z_.layers; ++i) {
        const Layer& l = l_[i];
        const float* next = i + 1 < z_.layers ? l_[i + 1].norm_in : norm_;
        uint16_t* ring = rings() + i * kDRingHalves;
        if (conv) {
            prod8(to(l.kpa, dyn_, kDDyn, kDSplitsDyn), nullptr, kHidden, x_, kHidden, kDBlock, s);
            mark("conv kernels", s);
            conv_in(x_, dyn_, l.base_a, y_, s);
            mark("conv in", s);
        }
        const Prod kv = to(l.kv, kvf_, kDKv);
        prod8(to(l.q, qf_, kQDim), &kv, kHidden, in, kHidden, kDBlock, s);
        mark("qkv", s);
        Heads h;
        h.q = qf_, h.kv = kvf_, h.ldkv = kDKv, h.qn = l.qn, h.kn = kn_ + i * kHeadDim, h.qo = qh_, h.ring = ring, h.ctl = ctl_, h.freq = freq_;
        heads_block(h, s);
        mark("heads", s);
        attend(form_, qh_, ring, ctl_, part_, s);
        mark("attention", s);
        attend_merge(form_, part_, l.sink, ctl_, att_, s);
        mark("attention merge", s);
        prod8(to(l.o, o_, kHidden, kDSplitsOut), nullptr, kQDim, att_, kQDim, kDBlock, s);
        mark("o", s);
        if (conv) {
            conv_out(o_, dyn_, l.base_a, l.norm_post, resid_, x_, s);
            mark("conv out + norm", s);
            prod8(to(l.kpm, dyn_, kDDyn, kDSplitsDyn), nullptr, kHidden, x_, kHidden, kDBlock, s);
            mark("conv kernels", s);
            conv_in(x_, dyn_, l.base_m, y_, s);
            mark("conv in", s);
        } else {
            add_out(o_, l.norm_post, resid_, x_, kDBlock, s);
            mark("sum + norm", s);
        }
        prod8_gate(l.gu, l.up_scale, kHidden, in, kHidden, act_, z_.inter, s);
        mark("gate up", s);
        prod8(to(l.down, o_, kHidden, kDSplitsOut), nullptr, z_.inter, act_, z_.inter, kDBlock, s);
        mark("down", s);
        if (conv) conv_out(o_, dyn_, l.base_m, next, resid_, x_, s);
        else add_out(o_, next, resid_, x_, kDBlock, s);
        mark(conv ? "conv out + norm" : "sum + norm", s);
    }
    const uint16_t* books = dev(books_);
    if constexpr (kDScreen) {
        enqueue_screen(1, s);
        walk(form_, val_ + kDTop, cid_ + kDTop, conv ? g_ + z_.rank : nullptr, books, books + static_cast<size_t>(kVocab) * z_.rank, ids(), t_.pos,
             dev(out_), s);
        mark("walk", s);
        return;
    }
    const Prod g = to(hproj_, g_, z_.rank);
    prod8(to(head(), logits_, kDHead), conv ? &g : nullptr, kHidden, x_ + kHidden, kHidden, kDDrafts, s);
    mark("head", s);
    top_chunks(logits_, cv_, ci_, s);
    mark("top 16 of chunks", s);
    top_merge(cv_, ci_, val_, cid_, s);
    mark("top 16", s);
    walk(form_, val_, cid_, g_, books, books + static_cast<size_t>(kVocab) * z_.rank, ids(), t_.pos, dev(out_), s);
    mark("walk", s);
}

Prod DFlash::head() const {
    Prod m;
    m.nib = t_.lm_head.nib, m.scl = t_.lm_head.scl, m.gscale = t_.lm_head.gscale, m.n = kDHead;
    return m;
}

// The 16 candidates of every row, and what DFlash 2's walk needs of it.
void DFlash::enqueue_screen(int n, cudaStream_t s) {
    if constexpr (kDScreen) {
        Prod d = dims_, g = hproj_;
        d.y = dimsf_, d.ldy = kDDims, d.splits = kDSplitsDims;
        g.y = g_, g.ldy = z_.rank;
        const Prod* second = form_ == Form::dflash2 ? &g : nullptr;
        if (n == 1) prod8(d, second, kHidden, x_, kHidden, kDBlock, s);
        else many_prod(d, second, kHidden, x_, kHidden, n, s);
        mark("head's directions", s);
        screen_inputs(dimsf_, dimsh_, n, s);
        mark("screen's inputs", s);
        screen(screen_.nib, screen_.scl, dimsh_, logits_, n, s);
        mark("screen", s);
        screen_try(logits_, head(), x_, cv_, ci_, n, s);
        mark("best of chunks", s);
        screen_top(cv_, ci_, val_, cid_, n, s);
        mark("top 16", s);
    } else {
        (void)n, (void)s;
    }
}

// The head on the directions: each of them is run through the head as if it were a hidden state.
Result<void> DFlash::make_screen() {
    if constexpr (kDScreen) {
        const uint64_t nb = r8_nib_bytes(kDDims, kHidden), sb = r8_scl_bytes(kDDims, kHidden);
        const auto *nib = reinterpret_cast<const uint8_t*>(kHeadDirections), *scl = nib + nb;
        std::memcpy(&dims_.gscale, scl + sb, 4);
        CK(cudaMemcpy(const_cast<uint8_t*>(dims_.nib), nib, nb, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(const_cast<uint8_t*>(dims_.scl), scl, sb, cudaMemcpyHostToDevice));
        std::vector<float> x(static_cast<size_t>(kDBlock) * kHidden);
        std::vector<uint16_t> w(static_cast<size_t>(kVocab) * kDDims);
        std::vector<float> y(static_cast<size_t>(kDBlock) * kVocab);
        Prod all = head();
        all.y = logits_, all.ldy = kVocab;
        for (int d = 0; d < kDDims; d += kDBlock) {
            for (int r = 0; r < kDBlock; ++r)
                for (int i = 0; i < kHidden; ++i)
                    x[static_cast<size_t>(r) * kHidden + static_cast<size_t>(i)] = r8_value(nib, scl, dims_.gscale, kHidden, d + r, i);
            CK(cudaMemcpyAsync(resid_, x.data(), x.size() * 4, cudaMemcpyHostToDevice, s_));
            to_half(resid_, kDBlock, x_, s_);
            prod8(all, nullptr, kHidden, x_, kHidden, kDBlock, s_);
            CK(cudaStreamSynchronize(s_));
            CK(cudaMemcpy(y.data(), logits_, y.size() * 4, cudaMemcpyDeviceToHost));
            // What all ids have in common does not change their order, but it is large and would coarsen the 4 bits.
            double mean[kDBlock] = {};
            parallel(kDBlock, [&](int r) {
                for (int id = 0; id < kVocab; ++id) mean[r] += y[static_cast<size_t>(r) * kVocab + static_cast<size_t>(id)];
                mean[r] /= kVocab;
            });
            parallel(16, [&](int part) {
                for (int id = kVocab / 16 * part; id < kVocab / 16 * (part + 1); ++id)
                    for (int r = 0; r < kDBlock; ++r)
                        w[static_cast<size_t>(screen_row(id)) * kDDims + static_cast<size_t>(d + r)] = f32_to_bf16(y[static_cast<size_t>(r) * kVocab + static_cast<size_t>(id)] - static_cast<float>(mean[r]));
            });
        }
        screen_.gscale = nvfp4_gscale(bf16_absmax(w.data(), static_cast<int64_t>(w.size())));
        std::vector<uint8_t> q(r8_bytes(kVocab, kDDims));
        const uint64_t codes = r8_nib_bytes(kVocab, kDDims);
        parallel(kVocab / 64, [&](int tile) {
            uint8_t n[kDTile * kDSteps * kR8Block], c[kDTile * kDSteps * kR8Scales];
            quant_bf16_r8(w.data() + static_cast<size_t>(tile) * 64 * kDDims, 64, kDDims, screen_.gscale, 0, 64, n, c);
            uint8_t *to = q.data() + static_cast<size_t>(tile) * sizeof n, *tc = q.data() + codes + static_cast<size_t>(tile) * sizeof c;
            for (size_t b = 0; b < kDSteps; ++b)
                for (size_t g = 0; g < kDTile; ++g) {
                    std::memcpy(to + (kDTile * b + g) * kR8Block, n + (g * kDSteps + b) * kR8Block, kR8Block);
                    std::memcpy(tc + (kDTile * b + g) * kR8Scales, c + (g * kDSteps + b) * kR8Scales, kR8Scales);
                }
        });
        CK(cudaMemcpy(const_cast<uint8_t*>(screen_.nib), q.data(), codes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(const_cast<uint8_t*>(screen_.scl), q.data() + codes, r8_scl_bytes(kVocab, kDDims), cudaMemcpyHostToDevice));
    }
    return {};
}

// enqueue_pass for `blocks` slots, by the table instead of the slot in use.
void DFlash::enqueue_many(int n, cudaStream_t s) {
    if constexpr (kRowSteps) {
        many_begin(dev(many_in_), embedding(), l_[0].norm_in, tab_, resid_, x_, n, s);
        mark("begin", s);
        auto to = [](Prod m, float* y, int ldy, int splits = 1) {
            m.y = y, m.ldy = ldy, m.splits = splits;
            return m;
        };
        many_prod_taps(to(fc_, ctx_, kHidden), taps_, tab_, n, s);
        mark("commit fc", s);
        norm_rows(ctx_, norm_ctx_, n * kDCommit, cx_, s, kDTaps);
        mark("commit norm", s);
        many_prod(to(kv_all_, ckv_, z_.layers * kDKv), nullptr, kHidden, cx_, kHidden, n, s);
        mark("commit kv", s);
        Heads h;
        h.kv = ckv_, h.ldkv = z_.layers * kDKv, h.kn = kn_, h.ring = rings_, h.slot_rings = slot_rings(), h.layers = z_.layers, h.freq = freq_;
        many_heads_context(h, tab_, n, s);
        mark("commit heads", s);
        const bool conv = form_ == Form::dflash2;
        const uint16_t* in = conv ? y_ : x_;
        for (int i = 0; i < z_.layers; ++i) {
            const Layer& l = l_[i];
            const float* next = i + 1 < z_.layers ? l_[i + 1].norm_in : norm_;
            uint16_t* ring = rings_ + i * kDRingHalves;
            if (conv) {
                many_prod(to(l.kpa, dyn_, kDDyn, kDSplitsDyn), nullptr, kHidden, x_, kHidden, n, s);
                mark("conv kernels", s);
                many_conv_in(x_, dyn_, l.base_a, y_, n, s);
                mark("conv in", s);
            }
            const Prod kv = to(l.kv, kvf_, kDKv);
            many_prod(to(l.q, qf_, kQDim), &kv, kHidden, in, kHidden, n, s);
            mark("qkv", s);
            h = {};
            h.q = qf_, h.kv = kvf_, h.ldkv = kDKv, h.qn = l.qn, h.kn = kn_ + i * kHeadDim, h.qo = qh_, h.ring = ring, h.slot_rings = slot_rings(), h.freq = freq_;
            many_heads_block(h, tab_, n, s);
            mark("heads", s);
            many_attend(form_, qh_, ring, tab_, part_, n, s);
            mark("attention", s);
            many_attend_merge(form_, part_, l.sink, tab_, att_, n, s);
            mark("attention merge", s);
            many_prod(to(l.o, o_, kHidden, kDSplitsOut), nullptr, kQDim, att_, kQDim, n, s);
            mark("o", s);
            if (conv) {
                many_conv_out(o_, dyn_, l.base_a, l.norm_post, resid_, x_, n, s);
                mark("conv out + norm", s);
                many_prod(to(l.kpm, dyn_, kDDyn, kDSplitsDyn), nullptr, kHidden, x_, kHidden, n, s);
                mark("conv kernels", s);
                many_conv_in(x_, dyn_, l.base_m, y_, n, s);
                mark("conv in", s);
            } else {
                add_out(o_, l.norm_post, resid_, x_, n * kDBlock, s);
                mark("sum + norm", s);
            }
            many_prod_gate(l.gu, l.up_scale, kHidden, in, kHidden, act_, z_.inter, n, s);
            mark("gate up", s);
            many_prod(to(l.down, o_, kHidden, kDSplitsOut), nullptr, z_.inter, act_, z_.inter, n, s);
            mark("down", s);
            if (conv) many_conv_out(o_, dyn_, l.base_m, next, resid_, x_, n, s);
            else add_out(o_, next, resid_, x_, n * kDBlock, s);
            mark(conv ? "conv out + norm" : "sum + norm", s);
        }
        enqueue_screen(n, s);
        const uint16_t* books = dev(books_);
        many_walk(form_, val_, cid_, g_, books, books + static_cast<size_t>(kVocab) * z_.rank, dev(many_in_), dev(out_), n, s);
        mark("walk", s);
    } else {
        (void)n, (void)s;
    }
}

Result<void> DFlash::capture(cudaGraphExec_t* to, const std::function<void()>& launches) {
    cudaGraph_t g = nullptr;
    CK(cudaStreamBeginCapture(s_, cudaStreamCaptureModeThreadLocal));
    launches();
    CK(cudaStreamEndCapture(s_, &g));
    const cudaError_t e = cudaGraphInstantiate(to, g, 0);
    cudaGraphDestroy(g);
    CK(e);
    return {};
}

Result<void> DFlash::bind(const Target& t) {
    t_ = t;
    FP4_TRY(make_screen());
    for (cur_ = 0; Slot& q : slot_) {   // a slot's addresses are in its graphs: about 1 ms and little memory for the two
        FP4_TRY(capture(&q.pass, [&] { enqueue_pass(s_); }));
        FP4_TRY(capture(&q.commit, [&] {
            begin_commit(dev(in_), ctl_, s_);
            enqueue_commit(s_);
        }));
        ++cur_;
    }
    cur_ = 0;
    if (slot_.size() > 1)
        for (int n = 2; n <= many_blocks(static_cast<int>(slot_.size())); n *= 2) FP4_TRY(capture(&many_[n], [&] { enqueue_many(n, s_); }));
    return {};
}

Result<std::string> DFlash::profile(int position, int passes, int blocks) {
    CK(cudaMalloc(&stamps_, 256 * 8));
    stages_.clear();
    cudaGraphExec_t ge = nullptr;
    FP4_TRY(capture(&ge, [&] {
        mark("start", s_);
        blocks > 1 ? enqueue_many(blocks, s_) : enqueue_pass(s_);
    }));
    for (int i = 0; i < kDMany; ++i) many_in_->seq[i] = {i < blocks ? i : -1, position, 0, position, position, std::max(0, position + kDBlock - kDRing)};
    std::vector<std::pair<std::string, double>> sum;
    std::vector<uint64_t> t(stages_.size());
    double total = 0;
    for (int i = 0; i < passes; ++i) {
        *in_ = In{now().hi, position, now().lo, 0};
        CK(cudaGraphLaunch(ge, s_));
        CK(cudaStreamSynchronize(s_));
        CK(cudaMemcpy(t.data(), stamps_, t.size() * 8, cudaMemcpyDeviceToHost));
        for (size_t k = 1; k < t.size(); ++k) {
            const double us = static_cast<double>(t[k] - t[k - 1]) * 1e-3 / passes;
            auto it = std::find_if(sum.begin(), sum.end(), [&](const auto& e) { return e.first == stages_[k]; });
            if (it == sum.end()) sum.push_back({stages_[k], us});
            else it->second += us;
            total += us;
        }
    }
    cudaGraphExecDestroy(ge);
    cudaFree(stamps_);
    stamps_ = nullptr;
    std::string r = std::format("a pass with clock stamps: {:.0f} us\n", total);
    for (const auto& [what, us] : sum) r += std::format("  {:<18} {:7.1f} us\n", what, us);
    return r;
}

void DFlash::tap(int l, const float* x, int rows, cudaStream_t s, bool chain) const {
    if (const int k = tap_index(l); k >= 0) tap_rows(x, t_.pos, rows, k, taps(), s, chain);
}

void DFlash::reset() { forget(0); }

void DFlash::restore(int s) {
    Slot& q = now();
    if (s < q.lo || s > q.hi + kDTapCells) q.lo = q.hi = s;
    q.hi = std::min(q.hi, s);
}

Result<void> DFlash::copy_from(int slot, int n) {
    const int to = cur_;
    cur_ = slot;
    const auto taken = commit_waiting(n);
    const uint16_t* src = rings();
    const int lo = std::max(now().lo, n - z_.window);
    cur_ = to;
    FP4_TRY(taken);
    now().lo = std::min(lo, n), now().hi = n;
    uint16_t* dst = rings();
    for (int a = lo; a < n;) {   // the positions lie in the ring in one piece or two
        const int cell = a & (kDRing - 1), m = std::min(n - a, kDRing - cell);
        const size_t at = static_cast<size_t>(cell) * kKVDim, bytes = static_cast<size_t>(m) * kKVDim * 2;
        for (int part = 0; part < 2 * z_.layers; ++part)
            CK(cudaMemcpyAsync(dst + part * (kDRingHalves / 2) + at, src + part * (kDRingHalves / 2) + at, bytes, cudaMemcpyDeviceToDevice, s_));
        a += m;
    }
    return {};
}

// Waiting taps in passes of kDCommit rows until at most kDCommit wait (a draft pass takes those itself), or all.
Result<void> DFlash::commit_waiting(int position) {
    Slot& q = now();
    while (q.hi < position) {
        const int end = std::min(position, q.hi + kDCommit);
        CK(cudaStreamSynchronize(s_));   // in_ is read when the graph runs
        *in_ = In{q.hi, end, q.lo, 0};
        CK(cudaGraphLaunch(q.commit, s_));
        q.hi = end;
        q.lo = std::max(q.lo, q.hi + kDBlock - kDRing);
    }
    return {};
}

Result<void> DFlash::keep_up(int position) {
    if (position - now().hi <= kDTapCells / 2) return {};
    return commit_waiting(position);
}

Result<const Out*> DFlash::draft(int position) {
    Slot& q = now();
    if (position - q.hi > kDCommit) FP4_TRY(commit_waiting(position - kDCommit));
    CK(cudaStreamSynchronize(s_));
    q.lo = std::max(q.lo, position + kDBlock - kDRing);
    *in_ = In{q.hi, position, q.lo, 0};
    CK(cudaGraphLaunch(q.pass, s_));
    CK(cudaStreamSynchronize(s_));
    q.hi = position;
    return static_cast<const Out*>(out_);
}

Result<void> DFlash::draft_many(std::span<const Ask> asks, std::span<Out> out) {
    if (constexpr size_t kMost = kDMany; asks.size() > kMost && out.size() >= asks.size()) {
        FP4_TRY(draft_many(asks.first(kMost), out));
        return draft_many(asks.subspan(kMost), out.subspan(kMost));
    }
    const int blocks = many_blocks(static_cast<int>(asks.size()));
    if (asks.empty() || asks.size() > slot_.size() || out.size() < asks.size() || !many_[blocks]) return fail("a drafter's pass for {} slots", asks.size());
    const int was = cur_;
    for (const Ask& a : asks) {
        cur_ = a.slot;
        if (a.position - now().hi > kDCommit) FP4_TRY(commit_waiting(a.position - kDCommit));
    }
    cur_ = was;
    CK(cudaStreamSynchronize(s_));
    for (int i = 0; i < blocks; ++i) {
        ManyIn::Seq& to = many_in_->seq[i];
        if (i >= static_cast<int>(asks.size())) { to.slot = -1; continue; }
        const Ask& a = asks[static_cast<size_t>(i)];
        Slot& q = slot_[static_cast<size_t>(a.slot)];
        q.lo = std::max(q.lo, a.position + kDBlock - kDRing);
        to = {a.slot, a.position, a.token, q.hi, a.position, q.lo};
        q.hi = a.position;
    }
    CK(cudaGraphLaunch(many_[blocks], s_));
    CK(cudaStreamSynchronize(s_));
    std::copy_n(out_, asks.size(), out.begin());
    return {};
}

Result<void> DFlash::prompt_begin(int p0, int end, int more) {
    FP4_TRY(commit_waiting(p0));
    p_from_ = std::min(end, std::max(p0, end + more - z_.window));
    p_end_ = end;
    if (p_from_ > p0) now().lo = p_from_;   // the rows between are not taken in
    return {};
}

void DFlash::prompt_tap(int l, const float* x, int c0, int m) {
    const int k = tap_index(l);
    if (k < 0) return;
    if (rec_ && c0 + m <= rec_rows_) to_half(x, m, rec_ + (static_cast<size_t>(k) * rec_rows_ + c0) * kHidden, s_);
    R8 w;
    w.nib = fc_.nib + k * r8_nib_bytes(kHidden, kHidden);
    w.scl = fc_.scl + k * r8_scl_bytes(kHidden, kHidden);
    w.gscale = fc_.gscale;
    w.n = w.k = kHidden;
    for (int a = std::max(p_from_, c0); a < c0 + m; a += kPiece) {
        const int r = std::min(kPiece, c0 + m - a);
        float* sum = acc_ + static_cast<size_t>(a - p_from_) * kHidden;
        to_half(x + static_cast<size_t>(a - c0) * kHidden, r, ph_, s_);
        gemm_r8(w, reinterpret_cast<const __half*>(ph_), kHidden, r, sum, kHidden, k == 0 ? GemmEpi::store_f32 : GemmEpi::add_f32, s_);
        if (k < kDTaps - 1) continue;
        norm_rows(sum, norm_ctx_, r, ph_, s_);
        R8 kv;
        kv.nib = kv_all_.nib, kv.scl = kv_all_.scl, kv.gscale = kv_all_.gscale, kv.n = kv_all_.n, kv.k = kHidden;
        gemm_r8(kv, reinterpret_cast<const __half*>(ph_), kHidden, r, pkv_, z_.layers * kDKv, GemmEpi::store_f32, s_);
        Heads h;
        h.kv = pkv_, h.ldkv = z_.layers * kDKv, h.kn = kn_, h.ring = rings(), h.layers = z_.layers, h.ctl = ctl_, h.freq = freq_, h.base = a;
        heads_context(h, r, s_);
    }
}

void DFlash::prompt_end() {
    now().hi = p_end_;
    now().lo = std::max(now().lo, p_end_ + kDBlock - kDRing);
}

}  // namespace fp4::nh
