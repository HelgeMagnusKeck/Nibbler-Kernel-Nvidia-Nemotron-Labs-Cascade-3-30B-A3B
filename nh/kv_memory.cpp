// kv_memory.cpp - see kv_memory.h. A piece is the driver's smallest, 2 MB. Mapping one takes about 30 us and zeroing it as
// long, so 8,192 tokens more cost a conversation under 2 ms, once.
#include "nh/kv_memory.h"

#include <algorithm>

#include "nh/nh.h"
#include "sdk/nvidia/device.h"

namespace fp4::nh {

namespace {
constexpr size_t kPiece = 2u << 20;
}

Result<std::unique_ptr<KvMemory>> KvMemory::create(std::span<const size_t> row_bytes, int slots, int layers, int max_ctx, cudaStream_t s) {
    std::unique_ptr<KvMemory> m(new KvMemory);
    m->layers_ = layers, m->max_ctx_ = max_ctx, m->s_ = s;
    size_t at = 0;
    for (const size_t row : row_bytes) {
        m->arrays_.push_back({at, row});
        // a last piece more, because the last slot's memory may reach beyond its last position
        const size_t bytes = static_cast<size_t>(slots) * layers * max_ctx * row + (kStep + kBeyond) * row;
        at += (bytes + kPiece - 1) / kPiece * kPiece;
    }
    auto r = nibbler::gpu::VirtualRange::reserve(at, kPiece);
    if (!r) return fail_with("addresses for the conversations", r.error());
    m->range_ = std::move(*r);
    m->users_.assign(m->range_->chunks(), 0);
    m->have_.assign(static_cast<size_t>(slots), 0);
    return m;
}

template <class F>
void KvMemory::pieces(int slot, int from, int to, F&& fn) const {
    for (const Array& a : arrays_)
        for (int l = 0; l < layers_; ++l) {
            const size_t begin = a.at + (static_cast<size_t>(slot) * layers_ + l) * max_ctx_ * a.row;
            const size_t first = from == 0 ? begin / kPiece : (begin + from * a.row - 1) / kPiece + 1;
            const size_t end = to == 0 ? first : (begin + to * a.row - 1) / kPiece + 1;
            if (first < end) fn(first, end);
        }
}

uint64_t KvMemory::bytes_of(int slot, int positions) const {
    uint64_t n = 0;
    pieces(slot, 0, positions, [&](size_t a, size_t b) { n += b - a; });
    return n * kPiece;
}

Result<bool> KvMemory::grow_to(int slot, int positions) {
    const int had = have_[static_cast<size_t>(slot)];
    std::vector<size_t> fresh;
    pieces(slot, had, positions, [&](size_t a, size_t b) {
        for (size_t c = a; c < b; ++c)
            if (users_[c] == 0 && !range_->mapped(c)) fresh.push_back(c);
    });
    std::sort(fresh.begin(), fresh.end());   // two layers may meet in a piece
    fresh.erase(std::unique(fresh.begin(), fresh.end()), fresh.end());
    if (range_->mapped_bytes() + fresh.size() * kPiece > limit_) return false;
    for (size_t i = 0; i < fresh.size(); ++i)
        if (auto e = range_->map(fresh[i]); !e) {   // another program has the memory
            for (size_t j = 0; j < i; ++j) FP4_TRY(range_->unmap(fresh[j]));
            return false;
        }
    for (size_t i = 0; i < fresh.size();) {
        size_t n = 1;
        while (i + n < fresh.size() && fresh[i + n] == fresh[i] + n) ++n;
        FP4_TRY(nibbler::gpu::check(cudaMemsetAsync(range_->base() + fresh[i] * kPiece, 0, n * kPiece, s_), "a conversation's new memory"));
        i += n;
    }
    // Other streams work on it too.
    if (!fresh.empty()) FP4_TRY(nibbler::gpu::check(cudaStreamSynchronize(s_), "a conversation's new memory"));
    pieces(slot, had, positions, [&](size_t a, size_t b) {
        for (size_t c = a; c < b; ++c) ++users_[c];
    });
    have_[static_cast<size_t>(slot)] = positions;
    return true;
}

Result<void> KvMemory::shrink(int slot, int upto) {
    const int had = have_[static_cast<size_t>(slot)], keep = rounded(upto);
    if (keep >= had) return {};
    FP4_TRY(nibbler::gpu::check(cudaStreamSynchronize(s_), "a conversation's memory"));
    Result<void> e{};
    pieces(slot, keep, had, [&](size_t a, size_t b) {
        for (size_t c = a; c < b; ++c)
            if (--users_[c] == 0)
                if (auto u = range_->unmap(c); !u) e = u;
    });
    have_[static_cast<size_t>(slot)] = keep;
    return e;
}

}  // namespace fp4::nh
