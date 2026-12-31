// kv_memory_tests.cpp - K and V on demand (nh/kv_memory.h) without a model: slots grow and shrink in made-up orders; what
// is mapped is what their positions need and no more, what a slot wrote stays while others come and go, new memory is
// zero, the limit holds, and in the end nothing is left. A context whose arrays do not end at whole pieces is one of the
// cases: pieces then belong to two layers or slots. N1X only; a few seconds.
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <format>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "names.h"
#include "nh/kv_memory.h"
#include "sdk/nvidia/device.h"

using namespace fp4;

namespace {

int failed = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    std::fflush(stdout);
    failed += ok ? 0 : 1;
}
template <class T>
T must(Result<T> r, const char* what) {
    if (!r) std::printf("FAIL  %s: %s\n", what, r.error().message.c_str()), std::exit(1);
    if constexpr (!std::is_void_v<T>) return std::move(*r);
}

constexpr std::array<size_t, 4> kRows = {256, 256, 8, 8};
constexpr int kLayers = 6;
constexpr size_t kPiece = 2u << 20;

void run(int slots, int ctx, cudaStream_t s) {
    auto kv = must(nh::KvMemory::create(kRows, slots, kLayers, ctx, s), "create");
    std::mt19937 rnd(7);
    std::vector<int> have(static_cast<size_t>(slots), 0);
    const auto at = [&](size_t a, int slot, int layer, int pos) {
        return kv->array(a) + ((static_cast<size_t>(slot) * kLayers + layer) * ctx + pos) * kRows[a];
    };
    int bad_map = 0, bad_zero = 0, bad_kept = 0, steps = 0;
    uint64_t most = 0;
    std::vector<uint8_t> buf(256);
    // the first and the last row of a slot, in every array and layer
    const auto rows = [&](int slot, int upto, bool write) {
        for (size_t a = 0; a < kRows.size(); ++a)
            for (const int l : {0, kLayers - 1})
                for (const int p : {0, upto - 1}) {
                    const auto v = static_cast<uint8_t>(1 + slot * 7 + l + static_cast<int>(a));
                    if (write) {
                        cudaMemset(at(a, slot, l, p), v, kRows[a]);
                        continue;
                    }
                    cudaMemcpy(buf.data(), at(a, slot, l, p), kRows[a], cudaMemcpyDeviceToHost);
                    bad_kept += std::any_of(buf.begin(), buf.begin() + static_cast<ptrdiff_t>(kRows[a]), [&](uint8_t b) { return b != v; });
                }
    };
    for (; steps < 60; ++steps) {
        const int i = static_cast<int>(rnd() % static_cast<unsigned>(slots));
        const int to = rnd() % 4 == 0 ? 0 : 1 + static_cast<int>(rnd() % static_cast<unsigned>(std::min(ctx, 60000)));
        int& h = have[static_cast<size_t>(i)];
        if (to > h) {
            const int old = h;
            if (!must(kv->grow(i, to), "grow")) { check(false, "a grow without a limit"); return; }
            if (old == 0) {   // may lie in a piece of another slot's, but nobody has written there
                cudaMemcpy(buf.data(), at(0, i, 3, to / 2), 256, cudaMemcpyDeviceToHost);
                bad_zero += slots * ctx > 100000 && std::any_of(buf.begin(), buf.end(), [](uint8_t b) { return b != 0; });
            }
            h = to;
            rows(i, h, true);
        } else if (to < h) {
            must(kv->shrink(i, to), "shrink");
            if (to == 0) h = 0;
            else rows(i, h = to, true);
        }
        std::set<size_t> need;
        for (int j = 0; j < slots; ++j)
            if (have[static_cast<size_t>(j)] > 0)
                for (size_t a = 0; a < kRows.size(); ++a)
                    for (int l = 0; l < kLayers; ++l)
                        for (size_t c = static_cast<size_t>(at(a, j, l, 0) - kv->array(0)) / kPiece,
                                    e = static_cast<size_t>(at(a, j, l, have[static_cast<size_t>(j)] - 1) - kv->array(0)) / kPiece; c <= e; ++c) need.insert(c);
        // a slot has up to 8,703 positions more than it asked for: at most two pieces an array and layer
        const uint64_t mapped = kv->mapped(), least = need.size() * kPiece;
        int live = 0;
        for (const int v : have) live += v > 0;
        bad_map += mapped < least || mapped > least + static_cast<uint64_t>(live) * kLayers * kRows.size() * 2 * kPiece;
        most = std::max(most, mapped);
        for (int j = 0; j < slots; ++j)
            if (have[static_cast<size_t>(j)] > 0) rows(j, have[static_cast<size_t>(j)], false);
    }
    check(bad_map == 0 && bad_kept == 0 && bad_zero == 0,
          std::format("{} slots of {} tokens, {} changes: memory as needed (at most {} of {} MiB), what a slot wrote stays, new memory is zero", slots, ctx,
                      steps, most >> 20, static_cast<uint64_t>(slots) * kLayers * ctx * 528 >> 20));
    for (int i = 0; i < slots; ++i) must(kv->shrink(i, 0), "shrink");
    check(kv->mapped() == 0, "and nothing is left when all have gone");
    const int part = std::min(ctx, 20000);
    kv->set_limit(kv->bytes_for(part) * 2);
    const bool a = must(kv->grow(0, part), "grow"), b = slots < 3 || must(kv->grow(2, part), "grow");
    const uint64_t before = kv->mapped();
    const bool c = must(kv->grow(1, part), "grow");
    must(kv->shrink(0, 0), "shrink");
    const bool d = must(kv->grow(1, part), "grow");
    check(a && b && d && (slots < 3 || (!c && before <= kv->limit())), "the limit: the third slot gets nothing until another one goes");
}

}  // namespace

int main() {
    if (auto d = nibbler::gpu::start(); !d) return std::printf("FAIL  %s\n", d.error().message.c_str()), 1;
    cudaStream_t s = nullptr;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    run(32, 1048576, s);
    run(8, 262144, s);
    run(5, 70001, s);
    cudaStreamDestroy(s);
    if (failed) std::printf("%d FAILED\n", failed);
    else std::printf("all passed\n");
    return failed ? 1 : 0;
}
