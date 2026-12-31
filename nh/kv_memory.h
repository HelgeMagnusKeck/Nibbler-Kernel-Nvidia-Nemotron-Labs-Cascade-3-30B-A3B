// kv_memory.h - the K and V of all slots with memory only where a conversation has positions: the addresses are those of
// slots * context positions from the start, so the kernels and the captured graphs see plain arrays, and pieces of GPU
// memory (sdk/nvidia/vmm.h) come under them as a slot grows and go when its conversation does. Host code.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "names.h"
#include "sdk/nvidia/vmm.h"

namespace fp4::nh {

class KvMemory {
public:
    // One array for each of `row_bytes` (bytes a position), laid out [slot][layer][max_ctx].
    static Result<std::unique_ptr<KvMemory>> create(std::span<const size_t> row_bytes, int slots, int layers, int max_ctx, cudaStream_t s);
    uint8_t* array(size_t i) const { return range_->base() + arrays_[i].at; }

    // At most this many bytes for all slots; at first there is no limit.
    void set_limit(uint64_t bytes) { limit_ = bytes; }
    uint64_t limit() const { return limit_; }
    uint64_t mapped() const { return range_->mapped_bytes(); }
    // What the slot holds, and what one with that many positions would: shared pieces are counted for each.
    uint64_t held(int slot) const { return bytes_of(slot, have_[static_cast<size_t>(slot)]); }
    uint64_t bytes_for(int positions) const { return bytes_of(0, rounded(positions)); }

    // Memory for the slot's positions below `upto`, and a little more. false: the limit or the GPU's end is reached; then
    // the slot has what it had. The new memory is zero.
    Result<bool> grow(int slot, int upto) {
        return rounded(upto) <= have_[static_cast<size_t>(slot)] ? Result<bool>(true) : grow_to(slot, rounded(upto));
    }
    // Gives back what lies above `upto` positions. Waits for the stream: nothing may still work there.
    Result<void> shrink(int slot, int upto);

private:
    KvMemory() = default;
    struct Array {
        size_t at, row;                    // where it begins; bytes a position
    };
    // Positions a slot grows by: kv8's K of a layer fills a piece of 2 MB with them.
    static constexpr int kStep = 8192;
    // Kernels read keys by tiles and a step writes rows that are not kept: memory lies this far beyond the last position.
    static constexpr int kBeyond = 512;
    static int rounded(int positions) { return positions <= 0 ? 0 : (positions + kBeyond + kStep - 1) / kStep * kStep; }
    Result<bool> grow_to(int slot, int positions);
    // fn(first, last + 1) of the pieces under positions [from, to) of the slot, for each array and layer, that positions
    // below `from` do not touch.
    template <class F>
    void pieces(int slot, int from, int to, F&& fn) const;
    uint64_t bytes_of(int slot, int positions) const;

    std::unique_ptr<nibbler::gpu::VirtualRange> range_;
    std::vector<Array> arrays_;
    std::vector<uint16_t> users_;          // of each piece: how many (slot, layer, array) have positions in it
    std::vector<int> have_;                // positions a slot has memory for
    int layers_ = 0, max_ctx_ = 0;
    uint64_t limit_ = UINT64_MAX;
    cudaStream_t s_ = nullptr;
};

}  // namespace fp4::nh
