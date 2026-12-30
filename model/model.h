// model.h - what the engine knows about the checkpoint before it reads a weight: every tensor of the safetensors files,
// from their headers. Standard library, the system's file calls and nib_json only; no CUDA.
#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "names.h"

namespace fp4::model {

enum class DType : uint8_t { bf16, f16, f32, u8, f8_e4m3, i64, other };

std::string_view dtype_name(DType d) noexcept;
size_t dtype_size(DType d) noexcept;   // bytes per element; 0 for other

struct TensorInfo {
    std::string name;
    DType dtype = DType::other;
    uint8_t ndim = 0;                   // 0 for a scalar
    std::array<int64_t, 6> shape{};
    uint64_t bytes = 0;
    uint32_t file = 0;                  // index into TensorIndex::files()
    uint64_t offset = 0;                // absolute offset of the data in the file

    int64_t elements() const noexcept;
    std::string shape_text() const;     // "248320x2048", "scalar"
};

// Every tensor of every *.safetensors file of a folder, read from the file headers only. Checks each entry:
// known dtype, bytes = elements x dtype size, data inside the file, no two tensors overlapping.
class TensorIndex {
public:
    static Result<TensorIndex> open(const std::filesystem::path& dir);
    TensorIndex() = default;
    TensorIndex(TensorIndex&&) noexcept = default;   // moving keeps the names in place (the map views them)
    TensorIndex& operator=(TensorIndex&&) noexcept = default;
    TensorIndex(const TensorIndex&) = delete;
    TensorIndex& operator=(const TensorIndex&) = delete;

    std::span<const TensorInfo> tensors() const noexcept { return tensors_; }
    const TensorInfo* find(std::string_view name) const noexcept;
    std::span<const std::filesystem::path> files() const noexcept { return files_; }
    uint64_t file_size(uint32_t file) const noexcept { return file_sizes_[file]; }
    uint64_t total_bytes() const noexcept;
    const std::filesystem::path& dir() const noexcept { return dir_; }

private:
    std::filesystem::path dir_;
    std::vector<std::filesystem::path> files_;   // sorted by name
    std::vector<uint64_t> file_sizes_;
    std::vector<TensorInfo> tensors_;            // in file order, then by offset
    std::unordered_map<std::string_view, uint32_t> by_name_;
};

}  // namespace fp4::model
