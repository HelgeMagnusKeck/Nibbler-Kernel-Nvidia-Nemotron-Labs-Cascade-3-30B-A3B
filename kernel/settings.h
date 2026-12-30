// settings.h - this kernel's options (what --help lists), and the engine's settings made from them.
#pragma once

#include "engine/engine_api.h"
#include "sdk/api/kernel.h"

namespace cascade3 {

inline constexpr int32_t kMaxContext = 262144;   // tokens the model was trained for

std::span<const nibbler::Option> options();

// The engine's settings for one start. Fails with a sentence when a value is out of range.
nibbler::Result<fp4::Settings> settings(const nibbler::Start& start);

}  // namespace cascade3
