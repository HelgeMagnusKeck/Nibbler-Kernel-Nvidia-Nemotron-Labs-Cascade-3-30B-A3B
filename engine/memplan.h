// memplan.h - the GPU's share of the memory on a computer that divides it (Windows on the N1X): the shares that fit the
// model, and the sentence that says how to change it, with the NVIDIA app's numbers. Pure arithmetic on what the
// system says (SystemMemory).
#pragma once

#include <string>

#include "names.h"
#include "sdk/nvidia/device.h"

namespace fp4 {
using nibbler::gpu::SystemMemory;
}  // namespace fp4

namespace fp4::engine {

// The GPU share in whole GB (GiB, as the NVIDIA app counts) that fits the model: at least min_gb for the device
// block, at most max_gb so Windows keeps the RAM the pinned memory and its own programs need (what they hold now, at
// most 16 GiB of it) and the GPU's shared segment, a fixed fraction of Windows' RAM, holds the pinned memory. max_gb <
// min_gb: the machine has too little memory for both.
struct ShareAdvice {
    int min_gb = 0;
    int max_gb = 0;
    double installed_gib = 0;    // the memory modules (or Windows' RAM + the share where unknown)
    double windows_gib = 0;      // what Windows has with a share of max_gb
    // Unified memory: min_gb and max_gb are 0 (no share to set), installed_gib is the machine's memory and
    // windows_gib what the model needs of it.
};

ShareAdvice share_advice(const SystemMemory& m, double device_need, double pinned_need);

// The sentence that says how to change the share in the NVIDIA app, with the numbers of `advice`; empty when the
// share fits already (max_gb at or above the share and min_gb at or below it).
std::string share_advice_text(const SystemMemory& m, const ShareAdvice& advice);

}  // namespace fp4::engine
