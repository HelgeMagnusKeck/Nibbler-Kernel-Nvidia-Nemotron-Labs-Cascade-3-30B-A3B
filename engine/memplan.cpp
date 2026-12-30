// memplan.cpp - the GPU shares that fit the model, and the sentence about them (memplan.h).
#include "engine/memplan.h"

#include <algorithm>
#include <cmath>
#include <format>

namespace fp4::engine {

namespace {

constexpr double kGiBp = 1024.0 * 1024.0 * 1024.0;
// What the display and the driver keep of the share (~2.3 GiB of 32): the least share is the block plus
// this, rounded up to a step of 8 GB and at least 32.
constexpr double kShareOverheadGiB = 2.5;
// The advice's room for Windows beside the pinned memory: the RAM it and its programs hold now (at most kHeldCapGiB of
// it: the share is a setting for every day, more held now is a matter of closing programs), plus this.
constexpr double kWindowsMarginGiB = 2.0;
// The largest share the NVIDIA app sets, of the installed memory (a 64 GB laptop: 48 GB)
constexpr double kShareCapFraction = 0.75;
// What the display keeps of a share at the least (0.6 GiB of a 48 GB share, 1.2-2.3 GiB on a 128 GB laptop)
constexpr double kShareDisplayGiB = 1.0;
constexpr double kHeldCapGiB = 16.0;
// The same for the shared segment: what other processes have mapped now, plus this.
constexpr double kSegmentMarginGiB = 1.0;

double gib(double bytes) { return bytes / kGiBp; }

}  // namespace

ShareAdvice share_advice(const SystemMemory& m, double device_need, double pinned_need) {
    ShareAdvice s;
    const double total = static_cast<double>(m.ram_total);
    if (m.unified) {   // no share to set: min_gb and max_gb stay 0; windows_gib is what the model needs of the memory
        s.installed_gib = gib(total);
        s.windows_gib = gib(device_need + pinned_need + kWindowsMarginGiB * kGiBp);
        return s;
    }
    const double installed = m.ram_installed > 0 ? static_cast<double>(m.ram_installed) : total + static_cast<double>(m.share);
    s.installed_gib = gib(installed);
    s.min_gb = std::max(32, static_cast<int>(std::ceil((gib(device_need) + kShareOverheadGiB) / 8.0)) * 8);
    // Past the NVIDIA app's cap the 8 GB step asks for a share it cannot set: the cap itself when the need fits it with
    // what a display keeps there
    const int cap_gb = static_cast<int>(std::floor(kShareCapFraction * s.installed_gib + 0.01));
    if (s.min_gb > cap_gb && gib(device_need) + kShareDisplayGiB <= cap_gb) s.min_gb = cap_gb;
    // Windows keeps what it and its programs hold now (a smaller share does not change that) and the pinned memory
    const double held = m.ram_free > 0 && total > static_cast<double>(m.ram_free)
                            ? std::min(kHeldCapGiB * kGiBp, total - static_cast<double>(m.ram_free))
                            : 0.0;
    double ram_need = held + pinned_need + kWindowsMarginGiB * kGiBp;
    // The shared segment grows with Windows' RAM (a fixed fraction of it; ~3/4 on one machine, 1/2 on another), and
    // the pinned memory has to fit it beside what other processes have mapped.
    if (m.shared_segment > 0 && total > 0) {
        const double fraction = static_cast<double>(m.shared_segment) / total;
        ram_need = std::max(ram_need, (pinned_need + static_cast<double>(m.shared_used) + kSegmentMarginGiB * kGiBp) / fraction);
    }
    s.max_gb = static_cast<int>(std::floor(gib(installed - ram_need)));
    // The NVIDIA app offers at most 3/4 of the installed memory (a 64 GB laptop: 50 GB entered became 48)
    s.max_gb = std::min(s.max_gb, cap_gb);
    s.windows_gib = s.installed_gib - s.max_gb;
    return s;
}

std::string share_advice_text(const SystemMemory& m, const ShareAdvice& s) {
    if (m.unified)   // nothing to set: only a machine that is too small as a whole gets a sentence
        return s.windows_gib <= s.installed_gib
                   ? std::string()
                   : std::format("This machine has too little memory for the model: it needs about {:.0f} GiB, of {:.0f} GiB",
                                 std::ceil(s.windows_gib), s.installed_gib);
    const double share = gib(static_cast<double>(m.share));
    // windows_gib is then what Windows needs (the modules less max_gb)
    if (s.max_gb < s.min_gb)
        return std::format("This PC has too little memory for the model: it needs a GPU share of at least {} GB and "
                           "about {:.0f} GB for Windows, of {:.0f} GB",
                           s.min_gb, s.windows_gib, s.installed_gib);
    // DXGI reports the share a little below the value set (~0.01 GiB): half a GB of slack either way
    if (share <= s.max_gb + 0.5 && share + 0.5 >= s.min_gb) return {};
    if (share > s.max_gb) {
        const int percent = s.installed_gib > 0 ? static_cast<int>(std::floor(100.0 * s.max_gb / s.installed_gib)) : 0;
        return std::format("Give the GPU a smaller memory share so Windows keeps more of the RAM: NVIDIA app > System > "
                           "Advanced > GPU memory, at most {} GB (about {} % of the {:.0f} GB of memory, where the slider "
                           "shows a percentage; Windows then has about {:.0f} GB), then restart the computer. The slider's "
                           "value and the share Windows applies can differ: after the restart, Task Manager > Performance "
                           "> GPU should show at most {} GB of dedicated GPU memory",
                           s.max_gb, percent, s.installed_gib, s.windows_gib, s.max_gb);
    }
    return std::format("Give the GPU a larger memory share: NVIDIA app > System > Advanced > GPU memory, at least {} GB "
                       "(at most {} GB, so Windows keeps the RAM the model needs), then restart the computer",
                       s.min_gb, s.max_gb);
}

}  // namespace fp4::engine
