// kernel.cpp - what the server learns from this kernel file: its name and options, the GPUs it runs on, the folders it
// can load, and how to start it.
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>

#include "engine/log.h"
#include "kernel/engine.h"
#include "kernel/front.h"
#include "kernel/settings.h"
#include "kernel/version.h"
#include "nh/machine.h"
#include "nh/nh.h"
#include "sdk/nvidia/device.h"
#ifndef CASCADE3_N1X
#ifdef _WIN32
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#endif

namespace cascade3 {

using namespace nibbler;

namespace {

// The library's lines to the server's log while the result lives. The long ones, which explain a start in full, only with
// CASCADE3_VERBOSE=1: they are for those who measure.
std::unique_ptr<fp4::LogTo> log_to(Host* host) {
    if (!host) return nullptr;
    const char* verbose = std::getenv("CASCADE3_VERBOSE");
    return std::make_unique<fp4::LogTo>(
        [host](fp4::LogLevel level, std::string_view line) {
            host->log(level == fp4::LogLevel::error     ? Host::Level::error
                      : level == fp4::LogLevel::warning ? Host::Level::warning
                                                        : Host::Level::info,
                      line);
        },
        verbose && *verbose && *verbose != '0');
}

}  // namespace

// tests/kernel asks it about GPUs that this computer does not have.
#ifdef CASCADE3_N1X

Result<> runs_on(const Device& d) {
    if (d.arch != "12.1")
        return fail("this kernel is built for compute capability 12.1 (NVIDIA N1X and GB10); {} has {}", d.name, d.arch);
    if (d.units < fp4::nh::kSMs)
        return fail("this kernel is built for {} SMs; {} has {}", fp4::nh::kSMs, d.name, d.units);
    return {};
}

#else

// The cores compute the experts the GPU has no room for, with AVX2 and AVX-VNNI (nh/cpu_moe.cpp).
static const char* missing_instructions() {
#ifdef _WIN32
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return "AVX2";
    __cpuidex(r, 7, 0);
    const bool avx2 = (r[1] >> 5) & 1;
    __cpuidex(r, 7, 1);
    const bool vnni = (r[0] >> 4) & 1;
#else
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return "AVX2";
    const bool avx2 = (b >> 5) & 1;
    const bool vnni = a >= 1 && __get_cpuid_count(7, 1, &a, &b, &c, &d) && ((a >> 4) & 1);
#endif
    return !avx2 ? "AVX2" : !vnni ? "AVX-VNNI" : nullptr;
}

Result<> runs_on(const Device& d) {
    if (d.arch != "8.9")
        return fail("this kernel is built for compute capability 8.9 (NVIDIA GeForce RTX 40 series); {} has {}", d.name, d.arch);
    if (const char* what = missing_instructions())
        return fail("this kernel needs a processor with AVX2 and AVX-VNNI (Intel Core of the 12th generation or newer, AMD "
                    "Zen 5), which computes a part of the model; this computer's has no {}", what);
    return {};
}

#endif

namespace {

Result<Model> probe(std::string_view folder) {
    const std::filesystem::path path = std::filesystem::path(std::u8string(folder.begin(), folder.end())) / "config.json";
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail("{} has no config.json", folder);
    const std::string text(std::istreambuf_iterator<char>(in), {});
    json::Document doc;
    if (!doc.parse(text)) return fail("config.json is not JSON: {}", json::message(doc.error().code));
    const json::Value& root = doc.root();
    if (root["model_type"].as_string() != "nemotron_h")
        return fail("the model is a '{}', not a 'nemotron_h'", root["model_type"].as_string());
    if (root["num_hidden_layers"].as_int64() != fp4::nh::kLayers || root["hidden_size"].as_int64() != fp4::nh::kHidden ||
        root["n_routed_experts"].as_int64() != fp4::nh::kExperts)
        return fail("this kernel runs Nemotron-Labs-Cascade-3 30B A3B; the model has another size");
    if (root["quantization_config"].is_null())
        return fail("this kernel needs the model in NVFP4; the folder has it unquantized");
    return Model{"nemotron-cascade-3-30b-a3b", kMaxContext};
}

Result<std::unique_ptr<Front>> front(const Start& start) {
    const auto model = probe(start.folder);
    if (!model) return std::unexpected(model.error());
    auto f = CascadeFront::open(start, model->max_context);
    if (!f) return std::unexpected(f.error());
    return std::move(*f);
}

Result<Need> plan(const Start& start) {
    const auto log = log_to(start.host);
    const auto s = settings(start);
    if (!s) return std::unexpected(s.error());
    // Under Linux the memory in use on a GPU of its own is known only to a file that has the started device.
    if (start.device) NIBBLER_TRY(gpu::attach());
    const fp4::Engine::Plan p = fp4::Engine::plan(*s, start.freed);
    if (!p.ok) return fail(p.fault, "{}", p.error);
    Need n;
    // Every slot has the memory for a whole conversation from the start: nothing of it is a pool to share out.
    n.device_fixed = p.device;
    n.pinned = p.pinned;
    n.context = p.context, n.slots = p.slots;
    n.abilities = kAbilities;
    n.detail = p.json;
    return n;
}

Result<std::unique_ptr<Engine>> open(const Start& start) {
    const auto s = settings(start);
    if (!s) return std::unexpected(s.error());
    return open_engine(*s, log_to(start.host));
}

const Kernel kernel = {
    .name = "cascade3",
    .version = kVersion,
    .commit = kCommit,
    .options = options(),
    .gpu = &fp4::gpu::kNvidia,
    .runs_on = runs_on,
    .probe = probe,
    .front = front,
    .plan = plan,
    .open = open,
};

}  // namespace
}  // namespace cascade3

NIBBLER_KERNEL(cascade3::kernel)
