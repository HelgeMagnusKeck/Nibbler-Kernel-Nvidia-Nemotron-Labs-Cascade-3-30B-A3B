// settings.cpp - this kernel's options and the settings made from them (settings.h).
#include "kernel/settings.h"

#include <string>

#include "nh/engine/setup.h"
#include "nh/machine.h"

namespace cascade3 {

using namespace nibbler;

namespace {

constexpr OptionKind kFlag = OptionKind::flag, kInt = OptionKind::integer, kReal = OptionKind::real;

// An option without a default leaves the choice to the engine; its help says what that is. The options that act on one
// of the two machines only are in that machine's table only (nh/machine.h).
constexpr Option kOptions[] = {
#ifdef CASCADE3_N1X
    Option{"context", "context", "tokens one conversation may have, prompt and reply together; at most 1048576", kInt,
           "262144"}
        .titled("Context length"),
    Option{"slots", "slots",
           "requests that run at the same time, 1 to 32, each with its own memory for a whole conversation", kInt,
           "1"}.titled("Requests at once"),
    Option{"kv-on-demand", "kvOnDemand",
           "take the conversations' GPU memory only as they grow: many requests with a long context fit, not all of them full", kFlag,
           "off"}.titled("Conversation memory on demand"),
#else
    Option{"context", "context", "tokens one conversation may have, prompt and reply together; at most 1048576. A shorter one "
           "leaves room for more experts on the GPU", kInt, "65536"}.titled("Context length"),
#endif
    Option{"drafter", "drafter", "the folder of a DFlash 2 or DSpark drafter: faster replies, the same tokens (none)", OptionKind::path}
        .titled("Drafter"),

    Option{"kv8", "kv8", "keep the conversations in 8 bits: half the memory, long prompts are read faster", kFlag, "on"}
        .titled("Conversations in 8 bits"),
    Option{"snapshots", "snapshots",
           "points a conversation can go on from, 50 MB of RAM each; 0 to 256 (4, and 2 more per slot)", kInt}
        .titled("Resume points"),
    Option{"snap-stride", "snapStride", "such a point every this many tokens of a long prompt; 0: none", kInt, "0"}
        .titled("Tokens between resume points"),
    Option{"host-cache-gib", "hostCacheGib", "GiB of RAM for conversations another one pushes out of the GPU's memory",
           kReal, "0"}
        .titled("RAM for conversations (GiB)"),

    Option{"copy", "copy", "draft from the text itself and the request's prediction: faster replies, the same tokens",
           kFlag, "on"}
        .titled("Drafts from the text"),
#ifdef CASCADE3_N1X
    Option{"copy-wide", "copyWide", "tokens a step may check while a reply repeats earlier text; 0: up to 8 (128)", kInt}
        .titled("Longest draft from the text"),
    Option{"prompt-4bit", "prompt4bit",
           "read prompts with the expert layers' inputs in 4 bits: faster, slightly less exact", kFlag,
           "off", {}, true}.titled("Prompts in 4 bits"),
    Option{"outputs-8bit", "outputs8bit",
           "keep the outputs of the Mamba and attention layers in 8 bits instead of 4: replies closer to the original model, "
           "up to 9 % slower, 160 MB more memory", kFlag, "off", {}, true}.titled("Layer outputs in 8 bits"),
#else
    Option{"copy-wide", "copyWide", "tokens a step may check while a reply repeats earlier text; 0: up to 8 (256)", kInt}
        .titled("Longest draft from the text"),
#endif
    Option{"prompt-chunk", "promptChunk",
           "tokens of a prompt read in one go; 8192 takes 140 MB less memory and is slower", kInt,
           "16384"}.titled("Tokens read in one go"),

#ifdef CASCADE3_N1X
    Option{"warm-hold", "warmHold", "seconds the GPU is kept at full clocks after a request; 0: off", kReal, "0"}
        .titled("Keep the GPU awake (seconds)"),
#else
    Option{"warm-hold", "warmHold",
           "seconds the GPU is kept at full clocks after a request, for a faster next prompt; 0: off",
           kReal, "30"}.titled("Keep the GPU awake (seconds)"),
    Option{"adapt-spares", "adaptSpares",
           "free expert places on the GPU, through which its experts follow the text; 0: off", kInt,
           "4"}.titled("Free expert places"),
    Option{"lend", "lend", "between prompts the memory for reading them holds more experts", kFlag, "on"}
        .titled("Lend the prompt memory"),
#endif

    Option{"unknown-calls-as-text", "unknownCallsAsText",
           "a call to a function the request does not offer is part of the answer's "
           "text", kFlag, "off"}.titled("Unknown calls as text"),
};

}  // namespace

static_assert(kMaxContext == fp4::nh::kMaxContext);

std::span<const Option> options() { return kOptions; }

Result<fp4::Settings> settings(const Start& start) {
    const Options& o = *start.options;
    const auto number = [&](std::string_view name) { return static_cast<int32_t>(o.integer(name)); };
    const auto in_range = [&](std::string_view name, double low, double high) -> Result<> {
        const double v = o.real(name);
        if (v >= low && v <= high) return {};
        return fail("{} is {}: {} to {} are possible", name, o.text(name), low, high);
    };
    NIBBLER_TRY(in_range("context", 64, kMaxContext));
    NIBBLER_TRY(in_range("snapshots", 0, fp4::nh::kSnapshotsMax));
    NIBBLER_TRY(in_range("snap-stride", 0, kMaxContext));
    NIBBLER_TRY(in_range("copy-wide", 0, fp4::nh::kCopyRows));
    NIBBLER_TRY(in_range("prompt-chunk", 0, kMaxContext));
    NIBBLER_TRY(in_range("host-cache-gib", 0, 1024));
    NIBBLER_TRY(in_range("warm-hold", 0, 86400));

    fp4::Settings s;
    s.turns = start.turns;
    s.model_dir = start.folder;
    s.drafter_dir = o.text("drafter");
    s.max_context = number("context");
    s.kv8 = o.flag("kv8");
    s.snapshots = o.is_set("snapshots") ? number("snapshots") : -1;
    s.snap_stride = number("snap-stride");
    s.host_cache_gib = o.real("host-cache-gib");
    s.copy = o.flag("copy");
    s.copy_wide = o.is_set("copy-wide") ? number("copy-wide") : -1;
    s.prompt_chunk = number("prompt-chunk");
    s.warm_hold_s = o.real("warm-hold");
#ifdef CASCADE3_N1X
    NIBBLER_TRY(in_range("slots", 1, fp4::kMaxSlots));
    s.slots = number("slots");
    s.kv_on_demand = o.flag("kv-on-demand");
    s.prompt_4bit = o.flag("prompt-4bit");
    s.outputs_8bit = o.flag("outputs-8bit");
#else
    NIBBLER_TRY(in_range("adapt-spares", 0, 64));
    s.adapt_spares = number("adapt-spares");
    s.lend = o.flag("lend");
#endif
    return s;
}

}  // namespace cascade3
