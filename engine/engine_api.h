// engine_api.h - the border between the kernel's interface (kernel/engine.cpp) and the engine: what a request hands the
// engine, how generated tokens come back (a Sink, called on the launch thread), and the status snapshot. Implemented by
// nh/engine/engine.cpp.
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "chat/call_names.h"
#include "engine/constraint.h"
#include "names.h"
#include "sdk/api/kernel.h"

namespace fp4 {

// No exception crosses a component border: errors are fp4::Error of names.h (one sentence for a log or an HTTP 500) and
// Result<T> = std::expected<T, Error>.
using SlotId = uint64_t;   // 1, 2, 3, ... per process; 0 = none

struct Penalties {
    float presence = 0.0f;
    float frequency = 0.0f;
    float repetition = 1.0f;  // repetition_penalty (1 = off)
    int32_t last_n = 64;      // penalty window over prompt + output (repeat_last_n; -1 = the whole context)
};

// temperature 0 = greedy. top_k <= 0: every token.
struct Sampling {
    float temperature = 1.0f;
    float top_p = 0.95f;
    float min_p = 0.0f;
    int32_t top_k = 20;
    uint64_t seed = 0;
    Penalties pen;
};

// Token log-probabilities, when the request asked for them (RequestSpec::top_logprobs >= 0): the natural
// log-probability of the written token and of the n_top most likely ones (most likely first, ties to the lower id), all
// from the f32 logits row before temperature and penalties.
inline constexpr int kMaxTopLogprobs = 20;
struct TokenInfo {
    float logprob = 0.0f;
    int32_t n_top = 0;
    std::array<int32_t, kMaxTopLogprobs> top_ids{};
    std::array<float, kMaxTopLogprobs> top_logprobs{};
};

// What the engine reads of one request. Everything is copied by submit() before it returns.
struct RequestSpec {
    std::span<const int32_t> ids;                 // the whole prompt, a forced call's opening included
    Sampling sampling;
    int32_t max_tokens = 0;                       // > 0; the server has already clamped it to the context
    std::span<const int32_t> stop_ids;            // besides the two end tokens 11 and 2, which always stop
    int32_t top_logprobs = -1;                    // -1: no TokenInfo; 0..20: fill TokenInfo with that many alternatives
    // The conversation cache shares only between requests with the same salt. Empty: no salt (requests without one share
    // with each other, never with salted ones).
    std::string_view cache_salt;
    // false reads the whole prompt cold and keeps nothing of the request for later ones.
    bool cache_prompt = true;
    // OpenAI's `prediction` (predicted outputs), tokenized: text the answer is expected to repeat largely (an edited
    // file). Drafts are copied from it as from the text so far; they are only checked against the tokens the model
    // chooses, so the tokens never change. Empty: none.
    std::span<const int32_t> prediction;
    // The prompt's files without their line numbers, tokenized, -1 between two: also for drafts only.
    std::span<const int32_t> unnumbered;
    // A forced tool call's name among several (chat/call_names.h): the ids end with the opening "<tool_call>\n<function",
    // and what follows must spell "=" + one of these names + ">". Null: none. Immutable; the engine keeps the pointer
    // until the request is done.
    std::shared_ptr<const chat::CallNames> call_names;
    // Structured output (constraint.h): the reply is held to a grammar. start: now (it begins right after the prompt),
    // after_think (where the answer begins: once the model has ended its thinking), on_trigger (right after the model
    // writes `trigger`, which itself is written freely; when the State is done() the request writes freely again until
    // the next trigger: a strict tool's call, trigger <tool_call>, the grammar ending with </tool_call>). Null program:
    // none. Immutable; the engine keeps the pointer until the request is done.
    struct GrammarSpec {
        enum class Start : uint8_t { now, after_think, on_trigger };
        std::shared_ptr<const grammar::Program> program;
        Start start = Start::now;
        int32_t trigger = -1;       // on_trigger's id
    } grammar;
    // One call wanted (parallel_tool_calls false, or a named tool_choice): outside the thinking the engine ends the
    // request at the model's first </tool_call> (FinishReason::stop; the id is delivered, like an end token, and not
    // fed), so the conversation cache holds the reply as the next turn's template writes it. Inside the thinking
    // </tool_call> is text. False: no such stop.
    bool one_call = false;
};

enum class FinishReason : uint8_t {
    stop,       // an end token, a stop id, the end of a grammar or of the one call: delivered as the last id
    length,     // max_tokens or the context limit
    cancelled,  // cancel(): nothing was delivered after the round the flag was seen in
    error,      // Finish::error says why
};

// How far the prompt is: after each part of it, and once more when decoding starts.
struct Progress {
    int32_t total = 0;      // prompt tokens
    int32_t cached = 0;     // tokens the conversation cache held
    int32_t processed = 0;  // tokens read so far, the cached ones included
    double ms = 0.0;        // since the read began
};

// The end of a request with the engine's own clocks: prompt_ms covers the read of the prompt tokens that were not
// cached; predicted_ms runs from the start of decoding to the end; decoded_n is the engine's own count for the rates.
struct Finish {
    FinishReason reason = FinishReason::stop;
    int32_t slot = -1;              // the row it ran in, -1 if it never got one
    int32_t prompt_tokens = 0;
    int32_t cached_tokens = 0;
    int32_t predicted_n = 0;
    int32_t decoded_n = 0;
    int32_t draft_n = 0;
    int32_t draft_accepted = 0;
    int32_t prediction_accepted = 0;   // of draft_accepted: drafts copied from RequestSpec::prediction and kept
    double prompt_ms = 0.0;
    double predicted_ms = 0.0;
    const char* error = nullptr;    // static text
};

// Receives one request's events, in order. progress() and tokens() run on the launch thread and must not block or
// allocate. done() is called exactly once, as the last call; the sink may be deleted inside it.
class Sink {
public:
    virtual ~Sink() = default;
    virtual void progress(const Progress&) {}
    // ids of one round; info has one entry per id when logprobs were asked, else it is empty.
    virtual void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) = 0;
    virtual void done(Finish) = 0;
};

enum class SlotState : uint8_t { idle, prefill, decoding };

// One row of the snapshot the launch thread publishes after each round.
struct SlotStatus {
    SlotId request = 0;
    SlotState state = SlotState::idle;
    int32_t prompt_tokens = 0;
    int32_t prefill_done = 0;       // tokens of the prompt read so far
    int32_t reused = 0;             // tokens the conversation cache held
    int32_t generated = 0;
    int32_t max_tokens = 0;
    int32_t ctx_used = 0;
    int32_t drafts_offered = 0;
    int32_t drafts_accepted = 0;
    double ttft_s = -1.0;           // < 0 until the first token
    double prompt_ms = -1.0;
    double read_ms = 0.0;           // while the prompt is read: ms since the read began
    float tok_s = 0.0f;
    float draft_len = 0.0f;         // tokens a round writes, the mean so far
};

// The conversation cache's counters: how often a request found a resume point and how many prompt tokens that saved, how
// many conversations had to go, and how full the resume points are. Points that stay full while evictions climb want
// more of them (the option snapshots) or a host tier (host-cache-gib).
struct CacheStatus {
    int64_t lookups = 0, hits = 0;                // requests admitted, and those that resumed
    int64_t tokens_reused = 0;                    // prompt tokens the resumes spared
    int64_t snapshots_taken = 0;
    int64_t forks = 0;                            // a conversation continued from another slot's
    int64_t evictions = 0;                        // conversations that lost their place
    int32_t conversations = 0, idle = 0;
    int32_t snapshots_used = 0, snapshots = 0;    // resume points: how many are in use, and how many there are
    int64_t tokens = 0;                           // tokens whose K and V lie on the GPU now
    int64_t host_tokens = 0, host_tokens_max = 0; // the same in the host tier, and the most it holds
    int32_t host_conversations = 0;               // host tier (the option host-cache-gib): conversations kept there now
    int64_t host_saves = 0, host_restores = 0;    // host tier: conversations copied to it and back
};

inline constexpr int kMaxSlots = 32;
struct StatusSnapshot {
    uint64_t round = 0;
    int32_t total_slots = 0;
    int32_t queued = 0;
    int32_t n_ctx = 0;              // context limit of one conversation in tokens
    std::array<SlotStatus, kMaxSlots> slots{};
    CacheStatus cache{};
};

// What the engine is started with (kernel/settings.cpp makes it from the options).
struct Settings {
    nibbler::Turns* turns = nullptr;   // when other models are loaded beside this one: its turns on the GPU
    std::string model_dir;          // the checkpoint folder
    std::string drafter_dir;        // the drafter's folder, DFlash 2 or DSpark; empty: none
    int32_t max_context = 65536;
    int32_t slots = 1;              // rows; one row = one GPU stream
    double warm_hold_s = 30;        // seconds the GPU is kept at full clocks after a request (nh/warm.h: the next prompt
                                    // is read ~0.2-0.45 s sooner after a pause); 0: off
    int32_t adapt_spares = 4;       // free GPU expert blocks for the adaptive hot set (decode's experts follow the text,
                                    // nh/model.cpp swap_tick: +13-18 % decode); 0: off
    bool lend = true;               // between prompts the prompt path's idle memory holds more routed experts
                                    // (nh/model.h ModelOptions::lend; only where some are in system RAM)
    bool copy = true;               // drafts copied from the text itself or the request's prediction (nh/draft.h), checked
                                    // several a step; the tokens do not change
    bool prompt_4bit = false;       // N1X: the expert layers' inputs in 4 bits while a prompt is read
                                    // (PrefillRunner::Sizes moe4)
    bool outputs_8bit = false;      // N1X: the Mamba and attention layers' output matrices in 8 bits instead of 4
                                    // (nh/model.h ModelOptions::out8)
    int32_t prompt_chunk = 0;       // largest prompt chunk in rows; 0: 16,384, each chunk streaming the cold experts once;
                                    // 8,192 leaves more VRAM for experts
    int32_t kv8 = 1;                // the conversation cache as 8-bit codes: 1 on, 0 off (16-bit)
    bool kv_on_demand = false;      // N1X: a slot's K and V take GPU memory as the conversation grows
                                    // (nh/model.h ModelOptions::kv_on_demand)
    int32_t copy_wide = -1;         // the most rows of a verify step for copies; -1: the most the machine takes; 0: up to 8
    int32_t snap_stride = 0;        // a resume point every this many tokens of a long read; 0: none
    double host_cache_gib = 0;      // the conversation cache's host tier: GiB of pinned RAM for the K and V of
                                    // conversations another one pushes out; 0: off
    int32_t snapshots = -1;         // resume points; -1: 4 and 2 more per slot
};

// The engine. One per kernel; the server calls submit/cancel/status from any thread, sinks are called from the launch
// thread.
class Engine {
public:
    // Loads the model, builds its graphs, starts the launch thread. The device has been started (sdk/nvidia/device.h).
    static Result<std::unique_ptr<Engine>> open(const Settings&);
    // What a start with these settings would take on this machine as it is now. No CUDA context, no weights read.
    // `freed`: memory in use that counts as free (nibbler::Start); null: none.
    struct Plan {
        bool ok = false;
        std::string error;                      // !ok: why the start would fail, a sentence with what to do
        Fault fault = Fault::busy;              // and whether that may change by itself (busy) or not (request)
        uint64_t device = 0, pinned = 0;        // bytes of GPU memory with the conversations' part, and pinned memory
        int32_t context = 0, slots = 0;
        std::string json;                       // all of it by part, with the machine's own figures
    };
    static Plan plan(const Settings&, const nibbler::HeldMemory* freed);
    virtual ~Engine() = default;
    // Any thread. Copies the spec and queues the request. An error means nothing was queued and the sink is not called.
    virtual Result<SlotId> submit(const RequestSpec&, Sink*) = 0;
    // Any thread, any time, also after done(): sets the request's cancel flag. Unknown ids are ignored.
    virtual void cancel(SlotId) = 0;
    // Any thread, never waits for the GPU: a copy of the snapshot of the last round.
    virtual StatusSnapshot status() const = 0;
    // The memory the engine holds, by part, as one JSON object with the names of the plan's "need", and the options in
    // effect by their names. Any thread.
    virtual std::string memory() const = 0;
    virtual std::string options() const = 0;
};

}  // namespace fp4
