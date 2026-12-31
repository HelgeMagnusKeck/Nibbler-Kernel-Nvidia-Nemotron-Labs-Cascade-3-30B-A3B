// reopen_tests.cpp - the engine behind the server's interface, loaded three times in one process: every load writes the
// same tokens (on the N1X with the same probabilities) and gives its GPU memory back when it ends, also while it still
// keeps the GPU at full clocks (warm-hold); and what a request asks for arrives: a cancel, the end after one call, a
// grammar, a stop token, the conversation cache and its salts, two requests at once. GPU; loads the model.
//
//   cascade3_reopen_tests        NIBBLER_MODELS set (tests/devdirs.h); with a drafter there the second load has it
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <thread>

#include "kernel/engine.h"
#include "kernel/front.h"
#include "kernel/settings.h"
#include "nh/machine.h"
#include "sdk/nvidia/device.h"
#include "server/grammar/gbnf.h"
#include "server/grammar/language.h"
#include "tests/devdirs.h"

using namespace nibbler;
using namespace cascade3;

namespace {

int g_checks = 0, g_failed = 0;
bool check(bool ok, const std::string& what) {
    ++g_checks;
    g_failed += !ok;
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    std::fflush(stdout);
    return ok;
}

class Wait final : public Sink {
public:
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo> info) override {
        std::lock_guard l(mu_);
        ids_.insert(ids_.end(), ids.begin(), ids.end());
        for (const TokenInfo& t : info) {
            numbers_.push_back(t.logprob);
            for (const NibAlternative& a : t.top) numbers_.push_back(static_cast<float>(a.id)), numbers_.push_back(a.logprob);
        }
        cv_.notify_all();
    }
    void done(const Finish& f) override {
        std::lock_guard l(mu_);
        fin_ = f, over_ = true;
        cv_.notify_all();
    }
    void wait_for(size_t tokens) {
        std::unique_lock l(mu_);
        cv_.wait(l, [&] { return over_ || ids_.size() >= tokens; });
    }
    Finish wait() {
        std::unique_lock l(mu_);
        cv_.wait(l, [&] { return over_; });
        return fin_;
    }
    std::vector<int32_t> ids_;
    std::vector<float> numbers_;   // every probability and alternative

private:
    std::mutex mu_;
    std::condition_variable cv_;
    Finish fin_;
    bool over_ = false;
};

struct Got {
    Finish fin;
    std::vector<int32_t> ids;
    std::vector<float> numbers;
    bool operator==(const Got& o) const { return ids == o.ids && numbers == o.numbers; }
};

Request ask(const Prompt& p, int32_t tokens) {
    Request r;
    r.prompt = &p, r.max_tokens = tokens;
    r.sampling.temperature = 0;
    return r;
}
Got run(Engine& e, const Request& r) {
    Wait w;
    Got g;
    if (const auto id = e.submit(r, &w); !id) {
        g.fin.reason = FinishReason::failed;
        std::printf("  not taken: %s\n", id.error().message.c_str());
        return g;
    }
    g.fin = w.wait();
    g.ids = std::move(w.ids_), g.numbers = std::move(w.numbers_);
    return g;
}

std::vector<int32_t> ids_of(const std::string& file) {
    std::ifstream in(std::string(CASCADE3_TESTS) + file);
    std::vector<int32_t> v;
    for (int32_t x; in >> x;) {
        v.push_back(x);
        if (in.peek() == ',') in.get();
    }
    return v;
}

const char* kChat = R"({"messages":[{"role":"user","content":"Write a C++ function that reverses a string in place."}],)"
                    R"("reasoning_effort":"off"})";
const char* kJson = R"({"messages":[{"role":"user","content":"Give me a random number between 1 and 9 as JSON."}],)"
                    R"("reasoning_effort":"off"})";
// Files that a repository has: asked for a.txt and b.txt the model is close to answering without a call.
const char* kCalls = R"({"messages":[{"role":"user","content":"Read README.md and docs/plan.md, both at once, with two calls."}],)"
                     R"("reasoning_effort":"off","tools":[{"type":"function","function":{"name":"read_file","parameters":)"
                     R"({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]})";

// Two questions about one long text: the second reads only its end again, and writes what it writes where it reads all.
// On x64 two whole reads can differ already: the cores take a share of the experts, another one each time, and round
// differently. So there the second answer has to be right, for an item that the model finds after a whole read too.
void long_text(Engine& e, const CascadeFront& f) {
    std::string text;
    for (int i = 0; i < 5400; ++i) text += std::format("item {}: price {} euros\\n", i, 10 + (i * 7919) % 89);
    const auto question = [&](int item) {
        return f.chat(R"({"messages":[{"role":"user","content":")" + text + std::format("What is the price of item {}? Answer with the number only.", item) +
                      R"("}],"reasoning_effort":"off"})", {});
    };
#ifdef CASCADE3_N1X
    const int item = 3210;
#else
    const int item = 2900;
#endif
    const auto a = question(1234), b = question(item);
    if (!check(a && b, "the long prompts")) return;
    Request r = ask(**a, 8);
#ifdef CASCADE3_N1X
    r.top_logprobs = 5;
#endif
    const Got first = run(e, r);
    r.prompt = &**b;
    const Got second = run(e, r);
    const int read = second.fin.prompt_tokens - second.fin.cached_tokens;
    check(first.fin.cached_tokens < 1024 && first.fin.prompt_tokens >= 65536 && read > 0 && read <= 1024 + 64 + 16,
          std::format("a second question about a text of {} tokens reads {} again", first.fin.prompt_tokens, read));
#ifdef CASCADE3_N1X
    r.cache_salt = "another client";
    const Got whole = run(e, r);
    check(whole.fin.cached_tokens == 0 && second == whole, "and writes the same as where all of it is read");
#else
    std::string answer;
    f.tokenizer().decode(second.ids, answer);
    const int price = 10 + (item * 7919) % 89;
    check(answer.starts_with(std::to_string(price)), std::format("and finds the price: {} for {}", answer, price));
#endif
}

void requests(Engine& e, const CascadeFront& f) {
    const auto chat = f.chat(kChat, {}), json = f.chat(kJson, {}), calls = f.chat(kCalls, {});
    if (!check(chat && json && calls, "the prompts")) return;

    // the conversation cache: the same prompt again, and with another salt
    Request r = ask(**chat, 40);
    const Got cold = run(e, r), warm = run(e, r);
    check(cold.ids == warm.ids && warm.fin.cached_tokens > 0, std::format("the same request again takes {} of {} tokens from "
          "the cache and writes the same", warm.fin.cached_tokens, warm.fin.prompt_tokens));
    r.cache_salt = "another client";
    const Got salted = run(e, r);
    check(salted.fin.cached_tokens == 0 && salted.ids == cold.ids, "another salt shares nothing");
    r.cache_salt = {}, r.cache = false;
    check(run(e, r).fin.cached_tokens == 0, "cache off reads everything");
    r.cache = true;

    // a stop token: the reply's tenth
    const int32_t stop = cold.ids.at(9);
    const auto first = static_cast<size_t>(std::ranges::find(cold.ids, stop) - cold.ids.begin());
    r.stop_ids = {&stop, 1};
    const Got stopped = run(e, r);
    check(stopped.fin.reason == FinishReason::stop && stopped.ids.size() == first + 1 && stopped.ids.back() == stop,
          "a stop token ends the reply and is delivered");
    r.stop_ids = {};

    // go on behind tokens of the reply: the rest is the same
    r.more = std::span(cold.ids).first(12);
    r.max_tokens = 28;
    const Got rest = run(e, r);
    check(std::ranges::equal(rest.ids, std::span(cold.ids).subspan(12)), "a reply goes on where it was cut");
    r.more = {}, r.max_tokens = 40;

    // cancel
    {
        Wait w;
        Request longer = ask(**chat, 4000);
        const auto id = e.submit(longer, &w);
        w.wait_for(10);
        if (id) e.cancel(*id);
        const Finish fin = w.wait();
        check(id && fin.reason == FinishReason::cancelled && w.ids_.size() < 1000, "a cancelled request ends");
    }

    // a grammar for the whole reply
    const auto language = grammar::Language::make(f);
    if (check(language.has_value(), "the server knows the model's language")) {
        auto g = grammar::compile_gbnf("root ::= \"{\\\"number\\\": \" [1-9] \"}\" <[11]>", (*language)->vocabulary);
        if (check(g.has_value(), g ? "a grammar" : g.error().message)) {
            Request q = ask(**json, 40);
            q.grammar = *g;
            const Got o = run(e, q);
            std::string text;
            f.tokenizer().decode(o.ids, text);
            check(o.fin.reason == FinishReason::stop && text.starts_with("{\"number\": ") && text.ends_with("}<|im_end|>") &&
                      text.size() == 13 + 10, "a grammar holds the reply: " + text);
        }
    }

    // one call
    Request c = ask(**calls, 200);
    const Got both = run(e, c);
    c.one_call = true;
    const Got one = run(e, c);
    check(std::ranges::count(both.ids, kCallClose) == 2 && std::ranges::count(one.ids, kCallClose) == 1 &&
              one.ids.back() == kCallClose && one.fin.reason == FinishReason::stop, "one_call ends the reply after the first call");

    // two at once: with one slot the second waits, with two they are written together; the same tokens as alone
    Wait a, b;
    const Request ra = ask(**chat, 60), rb = ask(**json, 60);
    const Got alone_a = run(e, ra), alone_b = run(e, rb);
    const auto ia = e.submit(ra, &a), ib = e.submit(rb, &b);
    a.wait(), b.wait();
    check(ia && ib && *ia != *ib && a.ids_ == alone_a.ids && b.ids_ == alone_b.ids, "two requests at once write what each writes alone");
    const Status s = e.status();
    check(!s.failed && s.queued == 0 && s.lookups > 0 && s.hits > 0 &&
              std::ranges::all_of(s.slots, [](const Slot& x) { return x.state == SlotState::idle; }), "the status afterwards");
}

double used_gib() {
    const auto m = gpu::process_memory();   // Windows
    if (m) return static_cast<double>(m->dedicated + m->shared) / (1u << 30);
    const auto s = gpu::share_used();
    return s ? static_cast<double>(*s) / (1u << 30) : 0;
}

// The same once it is at most `limit`, or after ten seconds. Under WSL the driver's count still has the last block that was
// freed, until a large one is taken and given back.
double used_gib_at_most(double limit) {
    double now = used_gib();
    for (int i = 0; i < 20 && now > limit; ++i, now = used_gib()) {
#ifndef _WIN32
        void* block = nullptr;
        if (cudaMalloc(&block, size_t{20} << 30) == cudaSuccess) cudaFree(block);
        else (void)cudaGetLastError();
#endif
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    return now;
}

}  // namespace

int main() {
    if (auto d = gpu::start(); !d) return std::printf("FAIL %s\n", d.error().message.c_str()), 1;
    const std::string model = fp4::model::dev_model_dir(), drafter = fp4::model::dev_drafter_dir();
    Options options(cascade3::options());
    const auto set = [&](std::string_view name, std::string_view value) {
        if (const auto r = options.set(name, value); !r) check(false, r.error().message);
    };
    set("context", "81920");
    set("warm-hold", "20");
#ifdef CASCADE3_N1X
    set("slots", "2");
#else
    set("adapt-spares", "0");   // where an expert runs changes the last bits
#endif
    const Start start{.folder = model, .options = &options};
    const auto front = CascadeFront::open(start, kMaxContext);
    if (!front) return std::printf("FAIL %s\n", front.error().message.c_str()), 1;
    std::vector<int32_t> text = ids_of("nh/spec/rewrite.ids");
    const auto read = (*front)->prompt(text), chat = (*front)->chat(kChat, {});
    if (!read || !chat) return std::printf("FAIL the prompts\n"), 1;

    const bool have_drafter = std::filesystem::exists(std::filesystem::path(drafter) / "config.json");
    std::vector<Got> want;
    const double before = used_gib();
    for (int load = 0; load < 3; ++load) {
        // A drafter only proposes: with it the second load must write the same.
        set("drafter", load == 1 && have_drafter ? std::string_view(drafter) : std::string_view());
        const auto s = settings(start);
        if (!check(s.has_value(), "the settings")) return 1;
        const auto t0 = std::chrono::steady_clock::now();
        const auto seconds = [](auto since) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count(); };
        auto e = open_engine(*s);
        if (!check(e.has_value(), std::format("load {}{}: {}", load + 1, load == 1 && have_drafter ? " with the drafter" : "",
                                              e ? std::format("{:.1f} s", seconds(t0)) : e.error().message)))
            return 1;
        std::vector<Got> got;
        for (const Prompt* p : {read->get(), chat->get()}) {
            Request r = ask(*p, 60);
            r.cache = false;
            r.top_logprobs = 5;
            got.push_back(run(**e, r));
        }
        if (load == 0) {
            want = got;
            check(got[0].ids.size() == 60 && got[1].ids.size() == 60 && got[0].numbers.size() == 60 * 11,
                  std::format("60 tokens after {} and {} are the reference", (*read)->ids.size(), (*chat)->ids.size()));
        } else {
            check(got[0].ids == want[0].ids && got[1].ids == want[1].ids, "the same tokens as the first load");
#ifdef CASCADE3_N1X   // on x64 each load may place other experts on the GPU, whose sums end in other last bits
            if (load == 2) check(got == want, "and the same probabilities, bit for bit");
#endif
        }
        if (load == 1) requests(**e, **front), long_text(**e, **front);
        // The last request was a moment ago: the engine still holds the GPU's clocks.
        const auto t1 = std::chrono::steady_clock::now();
        e->reset();
        const double close = seconds(t1);
        check(close < 10, std::format("unloaded in {:.1f} s", close));
        // What stays is CUDA's: the code of the kernels that ran.
        const double left = used_gib_at_most(before + 0.5);
        check(left <= before + 0.5, std::format("{:.2f} GiB of memory are used, {:.2f} before the first load", left, before));
    }
    std::printf("reopen_tests: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
