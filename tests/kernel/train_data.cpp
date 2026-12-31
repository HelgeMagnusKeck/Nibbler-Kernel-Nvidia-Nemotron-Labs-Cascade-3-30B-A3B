// train_data.cpp - makes the data to train a draft model with (tests/train): the model's own replies to many requests,
// written several at once through the engine, and for each of them the hidden states a draft model reads. No test.
//
//   cascade3_train_data write <requests> <replies> [--slots N] [--seconds S] [--context N]
//       requests: a line each: name TAB temperature TAB seed TAB most tokens TAB the chat request as JSON.
//       replies:  a line each: name TAB prompt tokens TAB why it ended TAB all ids TAB the reply's text as a JSON string.
//       Lines are added; names that are there already are left out. After S seconds nothing new is begun.
//   cascade3_train_data taps <replies> <folder> [--seconds S] [--most N] [--fast 1]
//       <folder>/<name>.taps: [taps][n][2688] fp16 of prompt and reply, in the prompt path's exact form
//       (--fast 1: in the one the server reads prompts in). Those that are there already are left out, and replies
//       of more than N tokens (6,000).
//
// The model: NIBBLER_MODEL_DIR, the drafter (write: any, for the speed; taps: which layers): NIBBLER_DRAFTER_DIR.
#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include "kernel/engine.h"
#include "kernel/front.h"
#include "kernel/settings.h"
#include "nh/model.h"
#include "sdk/json/builder.h"
#include "sdk/nvidia/device.h"
#include "tests/devdirs.h"

using namespace nibbler;
using namespace cascade3;

namespace {

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

std::vector<std::string_view> fields(std::string_view line) {
    std::vector<std::string_view> f;
    for (size_t a = 0; a <= line.size();) {
        const size_t b = std::min(line.find('\t', a), line.size());
        f.push_back(line.substr(a, b - a));
        a = b + 1;
    }
    return f;
}

struct Writer {
    std::mutex mu;
    std::condition_variable cv;
    int running = 0, done = 0;
    int64_t tokens = 0, drafted = 0, kept = 0;
    std::FILE* out = nullptr;
    const CascadeFront* front = nullptr;
};

class Reply final : public Sink {
public:
    Reply(Writer& w, std::string name, std::unique_ptr<Prompt> p) : prompt(std::move(p)), w_(w), name_(std::move(name)) {}
    void tokens(std::span<const int32_t> ids, std::span<const TokenInfo>) override { ids_.insert(ids_.end(), ids.begin(), ids.end()); }
    void done(const Finish& f) override {
        std::string text, line = name_ + '\t' + std::to_string(prompt->ids.size()) + '\t' +
                                 (f.reason == FinishReason::stop ? "stop" : f.reason == FinishReason::length ? "length" : "failed") + '\t';
        for (const int32_t t : prompt->ids) line += std::to_string(t) + ' ';
        for (const int32_t t : ids_) line += std::to_string(t) + ' ';
        line.back() = '\t';
        w_.front->tokenizer().decode(ids_, text);
        line += '"';
        json::append_escaped(line, text);
        line += "\"\n";
        std::lock_guard l(w_.mu);
        if (f.reason == FinishReason::stop || f.reason == FinishReason::length) std::fwrite(line.data(), 1, line.size(), w_.out);
        else std::printf("%s: %.*s\n", name_.c_str(), static_cast<int>(f.error.size()), f.error.data());
        --w_.running, ++w_.done, w_.tokens += f.written, w_.drafted += f.drafted, w_.kept += f.drafts_kept;
        w_.cv.notify_all();
        over = true;
    }
    std::unique_ptr<Prompt> prompt;
    std::atomic<bool> over = false;

private:
    Writer& w_;
    std::string name_;
    std::vector<int32_t> ids_;
};

int write(const char* from, const char* to, int slots, int context, double seconds) {
    std::set<std::string> have;
    {
        std::ifstream in(to, std::ios::binary);
        for (std::string line; std::getline(in, line);) have.insert(line.substr(0, line.find('\t')));
    }
    Options options(cascade3::options());
    const auto set = [&](std::string_view name, const std::string& value) {
        if (const auto r = options.set(name, value); !r) std::printf("%s\n", r.error().message.c_str());
    };
    set("context", std::to_string(context));
    set("slots", std::to_string(slots));
    set("drafter", fp4::model::dev_drafter_dir());
    const std::string model = fp4::model::dev_model_dir();
    const Start start{.folder = model, .options = &options};
    const auto front = CascadeFront::open(start, kMaxContext);
    if (!front) return std::printf("%s\n", front.error().message.c_str()), 1;
    const auto s = settings(start);
    if (!s) return std::printf("%s\n", s.error().message.c_str()), 1;
    auto e = open_engine(*s);
    if (!e) return std::printf("%s\n", e.error().message.c_str()), 1;

    Writer w;
    w.front = front->get();
    w.out = std::fopen(to, "ab");
    std::ifstream in(from, std::ios::binary);
    if (!w.out || !in) return std::printf("cannot open %s or %s\n", from, to), 1;
    std::vector<std::unique_ptr<Reply>> open;
    const double t0 = now_s();
    int left = 0;
    for (std::string line; std::getline(in, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const auto f = fields(line);
        if (f.size() != 5 || have.contains(std::string(f[0]))) continue;
        if (now_s() - t0 > seconds) { ++left; continue; }
        auto p = (*front)->chat(f[4], {});
        if (!p) { std::printf("%.*s: %s\n", static_cast<int>(f[0].size()), f[0].data(), p.error().message.c_str()); continue; }
        Request r;
        std::from_chars(f[1].data(), f[1].data() + f[1].size(), r.sampling.temperature);
        std::from_chars(f[2].data(), f[2].data() + f[2].size(), r.sampling.seed);
        std::from_chars(f[3].data(), f[3].data() + f[3].size(), r.max_tokens);
        r.sampling.top_p = 0.95f;
        {
            std::unique_lock l(w.mu);
            w.cv.wait(l, [&] { return w.running < slots + 2; });
            ++w.running;
        }
        std::erase_if(open, [](const auto& x) { return x->over.load(); });
        open.push_back(std::make_unique<Reply>(w, std::string(f[0]), std::move(*p)));
        r.prompt = open.back()->prompt.get();
        if (const auto id = (*e)->submit(r, open.back().get()); !id) {
            std::printf("%s\n", id.error().message.c_str());
            std::lock_guard l(w.mu);
            --w.running;
            open.pop_back();
        }
    }
    {
        std::unique_lock l(w.mu);
        w.cv.wait(l, [&] { return w.running == 0; });
    }
    e->reset();
    std::fclose(w.out);
    const double t = now_s() - t0;
    std::printf("%d replies, %lld tokens in %.0f s: %.0f tok/s, %lld of %lld drafts kept; %d requests left\n", w.done,
                static_cast<long long>(w.tokens), t, w.tokens / t, static_cast<long long>(w.kept), static_cast<long long>(w.drafted), left);
    return 0;
}

int taps(const char* from, const std::filesystem::path& to, double seconds, int most, bool fast) {
    fp4::nh::ModelOptions opt;
    opt.dir = fp4::model::dev_model_dir();
    opt.draft_model = fp4::model::dev_drafter_dir();
    opt.max_ctx = most + 64;
    opt.prompt_f8 = fast;
    auto m = fp4::nh::Model::load(opt);
    if (!m) return std::printf("%s\n", m.error().message.c_str()), 1;
    std::ifstream in(from, std::ios::binary);
    std::vector<uint16_t> v;
    std::vector<int32_t> ids;
    const double t0 = now_s();
    int64_t tokens = 0;
    int n = 0, left = 0;
    double reading = 0;
    for (std::string line; std::getline(in, line);) {
        const auto f = fields(line);
        if (f.size() != 5) continue;
        const std::filesystem::path file = to / (std::string(f[0]) + ".taps");
        if (std::filesystem::exists(file)) continue;
        if (now_s() - t0 > seconds) { ++left; continue; }
        ids.clear();
        for (const char *p = f[3].data(), *end = p + f[3].size(); p < end; ++p) {
            int32_t t = 0;
            p = std::from_chars(p, end, t).ptr;
            ids.push_back(t);
        }
        if (static_cast<int>(ids.size()) > most) continue;
        const double t1 = now_s();
        if (const auto e = (*m)->prompt_taps(ids, v); !e) return std::printf("%s\n", e.error().message.c_str()), 1;
        reading += now_s() - t1;
        const std::filesystem::path part = to / "part.tmp";
        std::FILE* o = std::fopen(part.string().c_str(), "wb");
        if (!o || std::fwrite(v.data(), 2, v.size(), o) != v.size() || std::fclose(o)) return std::printf("cannot write %s\n", part.string().c_str()), 1;
        std::filesystem::rename(part, file);
        ++n, tokens += static_cast<int64_t>(ids.size());
    }
    std::printf("%d replies, %lld tokens in %.0f s (%.0f s of it the model); %d left\n", n, static_cast<long long>(tokens), now_s() - t0, reading, left);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    int slots = 8, context = 16384, most = 6000, fast = 0;
    double seconds = 1e9;
    for (int i = 4; i + 1 < argc; i += 2) {
        if (!std::strcmp(argv[i], "--slots")) slots = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--context")) context = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--most")) most = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--fast")) fast = std::atoi(argv[i + 1]);
        else if (!std::strcmp(argv[i], "--seconds")) seconds = std::atof(argv[i + 1]);
    }
    if (argc < 4) return std::printf("cascade3_train_data write <requests> <replies> | taps <replies> <folder>\n"), 2;
    if (auto d = gpu::start(); !d) return std::printf("%s\n", d.error().message.c_str()), 1;
    return !std::strcmp(argv[1], "write") ? write(argv[2], argv[3], slots, context, seconds) : taps(argv[2], argv[3], seconds, most, fast != 0);
}
