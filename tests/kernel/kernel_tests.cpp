// kernel_tests.cpp - the part of the kernel that faces the server: which GPUs and folders it accepts and what it says
// about the others, the options, the prompts of the reference's own requests (tests/chat/cases.json), prompts with a
// forced tool call, replies as the server's events, and where the library's lines go.
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <thread>

#include "engine/log.h"
#include "kernel/front.h"
#include "kernel/settings.h"
#include "nh/machine.h"
#include "tests/devdirs.h"

using namespace nibbler;
using namespace cascade3;

extern "C" const NibKernel* nibbler_kernel(void);
namespace cascade3 {
Result<> runs_on(const Device& d);
}

namespace {

int g_checks = 0, g_failed = 0;
void check(bool ok, std::string_view what) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::printf("FAILED %.*s\n", static_cast<int>(what.size()), what.data());
}
bool has(std::string_view text, std::string_view part) { return text.find(part) != text.npos; }

NibStr str(std::string_view s) { return {s.data(), s.size()}; }
NibError into(std::string& s) {
    return {&s, [](void* to, int32_t, NibStr why) { static_cast<std::string*>(to)->assign(why.data, why.size); }};
}

void gpus() {
    const auto runs = [](int major, int minor, int sms, std::string& why) {
        const auto r = cascade3::runs_on({.arch = std::format("{}.{}", major, minor), .name = "the GPU", .units = sms});
        why = r ? "" : r.error().message;
        return r.has_value();
    };
    std::string why;
#ifdef CASCADE3_N1X
    check(runs(12, 1, 48, why), "runs on N1X and GB10");
    check(!runs(12, 0, 170, why) && has(why, "12.1") && has(why, "the GPU has 12.0"), "refuses a desktop Blackwell: " + why);
    check(!runs(12, 1, 20, why) && has(why, "48 SMs"), "refuses a smaller chip: " + why);
    check(!runs(8, 9, 36, why) && has(why, "8.9"), "refuses an RTX 40 card");
#else
    // On a processor without AVX-VNNI the answer is that, for the right GPU.
    check(runs(8, 9, 36, why) || has(why, "AVX"), "runs on RTX 40 cards: " + why);
    check(!runs(12, 1, 48, why) && has(why, "8.9") && has(why, "the GPU has 12.1"), "refuses an N1X: " + why);
#endif
}

void folders(const std::string& model) {
    const auto probe = [](std::string_view folder, NibModel& m, std::string& why) {
        why.clear();
        m = {.size = sizeof m};
        return nibbler_kernel()->probe(str(folder), &m, into(why)) != 0;
    };
    NibModel m;
    std::string why;
    check(probe(model, m, why) && m.max_context == 262144, "knows its model: " + why);
    const auto folder = std::filesystem::temp_directory_path() / "cascade3-kernel-tests";
    std::filesystem::create_directories(folder);
    const auto other = [&](const char* config) {
        std::ofstream(folder / "config.json") << config;
        return probe(folder.string(), m, why);
    };
    check(!other(R"({"model_type":"llama"})") && has(why, "'llama'"), "refuses another model: " + why);
    check(!other(R"({"model_type":"nemotron_h","num_hidden_layers":88,"hidden_size":4096})") && has(why, "size"),
          "refuses another size: " + why);
    check(!other(R"({"model_type":"nemotron_h","num_hidden_layers":52,"hidden_size":2688,"n_routed_experts":128})") &&
              has(why, "NVFP4"), "refuses the unquantized model: " + why);
    check(!other("{"), "refuses a broken config.json");
    std::filesystem::remove_all(folder);
    check(!probe(folder.string(), m, why) && has(why, "config.json"), "refuses a folder without config.json");
}

void option_table(const std::string& model) {
    const auto make = [&](std::initializer_list<std::pair<const char*, const char*>> set) {
        Options o(options());
        for (const auto& [name, value] : set)
            if (const auto r = o.set(name, value); !r) check(false, r.error().message);
        Start s;
        s.folder = model, s.options = &o;
        return settings(s);
    };
    const auto d = make({});
    check(d.has_value(), "the defaults make a start");
    if (!d) return std::printf("%s\n", d.error().message.c_str()), void();
    check(d->model_dir == model && d->drafter_dir.empty() && d->kv8 == 1 && d->copy && d->prompt_chunk == 16384 &&
              d->snap_stride == 0 && d->host_cache_gib == 0 && !d->prompt_4bit && d->slots == 1, "the defaults");
    check(d->copy_wide == -1 && d->snapshots == -1, "what is not set is the engine's to choose");
    const auto e = make({{"copy-wide", "0"}, {"copy", "off"}, {"kv8", "off"}, {"snapshots", "0"}, {"snap-stride", "4096"},
                         {"host-cache-gib", "1.5"}, {"prompt-chunk", "8192"}, {"warm-hold", "2"}, {"context", "8192"},
                         {"drafter", "a folder"}});
    check(e && e->copy_wide == 0 && !e->copy && e->kv8 == 0 && e->snapshots == 0 && e->snap_stride == 4096 &&
              e->host_cache_gib == 1.5 && e->prompt_chunk == 8192 && e->warm_hold_s == 2 && e->max_context == 8192 &&
              e->drafter_dir == "a folder", "what is set arrives");
    const auto refused = [&](std::initializer_list<std::pair<const char*, const char*>> set, std::string_view says) {
        const auto r = make(set);
        check(!r && has(r.error().message, says), says);
    };
    refused({{"context", "2000000"}}, "context is 2000000");
    refused({{"snapshots", "257"}}, "snapshots is 257");
    refused({{"host-cache-gib", "-1"}}, "host-cache-gib is -1");
    Options o(options());
#ifdef CASCADE3_N1X
    check(d->max_context == 262144 && d->warm_hold_s == 0, "the N1X's context, and clocks that need no holding");
    const auto n = make({{"slots", "4"}, {"prompt-4bit", "on"}});
    check(n && n->slots == 4 && n->prompt_4bit, "several requests at once, prompts in 4 bits");
    refused({{"slots", "9"}}, "slots is 9");
    check(!o.set("lend", "off") && !o.set("adapt-spares", "0"), "no options for experts outside the GPU");
#else
    check(d->max_context == 65536 && d->warm_hold_s == 30 && d->adapt_spares == 4 && d->lend, "the laptop's defaults");
    const auto n = make({{"adapt-spares", "0"}, {"lend", "off"}});
    check(n && n->adapt_spares == 0 && !n->lend, "the experts stay where they are");
    check(!o.set("slots", "2") && !o.set("prompt-4bit", "on"), "no options that act on the N1X only");
#endif
}

struct Text {
    std::string reasoning, content, calls;   // a call as name(arguments), "..." behind an unfinished one
};
Text read(const CascadeFront& f, const Prompt& p, std::string_view reply, bool end) {
    Text t;
    std::string streamed;
    const auto parser = f.parser(p);
    std::vector<Event> events;
    std::vector<int32_t> ids;
    f.encode(reply, true, ids);
    if (end) ids.push_back(kEndOfTurn);
    const auto take = [&] {
        for (const Event& e : events) {
            switch (e.kind) {
            case EventKind::reasoning: t.reasoning += e.text; break;
            case EventKind::content: t.content += e.text; break;
            case EventKind::tool_start: t.calls += e.name, streamed.clear(); break;
            case EventKind::tool_args: streamed += e.text; break;
            case EventKind::tool_end:
                t.calls += "(" + streamed + ")" + (e.complete ? "" : "...");
                check(!e.name.empty() && !e.text.empty(), "a call's end repeats its name and arguments");
                break;
            }
        }
        events.clear();
    };
    bool over = false;
    for (const int32_t id : ids) {
        over = parser->push(id, events);
        take();
    }
    check(over == end, "the end token ends the reply, and nothing else");
    if (!over) parser->finish(events), take();
    return t;
}

// The reference's prompts for the same requests: text and tokens.
void cases(const CascadeFront& f) {
    std::ifstream in(CASCADE3_TESTS "chat/cases.json", std::ios::binary);
    const std::string text(std::istreambuf_iterator<char>(in), {});
    json::Document doc;
    json::ParseOptions limits;
    limits.max_nodes = 1u << 24;
    if (!doc.parse(text, limits)) return check(false, "tests/chat/cases.json cannot be read");
    int same = 0, refused = 0, thinking = 0;
    for (const json::Value& c : doc.root().items()) {
        const std::string name(c["name"].as_string());
        std::string request;
        json::dump(c["request"], request);
        const auto p = f.chat(request, {.open_reply = c["generation"].as_bool(), .want_text = true, .grammar_writes_calls = true});
        if (c["error"].as_bool()) {
            check(!p && !p.error().message.empty(), name + ": must be refused");
            ++refused;
            continue;
        }
        if (!p) {
            check(false, name + ": refused: " + p.error().message);
            continue;
        }
        const json::Value& want = c["ids"];
        const auto ids = (*p)->ids;
        bool equal = ids.size() == want.size() && (*p)->text == c["text"].as_string();
        for (size_t i = 0; equal && i < ids.size(); ++i) equal = ids[i] == want[i].as_int64();
        check(equal, name + ": another prompt than the reference's");
        const bool open = !ids.empty() && ids.back() == kThinkOpen;
        check((*p)->thinking == open, name + ": whether it thinks");
        same += equal, thinking += open;
    }
    std::printf("%d prompts as the reference's (%d think), %d requests refused\n", same, thinking, refused);
    check(same > 100 && refused > 10 && thinking > 10, "enough of each kind");
}

constexpr std::string_view kTools =
    R"("tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object","properties":{"path":{"type":"string"}}}}},)"
    R"({"type":"function","function":{"name":"list_files","parameters":{"type":"object","properties":{}}}}])";

void prompts(const CascadeFront& f, const std::string& model) {
    const auto chat = [&](std::string_view more) {
        std::string r = R"({"messages":[{"role":"user","content":"Hello"}])";
        if (!more.empty()) r += "," + std::string(more);
        return f.chat(r + "}", {});
    };
    const auto of = [](const Result<std::unique_ptr<Prompt>>& p) -> const CascadePrompt& {
        return static_cast<const CascadePrompt&>(**p);
    };
    const auto plain = chat({});
    check(plain && (*plain)->thinking && (*plain)->effort == "high" && (*plain)->after_thinking.empty(),
          "a plain request thinks");
    if (!plain) return;
    const Text t = read(f, **plain, "I greet.</think>\n\nHello! \xF0\x9F\x98\x80", true);
    check(has(t.reasoning, "I greet.") && has(t.content, "Hello! \xF0\x9F\x98\x80") && t.calls.empty(), "thinking, then the answer");
    const Text loose = read(f, **plain, "Hm.</think>\n\n<tool_call>\n<function=list_files>\n</function>\n</tool_call>", true);
    check(loose.calls.empty() && has(loose.content, "<function=list_files>"), "without tools a call is text: " + loose.content);

    const auto quiet = chat(R"("reasoning_effort":"off")");
    check(quiet && !(*quiet)->thinking && (*quiet)->effort == "off", "effort off does not think");

    const std::string named = R"("tool_choice":{"type":"function","function":{"name":"read_file"}},)" + std::string(kTools);
    const auto now = chat(R"("reasoning_effort":"off",)" + named);
    check(now && !of(now).opening.empty() && (*now)->ids.size() > of(now).opening.size() &&
              std::ranges::equal((*now)->ids.last(of(now).opening.size()), of(now).opening) && !of(now).names,
          "a named call without thinking opens at the end of the prompt");
    if (now) {
        const Text c = read(f, **now, "<parameter=path>\na.txt\n</parameter>\n</function>\n</tool_call>", true);
        check(c.calls == R"(read_file({"path":"a.txt"}))" && c.content.empty(), "and the reply has the whole call: " + c.calls);
        const Text cut = read(f, **now, "<parameter=path>\na.t", false);
        check(cut.calls.starts_with("read_file(") && cut.calls.ends_with("..."), "a reply cut inside its call says so");
    }
    const auto later = chat(named);
    check(later && (*later)->thinking && std::ranges::equal((*later)->after_thinking, of(later).opening) &&
              !of(later).opening.empty(), "with thinking the opening comes after it");
    if (later) {
        const Text c = read(f, **later, "<tool_call>\n<function=read_file>\n</think>\n<tool_call>\n<function=read_file>\n"
                                        "<parameter=path>\nb\n</parameter>\n</function>\n</tool_call>", true);
        check(c.calls == R"(read_file({"path":"b"}))" && has(c.reasoning, "<function=read_file>"),
              "what looks like a call inside the thinking of a forced call is thinking: " + c.calls);
    }
    const auto any = chat(R"("tool_choice":"required",)" + std::string(kTools));
    check(any && of(any).names && of(any).names->names().size() == 2, "a required call among several is held to their names");
    if (!any) return;
    const auto free = chat(kTools);
    if (!free) return check(false, "a request with tools");
    const Text c = read(f, **free, "Hm.</think>\n\n<tool_call>\n<function=list_files>\n</function>\n</tool_call>", true);
    check(c.calls == "list_files({})", "a call the model makes by itself: " + c.calls);
    constexpr std::string_view kStrange = "Hm.</think>\n\n<tool_call>\n<function=web_search>\n</function>\n</tool_call>";
    check(read(f, **free, kStrange, true).calls == "web_search({})", "a call nobody offered stays a call");
    {
        Options o(options());
        check(o.set("unknown-calls-as-text", "on").has_value(), "unknown-calls-as-text");
        const auto other = CascadeFront::open({.folder = model, .options = &o}, kMaxContext);
        const auto p = other ? (*other)->chat(R"({"messages":[{"role":"user","content":"Hello"}],)" + std::string(kTools) + "}", {})
                             : Result<std::unique_ptr<Prompt>>(std::unexpected(other.error()));
        const Text s = p ? read(**other, **p, kStrange, true) : Text{};
        check(s.calls.empty() && has(s.content, "<function=web_search>"), "or text, when the user wants it so");
    }

    const auto edit = chat(R"("prediction":{"type":"content","content":[{"type":"text","text":"int main() {"},{"type":"text","text":"}"}]})");
    std::vector<int32_t> main;
    f.encode("int main() {}", false, main);
    check(edit && of(edit).prediction == main, "the client's prediction is kept for the drafts");

    check(!f.chat("{", {}) && !f.chat(R"({"messages":[{"role":"nobody","content":"x"}]})", {}), "broken requests are refused");
    const auto shown = f.chat(R"({"messages":[{"role":"user","content":"Hello"}]})", {.open_reply = false, .want_text = true});
    check(shown && !(*shown)->thinking && has((*shown)->text, "Hello"), "a prompt as text, without the opening of a reply");

    const auto raw = f.prompt("<|im_start|>x", true);
    const auto literal = f.prompt("<|im_start|>x", false);
    check(raw && literal && (*raw)->ids.size() == 2 && (*literal)->ids.size() > 2, "control tokens as tokens or as text");
    check(!f.prompt("", true), "empty prompts are refused");
    const int32_t good[] = {1, 2, 3}, bad[] = {1, 131072};
    check(f.prompt(good) && !f.prompt(bad), "token ids are checked");
    check(f.special(kEndOfTurn) && !f.special(5000) && f.token_bytes(kEndOfTurn) == "<|im_end|>" &&
              f.token_bytes(kEndOfText) == "</s>" && f.token_bytes(kThinkOpen) == "<think>" &&
              f.token_bytes(kThinkClose) == "</think>" && f.token_bytes(kCallOpen) == "<tool_call>" &&
              f.token_bytes(kCallClose) == "</tool_call>", "control tokens have names");
    const Facts& facts = f.facts();
    check(facts.wrap_up.size() > 5 && facts.wrap_up.back() == kThinkClose && facts.end_ids[0] == kEndOfTurn &&
              facts.sampling.temperature == 1.0f && facts.sampling.top_p == 0.95f && facts.sampling.top_k == 20,
          "how a long thinking ends, and the sampling of a request that says nothing");

    // the front serves many connections at once
    std::vector<std::thread> threads;
    std::vector<int> same(8);
    for (int& s : same)
        threads.emplace_back([&] {
            const auto p = chat(R"("tool_choice":"required",)" + std::string(kTools));
            s = p && std::ranges::equal((*p)->ids, (*any)->ids);
        });
    for (auto& th : threads) th.join();
    check(std::ranges::count(same, 1) == 8, "eight threads get the same prompt");
}

// The lines without a LogTo go to stderr, which nobody here reads; with one, nothing does.
void logging() {
    using fp4::LogLevel;
    std::vector<std::string> outer, inner;
    const auto into_list = [](std::vector<std::string>& to) {
        return [&to](LogLevel l, std::string_view line) { to.push_back(std::to_string(static_cast<int>(l)) + std::string(line)); };
    };
    {
        const fp4::LogTo a(into_list(outer), false);
        fp4::log_info("{} GiB", 3);
        fp4::log_detail("a table\n");
        {
            const fp4::LogTo b(into_list(inner), true);
            fp4::log_warning("careful");
            fp4::log_detail("one\n\ntwo\nthree");
        }
        fp4::log_error("over");
    }
    check(outer.size() == 2 && outer[0] == "03 GiB" && outer[1] == "2over", "whole lines with their level, no details");
    check(inner == std::vector<std::string>{"1careful", "0one", "0", "0two", "0three"},
          "the newest gets the lines, details cut into lines");
}

}  // namespace

int main() {
    const std::string model = fp4::model::dev_model_dir();
    gpus();
    folders(model);
    option_table(model);
    const Options options(cascade3::options());
    const auto front = CascadeFront::open({.folder = model, .options = &options}, kMaxContext);
    check(front.has_value(), "the front opens");
    logging();
    if (front) cases(**front), prompts(**front, model);
    else std::printf("%s\n", front.error().message.c_str());
    std::printf("kernel_tests: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
