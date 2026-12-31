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
#include "nh/draft.h"
#include "nh/machine.h"
#include "tests/devdirs.h"
#include "text/line_numbers.h"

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

// The steps a reply takes when its drafts are copies of the prompt or of `more`; every draft has to be a token.
int steps_to_copy(std::vector<int32_t> text, const std::vector<int32_t>& reply, const fp4::nh::Sources& more) {
    fp4::nh::Drafter drafter;
    int steps = 0;
    for (size_t at = 0; at < reply.size(); ++steps) {
        int32_t d[fp4::nh::kCopyRows];
        const int k = drafter.draft(text, more, fp4::nh::kCopyRows - 1, d);
        size_t kept = 0;
        while (kept < static_cast<size_t>(k) && at + kept < reply.size() && d[kept] == reply[at + kept]) ++kept;
        check(std::all_of(d, d + k, [](int32_t t) { return t >= 0; }), "a draft is a token");
        drafter.update(k, static_cast<int>(kept));
        const size_t n = std::min(kept + 1, reply.size() - at);
        text.insert(text.end(), reply.begin() + static_cast<std::ptrdiff_t>(at), reply.begin() + static_cast<std::ptrdiff_t>(at + n));
        at += n;
    }
    return steps;
}

// Files shown with line numbers: found, kept without them, and copied from.
void line_numbers(const CascadeFront& f) {
    using Runs = std::vector<std::string>;
    const auto runs = [](std::string_view s) { return fp4::text::without_line_numbers(s); };
    check(runs("     1\tint x;\n     2\t\n     3\t  y();\n") == Runs{"int x;\n\n  y();\n"}, "cat -n");
    check(runs("a\n   9\xE2\x86\x92x\r\n  10\xE2\x86\x92 y\r\nb") == Runs{"x\r\n y\r\n"}, "an arrow, one digit more");
    check(runs("7: a\n8:   b\n9:\n10: c") == Runs{"a\n  b\n\nc"}, "a colon and one space, the last line without an end");
    check(runs("   1 | a\n   2 | \n   3 |\n4| d\n") == Runs{"a\n\n\nd\n"}, "a bar");
    check(runs("1\ta\n2\tb\n9\tc\n10\td\n10\te\n11: f\n12: g\n") == Runs{"a\nb\n", "c\nd\n", "f\ng\n"}, "a gap and another style end a file");
    for (const std::string_view s : {"", "\n", "1. open\n2. close\n", "1: one line\nand prose\n", "1234567890\ta\n1234567891\tb\n",
                                     "x 1\ta\nx 2\tb\n", "12\n13\n", "12", "3\ta\n2\tb\n"})
        check(runs(s).empty(), "no file with line numbers: " + std::string(s));

    std::string code, other;
    for (int i = 0; i < 60; ++i) code += std::format("{}value_{} = combine(left[{}], right[{}]);{}\n", i % 3 ? "    " : "", i * 7, i, i + 3, i % 5 ? "" : "  // step");
    for (int i = 0; i < 20; ++i) other += std::format("def f{}(x): return x * {}\n", i, i * i);
    const auto numbered = [](std::string_view s, int style) {
        std::string out;
        for (int n = 1; !s.empty(); ++n) {
            const std::string_view line = s.substr(0, s.find('\n') + 1);
            s.remove_prefix(line.size());
            out += style == 0 ? std::format("{:6}\t", n) : style == 1 ? std::format("{:6}\xE2\x86\x92", n) : style == 2 ? std::format("{}: ", n) : std::format("{:4} | ", n);
            out += line;
        }
        return out;
    };
    std::vector<int32_t> plain, both;
    f.encode(code, false, plain);
    both = plain;
    both.push_back(-1);
    f.encode(other, false, both);
    for (int style = 0; style < 4; ++style) {
        const auto p = f.prompt("The file:\n\n" + numbered(code, style) + "\nAnother:\n\n" + numbered(other, style) + "\nWrite the first again.\n", false);
        if (!p) return check(false, "a prompt with line numbers");
        const auto& kept = static_cast<const CascadePrompt&>(**p).unnumbered;
        check(kept == both, std::format("style {}: both files are kept without their numbers", style));
        const std::vector<int32_t> text((*p)->ids.begin(), (*p)->ids.end());
        const int with = steps_to_copy(text, plain, {.unnumbered = kept}), without = steps_to_copy(text, plain, {});
        std::printf("line numbers, style %d: %zu tokens written in %d steps, %d without the second text\n", style, plain.size(), with, without);
        check(with * 3 < without, std::format("style {}: a copy goes on over the line's end", style));
    }
    const auto none = f.prompt(code, false);
    check(none && static_cast<const CascadePrompt&>(**none).unnumbered.empty(), "a file without numbers is not kept twice");
}

// What a reply changes while it copies is learnt and carried along, and what was learnt wrongly goes again.
void edits() {
    using fp4::nh::Edits;
    std::vector<int32_t> source;
    for (int i = 0; i < 600; ++i) source.push_back(i % 30 == 20 ? 7 : i % 30 == 21 ? 8 : 100 + i);
    const auto changed = [&](std::vector<int32_t> to, int every) {
        std::vector<int32_t> out;
        for (size_t i = 0, seen = 0; i < source.size(); ++i) {
            if (source[i] == 7 && seen++ % every == 0) out.insert(out.end(), to.begin(), to.end()), i += 1;
            else out.push_back(source[i]);
        }
        return out;
    };
    std::vector<int32_t> prompt = source;
    prompt.insert(prompt.end(), {1, 2, 3});
    const int plain = steps_to_copy(prompt, source, {});
    // 7 8 becomes: a longer name, a shorter one, a word more, a word less, nothing
    for (const auto& to : std::vector<std::vector<int32_t>>{{5, 6, 9}, {5}, {7, 9, 8}, {7}, {}}) {
        const int steps = steps_to_copy(prompt, changed(to, 1), {});
        std::printf("a change at 20 places, %zu tokens for 2: %d steps, %d without a change\n", to.size(), steps, plain);
        check(steps < plain + 14, "a change is carried along after the first or second time");
    }
    // The steps follow the build's step costs: 42 and 32 on the N1X, 54 and 38 on the laptop. Without what edits.h learns
    // they are 59 and 47, 74 and 55.
    for (const auto& [every, most] : {std::pair{2, 58}, {3, 42}}) {
        const int steps = steps_to_copy(prompt, changed({5, 6, 9}, every), {});
        std::printf("a change at every %d. of 20 places: %d steps\n", every, steps);
        check(steps < most, "a change at some places only does not stop the copies");
    }

    Edits e;
    std::vector<int32_t> text = prompt;
    const auto write = [&](std::vector<int32_t> more) { text.insert(text.end(), more.begin(), more.end()), e.follow(text, source); };
    const auto part = [&](int from, int to) { return std::vector<int32_t>(source.begin() + from, source.begin() + to); };
    e.place(0, 0, 2, static_cast<int>(text.size()));
    write(part(0, 20)), write({5, 6, 9}), write(part(22, 24));
    check(e.known() == 1 && e.replacement(0).nf == 2 && e.replacement(0).nt == 3 && e.replacement(0).carried(), "a name for another is learnt once the reply is back");
    int32_t d[64];
    int next[64];
    float sure[64];
    int n = e.drafts(text, source, 40, d, next, sure);
    check(n == 40 && d[25] == source[49] && d[26] == 5 && d[28] == 9 && d[29] == source[52] && next[28] == 52 && sure[26] > 0 && sure[27] < 0 && sure[29] == 0,
          "and is in the next drafts");
    write(part(24, 50)), write({5});
    n = e.drafts(text, source, 8, d, next, sure);
    check(n == 8 && d[0] == 6 && d[1] == 9 && d[2] == source[52], "one that began is ended");
    write(part(51, 60));
    check(e.known() == 1 && e.replacement(0).nf == 1 && e.replacement(0).to[0] == 5, "one that did not come goes, and what came is learnt");
    write({1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012});
    check(e.run() == 0 && e.drafts(text, source, 8, d, next, sure) == 0, "a reply that goes its own way has no place");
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
    check(probe(model, m, why) && m.max_context == 1048576, "knows its model: " + why);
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
              d->snap_stride == 0 && d->host_cache_gib == 0 && !d->prompt_4bit && !d->outputs_8bit && d->slots == 1, "the defaults");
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
    const auto n = make({{"slots", "4"}, {"prompt-4bit", "on"}, {"outputs-8bit", "on"}});
    check(n && n->slots == 4 && n->prompt_4bit && n->outputs_8bit, "several requests at once, prompts in 4 bits, outputs in 8");
    refused({{"slots", "33"}}, "slots is 33");
    const auto w = make({{"context", "1048576"}, {"slots", "32"}, {"kv-on-demand", "on"}});
    check(w && w->max_context == 1048576 && w->slots == 32 && w->kv_on_demand && !d->kv_on_demand, "the longest context for the most requests, memory on demand");
    check(!o.set("lend", "off") && !o.set("adapt-spares", "0"), "no options for experts outside the GPU");
#else
    check(d->max_context == 65536 && d->warm_hold_s == 30 && d->adapt_spares == 4 && d->lend, "the laptop's defaults");
    const auto n = make({{"adapt-spares", "0"}, {"lend", "off"}});
    check(n && n->adapt_spares == 0 && !n->lend, "the experts stay where they are");
    check(!o.set("slots", "2") && !o.set("prompt-4bit", "on") && !o.set("outputs-8bit", "on"), "no options that act on the N1X only");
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
    const auto view = f.chat(R"({"messages":[{"role":"user","content":"Look:\n1\tint a;\n2\tint b;\n"}]})", {});
    std::vector<int32_t> lines;
    f.encode("int a;\nint b;\n", false, lines);
    check(view && of(view).unnumbered == lines, "a file with line numbers in a message is kept without them");
    line_numbers(f);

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
    edits();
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
