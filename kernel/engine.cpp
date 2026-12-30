// engine.cpp - the engine for the server (engine.h): requests, replies and status in the interface's words.
#include "kernel/engine.h"

#include <algorithm>

#include "kernel/front.h"
#include "sdk/json/writer.h"

namespace cascade3 {

using namespace nibbler;

namespace {

// The server's grammar as the engine reads it.
class State final : public fp4::grammar::State {
public:
    explicit State(std::unique_ptr<GrammarState> s) : s_(std::move(s)) {}
    bool accept(int32_t id) override { return s_->accept(id); }
    void rollback(int n) override { s_->rollback(n); }
    int fill(std::span<uint32_t> bits, std::vector<int32_t>& list, int cap) override { return s_->fill(bits, list, cap); }
    bool done() const override { return s_->done(); }

private:
    std::unique_ptr<GrammarState> s_;
};
class Program final : public fp4::grammar::Program {
public:
    explicit Program(std::shared_ptr<const Grammar> g) : g_(std::move(g)) {}
    std::unique_ptr<fp4::grammar::State> start() const override { return std::make_unique<State>(g_->start()); }

private:
    std::shared_ptr<const Grammar> g_;
};

// Hands one request's tokens on. It lives from submit() to the end of done(), which deletes it.
class Relay final : public fp4::Sink {
public:
    explicit Relay(nibbler::Sink* to) : to_(to) {}
    void progress(const fp4::Progress& p) override { to_->progress({p.total, p.cached, p.processed, p.ms}); }
    void tokens(std::span<const int32_t> ids, std::span<const fp4::TokenInfo> info) override {
        info_.resize(info.size());
        top_.resize(info.size() * fp4::kMaxTopLogprobs);
        for (size_t i = 0; i < info.size(); ++i) {
            const fp4::TokenInfo& from = info[i];
            NibAlternative* top = top_.data() + i * fp4::kMaxTopLogprobs;
            const auto n = static_cast<size_t>(from.n_top);
            for (size_t k = 0; k < n; ++k) top[k] = {from.top_ids[k], from.top_logprobs[k]};
            info_[i] = {from.logprob, {top, n}};
        }
        to_->tokens(ids, info_);
    }
    void done(fp4::Finish f) override {
        Finish out;
        switch (f.reason) {
        case fp4::FinishReason::stop: out.reason = FinishReason::stop; break;
        case fp4::FinishReason::length: out.reason = FinishReason::length; break;
        case fp4::FinishReason::cancelled: out.reason = FinishReason::cancelled; break;
        case fp4::FinishReason::error: out.reason = FinishReason::failed; break;
        }
        out.slot = f.slot;
        out.prompt_tokens = f.prompt_tokens, out.cached_tokens = f.cached_tokens;
        out.written = f.predicted_n, out.decoded = f.decoded_n;
        out.drafted = f.draft_n, out.drafts_kept = f.draft_accepted, out.prediction_kept = f.prediction_accepted;
        out.prompt_ms = f.prompt_ms, out.write_ms = f.predicted_ms;
        if (f.error) out.error = f.error;
        to_->done(out);
        delete this;
    }

private:
    nibbler::Sink* to_;
    std::vector<TokenInfo> info_;
    std::vector<NibAlternative> top_;
};

class CascadeEngine final : public Engine {
public:
    CascadeEngine(std::unique_ptr<fp4::Engine> e, std::unique_ptr<fp4::LogTo> log) : log_(std::move(log)), e_(std::move(e)) {}

    Result<uint64_t> submit(const Request& r, Sink* sink) override {
        const auto& p = static_cast<const CascadePrompt&>(*r.prompt);
        std::vector<int32_t> ids;
        fp4::RequestSpec s;
        s.ids = p.tokens;
        if (!r.more.empty()) {
            ids.reserve(p.tokens.size() + r.more.size());
            ids = p.tokens;
            ids.insert(ids.end(), r.more.begin(), r.more.end());
            s.ids = ids;
        }
        s.sampling = {.temperature = r.sampling.temperature, .top_p = r.sampling.top_p, .min_p = r.sampling.min_p,
                      .top_k = r.sampling.top_k, .seed = r.sampling.seed,
                      .pen = {r.sampling.presence, r.sampling.frequency, r.sampling.repetition, r.sampling.last_n}};
        s.max_tokens = r.max_tokens;
        s.stop_ids = r.stop_ids;
        s.top_logprobs = r.top_logprobs;
        const bool thinking = p.thinking && std::ranges::find(r.more, kThinkClose) == r.more.end();
        s.cache_salt = r.cache_salt;
        s.cache_prompt = r.cache;
        s.prediction = p.prediction.empty() ? r.prediction : p.prediction;
        s.unnumbered = p.unnumbered;
        // After a thinking the server sends the forced call's opening in `more`, and its name is due then.
        if (p.names && s.ids.size() >= p.opening.size() && std::ranges::equal(p.opening, s.ids.last(p.opening.size())))
            s.call_names = p.names;
        if (r.grammar) {
            using From = fp4::RequestSpec::GrammarSpec::Start;
            s.grammar.program = as_program(r.grammar);
            s.grammar.start = r.grammar_start == GrammarStart::trigger                      ? From::on_trigger
                              : r.grammar_start == GrammarStart::after_thinking && thinking ? From::after_think
                                                                                            : From::now;
            s.grammar.trigger = r.grammar_trigger;
        }
        s.one_call = r.one_call;
        auto relay = std::make_unique<Relay>(sink);
        auto id = e_->submit(s, relay.get());
        if (id) relay.release();   // NOLINT: done() deletes it
        return id;
    }

    void cancel(uint64_t request) override { e_->cancel(request); }

    Status status() const override {
        const fp4::StatusSnapshot from = e_->status();
        Status s;
        s.rounds = from.round, s.context = from.n_ctx, s.queued = from.queued;
        s.slots.resize(static_cast<size_t>(from.total_slots));
        for (size_t i = 0; i < s.slots.size(); ++i) {
            const fp4::SlotStatus& f = from.slots[i];
            Slot& t = s.slots[i];
            t.state = f.state == fp4::SlotState::idle      ? SlotState::idle
                      : f.state == fp4::SlotState::prefill ? SlotState::reading
                                                           : SlotState::writing;
            t.request = f.request;
            t.prompt_tokens = f.prompt_tokens, t.read = f.prefill_done, t.cached = f.reused;
            t.written = f.generated, t.max_tokens = f.max_tokens, t.context_used = f.ctx_used;
            t.drafted = f.drafts_offered, t.drafts_kept = f.drafts_accepted;
            t.first_token_s = f.ttft_s, t.prompt_ms = f.prompt_ms, t.tokens_per_s = f.tok_s;
            t.read_ms = f.read_ms, t.tokens_per_round = f.draft_len;
        }
        const fp4::CacheStatus& c = from.cache;
        s.conversations = c.conversations;
        s.lookups = c.lookups, s.hits = c.hits, s.tokens_reused = c.tokens_reused, s.evictions = c.evictions;
        return s;
    }

    std::string extras() const override {
        const fp4::CacheStatus c = e_->status().cache;
        std::string out(2048, '\0');
        json::Writer w(out.data(), out.size());
        w.begin_object();
        w.key("snapshots_used").integer(c.snapshots_used).key("snapshots").integer(c.snapshots);
        w.key("snapshots_taken").integer(c.snapshots_taken);
        w.key("idle").integer(c.idle).key("forks").integer(c.forks);
        w.key("tokens").integer(c.tokens);
        w.key("host_tokens").integer(c.host_tokens).key("host_tokens_max").integer(c.host_tokens_max);
        w.key("host_conversations").integer(c.host_conversations);
        w.key("host_saves").integer(c.host_saves).key("host_restores").integer(c.host_restores);
        w.end_object();
        if (!w.ok()) return "{}";
        out.resize(w.size());
        return "{\"cache\":" + out + ",\"memory\":" + e_->memory() + ",\"options\":" + e_->options() + "}";
    }

private:
    std::unique_ptr<fp4::LogTo> log_;      // goes last: the engine's end has lines too
    std::unique_ptr<fp4::Engine> e_;
};

}  // namespace

std::shared_ptr<const fp4::grammar::Program> as_program(std::shared_ptr<const Grammar> grammar) {
    return std::make_shared<Program>(std::move(grammar));
}

Result<std::unique_ptr<Engine>> open_engine(const fp4::Settings& settings, std::unique_ptr<fp4::LogTo> log) {
    auto e = fp4::Engine::open(settings);
    if (!e) return std::unexpected(e.error());
    return std::make_unique<CascadeEngine>(std::move(*e), std::move(log));
}

}  // namespace cascade3
