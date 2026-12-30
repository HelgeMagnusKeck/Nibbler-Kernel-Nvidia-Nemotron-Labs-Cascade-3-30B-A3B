// front.h - the model's text side for the server: its tokenizer and chat format behind the interface's Front.
#pragma once

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "chat/call_names.h"
#include "chat/chat.h"
#include "sdk/api/kernel.h"
#include "text/tokenizer.h"

namespace cascade3 {

inline constexpr int32_t kEndOfText = 2, kEndOfTurn = 11;          // both end a reply
inline constexpr int32_t kThinkOpen = 12, kThinkClose = 13;
inline constexpr int32_t kCallOpen = 14, kCallClose = 15;           // around a tool call

// A rendered prompt with what the parser and the engine want to know besides the tokens.
struct CascadePrompt final : nibbler::Prompt {
    std::string request;                 // the client's JSON; `document` and `rendered` point into it
    nibbler::json::Document document;
    fp4::chat::Prompt rendered;          // the tools
    std::vector<int32_t> tokens;         // the prompt, with the forced call's opening when it does not think first
    std::vector<int32_t> opening;        // of a forced tool call; empty: none is forced
    bool forced_call = false;            // the request must be answered with a call
    bool strange_calls_are_text = false; // a call to a function nobody offered is text
    std::shared_ptr<const fp4::chat::CallNames> names;   // the names the forced call may have; null: it is in the opening
    std::vector<int32_t> prediction;     // the client's `prediction`, which the reply may copy from: only for the speed
    std::vector<int32_t> unnumbered;     // the prompt's files without their line numbers, -1 between two: likewise
};

class CascadeFront final : public nibbler::Front {
public:
    static nibbler::Result<std::unique_ptr<CascadeFront>> open(const nibbler::Start& start, int32_t max_context);

    const nibbler::Facts& facts() const override { return facts_; }
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> chat(std::string_view request,
                                                           const nibbler::RenderOptions&) const override;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> prompt(std::string_view text, bool special) const override;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> prompt(std::span<const int32_t> ids) const override;
    std::unique_ptr<nibbler::Parser> parser(const nibbler::Prompt& prompt) const override;
    void encode(std::string_view text, bool special, std::vector<int32_t>& ids) const override;
    std::string_view token_bytes(int32_t id) const override { return tokenizer_.token_bytes(id); }
    bool special(int32_t id) const override { return tokenizer_.is_special(id); }
    const fp4::text::Tokenizer& tokenizer() const { return tokenizer_; }

private:
    CascadeFront() = default;
    nibbler::Result<std::unique_ptr<nibbler::Prompt>> plain(std::vector<int32_t> tokens) const;
    void add_unnumbered(CascadePrompt& p) const;
    const fp4::chat::TokenIndex& index() const;

    fp4::text::Tokenizer tokenizer_;
    std::unique_ptr<fp4::chat::Encoder> encoder_;
    std::vector<int32_t> wrap_up_, call_opening_;
    bool strange_calls_are_text_ = false;
    nibbler::Facts facts_;
    mutable std::once_flag index_once_;                          // 50 ms, and few requests need it
    mutable std::unique_ptr<fp4::chat::TokenIndex> index_;
};

}  // namespace cascade3
