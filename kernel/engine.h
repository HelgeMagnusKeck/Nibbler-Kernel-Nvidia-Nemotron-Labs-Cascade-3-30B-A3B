// engine.h - the engine for the server: engine/ behind the interface's Engine.
#pragma once

#include <memory>

#include "engine/engine_api.h"
#include "engine/log.h"
#include "sdk/api/kernel.h"

namespace cascade3 {

// What this engine can do itself. It writes nothing of its own into a reply: the server ends a thinking that has become
// too long, and opens the forced call after it, with a second request.
inline constexpr nibbler::Abilities kAbilities = {.grammar = true, .logprobs = true, .one_call = true, .tools = true,
                                                  .turns = true};

// A grammar of the server as the engine reads it.
std::shared_ptr<const fp4::grammar::Program> as_program(std::shared_ptr<const nibbler::Grammar> grammar);

// `log`: where the engine's lines go as long as it lives, its end included; null: stderr.
nibbler::Result<std::unique_ptr<nibbler::Engine>> open_engine(const fp4::Settings& settings,
                                                              std::unique_ptr<fp4::LogTo> log = nullptr);

}  // namespace cascade3
