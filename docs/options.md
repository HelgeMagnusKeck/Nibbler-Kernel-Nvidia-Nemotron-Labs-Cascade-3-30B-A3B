# Options

Every option of this kernel: what it does, what it costs, and when to change it. They are defined in
`kernel/settings.cpp`, and `nibbler --help` lists those of the build at hand: some act on one of the two machines only
and do not exist on the other.

On the command line an option is `--prompt-chunk 8192`, a switch `--prompt-4bit` or `--no-copy`. In a settings file it
stands in the model's `options` under the same name or its key: `"promptChunk": 8192`, `"copy": false`. (The server's
docs/settings.md describes the file.) A value outside the range is refused with a sentence.

*N1X* means the Arm build (RTX Spark N1X, DGX Spark), *laptop* the x64 build (8 GB GPU beside a processor with
AVX-VNNI). *Changes replies* means: other text than without the option, a little further from the model.

What each option costs in memory is in [memory.md](memory.md).

## How much at once

| Option | Key | Default | |
| --- | --- | --- | --- |
| `context` | `context` | N1X 262144, laptop 65536 | tokens of one conversation, prompt and reply; 64 to 262144. Its memory is taken at the start, about 4 KB a token with `kv8`. On the laptop that is room experts would have, one for every 1,500 tokens: a longer context writes a little more slowly |
| `slots` (N1X) | `slots` | 1 | requests that run at the same time, 1 to 8; others wait. Each has the memory for a whole `context`: with 8 slots choose a shorter one, or give the GPU a larger share. Several requests share each reading of the weights, so together they are written faster than one: 8 of them about twice as fast |

## The conversations

A slot keeps its last conversation, and the next request that begins like it goes on from there. The state of the Mamba
layers cannot be taken back, so a request that shares only a part of it goes on from a *snapshot*: the state at one
place of a conversation, 50 MB of the computer's memory.

| Option | Key | Default | |
| --- | --- | --- | --- |
| `kv8` | `kv8` | on | keys and values in 8 bits, half the memory. Off: 16 bits. The attention reads the 8-bit form faster. *Changes replies* slightly, in either direction |
| `snapshots` | `snapshots` | 4, and 2 more per slot | places where a conversation can go on, 0 to 256. One is taken at the end of each prompt and where two prompts part; the one used longest ago makes room. More for several agents that take turns; 0: only the slots themselves |
| `snap-stride` | `snapStride` | 0 | also one every so many tokens of a long prompt. For several questions on one long text. 0: none |
| `host-cache-gib` | `hostCacheGib` | 0 | GiB of the computer's memory for conversations that another one pushes out of its slot; one GiB holds 338,000 tokens with `kv8`. Each conversation also needs a snapshot, so raise `snapshots` too. On the laptop, with its one slot, this lets two conversations take turns |

## Writing

| Option | Key | Default | |
| --- | --- | --- | --- |
| `copy` | `copy` | on | drafts copied from the text so far and from the request's `prediction`. They are checked in the same step, and only when that pays. There is no reason to turn it off but a measurement |
| `copy-wide` | `copyWide` | N1X 128, laptop 256 | the most tokens one step checks while a reply repeats a longer text. 0, or any number below 8: up to 8, with much slower copies and without the near ties of wide steps |
| `drafter` | `drafter` | none | the folder of the DFlash 2 drafter for this model: seven drafts from one pass of a small model. New code is written 14 to 16 % faster on the N1X and thinking about a quarter. On the laptop it takes the place of 55 experts: thinking is faster, rewriting files slower. 0.3 GB of the GPU's memory, 58 MB more for every further slot, and 0.13 GB of the computer's. A folder that holds no such drafter is named in the log, and the model runs without |
| `adapt-spares` (laptop) | `adaptSpares` | 4 | free places on the GPU through which its experts follow what the text needs; 0 to 64. 0: always the same experts, and nothing is lent; ordinary text is then written 11 to 15 % more slowly |
| `lend` (laptop) | `lend` | on | between prompts the memory for reading them holds about 100 more experts. Rewrites and edits gain 3 to 5 % |

## Reading

| Option | Key | Default | |
| --- | --- | --- | --- |
| `prompt-chunk` | `promptChunk` | 16384 | the most tokens in one pass. 8192 takes 140 MB less memory and reads more slowly |
| `prompt-4bit` (N1X) | `prompt4bit` | off | the expert layers take their inputs in 4 bits instead of as the sum of two such numbers. Long prompts are read up to a sixth faster. *Changes replies* |
| `warm-hold` | `warmHold` | N1X 0, laptop 30 | seconds after a request during which the GPU is kept at full clocks by a small program that waits. A laptop GPU drops its clocks two seconds after its last work, and the next prompt is then read 0.2 to 0.45 s later. Costs about 17 W while it holds. It ends with the model, and does nothing while the server may hold several models |

## Replies

| Option | Key | Default | |
| --- | --- | --- | --- |
| `unknown-calls-as-text` | `unknownCallsAsText` | off | a call to a function the request does not offer. Off: it reaches the client as a call, so that an agent can answer that there is no such tool. On: it is part of the answer's text. A request without tools never gets a call |

The server's own options `--answer-room` and `--thinking-loop` end a thinking that has become too long; the kernel only
says with which words.
