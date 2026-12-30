# Benchmarks

The full numbers behind the [README](README.md), measured on the two machines this kernel is made for:

| | RTX Spark N1X | RTX 4070 laptop |
| --- | --- | --- |
| GPU | Blackwell, 48 SMs | GeForce RTX 4070 Laptop GPU, 8 GB, up to 115 W |
| Processor | 20 Arm cores | Intel Core i7-13800H, 6 fast and 8 small cores |
| Memory | 128 GB LPDDR5X, 64 of it for the GPU | 64 GB DDR5-5200, PCIe 4.0 x8 to the GPU |
| System | Windows 11 on Arm | Windows 11 x64 |
| Where the experts are | all 2,944 on the GPU | about 850 on the GPU, the others in the computer's memory |

The model is NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B in the 4-bit format NVFP4. All speeds are tokens per second. There are
no figures for a DGX Spark, and none for Linux.

**On this page:** [The tests](#the-tests) · [What was measured](#what-was-measured) ·
[Writing code](#writing-code) · [Writing prose](#writing-prose) · [Prefill](#prefill) ·
[Time to first token](#time-to-first-token) · [Agent turns](#agent-turns) ·
[Several requests at once](#several-requests-at-once) · [On an RTX 4070 laptop](#on-an-rtx-4070-laptop) ·
[Against Magnitude and llama.cpp](#against-magnitude-and-llamacpp) · [In short](#in-short)

## The tests

On the RTX Spark the page follows the sections of the Nibbler app's benchmark (its *Benchmark* page).

- **Writing code:** new code, rewriting a whole file, an agent's edit, writing tests for code it was given, and thinking
  before coding, each in C++, C# and JavaScript (15 tests).
- **Writing prose:** a story, an essay, an explanation and a letter, a passage rewritten, and a passage translated into
  German (6 tests).
- **Prefill:** a prompt of source code at seven lengths up to 192K tokens, then an answer of one word.
- **Time to first token:** a short prompt, the next turn of a conversation in the cache, a 29K-token prompt, and four
  prompts sent at once.
- **Agent turns:** a coding agent's session of five requests with tools.
- **Several requests at once:** 1 to 8 different programs to write, sent at the same moment. This test is not the app's.

The replies are sampled. The prompt cache is off except for the cached next turn and the agent's session. The speeds are
the server's own timings. The [RTX 4070 laptop](#on-an-rtx-4070-laptop) had tests of its own.

## What was measured

The figures of the RTX Spark come from this kernel's code in a server program of its own. They have not been repeated in
the Nibbler server yet. Those of the laptop were measured in the Nibbler server, with a change that comes after its version
1.0.0: with 1.0.0 the laptop's GPU goes to sleep after a request, and the next prompt is answered about 0.2 s later.

- **The settings:** `slots` 8 and `prompt-4bit`, which changes replies, on the RTX Spark; the standard options on the
  laptop. The drafter was off.
- **Noise:** on the RTX Spark two runs differ by about 5 %, single edits and reads by up to 10 %; on the laptop runs of
  writing by 1 to 5 %, one rewrite by a third. Reading gets 7 to 15 % slower as a computer warms up.

## Writing code

```
Writing code, the 15 tests     (█ = 20 tok/s)
  C++ new code          ████████ 151
  C# new code           ███████ 143
  JS new code           ███████ 138
  C++ rewrite file      ██████████████████████████████████████████ 841   88 % drafts
  C# rewrite file       ████████████████ 325   62 % drafts
  JS rewrite file       ██████████ 194   46 % drafts
  C++ code edit         █████████████████ 347
  C# code edit          ██████████████ 282
  JS code edit          █████████████████ 338
  C++ write tests       ███████ 137
  C# write tests        █████████ 176
  JS write tests        ████████ 156
  C++ think, then code  ███████ 134
  C# think, then code   ███████ 140
  JS think, then code   ███████ 138
```

- **Mean of the 15 speeds: 243.** Fastest test: rewriting a whole C++ file, **841**.
- **"Drafts"** is the share of the drafted tokens that was kept. A rewrite is as fast as its copies are right.

## Writing prose

```
Writing prose, the 6 tests     (█ = 10 tok/s)
  Short story    █████████████ 133
  Essay          █████████████ 133
  Explain        ██████████████ 135
  Letter         ██████████████ 136
  Rewrite prose  █████████████████████ 209
  Translate      ██████████████ 136
```

- **Mean of the 6 speeds: 147.**
- **Free prose runs at 133-136,** nearly as fast as new code. The rewrite copies most of the passage and runs at 209.

## Prefill

Prefill is reading the prompt before the first token is written.

```
Prefill: reading a prompt of source code     (█ = 300 tok/s)
  4K tokens    █████████████████████████████████████████████████████████ 17,197
  8K tokens    ██████████████████████████████████████████████████████████████████ 19,799
  16K tokens   █████████████████████████████████████████████████████████████████ 19,589
  32K tokens   ███████████████████████████████████████████████████████████ 17,699
  64K tokens   ██████████████████████████████████████████████████ 14,896
  128K tokens  █████████████████████████████████████ 11,131
  192K tokens  █████████████████████████████ 8,752
```

- **Mean of the 7 reads: 15,580.** The fastest is 19,799, at 8K.
- **Long prompts are slower** because attention has more to choose from: at 128K it takes 46 % of the time.

## Time to first token

| Test | First token |
| --- | ---: |
| Short prompt, cold | **66 ms** |
| Next turn, about 15,000 tokens in the cache | **48 ms** |
| Long prompt of 29K tokens, cold | **1,754 ms** |
| Four prompts at once, 27K tokens in all | **647 ms** (median) |

## Agent turns

- **The whole session of five requests took 3.8 s.** The replies are sampled and differ in length, and the time with them.

## Several requests at once

```
Requests sent at the same moment, all tokens together     (█ = 5 tok/s)
  1 at once  ██████████████████████████ 131
  2 at once  ██████████████████████████████████████ 189
  4 at once  ████████████████████████████████████████████████ 242
  8 at once  ██████████████████████████████████████████████████████████ 292
```

- **All requests together: 292 with 8 at once,** 242 with 4.

## On an RTX 4070 laptop

Here the GPU, the processor's cores and PCIe share the work. The tests are other ones than above, so compare the two
machines only roughly: temperature 0, prompts made of source code, one request at a time. Means of three runs in the
Nibbler server on 30 December 2026, each with a server started for it.

```
RTX 4070 laptop, writing     (█ = 10 tok/s)
  New code           ██████████ 105
  Rewrite a file     ████████████████████████████████████████████████ 479
  Edit a file        ████████████████████████████████████████████████████ 515
  Prose              ██████████ 101
  Think, then code   ██████████ 104
  Rewrite after 40K  ███████████████████████████████████████████████ 470
```

```
RTX 4070 laptop, prefill: reading a prompt of source code     (█ = 100 tok/s)
  2K tokens   ██████████████████████████ 2,554
  4K tokens   ██████████████████████████████████████████ 4,228
  8K tokens   ██████████████████████████████████████████████████████████████████ 6,580
  16K tokens  ███████████████████████████████████████████████████████████████ 6,331
  32K tokens  ███████████████████████████████████████████████████████████████████ 6,691
  60K tokens  ██████████████████████████████████████████████████████████████████ 6,614
```

- **A whole rewrite** of a header file with 2,959 tokens took 5.1 s from the request to the end of the reply.
- **First token:** 0.14 s with a short prompt, 1.3 s after a prompt of 8K tokens.
- **The rewrite after 40K** varies the most: 534, 532 and 345 in the three runs.
- **16K is slower than 8K and 32K** because the kernel reads 16,384 tokens in one pass. This prompt has 20 more, and a
  second pass brings the experts over PCIe again.
- **A short prompt is read more slowly** because nearly every expert must come over PCIe once, however few tokens there
  are.

## Against Magnitude and llama.cpp

On the RTX 4070 laptop, the same kind of tests without a drafter. Magnitude 0.3.48 ran its fastest file, Q4_0; llama.cpp a
Q5_1 file made from the same checkpoint. Newer versions may be faster. No other engine has been
measured with this model on the N1X.

```
RTX 4070 laptop, writing new code     (█ = 2 tok/s)
  Magnitude             █████████████ 25.3
  llama.cpp             ███████████████████▒▒▒▒▒▒▒ 38-52   over its writing tests
  Nibbler, this kernel  ████████████████████████████████████████████████████ 105
```

```
RTX 4070 laptop, rewriting a file     (█ = 10 tok/s)
  Magnitude             ███ 32.1
  Nibbler, this kernel  ████████████████████████████████████████████████ 479
```

- **New code:** 4.1 times as fast as Magnitude and about twice as fast as llama.cpp.
- **Magnitude's rewrite** was a shorter file, so compare it only roughly.

## In short

- **RTX Spark N1X:** new code at 138-151, a file rewritten at up to 841, 243 on average over the 15 tests; prose 147; prompts
  read at 14,900 to 19,800 up to 64K; 292 tokens a second with 8 requests at once.
- **RTX 4070 laptop:** new code at 105, a file rewritten at 479, prompts of 8K tokens and more read at 6,300 to 6,700, with
  a model that is more than twice as large as the GPU's memory.
