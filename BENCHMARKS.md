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
[Writing code](#writing-code) · [Writing prose](#writing-prose) ·
[Files with line numbers](#files-with-line-numbers) · [Prefill](#prefill) ·
[Time to first token](#time-to-first-token) · [Agent turns](#agent-turns) ·
[Several requests at once](#several-requests-at-once) · [On an RTX 4070 laptop](#on-an-rtx-4070-laptop) ·
[Against Magnitude and llama.cpp](#against-magnitude-and-llamacpp) · [In short](#in-short)

## The tests

On the RTX Spark the page follows the sections of the Nibbler app's benchmark (its *Benchmark* page).

- **Writing code:** new code, rewriting a whole file, an agent's edit, writing tests for code it was given, and thinking
  before coding, each in C++, C# and JavaScript (15 tests).
- **Writing prose:** a story, an essay, an explanation and a letter, a passage rewritten, and a passage translated into
  German (6 tests).
- **Files with line numbers:** a C++ file rewritten and edited, shown in four styles with line numbers and once without
  (10 tests).
- **Prefill:** a prompt of source code at seven lengths up to 192K tokens, then an answer of one word.
- **Time to first token:** a short prompt, the next turn of a conversation in the cache, a 29K-token prompt, and four
  prompts sent at once.
- **Agent turns:** a coding agent's session of five requests with tools.
- **Several requests at once:** 1 to 8 different programs to write, sent at the same moment.

The replies are sampled. The prompt cache is off except for the cached next turn and the agent's session. The speeds are
the server's own timings. The [RTX 4070 laptop](#on-an-rtx-4070-laptop) had tests of its own.

## What was measured

The figures of the RTX Spark are means of two runs with this kernel's version 1.0.1 in the Nibbler server 1.0.0, those
of files with line numbers with version 1.0.2. The laptop was measured in the Nibbler server too, with a change that
comes after its version 1.0.0: with 1.0.0 the laptop's GPU goes to sleep after a request, and the next prompt is answered
about 0.2 s later.

- **The settings:** `slots` 8 and `prompt-4bit`, which changes replies, on the RTX Spark; the standard options on the
  laptop. The drafter was off.
- **Noise:** on the RTX Spark the two runs differ by about 5 %, single tests by up to 20 %, the first token by up to 25 %;
  on the laptop runs of writing by 1 to 5 %, one rewrite by a third. Reading gets 7 to 15 % slower as a computer
  warms up.

## Writing code

```
Writing code, the 15 tests     (█ = 20 tok/s)
  C++ new code          ████████ 151
  C# new code           ███████ 140
  JS new code           ███████ 136
  C++ rewrite file      ████████████████████████████████████████████████ 955   82 % drafts
  C# rewrite file       ███████████████ 303   52 % drafts
  JS rewrite file       █████████ 183   46 % drafts
  C++ code edit         █████████████████ 344
  C# code edit          ████████████████ 316
  JS code edit          █████████████████ 334
  C++ write tests       ███████ 143
  C# write tests        ████████ 169
  JS write tests        ████████ 158
  C++ think, then code  ███████ 137
  C# think, then code   ███████ 140
  JS think, then code   ███████ 138
```

- **Mean of the 15 speeds: 250.** Fastest test: rewriting a whole C++ file, **955**.
- **"Drafts"** is the share of the drafted tokens that was kept. A rewrite is as fast as its copies are right.

## Writing prose

```
Writing prose, the 6 tests     (█ = 10 tok/s)
  Short story    █████████████ 134
  Essay          █████████████ 134
  Explain        █████████████ 129
  Letter         █████████████ 132
  Rewrite prose  ███████████████████ 193
  Translate      ████████████ 125
```

- **Mean of the 6 speeds: 141.**
- **Free prose runs at 129-134,** nearly as fast as new code. The rewrite copies most of the passage and runs at 193.

## Files with line numbers

Coding agents often show the model a file with a number in front of every line, and want the code back without them. The
test has four such styles, and the same file without numbers.

| | With line numbers | Without |
| --- | ---: | ---: |
| Rewrite the whole file, one name changed | 568-607 | 1,139 |
| Edit two functions | 300-308 | 296 |

- **Line numbers do not break the copies.** The kernel also copies from the file as it is without its numbers.
- **The two rewrites are not the same work.** With line numbers the model changed the name, and a copy stops for a moment
  at each such place. Without them it returned the file unchanged, although it was asked for the new name.

## Prefill

Prefill is reading the prompt before the first token is written.

```
Prefill: reading a prompt of source code     (█ = 300 tok/s)
  4K tokens    █████████████████████████████████████████████████████ 15,835
  8K tokens    ████████████████████████████████████████████████████████████████ 19,063
  16K tokens   ████████████████████████████████████████████████████████████████ 19,185
  32K tokens   ███████████████████████████████████████████████████████████ 17,682
  64K tokens   █████████████████████████████████████████████████ 14,781
  128K tokens  ██████████████████████████████████████ 11,272
  192K tokens  ██████████████████████████████ 8,939
```

- **Mean of the 7 reads: 15,251.** The fastest is 19,185, at 16K.
- **Long prompts are slower** because attention has more to choose from.

## Time to first token

| Test | First token |
| --- | ---: |
| Short prompt, cold | **76 ms** |
| Next turn, about 15,000 tokens in the cache | **65 ms** |
| Long prompt of 29K tokens, cold | **1,767 ms** |
| Four prompts at once, 27K tokens in all | **536 ms** (median) |

## Agent turns

- **The whole session of five requests took 3.6 s.** The replies are sampled and differ in length, and the time with them.

## Several requests at once

```
Requests sent at the same moment, all tokens together     (█ = 5 tok/s)
  1 at once  ███████████████████████████ 133
  2 at once  █████████████████████████████████████ 186
  4 at once  ██████████████████████████████████████████████████ 248
  8 at once  █████████████████████████████████████████████████████████████ 304
```

- **All requests together: 304 with 8 at once,** 248 with 4.

## On an RTX 4070 laptop

Here the GPU, the processor's cores and PCIe share the work. The tests are other ones than above, so compare the two
machines only roughly: temperature 0, prompts made of source code, one request at a time. Means of three runs in the
Nibbler server, each with a server started for it.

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

- **RTX Spark N1X:** new code at 136-151, a file rewritten at up to 955, 250 on average over the 15 tests; prose 141; prompts
  read at 14,800 to 19,200 up to 64K; 304 tokens a second with 8 requests at once.
- **RTX 4070 laptop:** new code at 105, a file rewritten at 479, prompts of 8K tokens and more read at 6,300 to 6,700, with
  a model that is more than twice as large as the GPU's memory.
