<h1><img src="docs/readme/title.svg" width="1027" height="56" alt="Nibbler Kernel, Nemotron Cascade-3 (Preview). CUDA engine for the Nibbler server · RTX Spark, DGX Spark, RTX 4070 · nvidia/Nemotron-Labs-Cascade-3-30B-A3B"></h1>

**Kernel for the [Nibbler Server](https://github.com/HelgeMagnusKeck/Nibbler).** Runs Nemotron-Labs-Cascade-3 30B A3B on NVIDIA N1X, GB10 and RTX 4070 laptops. A preview.

<p align="center">
  <img src="docs/readme/stats.svg" alt="Nibbler kernel for Nemotron Cascade-3: Cascade-3 NVFP4 NVIDIA&#x27;s Nemotron 30B A3B; RTX Spark N1X laptops, Windows on Arm; DGX Spark GB10, Linux (DGX OS); RTX 4070 8 GB laptops with an Intel or AMD CPU. Speeds: 949 tok/s rewriting a C++ file (C# 390, JavaScript 270); 443 tok/s editing a file like an agent (C++, C# and JavaScript: 355-443); 186 tok/s writing new code, one request (183-186 in the three languages); 676 tok/s 32 requests at once, in total (392 with 8, 305 with 4); 21,083 tok/s prefill of a 16K prompt (15,528 at 64K, 11,527 at 128K); 297 tok/s mean speed of 15 writing tests (prose: 149, mean of 6). nvidia/Nemotron-Labs-Cascade-3-30B-A3B: 0.182 KL vs BF16, nats (same top token 83.5 %); 1M context (20.3 GB with 256K)" width="100%">
</p>

<div align="center">

<sub>Speeds of the RTX Spark laptop ([BENCHMARKS.md](BENCHMARKS.md)), with `prompt-4bit` and the drafter trained for this model. The memory is that of the standard options.</sub>

</div>

<p align="center">
  <img src="docs/readme/stats-rtx4070.svg" alt="Nibbler kernel for Nemotron Cascade-3: RTX 4070 8 GB laptop GPU, up to 115 W; i7-13800H 6 fast and 8 small cores; 64 GB DDR5-5200 system memory; 850 experts about, of 2,944, on the GPU. Speeds: 479 tok/s rewriting a file (470 after a prompt of 40K); 515 tok/s editing a file (one method added to a header); 105 tok/s writing new code, one request (4.1x Magnitude, about 2x llama.cpp); 104 tok/s thinking, then code (prose: 101); 6,580 tok/s prefill of an 8K prompt (6,614 at 60K); 5.1 s for a whole rewrite (a header file read and written)" width="100%">
</p>

<div align="center">

<sub>Speeds of a laptop with an RTX 4070, standard options. Compared with Magnitude 0.3.48 and llama.cpp on the same laptop; newer versions may be faster.</sub>

</div>

This kernel lets the Nibbler server (the repository Nibbler) run NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B in the
4-bit format NVFP4. It runs on two kinds of machines; the processor it is built for decides
which:

| Built for | Runs on | How |
| --- | --- | --- |
| Arm (Windows, Linux) | the RTX Spark N1X and the DGX Spark's GB10: compute capability 12.1, 48 SMs, memory shared with the processor | the whole model on the GPU |
| x64 (Windows, Linux) | GeForce RTX 40 GPUs with 8 GB, made and tuned on an RTX 4070 Laptop GPU: compute capability 8.9, beside a processor with AVX2 and AVX-VNNI (Intel Core of the 12th generation or newer, AMD Zen 5) | the GPU holds the dense layers and the experts used most; the processor's cores compute the others, or they are streamed to the GPU while a long prompt is read |

## Features

**Fast**

- **Drafts, checked in the same step.** They come from the prompt, from the client's `prediction` and, if you like, from a
  small second model, a drafter trained on this model's own replies. While a reply repeats a longer text, a step checks up
  to 128 tokens on the RTX Spark and up to 256 on the RTX 4070 laptop. When the reply renames something, the drafts take
  the new name over.
- **Prompts at up to 21,100 tokens per second** on the RTX Spark, in number formats made for reading. Beyond 100,000 tokens
  reading gets slower: one of 934,000 takes seven and a half minutes.
- **Up to 32 requests at once** on the RTX Spark. With `kv-on-demand` their conversations take memory only as they grow. A
  laptop with an 8 GB GPU takes one request, and others wait.
- **A model of 20.9 GB on a GPU with 8.** The GPU holds the experts used most and changes them while it writes; the
  processor's cores compute the others.
- **A cache for conversations.** An agent sends its whole conversation with every request; only what is new is read.
  Another question about the same long text begins at once too, even in a new conversation.

**Made for coding agents**

- **Up to 1,048,576 tokens of context.** The standard is 262,144 on the RTX Spark and 65,536 on an 8 GB GPU.
- **Thinking** on or off. The levels low, high and xhigh are the same prompt: the model knows only on and off.
- **Tool calls,** and replies held to a JSON schema.
- **Text only.** The model reads no pictures.

The server adds the rest: the OpenAI and Anthropic APIs, the dashboard and the installer.

## Speed

Tokens per second on a laptop with the RTX Spark, with `prompt-4bit` and the drafter trained for this model:

```
Reading a prompt     (█ = 400 tok/s)
  8K tokens    ████████████████████████████████████████████████████ 20,935
  64K tokens   ███████████████████████████████████████ 15,528
  128K tokens  █████████████████████████████ 11,527
  1M tokens    █████ 2,074

Writing, one request     (█ = 20 tok/s; ▒ = spread over C++ / C# / JS)
  New code                █████████▒ 183-186
  Editing a file          ██████████████████▒▒▒▒ 355-443
  Rewriting a whole file  ██████████████▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒ 270-949
  Prose, mean of 6 tests  ███████ 149

Several requests at once, all together     (█ = 10 tok/s)
  4 requests   ███████████████████████████████ 305
  8 requests   ███████████████████████████████████████ 392
  32 requests  ████████████████████████████████████████████████████████████████████ 676
```

And on a laptop with an RTX 4070 and 8 GB, with the standard options. Its tests are other ones, so compare the two only
roughly:

```
Reading a prompt     (█ = 100 tok/s)
  8K tokens   ██████████████████████████████████████████████████████████████████ 6,580
  60K tokens  ██████████████████████████████████████████████████████████████████ 6,614

Writing new code     (█ = 2 tok/s)
  Magnitude  █████████████ 25.3
  llama.cpp  ███████████████████▒▒▒▒▒▒▒ 38-52   over its writing tests
  Nibbler    ████████████████████████████████████████████████████ 105

Rewriting a file     (█ = 10 tok/s)
  Magnitude  ███ 32.1   a shorter file
  Nibbler    ████████████████████████████████████████████████ 479
```

Files are rewritten so fast because most of the reply is copied from the prompt. [BENCHMARKS.md](BENCHMARKS.md) has every
test, the settings and the versions of the other two. There are no figures for a DGX Spark, and none for Linux.

## Quality

The routed experts, the largest part of the model, are used in the 4 bits of the model's files. The other layers have 16
bits there. The kernel brings most of them to 4 bits while it loads, and this is where it gives up exactness for speed and
memory.

How far is the result from the published model in 16 bits? The mean KL divergence says how much the probabilities of the
next token differ, here over 2,397 positions of text:

```
Distance from the published model, lower is closer     (█ = 0.005)
  This kernel, all layers in 4 bits                         ████████████████████████████████████ 0.182
  If the output products of Mamba and attention had 8 bits  ███████████████████ 0.095
  If all layers but the experts had 8 bits                  ████ 0.021
```

- **This is a clear distance.** The most likely next token is the published model's at 83.5 % of the positions.
- **Nearly all of it comes from rounding the layers beside the experts to 4 bits.** The two lower rows show what 8 bits
  would bring there, computed with a reference program. The upper of them is an option on the RTX Spark, `outputs-8bit`:
  160 MB more memory, ordinary text written up to 9 % slower. Measured with the kernel itself on other, harder texts, it
  brought the distance from 0.292 to 0.112.
- **The computation itself adds nearly nothing.** Against the reference program with the same 4-bit weights, the distance is
  0.0013 or less.
- **`prompt-4bit`,** which the speeds of the RTX Spark were measured with, reads prompts less exactly. It is off unless you
  choose it, and marked `[changes replies]` in `--help`.
- **Drafts do not change what the model writes,** with two exceptions. In the widest steps, for a reply that repeats a long
  text, two equally likely tokens can change places. On an 8 GB GPU the experts move while a reply is written, and the GPU
  and the processor round differently. With a temperature the reply is drawn from the same probabilities.

## Build

The kernel is built in a work tree of the server, which fetches it into `kernels/cascade3`:

```
python tools/get_kernels.py cascade3
build.cmd main kernels=cascade3         Windows
./build.sh main kernels=cascade3        Linux
```

The result is one file, `build/main/bin/kernels/cascade3/kernel.dll` or `kernel.so`. `python tools/package.py
build/main/bin --kernel cascade3` makes the archive of a release from it. The server's `docs/kernels.md` has the whole way.

People need none of this: the server's installer and the Nibbler app offer the kernel and download it with the model.

## Model files

| What | Where | From |
| --- | --- | --- |
| the model, 20.9 GB | the folder given with `--model` | `Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4` on Hugging Face |
| a drafter, 1.4 GB, if you like. For the RTX Spark and the DGX Spark: trained on this model's own replies, the fastest there | `--drafter` | `HelgeKeck/Nemotron-Labs-Cascade-3-30B-A3B-Nibbler` |
| another drafter, 0.8 GB, for laptops with an RTX 4070: thinking is written faster, but rewriting a file more slowly | `--drafter` | `latencylabs/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2` |

The files are used where they are. The dense layers are brought to 4 bits while the model loads, which takes a few
seconds. On the N1X the model takes 20.3 GB of the GPU's memory with the standard options, a conversation of 262,144
tokens included, and 1.1 GB of the computer's. On an 8 GB GPU it takes what is free, at most what its experts fill, and
keeps the rest of the experts in the computer's memory. `nibbler --model <folder> --plan` says what a start would take
on this computer; `nibbler --help` lists the options.

## Read on

| Document | Tells |
| --- | --- |
| [docs/memory.md](docs/memory.md) | what lies where, what each option costs, how a start decides |
| [docs/options.md](docs/options.md) | every option, with advice |

## The folders

| Folder | Holds |
| --- | --- |
| `kernel/` | what the server sees: the descriptor, the options, the front and the engine behind the server's interface |
| `text/`, `chat/` | the tokenizer; the chat format and the reader of replies |
| `model/` | the tensors of the model's files |
| `nh/` | the model on the GPU and the cores: loading, the writing step, the prompt path, drafts; `gemm/`, `fattn/`, `sample/`, `dflash/` are its products, its attention, the choice of a token and the drafter |
| `nh/engine/` | requests, the conversation cache, the memory plan |
| `engine/` | what stands between `kernel/` and `nh/engine/`: requests and settings, the log |
| `sys/` | small system calls of the Linux side |
| `names.h` | the server's SDK under this kernel's own names |
| `tests/` | the tests, the reference programs and the measurements; `python tests/run.py` |
| `docs/` | the documents above |

MIT license.
