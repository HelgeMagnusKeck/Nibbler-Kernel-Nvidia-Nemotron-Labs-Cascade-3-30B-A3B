<h1><img src="docs/readme/title.svg" width="1027" height="56" alt="Nibbler Kernel, Nemotron Cascade-3 (Preview). CUDA engine for the Nibbler server · RTX Spark, DGX Spark, RTX 4070 · nvidia/Nemotron-Labs-Cascade-3-30B-A3B"></h1>

**Kernel for the [Nibbler Server](https://github.com/HelgeMagnusKeck/Nibbler).** Runs Nemotron-Labs-Cascade-3 30B A3B on NVIDIA N1X, GB10 and RTX 4070 laptops. A preview.

<p align="center">
  <img src="docs/readme/stats.svg" alt="Nibbler kernel for Nemotron Cascade-3: Cascade-3 NVFP4 NVIDIA&#x27;s Nemotron 30B A3B; RTX Spark N1X laptops, Windows on Arm; DGX Spark GB10, Linux (DGX OS); RTX 4070 8 GB laptops with an Intel or AMD CPU. Speeds: 841 tok/s rewriting a C++ file (C# 325, JavaScript 194); 347 tok/s editing a file like an agent (C++, C# and JavaScript: 282-347); 151 tok/s writing new code, one request (138-151 in the three languages); 292 tok/s 8 requests at once, in total (242 with 4, 189 with 2); 19,799 tok/s prefill of an 8K prompt (14,896 at 64K, 11,131 at 128K); 243 tok/s mean speed of 15 writing tests (prose: 147, mean of 6). nvidia/Nemotron-Labs-Cascade-3-30B-A3B: 0.182 KL vs BF16, nats (same top token 83.5 %); 256K context (20.3 GB of GPU memory)" width="100%">
</p>

<div align="center">

<sub>Speeds of the RTX Spark laptop ([BENCHMARKS.md](BENCHMARKS.md)), with `slots` 8 and `prompt-4bit`. Context and memory are those of the standard options.</sub>

</div>

<p align="center">
  <img src="docs/readme/stats-rtx4070.svg" alt="Nibbler kernel for Nemotron Cascade-3: RTX 4070 8 GB laptop GPU, up to 115 W; i7-13800H 6 fast and 8 small cores; 64 GB DDR5-5200 system memory; 850 experts about, of 2,944, on the GPU. Speeds: 506 tok/s rewriting a file (563 after a prompt of 40K); 524 tok/s editing a file (one method added to a header); 98 tok/s writing new code, one request (3.9x Magnitude, about 2x llama.cpp); 103 tok/s thinking, then code (prose: 101); 4,597 tok/s prefill of an 8K prompt (3,785 at 60K); 5.0 s for a whole rewrite (a header file read and written)" width="100%">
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
| a drafter, 0.8 GB, if you like: on the N1X new code and thinking are written faster | `--drafter` | `latencylabs/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2` |

The files are used where they are. The dense layers are brought to 4 bits while the model loads, which takes a few
seconds. On the N1X the model takes 20.3 GB of the GPU's memory with the standard options, a conversation of 262,144
tokens included, and 1.1 GB of the computer's. On an 8 GB GPU it takes what is free, at most what its experts fill, and
keeps the rest of the experts in the computer's memory. `nibbler --model <folder> --plan` says what a start would take
on this computer; `nibbler --help` lists the options.

## What it can do

Chat with and without thinking (the levels low, high and xhigh are the same prompt: the model knows on and off); tool
calls; up to 262,144 tokens of context; up to 8 requests at once on the N1X, one on a laptop with an 8 GB GPU, where
others wait; a cache that lets conversations go on where they stopped; drafts from the prompt, from the client's
`prediction` and from the drafter. It reads no pictures.

Drafts do not change what the model writes, with two exceptions. In the widest steps, for a reply that repeats a long
text, two equally likely tokens can change places. On an 8 GB GPU the experts move while a reply is written, and the GPU
and the processor round differently. With a temperature the reply is drawn from the same probabilities. The option
marked `[changes replies]` in `--help` gives exactness up for speed.

It writes new code at 138 to 151 tokens per second, copies files at up to 841, and reads prompts of up to 64K tokens at
14,900 to 19,800, on an RTX Spark N1X. A laptop with an RTX 4070 and 8 GB writes new code at 98, copies files at 506 and
reads a prompt of 8K tokens at 4,600: [BENCHMARKS.md](BENCHMARKS.md).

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
