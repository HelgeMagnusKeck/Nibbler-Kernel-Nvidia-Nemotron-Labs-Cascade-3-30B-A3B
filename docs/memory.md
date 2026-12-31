# Memory

What the kernel keeps where, what each option costs, and how a start decides.

GiB is 2^30 bytes, GB is 10^9. The figures are those of the memory plan (`nibbler --plan`), which a start follows.
`nibbler --model <folder> --plan` gives them for your computer and your options: it reads only the headers of the
model's files and does not touch the GPU, and the kernel's part of its output lists every item.

*N1X* means the Arm build, *laptop* the x64 build.

## The large parts

| What | Size | N1X | laptop |
| --- | ---: | --- | --- |
| 2,944 routed experts, 5.6 MB each | 16.5 GB | GPU | GPU as many as fit, the others pinned memory |
| dense layers in 4 bits, routers, norms | 1.05 GB | GPU | GPU |
| keys and values, 3,168 bytes a token with `kv8` | 0.83 GB for 262,144 tokens | GPU | GPU |
| Mamba states and logs | 64 MB per slot | GPU | GPU |
| work memory of prompts and steps | 1.6 GB; laptop about 0.65 GB | GPU | GPU |
| CUDA itself, the kernels' code, the graphs | 0.2 GB, and 0.08 GB pinned | GPU | GPU |
| embedding | 0.7 GB | pinned memory | pinned memory |
| snapshots, 50 MB each | 0.3 GB for 6 | pinned memory | pinned memory |
| conversations that lost their slot (`host-cache-gib`) | none | pinned memory | pinned memory |
| drafter, if there is one | 0.34 GB, laptop 0.3, and 0.13 GB pinned; DSpark 0.39 and 0.97 GB | GPU | GPU |

*Pinned memory* is memory of the computer that Windows or Linux must not move, so that the GPU can read it by itself. No
weight is kept twice, with one exception: on the laptop copies of some experts lie in memory that is idle at the moment.

**The embedding is not on the GPU** because a token reads one row of it, 5 kB. That is as good as nothing over PCIe,
and the place is better used for experts or conversations.

**Every slot has its memory for a full conversation** from the start, there is no common pool. One conversation of
262,144 tokens needs 0.8 GB, which is little beside the model. So a running request never has to end because others
took the memory.

**With `kv-on-demand` (N1X) there is one,** for settings whose full memory no GPU has: 32 requests of 1,048,576 tokens
would be 106 GB. Only the addresses are taken at the start. Memory comes in pieces of 2 MB as a conversation grows, 8,192
tokens at a time, and goes with it. All together may have what the GPU's own memory leaves after the model, less
850 MB. The start is refused only if not even one full conversation fits. When the memory is used up:

1. Idle conversations leave, the one used longest ago first (to the host tier, if there is one).
2. A prompt that would not fit beside the running requests waits until one of them ends.
3. A reply that needs more than there is ends as if its context were full, the newest first.

A conversation, however short, holds about 50 MB.

**One allocation.** The kernel takes the GPU's memory in one block, and the drafter's in another, while it loads. Later
it takes nothing but the pinned memory of a snapshot at its first use, and the plan has counted that.

## On an RTX Spark N1X or a DGX Spark

The whole model has to fit. If it does not, the start is refused and says how much is missing.

| Options | GPU | Pinned |
| --- | ---: | ---: |
| `context` 65536 | 18.1 GiB | 1.0 GiB |
| **standard:** `context` 262144, one slot, 6 snapshots | 18.9 GiB | 1.0 GiB |
| `context` 65536, `slots` 4 | 18.9 GiB | 1.3 GiB |
| `context` 262144, `slots` 8, 6 snapshots, a drafter | 25.4 GiB | 1.2 GiB |

**The GPU's share under Windows.** The chip has one memory for processor and GPU, and Windows splits it at boot. The
size of the GPU's part is set in the NVIDIA app (System > Advanced > GPU memory), at most three quarters of the memory.
32 GB are enough for every row of this table, so the kernel also fits a computer with 64 GB. When the share is full,
Windows lends the GPU some of its own memory: the model runs then, but slower, and the plan advises a larger share.

**Linux on the DGX Spark** has no such split. Both kinds come from the same free memory.

What one option changes, against the standard:

| Option | GPU | Pinned |
| --- | --- | --- |
| `context` | about 4 KB a token: 3.2 KB for each slot, the rest once. 1048576 instead of 262144 with one slot: +2.9 GB | |
| `slots` | 64 MB and a whole `context` for each: 0.9 GB with 262,144 tokens, 0.27 GB with 65,536, 3.4 GB with 1,048,576 | 2 more snapshots each |
| `kv-on-demand` (N1X) | the `context` of one slot instead of all; more while conversations need it | |
| `--no-kv8` | keys and values take 6 KB a token instead of 3.2 | the host tier holds half as many tokens |
| `prompt-chunk` 8192 | -0.13 GiB | |
| `--outputs-8bit` (N1X) | 160 MB | |
| `drafter` | 0.34 GB, laptop 0.3, and 58 MB for every further slot | 0.13 GB |
| `drafter`, DSpark | 0.39 GB, and 65 MB for every further slot | 0.97 GB: its own embedding and its pair table |
| `snapshots` | | 50 MB each |
| `host-cache-gib` | | what you set; 1 GiB holds 338,000 tokens |

## On a laptop with an 8 GB GPU

Here the question is not whether the model fits, but how many experts the GPU gets. The kernel takes what is free:

1. 600 MiB stay free, for the desktop and other programs.
2. Dense layers, slot, conversation and work memory have their fixed size.
3. Everything that is left is filled with experts, those first that ordinary text chooses most.

With the standard options an RTX 4070 Laptop GPU holds about 850 of the 2,944 experts, and 5.8 GB of its memory are in
use in all. The other experts are in the computer's memory, with the embedding and the snapshots 12.5 GB. So the
computer needs about 13 GB that are free, and a GPU with about 6 GB free.

**What an expert is worth.** Each one less on the GPU makes writing about 0.03 % slower. So a little memory is not worth
a thought, and a large piece is:

| | Experts on the GPU |
| --- | ---: |
| standard: `context` 65536 | about 850 |
| each 1,500 tokens of `context` | -1 |
| `context` 262144 | about -130 |
| `--no-kv8` | about -35 |
| `prompt-chunk` 8192 | +25 |
| a drafter | -55 |
| `adapt-spares`, each | -1 |
| other programs, each 100 MB on the GPU | -18 |

So close browsers and games that use the GPU **before** the start: the kernel counts what is free then and does not take
more later. If something needs GPU memory while the kernel runs, there are the 600 MiB.

**Lent memory.** About 550 MB of the work memory are used only while a prompt is read. In between they hold some 100
experts more (`lend`).

**The pinned memory has two limits:** what is free in the computer, and what Windows lets the GPU use of it (Task
Manager: *Shared GPU memory*). Under WSL it is at most half of Windows' memory.

## What the plan does

1. It adds up what the options need, with the same code that later loads the model.
2. It asks the system what is free on the GPU and in the computer.
3. If the GPU has too little, or the pinned memory is not free, the start is refused with one sentence that says what to
   change.
4. On the N1X it also says which share of the memory the GPU should have.

Options are kept as they are given and never made smaller. The one thing the kernel chooses by itself is the number of
experts on the laptop. The server uses the same plan when it changes models.

While the model loads, 0.2 GB of pinned memory are used in addition, for reading the files.

`GET /metrics` of the running server shows under `extras` what was taken.
