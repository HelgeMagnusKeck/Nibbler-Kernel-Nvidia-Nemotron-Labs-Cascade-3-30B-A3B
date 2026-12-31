# Training a DSpark drafter

`dspark_train.py` trains the drafter on the model's own replies. It needs PyTorch with CUDA (used here: 2.16 under Linux in
WSL) and NumPy. The programs are run with `python -I`.

1. **Requests**: a text file with a line for each: name, temperature, seed, most tokens and the chat request as JSON, with tabs
   between them. No request of a test or a benchmark belongs in it.
2. **Replies**: `cascade3_train_data write <requests> <replies> --slots 8`, about 280 tokens per second on the N1X. It goes on
   where it stopped.
3. **What the drafter reads of the model**: `cascade3_train_data taps <replies> <folder>`, with a DSpark folder in
   `NIBBLER_DRAFTER_DIR`. About 5,000 tokens per second and 32 KB a token: 41 GB for 1.3 million tokens.
4. **Training**: `dspark_train.py <replies> <folder> <drafter> <checkpoint> <run folder> --steps 2000`. 1.75 s a step and 20 GB
   of GPU memory. `--seconds` ends it early with its state saved; the same command goes on. Every 250 steps it prints the
   drafts kept of 7 on replies left out (one in 25, by its name).
5. **The file**: `--export <model.safetensors>`: the same tensors in the same formats as the drafter it started from. Its
   `config.json` and `LICENSE` belong beside it. The confidences it prints are for the table in `nh/dflash/share.h`.
6. **The head's directions**, `nh/dflash/head_directions.bin`: `head_directions.py`. On the N1X the engine looks for the
   drafter's candidates in them instead of reading the whole head. They are in the repository and hold for
   both drafters. The file there was made of the trained DSpark's hidden states on the replies of steps 1 to 3 (`moment ...`,
   every 16th token; 246,554 rows), its states on 86 replies in 20 other languages and with rare words (every 6th; 38,339 rows)
   and DFlash 2's on every fifth of the first replies (every 20th; 80,157 rows): `write <file> <first> <second>:0.5 <third>`.
   A drafter trained anew needs them again only if `drafter` or `drafter-dspark` of the tests, or its drafts kept, say so.

The weights are rounded to 4 bits in the training as the engine rounds them. The embedding, the model's head and the block
scales of the stored 4-bit matrices stay as they are.
