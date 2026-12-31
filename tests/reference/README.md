# The reference programs

The model and its drafter once more in Python and numpy, slow and exact, written from the description of the model and not
from the engine's code. No test runs them: what the tests need from them is in the repository.

They need Python 3 with numpy, and `tokenizers` and `jinja2` where a prompt is made from text; no GPU. The checkpoint is
`NIBBLER_MODEL_DIR`, the drafter `NIBBLER_DRAFTER_DIR` or an argument. Results go to `cascade3-golden` in the current
folder, or to `--out`.

| Program | What it does |
| --- | --- |
| `cascade_ref.py` | the model: `selftest`, or the ten likeliest next tokens after a text; the others import it |
| `cascade_golden.py` | logits and states of a chat prompt and 32 tokens after it, to compare the engine with (`cascade3_nh_run`) |
| `cascade_quant.py` | what each kind of dense layer loses in 4 and in 8 bits; `nvfp4x2` is the kernel's form in 8 bits |
| `cascade_a8.py` | what the prompt path's 8-bit inputs lose |
| `cascade_i8.py` | what each kind of product loses in 8-bit whole numbers, inputs and weights apart |
| `edit_tasks.py` | no reference, but a judge: seven tasks (`--more`: 34) that change a file and give it back whole, sent to a server, wrong and missing lines counted |
| `cascade_routing.py`, `gen_routing_counts.py` | how often each expert is chosen, and `nh/routing_counts.h` from it |
| `dflash2_golden.py`, `dspark_golden.py` | `tests/nh/dflash/golden.bin`, `golden-dspark.bin` |
| `dspark_eval.py` | the DSpark drafter: how many of its drafts are kept, by their confidence |
| `dflash2_taps.py`, `dflash2_eval.py`, `dflash2_accept.py`, `dflash2_sim.py` | what the drafter sees; how many of its drafts are kept, and what a rule for their number would gain |
