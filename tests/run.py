"""run.py - runs the kernel's tests: those without a GPU at the same time, those with one after the other.

usage: python tests/run.py cpu|gpu [--bin <folder with the programs>] [--only name,name] [--via "<command>"]
                           [--outputs-8bit]

cpu   reads the files of the model. Seconds.
gpu   the kernels against plain arithmetic, and the loaded model against itself: whatever the engine does for speed must
      leave the tokens as they are. Some minutes in all.

NIBBLER_MODELS names the folder with the model files, or NIBBLER_MODEL_DIR the checkpoint, NIBBLER_DRAFTER_DIR the
DFlash 2 drafter and NIBBLER_DSPARK_DIR the DSpark one (tests/devdirs.h). --via runs each GPU program through another
command, for example one that holds a lock on the GPU. --outputs-8bit runs those of the loaded model with that option
(N1X); without it the short ones of them follow once more with it. The programs come from the target cascade3_tests;
what is not built for this machine is left out.
"""
import argparse, os, pathlib, shlex, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
EXE = ".exe" if os.name == "nt" else ""
CPU = {
    "kernel": ["kernel_tests"],
    "text": ["text_tests"],
    "chat": ["chat_tests"],
    "rules": ["nh_rules_tests"],
    "cores": ["nh_cores_tests"],
}
GPU = {
    "attention": ["fattn_tests"],
    "attention-long": ["fattn_tests", "--long"],
    "attention-step": ["attn_dec_tests"],
    "attention-step-long": ["attn_dec_tests", "--long"],
    "products": ["nh_gemm_tests"],
    "sampler": ["nh_sample_tests"],
    "mamba": ["nh_ssd_tests"],
    "drafter": ["nh_dflash_tests"],
    "drafter-dspark": ["nh_dflash_tests", "dspark"],
    "step": ["nh_step_tests"],
    "rows": ["nh_rows_tests"],
    "drafts": ["nh_spec_tests"],
    "drafts-model": ["nh_dflash_spec_tests"],
    "drafts-dspark": ["nh_dflash_spec_tests", "dspark"],
    "slots": ["nh_slots_tests"],
    "slots-many": ["nh_slots_tests", "--many"],
    "slots-demand": ["nh_slots_tests", "--demand"],
    "kv-memory": ["nh_kv_memory_tests"],
    "reopen": ["reopen_tests"],
    # With the option outputs-8bit: fewer tokens, no speeds.
    "step-8bit": ["nh_step_tests", str(HERE / "nh/spec/rewrite.ids"), "64", "0"],
    "rows-8bit": ["nh_rows_tests", "160"],
    "slots-8bit": ["nh_slots_tests"],
}

p = argparse.ArgumentParser()
p.add_argument("kind", choices=["cpu", "gpu"])
p.add_argument("--bin", type=pathlib.Path, default=HERE.parents[2] / "build" / "main" / "bin")
p.add_argument("--only", default="")
p.add_argument("--via", default="")
p.add_argument("--outputs-8bit", action="store_true")
a = p.parse_args()
a.bin = a.bin.resolve()
tests = CPU if a.kind == "cpu" else GPU
if a.outputs_8bit:
    loaded = {"step", "rows", "drafts", "drafts-model", "slots", "slots-many", "reopen"}
    tests = {n: t for n, t in tests.items() if n in loaded}
if a.only:
    tests = {n: tests[n] for n in a.only.split(",")}


def program(name):
    return a.bin / f"cascade3_{tests[name][0]}{EXE}"


ONE_MACHINE = {"cores", "kv-memory", "step", "rows", "step-8bit", "rows-8bit"}     # programs that only one of the two machines has
tests = {n: t for n, t in tests.items() if n not in ONE_MACHINE or program(n).exists()}
logs = a.bin / "cascade3-logs"
logs.mkdir(exist_ok=True)
via = [s.strip('"') for s in shlex.split(a.via, posix=os.name != "nt")] if a.kind == "gpu" else []


def begin(name):
    log = open(logs / f"{name}.log", "w+", encoding="utf-8", errors="replace")
    command = [*via, program(name), *tests[name][1:]]
    env = dict(os.environ)
    if a.outputs_8bit or name.endswith("-8bit"):
        env["CASCADE3_OUTPUTS_8BIT"] = "1"
    return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, cwd=HERE.parent, env=env), log, time.time()


def end(name, process, log, started):
    code = process.wait()
    log.seek(0)
    lines = log.read().splitlines()
    log.close()
    print(f"{name}: {'passed' if code == 0 else f'FAILED (exit code {code})'}  {time.time() - started:.0f} s", flush=True)
    for line in lines[-2:] if code == 0 else [l for l in lines if "FAIL" in l or "ERROR" in l][-10:] + lines[-5:]:
        print("    " + line[:200], flush=True)
    return code != 0


start = time.time()
if a.kind == "cpu":
    failed = sum(end(n, *r) for n, r in [(n, begin(n)) for n in tests])
else:
    failed = sum(end(n, *begin(n)) for n in tests)
print(f"{len(tests) - failed} of {len(tests)} tests passed in {time.time() - start:.0f} s; their output: {logs}")
sys.exit(1 if failed else 0)
