# edit_tasks.py - what a form of the prompt path costs in real edits: seven tasks in which a file of this repository is
# changed and returned whole, at temperature 0. Each has one right answer; the lines of a reply that differ from it count.
# It starts a server (nibbler) with the variables of its own environment, so a form is chosen as for any server
#, and ends it. Every request begins differently, so that each prompt is read anew.
#
#   python tests/reference/edit_tasks.py --server <build>/bin/nibbler --model <folder> [--runs 3] [--drafter <folder>]
#
#   python tests/reference/edit_tasks.py --ids <folder> --model <folder>
#
# writes the prompts and the right answers of more such tasks as token ids instead (two files each, and list.txt with all of
# them), for `cascade3_nh_run --steer`: it leads the model along the right answers and counts where it would leave them,
# thousands of places a task instead of one verdict.
#
# The laptop's exact read: about 2 wrong lines a reply. In a form with other results they may be 2.5, and none may be lost.
import argparse
import difflib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

REVISION = "45998fc"   # the files as they were then: a task must not change with the repository
HERE = os.path.dirname(os.path.abspath(__file__))


def word(old, new):
    return lambda t: re.sub(rf"\b{old}\b", new, t)


def swap(old, new):
    def change(t):
        assert t.count(old) == 1, old
        return t.replace(old, new)
    return change


RATE = "    float rate() const { return rate_; }\n"
FORGET = "    // The next draft starts without the last copy's place.\n    void forget() { last_text_ = -1, last_at_ = 0; }\n"
TASKS = [
    ("add a method", "nh/draft.h", swap(RATE, RATE + FORGET),
     "Add this method to the class CopyDrafter, directly after the method rate(), exactly as it is written here:\n\n" + FORGET),
    ("rename a struct", "text/bpe.cpp", word("CacheEntry", "MergedPiece"), "Rename the struct CacheEntry to MergedPiece everywhere."),
    ("rename a class", "tests/reference/dflash2_eval.py", word("Drafter", "DraftModel"),
     "Rename the class Drafter to DraftModel everywhere."),
    ("change a default", "nh/prefill_run.h", swap("int cpu_max_rows = 4096;", "int cpu_max_rows = 2048;"),
     "Change the default of cpu_max_rows from 4096 to 2048."),
    ("change a constant", "nh/dflash/share.h", swap("kCopies = 2.0f;", "kCopies = 3.0f;"), "Change the constant kCopies from 2.0f to 3.0f."),
    ("rename a function", "tests/reference/cascade_a8.py", word("w8", "round_weights"),
     "Rename the Python function w8 to round_weights everywhere."),
    ("repeat a file", "nh/engine/constraint.cpp", lambda t: t, "Change nothing."),
]


def more_tasks():
    """Of every file of middle length: repeat it, rename what it names most often, put a line behind another."""
    names = subprocess.run(["git", "-C", HERE, "ls-tree", "-r", "--name-only", "--full-tree", REVISION], check=True, capture_output=True, text=True).stdout.split()
    out = []
    for path in names:
        if not path.endswith((".h", ".cpp", ".py")):
            continue
        text = at_revision(path)
        lines = text.split("\n")
        if not 130 <= len(lines) <= 280:
            continue
        count = {}
        for w in re.findall(r"\b[A-Za-z_][A-Za-z_0-9]{5,}\b", re.sub(r"//.*|#.*", "", text)):
            if any(c.isupper() for c in w) or "_" in w:
                count[w] = count.get(w, 0) + 1
        name = max(sorted(count), key=lambda w: count[w])
        new = "Renamed" + name[0].upper() + name[1:]
        unique = [l for l in lines[len(lines) // 2:] if len(l) > 30 and l.strip().endswith((";", ")")) and lines.count(l) == 1]
        line = (unique or [l for l in lines if len(l) > 30 and lines.count(l) == 1])[0]
        mark = "    # checked by hand" if path.endswith(".py") else "    // checked by hand"
        out += [(path, lambda t: t, "Change nothing."),
                (path, word(name, new), f"Rename {name} to {new} everywhere."),
                (path, swap(line + "\n", line + "\n" + mark + "\n"), f"Put the line\n\n{mark}\n\ndirectly after this one:\n\n{line}")]
    return out


def write_ids(folder, model, step):
    import cascade_ref as R
    tok = R.TextTokenizer(model)
    os.makedirs(folder, exist_ok=True)
    tasks = ([(path, change, what) for _, path, change, what in TASKS] + more_tasks()[::step])
    pairs = []
    for i, (path, change, what) in enumerate(tasks):
        text = at_revision(path)
        prompt = R.render_chat(model, [{"role": "user", "content": request(i + 1, path, text, what)}], enable_thinking=False)
        reply = f"```{'python' if path.endswith('.py') else 'cpp'}\n" + change(text).strip("\n") + "\n```"
        pair = []
        for kind, t in (("p", prompt), ("r", reply)):
            pair.append(os.path.join(os.path.abspath(folder), f"{kind}{i:02}.txt").replace("\\", "/"))
            with open(pair[-1], "w") as f:
                f.write(" ".join(map(str, tok.encode(t))))
        pairs.append("=".join(pair))
    with open(os.path.join(folder, "list.txt"), "w") as f:
        f.write(",".join(pairs))
    print(f"{len(pairs)} tasks in {folder}")


def at_revision(path):
    return subprocess.run(["git", "-C", HERE, "show", f"{REVISION}:{path}"], check=True, capture_output=True).stdout.decode("utf-8").replace("\r\n", "\n")


def request(number, path, text, what):
    return (f"Request {number}. Here is the file {path}:\n\n```\n{text}```\n\n{what}\n\n"
            "Return the complete file in one code block, with everything else exactly as it is. No explanation.")


def ask(url, text, limit):
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": limit,
            "chat_template_kwargs": {"enable_thinking": False}}
    q = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(q, timeout=600) as r:
        return json.load(r)


def code_of(reply):
    """The file in a reply: what stands between its first and its last fence, or all of it."""
    lines = reply.strip("\n").split("\n")
    fences = [i for i, l in enumerate(lines) if l.startswith("```")]
    if len(fences) > 1:
        lines = lines[fences[0] + 1:fences[-1]]
    while lines and (not lines[0] or lines[0].startswith("```")):   # a fence twice
        lines.pop(0)
    while lines and (not lines[-1] or lines[-1].startswith("```")):
        lines.pop()
    return lines


def wrong(want, got):
    """Lines that differ, each changed one once; and those of them that are missing without another in their place."""
    n = lost = 0
    for op, a0, a1, b0, b1 in difflib.SequenceMatcher(None, want, got, autojunk=False).get_opcodes():
        if op != "equal":
            n += max(a1 - a0, b1 - b0)
            lost += max(0, (a1 - a0) - (b1 - b0))
    return n, lost


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--server")
    p.add_argument("--ids", help="write token ids to this folder instead")
    p.add_argument("--step", type=int, default=4, help="with --ids and --more: every so many of the further tasks")
    p.add_argument("--first", type=int, default=1, help="the number of the first request: another one is another sample")
    p.add_argument("--more", action="store_true", help="further tasks beside the seven, of all files of middle length")
    p.add_argument("--model", required=True)
    p.add_argument("--drafter")
    p.add_argument("--port", type=int, default=18085)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--only", help="tasks to run, by a part of their names, separated by commas")
    p.add_argument("--save", help="a folder for the replies")
    p.add_argument("--show", action="store_true", help="print the lines that differ")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.more:
        TASKS.extend((f"{what.split()[0].lower()}: {os.path.basename(path)}", path, change, what) for path, change, what in more_tasks()[::a.step])
    tasks = [t for t in TASKS if not a.only or any(o in t[0] for o in a.only.split(","))]
    if a.ids:
        return write_ids(a.ids, a.model, a.step)
    if not a.server:
        p.error("--server or --ids")
    files = {path: at_revision(path) for _, path, _, _ in tasks}
    url = f"http://127.0.0.1:{a.port}"
    cmd = [os.path.abspath(a.server), "--model", a.model, "--port", str(a.port)] + (["--drafter", a.drafter] if a.drafter else [])
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        t0 = time.time()
        while True:
            if server.poll() is not None:
                sys.exit(f"the server ended with {server.returncode}")
            try:
                ask(url, "Say yes.", 4)
                break
            except OSError:
                if time.time() - t0 > 180:
                    sys.exit("the server does not answer")
                time.sleep(1)
        total = lost_all = replies = bad = 0
        for run in range(a.runs):
            for name, path, change, what in tasks:
                text = files[path]
                want = change(text).strip("\n").split("\n")
                t = time.time()
                r = ask(url, request(a.first + replies, path, text, what), 8000)
                c = r["choices"][0]
                got = code_of(c["message"]["content"] or "")
                if a.save:
                    os.makedirs(a.save, exist_ok=True)
                    with open(os.path.join(a.save, f"{run + 1}-{name.replace(' ', '-')}.txt"), "w", encoding="utf-8", newline="\n") as f:
                        f.write(c["message"]["content"] or "")
                n, lost = wrong(want, got)
                total, lost_all, replies, bad = total + n, lost_all + lost, replies + 1, bad + (n > 12)
                print(f"{run + 1} {name:28.28} {len(want):4} lines  {n:3} wrong, {lost:3} of them missing  {c['finish_reason']:6} "
                      f"{r['usage']['prompt_tokens']:5} + {r['usage']['completion_tokens']:5} tokens {time.time() - t:5.1f} s", flush=True)
                if a.show and n:
                    print("\n".join(l for l in difflib.unified_diff(want, got, lineterm="", n=0) if l[:2] not in ("--", "++", "@@")))
        print(f"RESULT {total / replies:.2f} wrong lines a reply, {lost_all} missing in {replies} replies; {bad} replies with more than 12")
    finally:
        server.terminate()
        server.wait(60)


main()
