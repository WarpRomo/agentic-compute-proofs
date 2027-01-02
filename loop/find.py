"""Finding speedups: an agent looks for a faster version of a kernel, and only what can be proved counts.

    python loop/find.py start KERNEL.py --name RUN --size n=4096 [--on gpu]    make the agent's folder and print its prompt
    python loop/find.py close RUN [--transcript LOG]    after the agent has stopped: measure its best idea again, three times
    python loop/find.py report RUN                      what was found, how much faster it is, and if it's proved

    try is for the agent.

A kernel is a question without `after`: `bits`, `inputs`, `before`, and `applies` for what callers promise. The agent writes `after`.
Each try goes through three steps, and stops at the first that fails:

1. The search looks for an input that breaks the idea.
2. The translation has to be able to turn it into a claim in Lean. Otherwise nobody could prove it.
3. tools/speed.py measures both versions on the chip, compiled by JAX.

`close` measures the fastest idea again in three new processes, and only keeps it if all three say FASTER. Then it prints the command that asks for
a proof, which another agent writes. An agent can't change the kernel, what callers promise, or the numbers that were measured: those are outside its folder.
"""

import argparse
import ast
import json
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loop  # noqa: E402
from loop import HOME, WORK, check, read, search, translate, write  # noqa: E402

AGAIN = 3  # how often the best idea is measured again


def together(kernel, idea):
    """The kernel with the agent's `after`. The idea may bring nothing else."""
    tree = ast.parse(idea)
    body = [x for x in tree.body if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant))]
    if [getattr(x, "name", None) for x in body] != ["after"] or not isinstance(body[0], ast.FunctionDef):
        raise ValueError("idea.py has to define `after` and nothing else")
    return f"{kernel.rstrip()}\n\n\n{ast.get_source_segment(idea, body[0])}\n"


def speed(question, settings):
    """What tools/speed.py measures, in a process of its own."""
    words = [sys.executable, str(HOME / "tools/speed.py"), str(question), "--json", *(x for s in settings["size"] for x in ("--size", s))]
    done = subprocess.run(words + (["--on", settings["on"]] if settings["on"] else []), capture_output=True, text=True, encoding="utf-8")
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return {"verdict": "error", "problem": (done.stdout + done.stderr).strip()[-600:]}


def tested(text, question, settings):
    """{"verdict": "broken", "error", "no claim", "slower", "no clear difference" or "faster", "said", "gain"}"""
    question.write_text(text, encoding="utf-8")
    with check.quiet():
        found = search.ask(text)
    said = search.in_words(found)
    if found["verdict"] not in ("nothing found", "wrong before too"):  # the second: the old version rounds about as badly there
        return {"verdict": found["verdict"], "said": said}
    try:
        translate.translate(text)
    except (TypeError, ValueError) as problem:
        return {"verdict": "no claim", "said": f"The search found no input where only this version is wrong, but it can't be turned into a claim in Lean: {problem}. Write it another way."}
    with check.quiet():
        took = speed(question, settings)
    words = "the chip: " + (took["problem"] if took["verdict"] == "error" else f"{took['verdict']}, {took['gain']}x ({took['from']}x to {took['to']}x), {took['before, ms']} ms before and {took['after, ms']} ms after")
    return {"verdict": took["verdict"], "said": f"{said}\n\nIt can be turned into a claim in Lean.\n\nOn {words}", "gain": took.get("gain"), "speed": took}


def start(args):
    run, kernel = WORK / args.name, Path(args.kernel).read_text(encoding="utf-8")
    if run.exists():
        raise SystemExit(f"{args.name} exists already. Choose another name.")
    settings = {"size": args.size, "on": args.on, "tries": args.tries}
    same = kernel.rstrip() + "\n\n\n" + ast.unparse(next(x for x in ast.parse(kernel).body if getattr(x, "name", "") == "before")).replace("def before(", "def after(", 1) + "\n"
    (run / "idea").mkdir(parents=True)
    try:
        first = tested(same, run / "same.py", settings)
    except (TypeError, ValueError, SyntaxError) as problem:
        first = {"verdict": "error", "said": str(problem)}
    if first["verdict"] != "no clear difference":  # a kernel against itself
        shutil.rmtree(run)
        raise SystemExit(f"The kernel against its own copy should give no clear difference, but it gave: {first['verdict']}\n{first['said']}")
    (run / "kernel.py").write_text(kernel, encoding="utf-8")
    shutil.copy(run / "kernel.py", run / "idea")
    shutil.copy(HOME / "tests/speed/decay.py", run / "idea/example.py")
    took = first["speed"]
    prompt = (HOME / "loop/find.md").read_text(encoding="utf-8").format(
        folder=(run / "idea").as_posix(), chip=took["chip"], compiler=took["compiler"], sizes=", ".join(args.size), now=took["before, ms"], tries=args.tries,
        tools=(HOME / "tools").as_posix(), command=f"python {(HOME / 'loop/find.py').as_posix()} try {args.name}")  # fmt: skip
    (run / "idea/prompt.md").write_text(prompt, encoding="utf-8")
    write(run / "find.json", settings | {"itself": took, "ideas": [], "began": time.time(), "closed": False})
    print(f"Against its own copy the kernel gets {took['gain']}x, so that's the noise.\n\nStart one new agent with exactly this prompt:\n")
    print(f"Read {(run / 'idea/prompt.md').as_posix()} and do what it says.")


def attempt(args):
    run = WORK / args.name
    state = read(run / "find.json")
    if state["closed"]:
        raise SystemExit("This run is over.")
    if len(state["ideas"]) >= state["tries"]:
        raise SystemExit("No tries left.")
    idea = (run / "idea/idea.py").read_text(encoding="utf-8")
    at = len(state["ideas"]) + 1
    try:
        text = together((run / "kernel.py").read_text(encoding="utf-8"), idea)
        result = tested(text, run / f"idea{at}.py", state)
    except (TypeError, ValueError, SyntaxError) as problem:
        raise SystemExit(f"This didn't count, because it can't be read: {problem}")
    state["ideas"].append(result | {"after": round(time.time() - state["began"])})
    write(run / "find.json", state)
    print(f"{result['said']}\n\n{state['tries'] - at} tries left.")


def close(args):
    run = WORK / args.name
    state = read(run / "find.json")
    if state["closed"]:
        raise SystemExit("It's closed already.")
    order = sorted((i for i, x in enumerate(state["ideas"], 1) if x["verdict"] == "faster"), key=lambda i: -state["ideas"][i - 1]["gain"])
    best = None
    for i in order:
        with check.quiet():
            times = [speed(run / f"idea{i}.py", state) for _ in range(AGAIN)]
        state["ideas"][i - 1]["again"] = times
        if all(x["verdict"] == "faster" for x in times):
            best = i
            break
    if args.transcript:
        used, tokens = loop.calls(args.transcript)
        state |= {"tokens": tokens, "calls": len(used)}
    write(run / "find.json", state | {"best": best, "closed": True})
    if best is None:
        return print("No idea was faster each time, so there is nothing to prove.")
    shutil.copy(run / f"idea{best}.py", run / "question.py")
    gains = [x["gain"] for x in state["ideas"][best - 1]["again"]]
    print(f"Idea {best} is {statistics.median(gains):.2f}x as fast as before, measured again in {AGAIN} new processes: {', '.join(f'{x:.2f}x' for x in gains)}.")
    print(f"\nNow ask for a proof:\n\npython loop/loop.py ask {(run / 'question.py').as_posix()} --name {args.name}-proof")


def report(args):
    run = WORK / args.name
    state = read(run / "find.json")
    names = [x["verdict"] for x in state["ideas"]]
    print(f"{len(names)} ideas: " + ", ".join(f"{names.count(x)} {x}" for x in dict.fromkeys(names)))
    if not state.get("best"):
        return print("No speedup was found." if state["closed"] else "Not closed yet.")
    took = state["ideas"][state["best"] - 1]["again"]
    print(f"The best one is {statistics.median(x['gain'] for x in took):.2f}x as fast, on {took[0]['chip']} with {took[0]['compiler']} and {', '.join(state['size'])}.\n")
    proof = WORK / f"{args.name}-proof"
    if not (proof / "run.json").exists():
        return print("It isn't proved. Nobody has asked yet.")
    if (proof / "question.md").read_text(encoding="utf-8") != (run / "question.py").read_text(encoding="utf-8"):
        return print("CAREFUL: the proof is about another question.")
    loop.answer(argparse.Namespace(name=f"{args.name}-proof"))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    add = parser.add_subparsers(dest="do", required=True)
    for name, job in (("start", start), ("try", attempt), ("close", close), ("report", report)):
        one = add.add_parser(name)
        one.set_defaults(job=job)
        if name == "start":
            one.add_argument("kernel")
            one.add_argument("--name", required=True)
            one.add_argument("--size", action="append", default=[], metavar="n=4096")
            one.add_argument("--on", choices=("cpu", "gpu"))
            one.add_argument("--tries", type=int, default=12)
        else:
            one.add_argument("name")
        if name == "close":
            one.add_argument("--transcript", help="the agent's log, to count its tokens")
    args = parser.parse_args()
    args.job(args)


if __name__ == "__main__":
    main()
