"""The loop: an agent settles a claim, Lean decides, and what was learned goes to the next agent.

    python loop/loop.py ask QUESTION --name RUN    search first. If that finds nothing, translate the question into a
                                                  claim and start on it
    python loop/loop.py start CLAIM --name RUN    make the next agent's folder and print its prompt
    python loop/loop.py close FOLDER --transcript LOG    after the agent has stopped
    python loop/loop.py report RUN                what happened, in words
    python loop/loop.py answer RUN                the answer to a question, in words

    look, try and finish are for the agent.

An agent gets the claim and the definitions, never a finished proof. It can't change the claim, the
checker or the count of tries. An answer is "proved", "broken" (proved to be false) or "not settled".
"""

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HOME / "tools"))
import check  # noqa: E402
import search  # noqa: E402
import translate  # noqa: E402

WORK = Path(os.environ.get("PROOFS_WORK", HOME / "work"))
MATHLIB = (HOME / ".lake/packages/mathlib/Mathlib").resolve()
START = "import Claim\nimport Model.Tools\n\nopen ComputeProofs\n\ntheorem proof : Claim := by\n  sorry\n"
MOST = 9000  # letters of Lean's messages that go back to an agent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, what):
    """All or nothing, so a crash can't leave half a file."""
    half = path.with_suffix(".half")
    half.write_text(json.dumps(what, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    half.replace(path)


def models(text, found=()):
    """The Model files a Lean file needs, and those they need."""
    found = list(found)
    for name in re.findall(r"^import (Model\.\w+)", text, re.MULTILINE):
        if name not in found:
            found.append(name)
            path = HOME / (name.replace(".", "/") + ".lean")
            found = models(path.read_text(encoding="utf-8"), found)
    return found


def rounds(run):
    return sorted((p for p in run.glob("round*") if p.is_dir()), key=lambda p: int(p.name[5:]))


def notes(run, given, outline=None):
    """What this agent hears: earlier rounds on this claim, and lessons from other claims."""
    lines = []
    for folder in rounds(run):
        state = read(folder / "state.json")
        lines.append(f"## An earlier agent on this claim: {state['verdict']} after {len(state['tries'])} tries")
        if (path := folder / "lessons.json").exists():
            said = read(path)
            lines += [said["idea"], *(f"- {x['lesson']} {x['how']}" for x in said["lessons"])]
        if state["tries"]:
            lines += ["Lean's last answer to it:", "```", state["tries"][-1]["problem"] or "", "```"]
    if given:
        lines += ["## Lessons from other claims", Path(given).read_text(encoding="utf-8").strip()]
    if outline:
        lines += ["## An outline of the proof", Path(outline).read_text(encoding="utf-8").strip()]
    return "\n".join(lines)


def compile_claim(claim):
    """A new folder with the compiled claim. Stops here if the claim itself is wrong."""
    folder = Path(tempfile.mkdtemp())
    shutil.copy(claim, folder)
    with check.alone():
        problem, _ = check.compile_files(folder, ["Claim"], 300, *check.lean_home())
    if problem:
        raise SystemExit(f"The claim itself is wrong. {problem}")
    return folder


ASKED = "a question"  # the claim of a run that began with `ask`. It's in the run's own folder


def claim_in(run):
    """The folder with the claim of this run."""
    name = read(run / "run.json")["claim"]
    return run / "claim" if name == ASKED else HOME / "claims" / name


def ask(args):
    """No person is needed here: the claim is translated from the question, and the translation is tested."""
    run, text = WORK / args.name, Path(args.question).read_text(encoding="utf-8")
    if run.exists():
        raise SystemExit(f"{args.name} exists already. Choose another name.")
    with check.quiet():
        found = search.ask(text)
    print(search.in_words(found))
    if found["verdict"] in ("broken", "error"):
        return
    with check.quiet():
        made = translate.claim_for(text, args.within)
    if "problem" in made:
        raise SystemExit(f"NOT SETTLED. There is no claim for Lean: {made['problem']}")
    (run / "claim").mkdir(parents=True)
    (run / "claim/Claim.lean").write_text(made["claim"], encoding="utf-8")
    (run / "question.md").write_text(text, encoding="utf-8")
    write(run / "search.json", {k: v for k, v in found.items() if k != "example"})
    missed = [f"The test of the translation never got there: {x}." for x in made["missed"]]
    about = {
        "says": made["says"],
        "numbers": "exact ones, with infinity, NaN and -0, by the rules of IEEE 754. Nothing is rounded",
        "assumes": ["The two Python functions are what the real program does, before and after."],
        "not_covered": " ".join(["Rounding, numbers that get too large or too small on the way, and the real code.", *missed]),
        "from": f"translated from the question, and the same as its Python on {made['tested']} inputs",
    }
    lines = [f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in about.items()]
    (run / "claim/claim.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    args.claim = ASKED
    print()
    start(args)
    write(run / "run.json", read(run / "run.json") | {"within": args.within})


def answer(args):
    """The whole answer to a question: with rounding from the search, and without it from Lean."""
    run = WORK / args.name
    found, last = read(run / "search.json"), read(rounds(run)[-1] / "state.json")
    verdict = last["tries"][-1] if last["tries"] else {"verdict": "not settled", "problem": "no try was made", "axioms": []}
    print(check.in_words(run / "claim/Claim.lean", verdict))
    if verdict["verdict"] == "broken" and not read(run / "run.json").get("within"):
        print("\nThe two may still be close. To ask if they stay within the question's `error`, use `ask` with --within.")
    print(f"\nWith rounding, we only searched:\n{search.in_words(found)}")


def start(args):
    run = WORK / args.name
    run.mkdir(parents=True, exist_ok=True)
    settings = run / "run.json"
    if not settings.exists():
        write(settings, {"claim": args.claim, "tries": args.tries, "lessons": args.lessons, "outline": args.outline})
    settings = read(settings)
    if settings["claim"] != args.claim:
        raise SystemExit(f"{args.name} is about {settings['claim']}. Choose another name.")
    for folder in rounds(run):
        state = read(folder / "state.json")
        if not state["closed"]:
            raise SystemExit(f"{folder} isn't closed yet.")
        if state["verdict"] != "not settled":
            raise SystemExit(f"Settled: {state['verdict']}. See {folder / 'Proof.lean'}")
    claim = claim_in(run)
    known = notes(run, settings["lessons"], settings.get("outline"))
    compiled = compile_claim(claim / "Claim.lean")
    folder = run / f"round{len(rounds(run)) + 1}"
    (folder / "Model").mkdir(parents=True)
    shutil.copy(claim / "Claim.lean", folder)
    for name in models((folder / "Claim.lean").read_text(encoding="utf-8")):
        shutil.copy(HOME / (name.replace(".", "/") + ".lean"), folder / "Model")
    shutil.move(compiled, folder / ".lean")  # what `look` uses, so changing Claim.lean changes nothing
    (folder / "Proof.lean").write_text(START, encoding="utf-8")
    (folder / "Look.lean").write_text(START, encoding="utf-8")
    (folder / "notes.md").write_text(known or "Nothing yet. You are the first.\n", encoding="utf-8")
    about = check.about(claim / "Claim.lean")
    prompt = (HOME / "loop/prompt.md").read_text(encoding="utf-8").format(
        says=about["says"],
        numbers=about.get("numbers", "see the claim"),
        folder=folder.as_posix(),
        inside=folder.as_posix(),
        notes=("what is known so far." if settings.get("outline") else "what earlier agents learned.") if known else "empty, you are the first.",
        command=f"python {(HOME / 'loop/loop.py').as_posix()}",
        tries=settings["tries"],
        mathlib=MATHLIB.as_posix(),
        lean=(HOME / "lean-toolchain").read_text().strip().split(":")[-1],
    )  # fmt: skip
    (folder / "prompt.md").write_text(prompt, encoding="utf-8")
    state = {"verdict": "not settled", "tries": [], "looks": 0, "began": time.time(), "closed": False}
    write(folder / "state.json", state)
    print(f"Start one new agent with exactly this prompt:\n\nRead {(folder / 'prompt.md').as_posix()} and do what it says.")


def open_state(folder):
    state = read(folder / "state.json")
    if state["closed"]:
        raise SystemExit("This round is over.")
    return state


def shorter(text):
    return text if len(text) <= MOST else text[:MOST] + "\n... (the rest is cut off)"


def look(args):
    folder = Path(args.folder).resolve()
    state = open_state(folder)
    state["looks"] += 1
    write(folder / "state.json", state)
    text = (folder / "Look.lean").read_text(encoding="utf-8")
    if problem := check.refused(text, finished=False):
        raise SystemExit(problem)
    with check.alone():
        lean, path = check.lean_home()
        env = {"LEAN_PATH": path + os.pathsep + str(folder / ".lean")}
        began = time.time()
        _, said = check.run(str(lean / "lean"), "Look.lean", folder=folder, seconds=300, **env)
    print(shorter(said.strip()) or "Lean has nothing to complain about.")
    print(f"({time.time() - began:.0f} seconds)")


def attempt(args):
    folder = Path(args.folder).resolve()
    state, run = open_state(folder), read(folder.parent / "run.json")
    if state["verdict"] != "not settled":
        raise SystemExit(f"Already settled: {state['verdict']}. Write lessons.json and run finish.")
    if len(state["tries"]) >= run["tries"]:
        raise SystemExit("No tries left. Write lessons.json and run finish.")
    claim = claim_in(folder.parent) / "Claim.lean"  # the original, not the agent's copy
    result = check.check_answer(claim, folder / "Proof.lean")
    if result["problem"]:
        result["problem"] = shorter(result["problem"])
    state["tries"].append(result | {"after": round(time.time() - state["began"])})
    state["verdict"] = result["verdict"]
    shutil.copy(folder / "Proof.lean", folder / f"try{len(state['tries'])}.lean")
    write(folder / "state.json", state)
    print(check.in_words(claim, result))
    print(f"\n{run['tries'] - len(state['tries'])} tries left.")


def finish(args):
    folder = Path(args.folder).resolve()
    try:
        said = read(folder / "lessons.json")
        fine = isinstance(said["idea"], str) and len(said["lessons"]) <= 4
        fine = fine and all(set(x) == {"lesson", "how"} for x in said["lessons"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"lessons.json isn't right yet: {error!r}")
    print("Thank you, that's everything." if fine else "lessons.json isn't in the form the prompt asks for.")


def calls(log):
    """(tool calls, tokens) in Claude Code's log of an agent. Text counts once per message."""
    used, seen, counted = [], {}, set()  # the log can repeat a message
    for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            message = json.loads(line).get("message") or {}
        except ValueError:
            continue
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        seen[message.get("id")] = message.get("usage") or {}
        for part in message.get("content") or []:
            if isinstance(part, dict) and part.get("type") == "tool_use" and part.get("id") not in counted:
                counted.add(part.get("id"))
                used.append((part["name"], json.dumps(part["input"], ensure_ascii=False)))

    def total(*names):
        return sum(u.get(n) or 0 for u in seen.values() for n in names)

    tokens = {
        "read, new": total("input_tokens", "cache_creation_input_tokens"),
        "read again": total("cache_read_input_tokens"),
        "written": total("output_tokens"),
    }
    return used, tokens


def outside(used, folder):
    """Tool calls that go online, or name a place that isn't the agent's folder or Mathlib. Agents start in
    this repo, which has finished answers in claims/, so a search without a folder counts too."""
    fine = [folder.as_posix(), MATHLIB.as_posix(), (HOME / "loop/loop.py").as_posix(), "/dev/null"]
    found = []
    for name, said in used:
        text = said.replace("\\\\", "/").replace("\\n", " ").replace("\\", "/")
        text = re.sub(r"(?<![\w/])/([a-zA-Z])/", lambda m: f"{m[1].upper()}:/", text)
        for place in fine:
            text = re.sub(re.escape(place), "", text, flags=re.IGNORECASE)
        here = name in ("Glob", "Grep") and '"path"' not in said or re.search(r"\b(claims|ComputeProofs)/", text)
        if here or name.startswith(("Web", "mcp__")) or re.search(r"[a-zA-Z]:/|\.\./|~/|/mnt/|\$HOME", text):
            found.append(f"{name}: {said[:200]}")
    return found


def close(args):
    folder = Path(args.folder).resolve()
    state = open_state(folder)
    state |= {"closed": True, "minutes": round((time.time() - state["began"]) / 60, 1)}
    if args.transcript:
        used, state["tokens"] = calls(args.transcript)
        if not used:  # an empty log would look like an agent that never left its folder
            raise SystemExit("There are no tool calls in this log, so it isn't the agent's log.")
        state["tool calls"], state["outside"] = len(used), outside(used, folder)
        for line in state["outside"]:
            print(f"Outside its folder: {line}")
    else:
        print("No log was given, so nobody checked what the agent read. Look through its log yourself.")
    write(folder / "state.json", state)
    print(f"{state['verdict']}, {len(state['tries'])} tries, {state['looks']} looks, {state.get('tokens', '')}")


def report(args):
    run = WORK / args.name
    claim = claim_in(run) / "Claim.lean"
    for folder in rounds(run):
        state = read(folder / "state.json")
        print(f"## {folder.name}: {state['verdict']}, {len(state['tries'])} tries, {state['looks']} looks,"
              f" {state.get('minutes', '?')} minutes, tokens {state.get('tokens', 'not counted')}")  # fmt: skip
        if state["tries"]:
            print(check.in_words(claim, state["tries"][-1]))
        if (path := folder / "lessons.json").exists():
            print(json.dumps(read(path), indent=1, ensure_ascii=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for name, what, do in (("ask", "question", ask), ("start", "claim", start)):
        add = commands.add_parser(name)
        add.add_argument(what)
        add.add_argument("--name", required=True)
        add.add_argument("--tries", type=int, default=10)
        add.add_argument("--lessons", help="a file with lessons from other claims")
        add.add_argument("--outline", help="a file with an outline of the proof, see loop/outline.py")
        add.set_defaults(do=do)
        if name == "ask":
            add.add_argument("--within", action="store_true", help="allow the question's `error` instead of no difference")
    for name, do in (("look", look), ("try", attempt), ("finish", finish), ("close", close)):
        add = commands.add_parser(name)
        add.add_argument("folder")
        add.set_defaults(do=do)
        if name == "close":
            add.add_argument("--transcript", help="the agent's log, to count tokens and see what it read")
    for name, do in (("report", report), ("answer", answer)):
        add = commands.add_parser(name)
        add.add_argument("name")
        add.set_defaults(do=do)
    args = parser.parse_args()
    args.do(args)


if __name__ == "__main__":
    main()
