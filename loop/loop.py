"""The loop: an agent settles a claim, Lean decides, and what was learned goes to the next agent.

    python loop/loop.py start CLAIM --name RUN    make the next agent's folder and print its prompt
    python loop/loop.py close FOLDER --transcript LOG    after the agent has stopped
    python loop/loop.py report RUN                what happened, in words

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


def start(args):
    claim, run = HOME / "claims" / args.claim, WORK / args.name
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
    claim = HOME / "claims" / run["claim"] / "Claim.lean"  # the original, not the agent's copy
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
    used, seen = [], {}
    for line in Path(log).read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            message = json.loads(line).get("message") or {}
        except ValueError:
            continue
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        seen[message.get("id")] = message.get("usage") or {}
        for part in message.get("content") or []:
            if isinstance(part, dict) and part.get("type") == "tool_use":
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
    write(folder / "state.json", state)
    print(f"{state['verdict']}, {len(state['tries'])} tries, {state['looks']} looks, {state.get('tokens', '')}")


def report(args):
    run = WORK / args.name
    claim = HOME / "claims" / read(run / "run.json")["claim"] / "Claim.lean"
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
    add = commands.add_parser("start")
    add.add_argument("claim")
    add.add_argument("--name", required=True)
    add.add_argument("--tries", type=int, default=10)
    add.add_argument("--lessons", help="a file with lessons from other claims")
    add.add_argument("--outline", help="a file with an outline of the proof, see loop/outline.py")
    add.set_defaults(do=start)
    for name, do in (("look", look), ("try", attempt), ("finish", finish), ("close", close)):
        add = commands.add_parser(name)
        add.add_argument("folder")
        add.set_defaults(do=do)
        if name == "close":
            add.add_argument("--transcript", help="the agent's log, to count tokens and see what it read")
    add = commands.add_parser("report")
    add.add_argument("name")
    add.set_defaults(do=report)
    args = parser.parse_args()
    args.do(args)


if __name__ == "__main__":
    main()
