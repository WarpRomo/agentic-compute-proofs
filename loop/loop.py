"""The loop: an agent settles a claim, Lean decides, and what was learned goes to the next agent.

    python loop/loop.py ask QUESTION --name RUN    search first. If that finds nothing, translate the question into a
                                                  claim and start on it
    python loop/loop.py start CLAIM --name RUN    make the next agent's folder and print its prompt
    python loop/loop.py close FOLDER --transcript LOG    after the agent has stopped
    python loop/loop.py report RUN                what happened, in words
    python loop/loop.py answer RUN                the answer to a question, in words

    look, try and finish are for the agent.

An agent gets the claim and the definitions, never a finished proof. An answer is "proved", "broken" (proved
to be false) or "not settled".

`close` and `answer` check the proof again, with definitions compiled afresh, and don't believe what was written down before.
Everything they rest on is outside the agent's folder: the claim, the checker and the count of tries. An agent with your rights on this
computer could still change those, so `start` prints a fingerprint of the claim, and `close` lists what the agent touched.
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
sys.path.insert(0, str(HOME / "loop"))
import check  # noqa: E402
import facts as library  # noqa: E402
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


def rounds(run):
    return sorted((p for p in run.glob("round*") if p.is_dir()), key=lambda p: int(p.name[5:]))


def kept(folder):
    """Where we write down how a round goes: next to the agent's folder, not in it. Older rounds have it inside."""
    new = folder.parent / "kept" / f"{folder.name}.json"
    old_round = "fingerprint" not in read(folder.parent / "run.json")
    return folder / "state.json" if old_round and not new.exists() else new


def whole_proof(folder, name="Proof.lean"):
    """(the file to check, how many lines were put in front). If the agent had a library of facts, the ones it uses are pasted in front of its text.
    The library and the whole proof are outside its folder."""
    given = folder.parent / "kept" / f"{folder.name}-facts.json"
    if not given.exists():
        return folder / name, 0
    text, lines, used = library.together((folder / name).read_text(encoding="utf-8"), read(given))
    path = given.with_name(f"{folder.name}-{name}")
    path.write_text(text, encoding="utf-8")
    write(given.with_name(f"{folder.name}-used.json"), used)
    return path, lines


def fingerprints(folder):
    """Of the claim, and of its plain words, which are in a file of their own."""
    words = folder / "claim.toml"
    return {"fingerprint": check.fingerprint(folder / "Claim.lean"), "words": check.fingerprint(words) if words.exists() else None}


def same_claim(run):
    """The claim, if it's still the one that the run began with."""
    claim, began = claim_in(run) / "Claim.lean", read(run / "run.json").get("fingerprint")
    if began and check.fingerprint(claim) != began:
        raise SystemExit(f"{claim} isn't the claim that this run began with. Nothing here counts.")
    began = read(run / "run.json")
    if "words" in began and began["words"] != fingerprints(claim.parent)["words"]:
        raise SystemExit(f"The plain words in {claim.with_name('claim.toml')} were changed since this run began. Nothing here counts.")
    return claim


def notes(run, given, outline=None):
    """What this agent hears: earlier rounds on this claim, and lessons from other claims."""
    lines = []
    for folder in rounds(run):
        state = read(kept(folder))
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


def claim_of(run, name):
    return run / "claim" if name == ASKED else HOME / "claims" / name


def claim_in(run):
    """The folder with the claim of this run."""
    return claim_of(run, read(run / "run.json")["claim"])


def confirmed(text, found):
    """For whole numbers, Lean only has to calculate the search's example. So this needs no agent."""
    try:
        claim, q, results, _ = translate.translate(text)
    except (TypeError, ValueError) as problem:
        return f"Lean didn't check this: {problem}"
    with tempfile.TemporaryDirectory() as folder:
        files = Path(folder) / "Claim.lean", Path(folder) / "Proof.lean"
        files[0].write_text(claim, encoding="utf-8")
        files[1].write_text("import Claim\n\n" + translate.refuted(q, results, found["example"]), encoding="utf-8")
        with check.quiet():
            verdict = check.check_answer(*files)
    if verdict["verdict"] == "broken":
        return "Lean calculated this example too, and agrees: the two versions are not always the same."
    return f"Lean couldn't confirm this example, so look at it yourself. {verdict['problem']}"


def ask(args):
    """No person is needed here: the claim is translated from the question, and the translation is tested."""
    run, text = WORK / args.name, Path(args.question).read_text(encoding="utf-8")
    if run.exists():
        raise SystemExit(f"{args.name} exists already. Choose another name.")
    with check.quiet():
        found = search.ask(text)
    print(search.in_words(found))
    if found["verdict"] == "broken" and isinstance(search.load(text).bits, str):
        print(f"\n{confirmed(text, found)}")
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
    whole = isinstance(search.load(text).bits, str)
    left_out = "The real code." if whole else "Rounding, numbers that get too large or too small on the way, and the real code."
    missed = [f"The test of the translation never got there: {x}." for x in made["missed"]]
    about = {
        "says": made["says"],
        "numbers": made["numbers"],
        "assumes": ["The two Python functions are what the real program does, before and after."],
        "not_covered": " ".join([left_out, *missed]),
        "from": f"translated from the question, and the same as its Python on {made['tested']} inputs",
    }
    lines = [f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in about.items()]
    (run / "claim/claim.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    args.claim = ASKED
    print()
    start(args)
    write(run / "run.json", read(run / "run.json") | {"within": args.within})


def unsettled(state):
    """Why a round that isn't settled isn't. A note that says "proved" here was changed by someone, or its proof didn't hold."""
    last = state["tries"][-1] if state["tries"] else {"problem": "no try was made"}
    problem = last.get("problem") or "a try was noted as settled, but the round wasn't. Its proof didn't hold when it was checked again, or the notes were changed"
    return {"verdict": "not settled", "problem": problem, "axioms": []}


def answer(args):
    """The whole answer to a question: with rounding from the search, and without it from Lean."""
    run = WORK / args.name
    folder = rounds(run)[-1]
    found, last, claim = read(run / "search.json"), read(kept(folder)), same_claim(run)
    made = check.about(claim).get("numbers", "")
    verdict = again(folder, last) or unsettled(last)
    print(check.in_words(claim, verdict))
    print(f"\nThe claim's fingerprint: {check.fingerprint(claim)[:16]}")
    if verdict["verdict"] == "broken" and not read(run / "run.json").get("within") and "int" not in made and "whole" not in made:
        print("\nThe example may use numbers that no chip has, such as 1/3. So run it on the chip before you give up the idea.")
        print("\nThe two may still be close. To ask if they stay within the question's `error`, use `ask` with --within.")
    print(f"\n{'The search, without a proof' if 'whole' in made or 'int' in made else 'With rounding, we only searched'}:\n{search.in_words(found)}")


def start(args):
    run = WORK / args.name
    run.mkdir(parents=True, exist_ok=True)
    settings = run / "run.json"
    if not settings.exists():
        write(settings, {"claim": args.claim, "tries": args.tries, "lessons": args.lessons, "outline": args.outline, "facts": args.facts and str(Path(args.facts).resolve()),
                         **fingerprints(claim_of(run, args.claim))})
    settings = read(settings)
    if settings["claim"] != args.claim:
        raise SystemExit(f"{args.name} is about {settings['claim']}. Choose another name.")
    for folder in rounds(run):
        state = read(kept(folder))
        if not state["closed"]:
            raise SystemExit(f"{folder} isn't closed yet.")
        if state["verdict"] != "not settled":
            raise SystemExit(f"Settled: {state['verdict']}. See {folder / 'Proof.lean'}")
    claim = same_claim(run).parent
    known = notes(run, settings["lessons"], settings.get("outline"))
    compiled = compile_claim(claim / "Claim.lean")
    folder = run / f"round{len(rounds(run)) + 1}"
    (folder / "Model").mkdir(parents=True)
    shutil.copy(claim / "Claim.lean", folder)
    for name in check.models((folder / "Claim.lean").read_text(encoding="utf-8")):
        shutil.copy(HOME / (name.replace(".", "/") + ".lean"), folder / "Model")
    shutil.move(compiled, folder / ".lean")  # what `look` uses, so changing Claim.lean changes nothing
    (folder / "Proof.lean").write_text(START, encoding="utf-8")
    (folder / "Look.lean").write_text(START, encoding="utf-8")
    (folder / "notes.md").write_text(known or "Nothing yet. You are the first.\n", encoding="utf-8")
    if settings.get("facts"):
        (run / "kept").mkdir(exist_ok=True)
        known_facts = library.read(settings["facts"])
        write(run / "kept" / f"{folder.name}-facts.json", known_facts)
        (folder / "facts.md").write_text(library.listed(known_facts), encoding="utf-8")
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
    if settings.get("facts"):
        prompt += (HOME / "loop/facts.md").read_text(encoding="utf-8")
    (folder / "prompt.md").write_text(prompt, encoding="utf-8")
    state = {"verdict": "not settled", "tries": [], "looks": 0, "began": time.time(), "closed": False}
    kept(folder).parent.mkdir(exist_ok=True)
    write(kept(folder), state)
    print(f"The claim's fingerprint is {check.fingerprint(claim / 'Claim.lean')[:16]}. `answer` prints it again, so you can compare.\n")
    print(f"Start one new agent with exactly this prompt:\n\nRead {(folder / 'prompt.md').as_posix()} and do what it says.")


def open_state(folder):
    state = read(kept(folder))
    if state["closed"]:
        raise SystemExit("This round is over.")
    return state


def shorter(text):
    return text if len(text) <= MOST else text[:MOST] + "\n... (the rest is cut off)"


def look(args):
    folder = Path(args.folder).resolve()
    state = open_state(folder)
    state["looks"] += 1
    write(kept(folder), state)
    text = (folder / "Look.lean").read_text(encoding="utf-8")
    if problem := check.refused(text, finished=False):
        raise SystemExit(problem)
    with check.alone():
        lean, path = check.lean_home()
        env = {"LEAN_PATH": path + os.pathsep + str(folder / ".lean")}
        file, lines = whole_proof(folder, "Look.lean")
        began = time.time()
        _, said = check.run(str(lean / "lean"), str(file) if lines else "Look.lean", folder=folder, seconds=300, **env)
        said = library.moved(said, lines).replace(str(file), "Look.lean")
    print(shorter(said.strip()) or "Lean has nothing to complain about.")
    print(f"({time.time() - began:.0f} seconds)")


def attempt(args):
    folder = Path(args.folder).resolve()
    state, run = open_state(folder), read(folder.parent / "run.json")
    if state["verdict"] != "not settled":
        raise SystemExit(f"Already settled: {state['verdict']}. Write lessons.json and run finish.")
    if len(state["tries"]) >= run["tries"]:
        raise SystemExit("No tries left. Write lessons.json and run finish.")
    claim = same_claim(folder.parent)  # the original, not the agent's copy
    file, lines = whole_proof(folder)
    result = check.check_answer(claim, file)
    if result["problem"]:
        result["problem"] = library.moved(result["problem"], lines)
        result["problem"] = shorter(result["problem"])
    state["tries"].append(result | {"after": round(time.time() - state["began"])})
    state["verdict"] = result["verdict"]
    shutil.copy(folder / "Proof.lean", folder / f"try{len(state['tries'])}.lean")
    write(kept(folder), state)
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


def in_folder(said, fine, home):
    """Does every command name one of these places, or run in one after `cd`? Returns where the shell is now, and if not."""
    try:
        text = json.loads(said).get("command", "")
    except (ValueError, AttributeError):
        text = said
    text = re.sub(r"<<-?\s*(['\"]?)(\w+)\1(.*?)\n.*?\n\s*\2\b", r" \3", text.replace("\\", "/"), flags=re.DOTALL)  # what goes into a file isn't a command
    text, lost = re.sub(r"(?<![\w/:])/([a-zA-Z])/", lambda m: f"{m[1].upper()}:/", text), False
    named = lambda part: any(place.lower() in part.lower() for place in fine if place != "/dev/null")
    for part in re.split(r"&&|\|\||;|\n", text):
        words = part.split("|")[0].split()
        if not words or words[0] in ("echo", "sleep", "true", "date", "#") or re.fullmatch(r"\w+=\S*", part.strip()):
            continue
        if words[0] in ("cd", "Set-Location", "pushd"):
            home = named(part) or home and not re.search(r"\.\.|claims|ComputeProofs", part)
        lost = lost or not home and not named(part)
    return home, lost


def outside(used, folder):
    """Tool calls that go online, or name a place that isn't the agent's folder or Mathlib. Agents start in
    this repo, which has finished answers in claims/, so a search without a folder counts too."""
    fine = [folder.as_posix(), MATHLIB.as_posix(), (HOME / "loop/loop.py").as_posix(), "/dev/null"]
    found, home = [], False  # home: an earlier command went to one of these places, so names without a folder mean files there
    for name, said in used:
        text = said.replace("\\\\", "/").replace("\\n", " ").replace("\\", "/")
        text = re.sub(r"(?<![\w/:])/([a-zA-Z])/", lambda m: f"{m[1].upper()}:/", text)
        for place in fine:
            text = re.sub(re.escape(place), "", text, flags=re.IGNORECASE)
        here = name in ("Glob", "Grep") and '"path"' not in said or re.search(r"\b(claims|ComputeProofs)/", text)
        if name in ("Bash", "PowerShell"):
            home, lost = in_folder(said, fine, home)
            here = here or lost
        if here or name.startswith(("Web", "mcp__")) or re.search(r"[a-zA-Z]:/|\.\./|~/|/mnt/|\$HOME", text):
            found.append(f"{name}: {said[:200]}")
    return found


def again(folder, state):
    """Check a settled answer once more, from the files alone. Only this verdict counts."""
    if state["verdict"] == "not settled":
        return None  # whatever a note about a try says
    found = check.check_answer(same_claim(folder.parent), whole_proof(folder)[0], fresh=True)
    if found["verdict"] != state["verdict"]:
        print(f"CAREFUL: {kept(folder)} says {state['verdict']}, but the proof in this folder gives {found['verdict']}. {found['problem'] or ''}")
    state["verdict"] = found["verdict"]
    return found


def close(args):
    folder = Path(args.folder).resolve()
    state = open_state(folder)
    again(folder, state)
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
    write(kept(folder), state)
    print(f"{state['verdict']}, {len(state['tries'])} tries, {state['looks']} looks, {state.get('tokens', '')}")


def report(args):
    run = WORK / args.name
    claim = claim_in(run) / "Claim.lean"
    for folder in rounds(run):
        state = read(kept(folder))
        print(f"## {folder.name}: {state['verdict']}, {len(state['tries'])} tries, {state['looks']} looks,"
              f" {state.get('minutes', '?')} minutes, tokens {state.get('tokens', 'not counted')}")  # fmt: skip
        print(check.in_words(claim, again(folder, state) or unsettled(state)))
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
        add.add_argument("--facts", help="a library of proved facts that the agent may use, see loop/facts.py")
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
