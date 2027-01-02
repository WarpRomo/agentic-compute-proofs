"""Is it really proved?

    python tools/check.py                        check everything: results.toml, and the agents' answers in claims/
    python tools/check.py CLAIM PROOF [--json]   check one answer to one claim

A person or tools/translate.py writes the claim, and an agent only writes the answer:

    Claim.lean   import Model            Proof.lean   import Claim
                 /-- in plain words -/                theorem proof : Claim := ...
                 def Claim : Prop := ...              or: theorem broken : ¬ Claim := ...

"Proved" means: Lean accepts the proof, it proves exactly the claim, it has no `sorry`, it adds no
axioms to Lean's usual three, and Lean's separate checker agrees with the finished file. It does not
mean that the claim is the right one, or that somebody's code is correct. A person has to read the
claim, and compare it with the code.

This stops mistakes and shortcuts. It isn't a sandbox: a Lean file can run code while it is checked.
The words we know for that are refused anywhere in the file, also in comments and texts. That list can't be complete.
If one gets through, the proof still has to hold in a clean folder, without any other file that it wrote.
But code that runs can also change Lean or Mathlib on this computer, and we don't notice that.
So run agents' files where they can do no harm. Someone who can change this program can make it say anything.
"""

import argparse
import contextlib
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent


def local_settings():
    """local.env can say where Lean is, as NAME=value lines, so agents don't need any setup. PATH is
    added in front of the usual one."""
    file = HOME / "local.env"
    for line in file.read_text(encoding="utf-8").splitlines() if file.exists() else []:
        name, found, value = line.partition("=")
        if found and name == "PATH":
            os.environ["PATH"] = value + os.pathsep + os.environ["PATH"]
        elif found:
            os.environ.setdefault(name, value)


local_settings()

# Ways to run code, to add notation that hides something, or to skip Lean's own checking.
# native_decide is one of them: it would add Lean's compiler to what has to be trusted.
RUNS_CODE = r"""\b(run_cmd|run_elab|run_meta|run_tac|by_elab|elab|elab_rules|macro|macro_rules|syntax|
    notation\w*|infix[lr]?|prefix|postfix|unsafe|extern|implemented_by|initialize|builtin_initialize|
    csimp|native_decide|debug\.\w+|IO|d?simproc(_decl)?|meta|Meta|MetaM|CoreM|TacticM|include_str|dbg_trace|polyrith)\b|
    \#eval\b|\+\s*native\b|\bLean\b|\b\w*(Elab|Elaborator|Parser)\w*\b|
    (@|\battribute\s*)\[[^\]]*\b(\w*elab\w*|tactic|init|export|norm_num|positivity|delab\w*|aesop)\b"""
UNFINISHED = r"\b(axiom|sorry|admit)\b|\#\w+"
SOLUTIONS = "ComputeProofs"  # finished proofs. Agents only get them when they are given on purpose


class TurnOver(SystemExit):
    """A job was too long for a short turn."""


TURN = 75  # seconds that a short job may take, if others on this computer are waiting for their turn
turn = {"ends": None}  # when our turn is over, while we have one


@contextlib.contextmanager
def quiet(long=False):
    """Wait until nothing else on this computer is being timed, if PROOFS_WAIT in local.env says how. That's a command that prints
    a line when it's our turn, keeps the turn until its input ends, and gives up after a while. A turn is short: what isn't done
    after TURN seconds is stopped. PROOFS_WAIT_LONG is the same for long jobs, without that limit."""
    command = os.environ.get("PROOFS_WAIT_LONG" if long else "PROOFS_WAIT")
    if not command or turn["ends"]:
        yield
        return
    with subprocess.Popen(shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as waiting:
        if not waiting.stdout.readline().strip():
            raise SystemExit("The computer is busy with a timing. Nothing was run or counted. Run the same command again.")
        turn["ends"] = time.time() + (float("inf") if long else TURN)
        try:
            yield
        finally:
            turn["ends"] = None
            waiting.stdin.close()


@contextlib.contextmanager
def alone(long=False):
    """One Lean at a time: each can need several GB of memory."""
    with quiet(long), only_lean():
        yield


def in_turn(work):
    """Do this in a short turn. If that isn't enough, start again in a long one."""
    try:
        with alone():
            return work()
    except TurnOver:
        with alone(long=True):
            return work()


@contextlib.contextmanager
def only_lean():
    path = Path(tempfile.gettempdir()) / "agentic-compute-proofs.lock"
    with open(path, "a+") as file:
        while True:
            try:
                file.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                time.sleep(0.5)
        yield  # closing the file lets go of the lock


def run(*words, folder=HOME, seconds=900, **more):
    env = {"LEAN_NUM_THREADS": "1"} | os.environ | more
    left = max(1, turn["ends"] - time.time()) if turn["ends"] else float("inf")
    seconds, limited = min(seconds, left), left < seconds
    words = shutil.which(words[0], path=env["PATH"]) or words[0], *words[1:]
    gently = {"creationflags": 0x4000} if os.name == "nt" else {}  # let everything else go first
    try:
        done = subprocess.run(
            words, cwd=folder, env=env, capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=seconds, **gently,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        if limited:
            raise TurnOver(f"This took longer than a short turn on this computer, {TURN} seconds. Try something smaller.") from None
        return False, f"stopped after {seconds} seconds"
    lines = (done.stdout + done.stderr).splitlines()
    return done.returncode == 0, "\n".join(x for x in lines if "consider adding `module`" not in x)


@functools.cache
def lean_home():
    """(folder with Lean's programs, where Lean finds this project and Mathlib). Builds our definitions first, if they aren't yet."""
    built = HOME / ".lake/build/lib/lean"
    for x in (HOME / "Model.lean", *(HOME / "Model").glob("*.lean")):
        made = built / x.relative_to(HOME).with_suffix(".olean")
        if not made.exists() or made.stat().st_mtime < x.stat().st_mtime:
            worked, said = run("lake", "build", "Model", seconds=3600)
            if not worked:
                raise SystemExit(said)
            break
    ask = "import os; print(os.environ['LEAN_SYSROOT']); print(os.environ['LEAN_PATH'])"
    worked, said = run("lake", "env", sys.executable, "-c", ask)
    if not worked:
        raise SystemExit(said)
    home, path = said.splitlines()[-2:]
    return Path(home) / "bin", path


def inspect(module, *theorems, **env):
    """What tools/Check.lean says about these theorems."""
    lean, path = lean_home()
    env = {"LEAN_PATH": path} | env
    worked, said = run(str(lean / "lean"), "--run", str(HOME / "tools/Check.lean"), module, *theorems, **env)
    found = [json.loads(x) for x in said.splitlines() if x.startswith("{")]
    if not worked and not found and module == "Proof" and "does not exist" in said:
        return [{"imports": [], "problem": f"the finished proof needs a file that isn't there: {said.strip().splitlines()[-1]}", "axioms": [], "extra axioms": []}]
    if not worked or len(found) != len(theorems):
        raise SystemExit(said)
    return found


def wrong(x):
    """What is wrong with a theorem, or None."""
    extra = x["extra axioms"]
    return x["problem"] or (f"it rests on {', '.join(extra)}" if extra else None)


def check_project():
    worked, said = run("lake", "build")
    if not worked or "declaration uses `sorry`" in said:
        raise SystemExit(said)
    results = tomllib.loads((HOME / "results.toml").read_text(encoding="utf-8"))["result"]
    problems = [wrong(x) for x in inspect("ComputeProofs", *(r["theorem"] for r in results))]
    for result, problem in zip(results, problems):
        print(f"{'NOT PROVED' if problem else 'PROVED    '} {result['theorem']} ({result['about']})")
        print(f"           {problem or result['says']}")
    modules = [
        ".".join(p.relative_to(HOME).with_suffix("").parts)
        for name in ("Model", "ComputeProofs")
        for p in sorted((HOME / name).rglob("*.lean"))
    ]
    worked, said = run("lake", "env", "leanchecker", *modules)
    print("Lean's separate checker agrees." if worked else said)
    return worked and not any(problems)


def plain(text):
    """Lean text without comments, which may nest, and without strings."""
    text, out, deep, i = re.sub(r'"(\\.|[^"\\])*"', '""', text), [], 0, 0
    while i < len(text):
        if text.startswith("/-", i):
            deep, i = deep + 1, i + 2
        elif deep and text.startswith("-/", i):
            deep, i = deep - 1, i + 2
        elif not deep and text.startswith("--", i):
            i = text.find("\n", i) if "\n" in text[i:] else len(text)
        else:
            out.append("" if deep else text[i])
            i += 1
    return "".join(out)


def refused(text, finished=True, library=False):
    """Why we don't even give this text to Lean, or None."""
    words = f"{RUNS_CODE}|{UNFINISHED}" if finished else RUNS_CODE  # in all of the text: whoever reads comments differently than Lean can be fooled
    if found := re.search(words, text, re.VERBOSE):
        return f"these files may not use `{found.group()}`, not even in a comment"
    allowed = {"Claim", "Model", "Mathlib"} | ({SOLUTIONS} if library else set())
    for name in re.findall(r"\bimport\s+(?:all\s+)?(\S+)", text):
        if name.split(".")[0] not in allowed:
            return f"these files may not import {name}"
        if name == "Mathlib":
            return "`import Mathlib` takes too much memory. Use `import Model.Tools`, and add single parts"
    return None


def models(text, found=()):
    """The Model files a Lean file needs, and those they need, each after the ones it needs."""
    found = list(found)
    for name in re.findall(r"^import (Model(?:\.\w+)?)\b", text, re.MULTILINE):
        if name not in found:
            inside = (HOME / (name.replace(".", "/") + ".lean")).read_text(encoding="utf-8")
            found = [*models(inside, found), name]
    return found


def fingerprint(*files):
    """Changes if any of these files does."""
    return hashlib.sha256(b"".join(hashlib.sha256(Path(x).read_bytes()).digest() for x in files)).hexdigest()


def trusted_files():
    """What a verdict rests on besides Lean and Mathlib."""
    built = HOME / ".lake/build/lib/lean"
    return [Path(__file__), HOME / "tools/Check.lean", HOME / "Model.lean", *sorted((HOME / "Model").glob("*.lean")), *sorted(built.glob("Model/*.olean"))]


def compile_files(folder, names, seconds, lean, path):
    """Lean's complaint about the first file it doesn't accept, or None, and what else it said."""
    env, said = {"LEAN_PATH": str(folder) + os.pathsep + path}, ""
    for name in names:
        file = name.replace(".", "/")
        words = str(lean / "lean"), f"{file}.lean", "-o", f"{file}.olean"
        worked, said = run(*words, folder=folder, seconds=seconds, **env)
        if not worked:
            return f"Lean doesn't accept {name}.lean:\n{said.strip()}", ""
    return None, said


def check_answer(claim, answer, seconds=300, library=False, fresh=False):
    """{"verdict": "proved", "broken" or "not settled", "problem": ..., "axioms": [...]}
    With `fresh`, the definitions are compiled again from their text, so that a changed compiled file can't matter."""

    def no(problem):
        return {"verdict": "not settled", "problem": problem, "axioms": []}

    text = Path(answer).read_text(encoding="utf-8")
    if problem := refused(text, library=library):
        return no(problem)
    says_no = re.search(r"\btheorem\s+broken\b", plain(text))
    theorem = "broken=not:Claim" if says_no else "proof=Claim"

    def work():
        with tempfile.TemporaryDirectory() as folder:
            folder, (lean, path) = Path(folder), lean_home()
            shutil.copy(claim, folder / "Claim.lean")
            (folder / "Proof.lean").write_text(text, encoding="utf-8")  # the text we looked through
            trusted = trusted_files()
            as_it_was = fingerprint(*trusted)
            needed = models(Path(claim).read_text(encoding="utf-8") + "\n" + text) if fresh else []
            for name in needed:
                copy = folder / (name.replace(".", "/") + ".lean")
                copy.parent.mkdir(exist_ok=True)
                shutil.copy(HOME / copy.relative_to(folder), copy)
            problem, _ = compile_files(folder, [*needed, "Claim"], seconds, lean, path)
            if problem:
                raise SystemExit(f"The claim itself is wrong, which isn't the answer's fault. {problem}")
            compiled = [folder / (name.replace(".", "/") + ".olean") for name in (*needed, "Claim")]
            before = fingerprint(*compiled)
            files = {x for x in folder.rglob("*") if x.is_file()}
            kept = {x.relative_to(folder): x.read_bytes() for x in compiled}
            problem, _ = compile_files(folder, ["Proof"], seconds, lean, path)
            if problem:
                return no(problem)
            if fingerprint(*compiled) != before:
                return no("the claim changed while the proof was checked")
            made = {x for x in folder.rglob("*") if x.is_file()} - files - {folder / "Proof.olean"}
            if made:
                return no(f"the proof wrote files of its own, such as {min(made).name}")
            # From here on, in a folder with nothing but the claim, its definitions, and the finished proof
            clean = folder / "clean"
            for name, content in (kept | {Path("Proof.olean"): (folder / "Proof.olean").read_bytes()}).items():
                (clean / name).parent.mkdir(parents=True, exist_ok=True)
                (clean / name).write_bytes(content)
            env = {"LEAN_PATH": str(clean) + os.pathsep + path}
            (found,) = inspect("Proof", theorem, **env)
            if other := set(found["imports"]) - {"Init", *re.findall(r"^import (\S+)", text, re.MULTILINE)}:
                return no(f"the finished proof imports {min(other)}, and its text doesn't say so")
            if problem := wrong(found):
                return no(problem)
            worked, said = run(str(lean / "leanchecker"), "Claim", "Proof", folder=clean, **env)
            if not worked:
                return no(f"Lean's separate checker disagrees:\n{said.strip()}")
            if trusted_files() != trusted or fingerprint(*trusted) != as_it_was:
                raise SystemExit("The checker or the definitions changed while the proof was checked. Nothing it says counts.")
        return {"verdict": "broken" if says_no else "proved", "problem": None, "axioms": found["axioms"]}

    return in_turn(work)


def about(claim):
    """What a claim means, for a reader who doesn't know Lean."""
    claim = Path(claim)
    text = claim.read_text(encoding="utf-8")
    comment = re.search(r"/--(.*?)-/\s*def Claim\b", text, re.DOTALL)
    found = {"says": " ".join(comment.group(1).split()) if comment else None}
    if (notes := claim.with_name("claim.toml")).exists():
        found |= tomllib.loads(notes.read_text(encoding="utf-8"))
    start = text.find("/-- The old version. -/")  # a translated question shows its two functions too
    return found | {"lean": text[start if start >= 0 else text.index("def Claim") :].strip()}


def check_answers():
    """Every agent's answer in claims/, and that the table in claims/README.md says the same. README.md shows a few of them."""
    row = re.compile(r"^\|.*\[\*\*(\w+)\*\*\]\((?:claims/)?(\w+)/Proof\.lean\)", re.MULTILINE)
    table, few = ({name: verdict for verdict, name in row.findall((HOME / x).read_text(encoding="utf-8"))}
                  for x in ("claims/README.md", "README.md"))  # fmt: skip
    answers = {p.parent.name: p for p in sorted((HOME / "claims").glob("*/Proof.lean"))}
    good = True
    for name, path in answers.items():
        found = check_answer(path.with_name("Claim.lean"), path)
        print(f"{found['verdict'].upper():<10} claims/{name} (an agent's answer)")
        print(f"           {found['problem'] or about(path.with_name('Claim.lean'))['says']}")
        if table.get(name, "").lower() != found["verdict"]:
            print(f"           claims/README.md says something else: {table.get(name, 'nothing')}")
            good = False
    for path in sorted((HOME / "claims").glob("*/Claim.lean")):
        if path.parent.name not in answers:
            print(f"NOT PROVED claims/{path.parent.name} (no answer yet)")
    for name in table.keys() - answers.keys():
        print(f"claims/README.md links to an answer for {name}, but there is none")
        good = False
    for name in few:
        if few[name] != table.get(name):
            print(f"README.md and claims/README.md disagree about {name}")
            good = False
    return good


def in_words(claim, answer):
    """The report people read."""
    found = about(claim)
    first = {
        "proved": "PROVED. This is true, for every input that meets the assumptions:",
        "broken": "BROKEN. This is not true in general, and there is a proof of that:",
        "not settled": "NOT SETTLED:",
    }
    lines = [first[answer["verdict"]], f"  {found['says']}", ""]
    if answer["problem"]:
        return "\n".join([*lines, f"What went wrong: {answer['problem']}"])
    lines += [f"Numbers:      {found.get('numbers', 'not said')}"]
    lines += [f"Assumed:      {x}" for x in found.get("assumes", [])]
    lines += [f"Not covered:  {found.get('not_covered', 'not said')}"]
    lines += [f"Axioms:       {', '.join(answer['axioms'])} (Lean's usual ones)", "", found["lean"]]
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("files", nargs="*", help="the claim and the answer")
    parser.add_argument("--json", action="store_true", help="print everything as JSON")
    parser.add_argument("--seconds", type=int, default=300, help="the longest a proof may take")
    options = parser.parse_args()
    if not options.files:
        with alone():
            good = check_project()
        good = check_answers() and good
        print("Everything holds." if good else "Something doesn't hold. See above.")
        raise SystemExit(0 if good else 1)
    if len(options.files) != 2:
        parser.error("give a claim and an answer")
    claim, answer = options.files
    result = check_answer(claim, answer, options.seconds, fresh=True)
    if options.json:
        print(json.dumps(result | about(claim), ensure_ascii=False, indent=1))
    else:
        print(in_words(claim, result))
    raise SystemExit(1 if result["verdict"] == "not settled" else 0)


if __name__ == "__main__":
    main()
