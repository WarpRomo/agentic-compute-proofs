"""A library of small facts that agents proved on the way, so that the next proof doesn't start from nothing.

    python loop/facts.py add LIBRARY ROUND     take the facts that the agent in this round's folder handed in
    python loop/facts.py clean LIBRARY RUN...  drop facts that none of these runs used, and ones that follow from others
    python loop/facts.py show LIBRARY

A library is one JSON file. `python loop/loop.py start CLAIM --name RUN --facts LIBRARY` gives it to an agent, as a list with one line in words for each fact.
The agent just uses a fact by its name. Before Lean sees the proof, the facts that it uses are pasted in front of it, with their own proofs. So each finished
proof stands on its own, and nobody has to trust the library.

A handed-in fact is only kept if it compiles without the claim, holds no gaps, and Lean can't prove it by itself in one step, also not with the facts that are there already.
"""

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HOME / "tools"))
import check  # noqa: E402

START = "import Model.Tools\nimport Model.Asked\n"
OPEN = "namespace Facts\nopen ComputeProofs Asked\n"
MOST = 3  # facts from one round
ALONE = "first | rfl | trivial | (simp; done) | omega | (norm_num; done) | (ring; done) | (grind) | (exact?)"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else {}


def write(path, facts):
    Path(path).write_text(json.dumps(facts, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def needed(text, facts):
    """The names of the facts that this text uses, and those that they use, each after the ones it needs."""
    found = []

    def take(text):
        for name in facts:
            if name not in found and re.search(rf"(?<![\w.'])(?:Facts\.)?{re.escape(name)}(?![\w'])", text):
                if name not in busy:
                    busy.add(name)
                    take(facts[name]["proof"] + " " + facts[name]["statement"])
                    found.append(name)

    busy = set()
    take(text)
    return found


def lean(name, fact, proof=None):
    return f"/-- {fact['words']} -/\ntheorem {name} {fact['statement']} := {proof or fact['proof']}\n"


def pasted(names, facts):
    return OPEN + "".join(lean(n, facts[n]) for n in names) + "end Facts\n" if names else ""


def together(text, facts):
    """(the proof with the facts it uses in front, how many lines they are, their names)"""
    names = needed(check.plain(text), facts)
    if not names:
        return text, 0, []
    lines = text.splitlines(keepends=True)
    last = max((i for i, x in enumerate(lines) if x.startswith("import ")), default=-1) + 1
    more = "".join(x + "\n" for x in START.splitlines() if x + "\n" not in lines[:last]) + pasted(names, facts) + "open Facts\n"
    return "".join(lines[:last]) + more + "".join(lines[last:]), more.count("\n"), names


def moved(said, lines):
    """Lean's messages with the line numbers that the agent sees."""
    return re.sub(r"(\.lean:)(\d+)(:)", lambda m: f"{m[1]}{max(1, int(m[2]) - lines)}{m[3]}", said or "") if lines else said


def listed(facts):
    """What the agent reads."""
    if not facts:
        return "No facts yet. You start from nothing.\n"
    return "Use these by their name, for example `rw [Facts.name]`. You don't import anything for them.\n\n" + "".join(f"- {x['words']}\n  `{n} {x['statement']}`\n" for n, x in facts.items())


def compiled(text, seconds=240):
    """Lean's complaint, or None."""
    with tempfile.TemporaryDirectory() as folder, check.alone(long=True):
        (Path(folder) / "Fact.lean").write_text(text, encoding="utf-8")
        exe, path = check.lean_home()
        worked, said = check.run(str(exe / "lean"), "Fact.lean", folder=folder, seconds=seconds, LEAN_PATH=path)
    return None if worked and "declaration uses" not in said else said.strip()[:1500]


def problem_with(name, fact, facts):
    """Why this fact isn't kept, or None."""
    if set(fact) != {"words", "statement", "proof"} or not all(isinstance(x, str) for x in fact.values()):
        return "it needs words, statement and proof"
    if not re.fullmatch(r"[a-z]\w*", name) or name in facts:
        return "it needs a new name of its own, with small letters, digits and _"
    text = fact["statement"] + "\n" + fact["proof"]
    if ":=" in fact["statement"] or re.search(r"\b(theorem|lemma|def|instance|import|open|namespace|section|end|set_option)\b", text) or "\n\n" in text:
        return "a statement and its proof, and nothing else"
    if "-/" in fact["words"] or re.search(r"\b(Claim|before|after|applies)\b", text):
        return "it may not be about the claim"
    used = needed(text, facts)
    front = START + pasted(used, facts) + OPEN
    if refused := check.refused(front + lean(name, fact)):
        return refused
    if said := compiled(front + lean(name, fact) + "end Facts\n"):
        return f"Lean doesn't accept it: {said}"
    if compiled(START + pasted(list(facts), facts) + OPEN + lean(name, fact, f"by {ALONE}") + "end Facts\n") is None:
        return "Lean proves it in one step, so nobody needs it"
    return None


def add(args):
    facts, folder = read(args.library), Path(args.round)
    given = read(folder / "facts.json")
    for name, fact in list(given.items())[:MOST]:
        problem = problem_with(name, fact, facts)
        print(f"{'left out' if problem else 'kept'}: {name}{': ' + problem if problem else ''}")
        if problem is None:
            facts[name] = fact
            write(args.library, facts)
    for name in list(given)[MOST:]:
        print(f"left out: {name}: only {MOST} facts from each round")


def clean(args):
    facts = read(args.library)
    used = {n for run in args.runs for p in Path(run).glob("kept/*-used.json") for n in read(p)}
    for name in list(facts):
        others = {k: v for k, v in facts.items() if k != name}
        needs = any(name in needed(x["proof"] + " " + x["statement"], facts) for x in others.values())
        why = "no proof used it" if name not in used and not needs else None
        if why is None and not needs and compiled(START + pasted(list(others), others) + OPEN + lean(name, facts[name], f"by {ALONE}") + "end Facts\n") is None:
            why = "it follows from the others in one step"
        if why:
            print(f"dropped: {name}: {why}")
            facts = others
            write(args.library, facts)
    print(f"{len(facts)} facts left")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for name, do in (("add", add), ("clean", clean), ("show", lambda a: print(listed(read(a.library))))):
        one = commands.add_parser(name)
        one.add_argument("library")
        one.set_defaults(do=do)
        if name == "add":
            one.add_argument("round")
        if name == "clean":
            one.add_argument("runs", nargs="+")
    args = parser.parse_args()
    args.do(args)


if __name__ == "__main__":
    main()
