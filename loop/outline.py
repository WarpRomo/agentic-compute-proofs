"""Writes the outline of a proof from the definitions, without any AI. An experiment.

    python loop/outline.py CLAIM [--parts OTHER_CLAIM ...] > outline.md

An idea from Trivet (arXiv 2609.19583): code writes what every such proof needs, and the agent fills
the gaps. For every type that is defined case by case we write

- for each function that turns such a thing into another one of its kind (`spread`), a guess that it
  leaves each measurement (`value`, `fine`, ...) as it is, with one case per kind,
- for each other claim it builds on, an induction with one case per kind.

Lean then closes the easy cases, and we say which are left. The guesses can be false.
"""

import argparse
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import loop  # noqa: E402
from loop import HOME, check  # noqa: E402


def read_types(text):
    """{type: {case: [field, ...]}}"""
    found = {}
    for name, body in re.findall(r"^inductive (\w+)[^\n]*\n((?:  .*\n)+)", text, re.MULTILINE):
        cases = {}
        for case, fields in re.findall(r"^  \| (\w+)(.*)$", body, re.MULTILINE):
            cases[case] = [n for names in re.findall(r"\(([\w ]+):", fields) for n in names.split()]
        found[name] = cases
    return found


def read_functions(text, types):
    """(name, arguments, what it takes, what it gives) of functions defined case by case."""
    heads = re.findall(r"^def ((?:\w+\.)?\w+)((?: \([^)]*\))*) : (\w+) → ([^\n]*?)(?: :=)?\n  \|", text, re.MULTILINE)
    return [(n, re.findall(r"\(([^:)]+) :", a), t, g.strip()) for n, a, t, g in heads if t in types]


def cases(fields, close):
    return [f"  | {' '.join([case, *names])} => {close}" for case, names in fields.items()]


def guesses(types, functions, texts):
    """`change` leaves `measure` as it is."""
    out = []
    for change, more, kind, gives in functions:
        if gives != kind or more:  # with other inputs it's usually meant to change something
            continue
        for measure, args, other, _ in functions:
            if other != kind or measure == change or gives == _:
                continue
            binders = " ".join(
                f"({a} : {t})" for f in (change, measure)
                for a, t in re.findall(r"\(([^:)]+) : ([^)]*)\)", re.search(rf"^def {re.escape(f)}(.*?) : {kind} →", texts, re.MULTILINE)[1])
            )  # fmt: skip
            name = f"{change.split('.')[-1]}_keeps_{measure.split('.')[-1]}"
            use = lambda f, a, x: f"{f} {' '.join(a)} {x}".replace("  ", " ")  # noqa: E731
            head = f"theorem {name} {binders} (x : {kind}) :\n    {use(measure, args, f'({use(change, more, chr(120))})')} = {use(measure, args, 'x')} := by\n  induction x with"
            out.append((name, head, types[kind], f"first | rfl | (simp_all [{change}, {measure}]; done) | sorry"))
    return out


def parts(claims, types, functions):
    """An induction for each claim that this one builds on, over the last such thing that it names."""
    out = []
    for claim in claims:
        text = (HOME / "claims" / claim / "Claim.lean").read_text(encoding="utf-8")
        body = text[text.index("def Claim") :].split(":=", 1)[1].strip()
        names = [(n, t) for t in types for n in re.findall(rf"\((\w+) : {t}\)", body)]
        if not names:
            continue
        name, kind = names[-1]
        binders = [n for group in re.findall(r"\(([\w ]+) :", body.split(",")[0]) for n in group.split()]
        known = ", ".join(sorted({f for f, _, t, _ in functions if t == kind}))
        head = f"theorem {claim} :\n    {body} := by\n  intro {' '.join(binders)}\n  induction {name} generalizing {' '.join(b for b in binders if b in ('want',))} with"
        out.append((claim, head.replace(" generalizing  with", " with"), types[kind], f"first | (simp_all [{known}]; done) | sorry"))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("claim")
    parser.add_argument("--parts", nargs="*", default=[])
    options = parser.parse_args()
    claim = (HOME / "claims" / options.claim / "Claim.lean").read_text(encoding="utf-8")
    needed = loop.check.models(claim)
    texts = "\n".join((HOME / (m.replace(".", "/") + ".lean")).read_text(encoding="utf-8") for m in needed)
    types = read_types(texts)
    functions = read_functions(texts, types)
    lemmas = guesses(types, functions, texts) + parts(options.parts, types, functions)
    top = re.search(r"^open .*", claim, re.MULTILINE)
    lines, at = ["import Claim", "import Model.Tools", "", top[0] if top else "", ""], {}
    for name, head, fields, close in lemmas:
        lines += head.split("\n")
        for line in cases(fields, close):
            lines.append(line)
            at[len(lines)] = name, line.split()[1]
        lines.append("")
    with tempfile.TemporaryDirectory() as folder, check.alone():
        folder, (lean, path) = Path(folder), check.lean_home()
        (folder / "Claim.lean").write_text(claim, encoding="utf-8")
        (folder / "Outline.lean").write_text("\n".join(lines), encoding="utf-8")
        problem, _ = check.compile_files(folder, ["Claim"], 300, lean, path)
        if problem:
            raise SystemExit(problem)
        env = {"LEAN_PATH": path + ";" + str(folder) if ";" in path or sys.platform == "win32" else path + ":" + str(folder)}
        # `done` fails with the open goal, where `sorry` would hide it
        text = "\n".join(lines).replace("| sorry", "| done")
        (folder / "Outline.lean").write_text(text, encoding="utf-8")
        _, said = check.run(str(lean / "lean"), "Outline.lean", folder=folder, seconds=300, **env)
    left = {}
    for line, goal in re.findall(r"Outline\.lean:(\d+):\d+: error[^:]*: (.*?)(?=\nOutline\.lean:|\Z)", said, re.DOTALL):
        if int(line) not in at or "unsolved goals" not in goal:
            raise SystemExit(f"The outline itself is wrong in line {line}: {goal[:500]}")
        left[at[int(line)]] = goal.split("unsolved goals", 1)[1].strip()
    done = [w for w in at.values() if w not in left]
    for number, _ in at.items():
        if at[number] not in left:
            lines[number - 1] = lines[number - 1].replace(" | sorry", "")
    print("Code wrote this outline from the definitions. Lean has checked every case without a `sorry`. The rest is open, and")
    print("a guess with an open case may be false. Use what helps, and change anything.\n\n```lean")
    print("\n".join(lines).strip() + "\n```\n")
    print(f"{len(done)} of {len(at)} cases are closed. What is left to show in the others:\n")
    for (name, case), goal in left.items():
        print(f"{name}, {case}:\n```\n{goal[:900]}\n```")


if __name__ == "__main__":
    main()
