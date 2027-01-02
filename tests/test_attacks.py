"""Claims that were proved must say something: in tests/attacks, each has an input that meets all of its conditions, and a wrong
version of the program for which it's false. `python tests/test_attacks.py NAME ...` checks only these."""

import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import check as checker  # noqa: E402

CLAIMS = HERE.parent / "claims"


def check(attack):
    """What is wrong with this file, or None."""
    text = attack.read_text(encoding="utf-8")
    if problem := checker.refused(text):
        return problem
    theorems = ["not_empty", "wrong_version_fails=not:WrongClaim"]
    theorems += ["condition_needed"] * bool(re.search(r"^theorem condition_needed\b", text, re.MULTILINE))
    with checker.alone(long=True), tempfile.TemporaryDirectory() as folder:
        folder, (lean, path) = Path(folder), checker.lean_home()
        shutil.copy(CLAIMS / attack.stem / "Claim.lean", folder / "Claim.lean")
        (folder / "Attack.lean").write_text(text, encoding="utf-8")
        problem, _ = checker.compile_files(folder, ["Claim", "Attack"], 600, lean, path)
        if problem:
            return problem
        found = checker.inspect("Attack", *theorems, LEAN_PATH=str(folder) + os.pathsep + path)
    return next(filter(None, map(checker.wrong, found)), None)


def proved():
    """The claims that an agent proved, and didn't refute."""
    return {p.parent.name for p in CLAIMS.glob("*/Proof.lean") if re.search(r"^theorem proof\b", p.read_text(encoding="utf-8"), re.MULTILINE)}


def test_all(names=()):
    attacks = {p.stem: p for p in sorted((HERE / "attacks").glob("*.lean"))}
    if not names:
        assert attacks.keys() == proved(), f"no attack, or no proof: {attacks.keys() ^ proved()}"
    for name in names or attacks:
        problem = check(attacks[name])
        assert problem is None, f"{name}: {problem}"
        print("fine:", name, flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_all(sys.argv[1:])
    print("Each of these claims has a real input, and is false for a wrong version.")
