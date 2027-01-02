"""`loop.py close` has to report every command that may read finished answers, and no ordinary one."""

import json
import sys
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(HOME / "loop"), str(HOME / "tools")]
import loop  # noqa: E402

OWN = Path("D:/w/demo/round1")
REPORTED = [
    "grep -rn broken . --include=Proof.lean",
    "cat */any_reference/Proof.lean",
    "cd claims && cat any_reference/Proof.lean",
    "cd D:/w/demo/round1 && cd ../../.. && ls",
    "ls D:/w/demo/round1; cat README.md",
    "cat D:/w/demo/round1/Claim.lean ../claims/any_reference/Proof.lean",
]
ORDINARY = [
    f"python {HOME.as_posix()}/loop/loop.py try D:/w/demo/round1",
    "cd D:/w/demo/round1 && cat Claim.lean | head -5 && ls",
    "cat > D:/w/demo/round1/Proof.lean <<'EOF'\nimport Claim\n-- claims of this kind; see below\ntheorem proof : Claim := by\n  simp\nEOF",
    f'grep -rn "sum_le_sum" {loop.MATHLIB.as_posix()}/Algebra | head',
]


def test_outside():
    for command in REPORTED + ORDINARY:
        found = loop.outside([("Bash", json.dumps({"command": command}))], OWN)
        assert bool(found) == (command in REPORTED), (command, found)
    after = [("Bash", json.dumps({"command": c})) for c in ("cd D:/w/demo/round1", "cat Proof.lean")]
    assert not loop.outside(after, OWN)


if __name__ == "__main__":
    test_outside()
    print("Every command that may look outside the agent's folder is reported.")
