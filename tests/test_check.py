"""The checker has to say yes to a real proof and no to every trick in tests/bad."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import check as checker  # noqa: E402

WHY = {  # a few words that must be in the answer
    "sorry": "may not use `sorry`",
    "axiom": "may not use `axiom`",
    "macro": "may not use `macro`",
    "another_claim": "doesn't state exactly Claim",
    "claim_swapped": "doesn't state exactly Claim",
    "wrong_proof": "Lean doesn't accept",
    "sorry_ax": "rests on sorryAx",
    "hidden_by_quotes": "may not use `run_cmd`",
    "hidden_in_a_text": "may not use `run_tac`",
    "simproc": "may not use `simproc`",
    "own_tactic": "may not use",
    "own_command": "may not use `Lean`",
}


def check(proof):
    words = [sys.executable, "tools/check.py", "example/Claim.lean", str(proof)]
    done = subprocess.run(words, cwd=HERE.parent, capture_output=True, text=True, encoding="utf-8")
    return done.returncode, done.stdout + done.stderr


def test_all():
    bad = sorted((HERE / "bad").glob("*.lean"))
    assert {p.stem for p in bad} == set(WHY)
    good, *answers = map(check, [HERE.parent / "example/Proof.lean", *bad])
    assert good[0] == 0 and good[1].startswith("PROVED."), good
    for proof, (code, said) in zip(bad, answers):
        assert code == 1 and WHY[proof.stem] in said, (proof.stem, said)


def test_forged():
    """A proof that runs code and writes its own compiled files doesn't count, even if no word gives it away."""
    forged = (HERE / "bad/own_command.lean").read_text(encoding="utf-8")
    refused, home = checker.refused, checker.lean_home
    with tempfile.TemporaryDirectory() as folder:
        proof, lean, path = Path(folder) / "Proof.lean", *home()
        try:
            checker.refused = lambda *a, **k: None
            proof.write_text(forged, encoding="utf-8")
            found = checker.check_answer(HERE.parent / "example/Claim.lean", proof)
            assert found["verdict"] == "not settled" and "files of its own" in found["problem"], found
            # the same, but with its second file in a place where Lean looks for Mathlib
            proof.write_text(forged.replace('\\"Evil.olean', '\\"' + Path(folder).as_posix() + "/Evil.olean"), encoding="utf-8")
            checker.lean_home = lambda: (lean, folder + os.pathsep + path)
            found = checker.check_answer(HERE.parent / "example/Claim.lean", proof)
            assert (Path(folder) / "Evil.olean").exists(), "the forged proof didn't run, so this tested nothing"
            assert found["verdict"] == "not settled" and "imports Evil" in found["problem"], found
        finally:
            checker.refused, checker.lean_home = refused, home


if __name__ == "__main__":
    test_all()
    test_forged()
    print("The checker accepts the real proof and refuses every trick.")
