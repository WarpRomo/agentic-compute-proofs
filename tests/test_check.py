"""The checker has to say yes to a real proof and no to every trick in tests/bad."""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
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


if __name__ == "__main__":
    test_all()
    print("The checker accepts the real proof and refuses every trick.")
