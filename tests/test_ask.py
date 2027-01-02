"""From a question to a checked answer without a person: the search, the claim, and a proof that belongs to this claim."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

HOME = Path(__file__).resolve().parent.parent
QUESTION = "bits = 64\ninputs = {{'x': ('n',), 'a': ()}}\ndef before(x, a): return max(x) * 1 + a\ndef after(x, a): return {}\n"
SAME = """import Claim
open ComputeProofs Asked
theorem proof : Claim := by
  intro n x a _ _ _
  show Ieee.Same (before n x a) (before n x a)
  generalize before n x a = y
  cases y <;> simp [Ieee.Same, Ieee.finite]
"""


def test_ask():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)

        def loop(*words):
            done = subprocess.run([sys.executable, HOME / "loop/loop.py", *map(str, words)], capture_output=True, text=True,
                                  encoding="utf-8", env=os.environ | {"PROOFS_WORK": str(folder), "PYTHONIOENCODING": "utf-8"})  # fmt: skip
            return done.stdout + done.stderr

        question = folder / "question.py"
        question.write_text(QUESTION.format("max(x) * 1 + a"), encoding="utf-8")
        said = loop("ask", question, "--name", "same")
        assert "NOTHING FOUND" in said and "Start one new agent" in said, said
        own = folder / "same/round1"
        (own / "Claim.lean").write_text("import Model.Asked\ndef Claim : Prop := True\n", encoding="utf-8")  # an easier claim
        (own / "Proof.lean").write_text("import Claim\ntheorem proof : Claim := trivial\n", encoding="utf-8")
        assert "NOT SETTLED" in loop("try", own)
        (own / "Proof.lean").write_text(SAME, encoding="utf-8")
        said = loop("try", own)
        assert "PROVED" in said, said
        said = loop("answer", "same")
        assert "PROVED" in said and "NOTHING FOUND" in said and "def before" in said, said

        # what is written down doesn't count, only a proof that holds: here someone took it away afterwards
        (own / "Proof.lean").write_text("import Claim\ntheorem proof : Claim := by\n  trivial\n", encoding="utf-8")
        (own / "state.json").write_text('{"verdict": "proved", "tries": [], "closed": false}', encoding="utf-8")
        said = loop("answer", "same")
        assert "CAREFUL" in said and "NOT SETTLED" in said, said
        # and after it was closed too, where the note about its last try still says "proved"
        tried = '{"verdict": "%s", "tries": [{"verdict": "proved", "problem": null, "axioms": [], "after": 1}], "looks": 0, "began": 0, "closed": false}'
        for noted in ("proved", "not settled"):
            (own / "state.json").write_text(tried % noted, encoding="utf-8")
            (folder / "same/kept/round1.json").write_text(tried % noted, encoding="utf-8")
            assert "not settled" in loop("close", own)
            for said in (loop("answer", "same"), loop("report", "same")):
                assert "NOT SETTLED" in said and "PROVED" not in said, (noted, said)
        claim = folder / "same/claim/Claim.lean"
        claim.write_text("import Model.Asked\ndef Claim : Prop := True\n", encoding="utf-8")
        said = loop("answer", "same")
        assert "isn't the claim" in said and "PROVED" not in said, said

        question.write_text(QUESTION.format("max(x) * 2 + a"), encoding="utf-8")
        said = loop("ask", question, "--name", "broken")
        assert "BROKEN" in said and not (folder / "broken").exists(), said
        # whole numbers: Lean confirms the example by itself, here with tables, true or false, and a condition
        question.write_text("""bits = 'int8'
inputs = {'x': ('n',), 'h': ('n', bool), 'a': ()}
def applies(x, h, a): return a > 0
def before(x, h, a): return where(h, x // a, 0)
def after(x, h, a): return where(h, divide_toward_0(x, a), 0)
""", encoding="utf-8")
        said = loop("ask", question, "--name", "broken")
        assert "BROKEN" in said and "Lean calculated this example too, and agrees" in said, said
        question.write_text(QUESTION.format("max(x[argsort(x)]) + a"), encoding="utf-8")
        said = loop("ask", question, "--name", "unknown")
        assert "NOT SETTLED" in said and "argsort" in said, said


if __name__ == "__main__":
    test_ask()
    print("A question becomes a claim, an easier claim isn't accepted, the answer has both parts, and a changed note, proof or claim is noticed.")
