"""The library of proved facts: what gets in, what gets pasted in front of a proof, and that a wrong fact can't make a wrong proof pass."""

import contextlib
import io
import json
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "loop"))
import facts as library  # noqa: E402
import loop  # noqa: E402
from loop import check  # noqa: E402

SPLIT = {"words": "A sum of sums is the sum of both.", "statement": "(n : ℕ) (f g : ℕ → ℝ) : (∑ i ∈ Finset.range n, (f i + 2 * g i)) = (∑ i ∈ Finset.range n, f i) + 2 * ∑ i ∈ Finset.range n, g i",
         "proof": "by\n  rw [Finset.sum_add_distrib, Finset.mul_sum]"}
USES = {"words": "Three times.", "statement": "(n : ℕ) (f : ℕ → ℝ) : (∑ i ∈ Finset.range n, (f i + 2 * f i)) = 3 * ∑ i ∈ Finset.range n, f i", "proof": "by\n  rw [split_sum n f f]\n  ring"}
IN = {"split_sum": SPLIT, "three_times": USES}
OUT = {  # the fact, and why it isn't kept
    "wrong": (SPLIT | {"statement": "(n : ℕ) : n = n + 1", "proof": "by\n  omega"}, "doesn't accept"),
    "gap": (SPLIT | {"proof": "by\n  sorry"}, "sorry"),
    "axiom_inside": (SPLIT | {"proof": "by\n  exact foo\naxiom foo : False"}, "axiom"),
    "easy": ({"words": "Easy.", "statement": "(a b : ℕ) : a + b = b + a", "proof": "by\n  omega"}, "one step"),
    "two_things": (SPLIT | {"proof": "by\n  simp\n\ntheorem more : True := trivial"}, "nothing else"),
    "about_it": (SPLIT | {"statement": ": Claim"}, "about the claim"),
    "Upper": (SPLIT, "new name"),
    "split_sum": (SPLIT, "new name"),
}


def test_pasted():
    """Only what is used, and what that uses. Lean's line numbers are the agent's again."""
    facts = {"a_b": SPLIT, "c_d": USES | {"proof": "a_b n"}, "other": SPLIT}
    text = "import Claim\nimport Model.Tools\n\ntheorem proof : Claim := by\n  exact Facts.c_d\n"
    full, lines, used = library.together(text, facts)
    assert used == ["a_b", "c_d"] and "other" not in full
    assert full.splitlines()[lines + 4] == "  exact Facts.c_d" and library.moved(f"Proof.lean:{lines + 5}:2: error", lines) == "Proof.lean:5:2: error"
    assert library.together(text.replace("c_d", "nothing"), facts)[1:] == (0, [])
    assert library.together(text.replace("exact Facts.c_d", "-- c_d\n  sorry"), facts)[1:] == (0, [])  # only in a comment


def test_kept():
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        (folder / "facts.json").write_text(json.dumps(IN), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as said:
            library.add(Namespace(library=folder / "library.json", round=folder))
        facts = library.read(folder / "library.json")
        assert list(facts) == list(IN), said.getvalue()
        for name, (fact, why) in OUT.items():
            problem = library.problem_with(name, fact, facts)
            assert problem and why in problem, (name, problem)
        # A proof with a fact from the library, and one with a fact that someone changed in the library
        claim = folder / "Claim.lean"
        claim.write_text("import Model.Tools\n\ndef Claim : Prop := ∀ (n : ℕ) (f : ℕ → ℝ), (∑ i ∈ Finset.range n, (f i + 2 * f i)) = 3 * ∑ i ∈ Finset.range n, f i\n", encoding="utf-8")
        proof = "import Claim\nimport Model.Tools\n\ntheorem proof : Claim := fun n f => Facts.three_times n f\n"
        lie = facts | {"three_times": USES | {"proof": "by\n  sorry"}}
        for given, right in ((facts, "proved"), (lie, "not settled")):
            (folder / "Proof.lean").write_text(library.together(proof, given)[0], encoding="utf-8")
            found = check.check_answer(claim, folder / "Proof.lean")
            assert found["verdict"] == right, found


def test_start():
    """An agent with a library gets the list, and its proof is checked with the facts in front."""
    with tempfile.TemporaryDirectory() as folder:
        run = Path(folder) / "run"
        (run / "round1").mkdir(parents=True)
        (run / "kept").mkdir()
        (run / "round1/Proof.lean").write_text("import Claim\n\ntheorem proof : Claim := Facts.split_sum\n", encoding="utf-8")
        assert loop.whole_proof(run / "round1") == (run / "round1/Proof.lean", 0)  # no library, no change
        library.write(run / "kept/round1-facts.json", IN)
        path, lines = loop.whole_proof(run / "round1")
        assert path.parent.name == "kept" and "theorem split_sum" in path.read_text(encoding="utf-8") and lines > 5
        assert loop.read(run / "kept/round1-used.json") == ["split_sum"]
        assert "split_sum" in library.listed(IN)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_pasted()
    test_start()
    if "--quick" not in sys.argv:
        test_kept()
    print("The library keeps what Lean accepts and can't do alone, and a changed fact doesn't get through.")
