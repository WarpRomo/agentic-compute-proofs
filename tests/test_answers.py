"""check.py has to notice when an answer in claims/ fails, or when a README says something else."""

import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import check  # noqa: E402


def answers(changed=None, verdict=None):
    """What check_answers says if one claim got another verdict. Lean isn't asked here."""

    def pretend(claim, answer):
        name = Path(claim).parent.name
        said = "broken" if "theorem broken" in Path(answer).read_text(encoding="utf-8") else "proved"
        return {"verdict": verdict if name == changed else said, "problem": None, "axioms": []}

    real, check.check_answer = check.check_answer, pretend
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            return check.check_answers()
    finally:
        check.check_answer = real


def test_all():
    assert answers()
    assert not answers("skip_masked", "not settled")
    assert not answers("skip_masked_unchecked", "proved")


if __name__ == "__main__":
    test_all()
    print("check.py compares every answer with claims/README.md and README.md.")
