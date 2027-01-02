"""The loop that finds speedups: what counts as an idea, which one wins, and what an agent can't do. The chip is played by a table of numbers here,
so this needs neither JAX nor Lean. tests/test_speed.py measures for real."""

import argparse
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "loop"))
import find  # noqa: E402

KERNEL = 'bits = 32\ninputs = {"x": ("n",)}\ndef applies(x): return all(isfinite(x))\ndef before(x): return x * 2 + x * 3\n'
IDEAS = {  # the idea, what it is, and what the chip says each time it's measured
    "def after(x): return x * 6": ("broken", []),
    "def after(x): return sort(x * 5)": ("error", []),
    "def after(x): return (x * 5)[argsort(x * 0, kind='stable')]": ("no claim", []),
    "def after(x): return 5 * x": ("no clear difference", [1.01]),
    "def after(x): return x + x + x + x + x": ("slower", [0.5]),
    "def after(x): return x * 5": ("faster", [3.0, 1.0, 1.0, 1.0]),  # luck the first time
    "def after(x): return x * 4 + x": ("faster", [2.0, 2.1, 1.9, 2.0]),
}
NO_IDEA = ["x = 1\ndef after(x): return x", "def before(x): return x\ndef after(x): return x", "after = before", "def applies(x): return False\ndef after(x): return x", "import os\ndef after(x): return x"]


def say(job, **args):
    with contextlib.redirect_stdout(io.StringIO()) as said:
        job(argparse.Namespace(**args))
    return said.getvalue()


def test_find():
    chip = {"x * 2 + x * 3": [1.0]}

    def speed(question, settings):
        text = Path(question).read_text(encoding="utf-8").split("def after", 1)[1]
        gain = next((v for k, v in chip.items() if k in text), [1.0])
        gain = gain.pop(0) if len(gain) > 1 else gain[0]
        verdict = "faster" if gain >= 1.05 else "slower" if gain < 0.95 else "no clear difference"
        return {"verdict": verdict, "gain": gain, "from": gain, "to": gain, "before, ms": 1, "after, ms": 1 / gain, "chip": "a table", "compiler": "none"}

    find.speed, find.check.quiet = speed, contextlib.nullcontext
    with tempfile.TemporaryDirectory() as folder:
        find.WORK, kernel = Path(folder), Path(folder) / "k.py"
        kernel.write_text(KERNEL, encoding="utf-8")
        said = say(find.start, kernel=str(kernel), name="a", size=["n=8"], on=None, tries=len(IDEAS))
        assert "prompt.md" in said and "after" not in (Path(folder) / "a/idea/kernel.py").read_text(encoding="utf-8")
        for idea in NO_IDEA:
            (Path(folder) / "a/idea/idea.py").write_text(idea, encoding="utf-8")
            try:
                say(find.attempt, name="a")
            except SystemExit as problem:
                assert "didn't count" in str(problem), problem
            else:
                raise AssertionError(idea)
        for at, (idea, (right, gains)) in enumerate(IDEAS.items()):
            chip[idea.split("return ")[1]] = list(gains) or [1.0]
            (Path(folder) / "a/idea/idea.py").write_text(idea, encoding="utf-8")
            (Path(folder) / "a/idea/kernel.py").write_text("changed by the agent", encoding="utf-8")
            said = say(find.attempt, name="a")
            state = json.loads((Path(folder) / "a/find.json").read_text(encoding="utf-8"))
            assert state["ideas"][-1]["verdict"] == right, (idea, state["ideas"][-1])
            assert f"{len(IDEAS) - at - 1} tries left" in said
        try:
            say(find.attempt, name="a")
        except SystemExit as problem:
            assert "No tries left" in str(problem)
        said = say(find.close, name="a", transcript=None)
        assert "Idea 7 is 2.00x" in said, said
        assert (Path(folder) / "a/question.py").read_text(encoding="utf-8").startswith(KERNEL.rstrip())
        assert "isn't proved" in say(find.report, name="a")


def test_plain():
    """The plain search finds two short answers that we know, and only ones that are right."""
    import plain

    same = lambda text: text + "def after(*x): return 0\n"  # noqa: E731
    mean = 'bits = 32\ninputs = {"x": ("n", "d"), "hidden": ("n", bool)}\ndef before(x, hidden): return sum(where(hidden.reshape(-1, 1), 0, x), axis=0)\n'
    pairs = 'bits = 32\ninputs = {"a": ("n",), "b": ("n",)}\ndef before(a, b): return sum(a.reshape(-1, 1) * b)\n'
    for text, right in ((mean, "((1.0 - hidden) @ x)"), (pairs, "sum((a * sum(b, axis=0)), axis=0)")):
        assert next(plain.expressions(same(text), 20))[0] == right


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_plain()
    test_find()
    print("The loop keeps the fastest idea that holds when it's measured again, and refuses what isn't an idea.")
