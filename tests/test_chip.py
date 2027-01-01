"""The test programs have to find out the rules of a chip that we made up, and the search has to use what was measured."""

import sys
import tempfile
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HOME / "tools"))
import chip  # noqa: E402
import rounding  # noqa: E402
import search  # noqa: E402

QUESTION = """
chip = "{}"
bits = 16
inputs = {{"a": ("n",), "b": ("n",)}}
def before(a, b): return a @ b
def after(a, b): return {}
"""
ATTENTION = (HOME / "tests/rounding/attention.py").read_text(encoding="utf-8")


def pretend(**rules):
    """Run the test programs on a made-up chip, and read its rules."""
    with tempfile.TemporaryDirectory() as folder:
        folder = Path(folder)
        plan, answers = chip.tests(folder, kinds=(16,)), {}
        made_up = type("MadeUp", (search.Chip,), {"kind": np.float16, "zero_below": 2.0**-14, "zero": (), **rules})
        steps = search.on(made_up, compile("", "", "exec"))
        steps |= {x: getattr(np, x) for x in ("multiply", "add", "subtract", "divide")}
        with np.load(folder / "inputs.npz") as inputs:
            for test in plan:
                made = [inputs[f"{test['name']}.{i}"].view(made_up) for i in range(len(test["inputs"]))]
                for step, *reads in test["steps"]:
                    if step in ("sum", "total"):
                        made.append(steps["sum"](made[reads[0]], axis=-1, keepdims=step == "total"))
                    else:
                        made.append(steps[step](*(made[i] for i in reads)))
                answers[test["name"]] = np.asarray(made[-1])
        np.savez(folder / "answers.npz", **answers)
        return chip.read(folder)[0][16]


def test_made_up():
    found = pretend()
    assert all(found[x]["rounds"] == "to the nearest" for x in chip.ONE), found
    assert found["softmax written out"]["as good as its steps"] and found["matmul"]["2047 small numbers next to a large one"] == "counted"
    assert found["multiply"]["too large"] == "becomes infinity" and found["multiply"]["too small"] == "keeps them"
    found = pretend(stops=True, stop=("multiply", "matmul"))
    assert found["multiply"]["too large"] == "becomes the largest number" and found["divide"]["too large"] == "becomes infinity"
    assert found["large between steps"]["rounds"] == "stops in between"
    assert found["matmul"]["too large on the way, in a product"] == "fine" and found["matmul"]["rounded once at the end"]
    found = pretend(zero=("divide", "multiply"), zero_inputs=("sqrt",))
    assert found["divide"]["too small"] == "becomes 0" and found["add"]["too small"] == "keeps them"
    assert found["sqrt"]["tiny inputs"] == "taken as 0" and found["tiny between steps"]["rounds"] == "becomes 0 in between"
    found = pretend(narrow=("matmul", "sum"))
    assert not found["matmul"]["rounded once at the end"] and found["matmul"]["digits while adding up"] < 14, found["matmul"]
    assert found["sum"]["2047 small numbers next to a large one"] != "counted", found["sum"]


def test_npu():
    """What we had found by hand on the Intel NPU."""
    found = chip.settings("intel-npu", 16)
    assert {"multiply", "add", "matmul"} <= found["stops"] and {"multiply", "exp"} <= found["zero"]
    assert "softmax" in str(found["not covered"])  # Intel's compiler puts its own there
    assert 6e-4 < found["exp error"] < 1e-3 and not found["adds in 16 bits"]


def test_search():
    """2048 + 1 + 1 is 2048 if every addition is rounded to 16 bits."""
    given = {"a": np.array([2048, 1, 1], np.float16), "b": np.ones(3, np.float16)}
    for name, answer in (("nvidia-gpu", 2050), ("intel-npu", 2050), ("intel-gpu", 2048)):
        q = search.load(QUESTION.format(name, "sum(a * b)"))
        assert q.calculate(q.real, "before", given) == answer, name
    found = search.ask(QUESTION.format("intel-npu", "b @ a"))
    assert found["verdict"] == "nothing found" and "as measured on intel-npu" in found["rules"][0], found
    wrong = search.ask(QUESTION.format("no-such-chip", "b @ a"))
    assert wrong["verdict"] == "error" and "There are: intel-cpu" in wrong["problem"], wrong


def test_compiled():
    """torch.compile keeps more digits between the steps of one kernel, so a * b may be too large there without harm."""
    for name in ("nvidia-gpu-torch", "nvidia-gpu-torch-compile"):
        text = QUESTION.format(name, "b * a * 0.001").replace("a @ b", "a * b * 0.001")
        found = search.ask(text)
        assert found["verdict"] == "wrong before too", found
        assert ("the old version may be right" in found.get("not covered", "")) == name.endswith("compile"), found


def test_rounding():
    for x in ("intel-npu", "nvidia-gpu", "intel-gpu"):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "question.py"
            path.write_text(f'chip = "{x}"\n' + ATTENTION.replace("bits, sums = 16, 32", "bits = 16"), encoding="utf-8")
            q = rounding.Question(path)
            assert (q.adding.kind == np.float16) == (x == "intel-gpu") and (q.plain.zero_below > 0) == (x != "nvidia-gpu"), x


if __name__ == "__main__":
    test_made_up()
    test_npu()
    test_search()
    test_compiled()
    test_rounding()
    print("The test programs find the rules of made-up chips, and the search and the rounding tool use them.")
