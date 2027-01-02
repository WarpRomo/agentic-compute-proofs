"""tools/rounding.py: its rules fit real 16-bit and 32-bit numbers, and its answers are what they should be.

The last test makes random kernels. Lean has proved that `limits` is right, but not that the Python kernel and
the one in Lean are the same. So no random kernel may go past its limit in real 16-bit numbers."""

import random
import re
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import check  # noqa: E402
import rounding  # noqa: E402


def test_rules():
    draw = np.random.default_rng(1)
    for rule in (rounding.Rule(16), rounding.Rule(16, 2**-14), rounding.Rule(32), rounding.Rule(32, 2**-126)):
        least, most = (-9, np.log10(65504)) if rule.kind is np.float16 else (-45, 38)
        x = 10 ** draw.uniform(least, most, 1_000_000) * draw.choice([-1, 1], 1_000_000)
        if rule.kind is np.float16:  # every 16-bit number, and the points halfway between two
            all_ = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
            all_ = np.sort(all_[np.isfinite(all_)])
            x = np.concatenate([x, all_, (all_[1:] + all_[:-1]) / 2])
        x = x[np.abs(x) <= float(rule.most)]
        off = np.abs(rule.store(x) - x)
        assert np.all(off <= float(rule.part) * np.abs(x) + float(rule.tiny))


def ask(text, seconds=1):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "question.py"
        path.write_text(text, encoding="utf-8")
        return rounding.answer(path, seconds)


def test_questions():
    expected = {"softmax": "proved", "softmax_flush": "proved", "row_size": "broken", "row_size_scaled": "proved", "attention": "proved"}
    for name, verdict in expected.items():
        found = rounding.answer(HERE / "rounding" / f"{name}.py", 1)
        assert found["verdict"] == verdict, (name, found)
        assert not found["facts"]


def test_row_length():
    """2,049 isn't a 16-bit number, so dividing by it isn't the calculation that the proof is about."""
    text = (HERE / "rounding" / "row_size_scaled.py").read_text(encoding="utf-8")
    found = ask(text.replace("128", "2049"))
    assert found["verdict"] == "error" and "2049" in str(found), found


def test_tiny_inputs_taken_as_0():
    """Intel's NPU takes inputs below 2^-14 as 0 when it divides. So x / 2^-10 can be 0 where 0.03 is right."""
    text = "bits = 16\nchip = 'intel-npu'\nloops = {'n': 1}\ninputs = {'x': (0, 2**-14.5, 'n')}\ndef kernel(x): return x / 2**-10\n"
    found = ask(text.replace("2**-14.5", str(2**-15)))
    assert found["verdict"] == "proved" and found["limit"] >= 2**-15 / 2**-10, found
    assert found["worst found"] >= 2**-15 / 2**-10, "the comparison can't see this kind of error"
    assert ask(text.replace("x / 2**-10", "row_size(x, 'n', 2**-8)"))["verdict"] == "error"


# the same softmax, as different people may write it: each needs a fact that the ranges don't show
WAYS = [
    "w = exp(s - top(s, 'key'))\n    return total(w * v, 'key') / total(w, 'key')",
    "w = exp(s - top(s, 'key'))\n    return total(v * w, 'key') / total(w, 'key')",
    "w = exp(s - top(s, 'key'))\n    p = w / total(w, 'key')\n    return total(p * v, 'key')",
    "w = exp(s - top(s, 'key'))\n    return dot(v, w / total(w, 'key'), 'key')",
    "return total(exp(s) * v, 'key') / total(exp(s), 'key')",
    "w = exp((s - top(s, 'key')) * 0.5)\n    return dot(w, v, 'key') * (1 / total(w, 'key'))",
    "w = exp(s - top(s, 'key'))\n    return total(w * (1 / total(w, 'key')) * v, 'key')",
    "w = exp(s - top(s, 'key'))\n    return 1 / total(w, 'key') * total(v * w, 'key')",
    "w = square(s) + 0.25\n    return dot(w, v, 'key') / total(w, 'key')",
]


def test_averages():
    start = 'bits, sums = 16, 32\nloops = {"key": 64}\ninputs = {"s": (-3, 3, "key"), "v": (-1, 1, "key")}\n'
    for way in WAYS:
        found = ask(start + f"def kernel(s, v):\n    {way}\n")
        assert found["verdict"] == "proved" and not found["facts"], (way, found)
        assert found["limit"] < 0.03, (way, found)


def test_refusals():
    start = 'bits = 16\nloops = {"n": 8}\ninputs = {"x": (-4, 4, "n"), "y": (0, 4, "n")}\n'
    false = ask(start + 'def kernel(x, y): return exp(known(x, -1, 1))\n')
    assert false["verdict"] == "not settled" and "false" in false["why"]
    for step in ("x / y", "sqrt(x + 4)", "square(square(square(x)))", "exp(x * 1000)"):
        found = ask(start + f"def kernel(x, y): return {step}\n")
        assert found["verdict"] == "not settled" and "no limit" in found["why"], (step, found)
    tight = ask(start + "within = 1e-9\ndef kernel(x, y): return x * y\n")
    assert tight["verdict"] == "broken" and tight["example"]
    wide = ask(start + "def kernel(x, y): return known(x, -4, 4, 2)\n")  # the range is right, the size isn't
    assert wide["verdict"] == "not settled" and "false" in wide["why"]
    for bad in ("def kernel(x, y): return x.q\n", "import os\n", "def kernel(x, y): return open('a')\n", "def kernel(x): return x\n"):
        assert ask(start + bad)["verdict"] == "error", bad
    odd = start.replace('"y"', '"y -/ x"') + "def kernel(**x): return x['x']\n"
    assert ask(odd)["verdict"] == "error"
    for step in ("x * 2 if y else x", "y and x", "x or y", "x if x == 0 else y", "x if x < 1 else y", "x * (not y)"):
        found = ask(start + f"def kernel(x, y): return {step}\n")  # Python would take one side, and the other would be lost
        assert found["verdict"] == "error" and "can't decide" in found["why"], (step, found)
    found = ask(start.replace("(0, 4", "(0, 1_000_000") + "def kernel(x, y): return y * 2**-10\n")
    assert found["verdict"] == "error" and "can be larger than 65,504" in found["why"], found
    long = 'bits = 16\nloops = {"n": 1000}\ninputs = {"x": (0, 1, "n")}\nadds = {"n": 1}\ndef kernel(x): return total(x, "n")\n'
    found = ask(long)  # a false `adds`: the numbers go one after the other here
    assert found["verdict"] == "not settled" and "don't trust" in found["why"] and "adds" in found["not covered"], found
    given = ask(start + "def kernel(x, y): return exp(known(x - 4, -8, 0))\n")
    assert given["verdict"] == "proved if" and len(given["facts"]) == 1


def kernel(draw, deep):
    """A random kernel as text."""
    if deep == 0:
        return draw.choice(["x", "y", "z", "w", "w * w", "0.1", "3", "-0.75"])
    a, b = kernel(draw, deep - 1), kernel(draw, draw.randrange(deep))
    return draw.choice([
        f"({a} + {b})", f"({a} - {b})", f"({a} * {b})", f"({a} / (1 + square({b})))", f"exp({a} / 8)", f"abs({a})", f"afresh({a})",
        f"sqrt(abs({a}) + 0.5)", f"maximum({a}, {b})", f'total({a}, "n")', f'top({a}, "n")', f'dot({a}, {b}, "m")',
    ])  # fmt: skip


def test_random_kernels(count=300):
    """All in one Lean file, as this only needs the limits."""
    draw, asked, lines = random.Random(5), [], ["import Model.RoundedKernels", "open ComputeProofs Rounding Program"]
    for i in range(count):
        flush = "zero_below = 2**-14\n" if i % 2 else ""
        text = (f'bits, sums = 16, {draw.choice([16, 32])}\n{flush}loops = {{"n": 5, "m": 20}}\n'
                f'inputs = {{"x": (-2, 2, "n"), "y": (0.25, 1, "m"), "z": (-1, 3, "n", "m"), "w": (-2**-10, 2**-10, "n")}}\n'
                f"def kernel(x, y, z, w): return {kernel(draw, 4)} * 1\n")  # fmt: skip
        with tempfile.TemporaryDirectory() as folder:
            (path := Path(folder) / "question.py").write_text(text, encoding="utf-8")
            asked.append((text, rounding.Question(path)))
        defined, _, ask_ = rounding.in_lean(asked[-1][1])
        lines += [f"namespace K{i}", *defined, ask_, f"end K{i}"]
    with tempfile.TemporaryDirectory() as folder, check.alone():
        (Path(folder) / "All.lean").write_text("\n".join(lines), encoding="utf-8")
        lean, path = check.lean_home()
        worked, said = check.run(str(lean / "lean"), "All.lean", folder=folder, LEAN_PATH=path)
    found = re.findall(r"\[[^\]]*\]", said)
    assert worked and len(found) == count, said[:2000]
    numbers, closest = 0, 0
    for (text, q), limits in zip(asked, found):
        last = re.findall(r'"([^"]*)"', limits)[-1]
        if last == "none":
            continue
        rel, size, more = (Fraction(int(a), int(b)) for a, b in zip(last.split()[::2], last.split()[1::2]))
        worst = rounding.search(q, 0.1)[0]
        assert worst <= float(rel * size + more) * (1 + 1e-12), (text, worst, float(rel * size + more))
        numbers, closest = numbers + 1, max(closest, worst / float(rel * size + more or 1))
    assert numbers >= count // 3, numbers
    return numbers, closest


if __name__ == "__main__":
    test_rules()
    test_questions()
    test_averages()
    test_refusals()
    test_row_length()
    test_tiny_inputs_taken_as_0()
    many, closest = test_random_kernels()
    print(f"rounding.py: the rules fit, the answers are right, and {many} random kernels stay within their limits.")
    print(f"The closest one reached {closest:.0%} of its limit.")
