"""The search has to agree with what Lean settled, and refuse questions that do more than calculate."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from search import ask, joined, load  # noqa: E402

SETTLED = {  # what Lean said about the claim with the same name
    "skip_masked": "nothing found",
    "skip_masked_max": "nothing found",
    "skip_masked_unchecked": "broken",
    "skip_masked_max_right": "broken",
}
IN_16_BITS = {
    "npu_softmax": "wrong before too",  # the NPU drops small weights, and `after` is the same program
    "softmax_no_maximum": "broken",
    "add_in_another_order": "wrong before too",  # both overflow. Rounding alone isn't blamed
    "add_in_another_order_small": "nothing found",
}
PLAIN = "bits = 16\ninputs = {'x': ('n',)}\ndef before(x): return x\n"
REFUSED = {
    "import os\n" + PLAIN + "def after(x): return x": "can't use import",
    PLAIN + "def after(x): return x.__class__": "can't use .__class__",
    PLAIN + "def after(x): return open('a')": "NameError",
    PLAIN + "def after(x): return np.load('a')": "can't use .load",
    PLAIN + "def after(x): return zeros(10**9)": "emoryError",
    PLAIN: "has no `after`",
    PLAIN + "def after(x): return x\ndef applies(x): return False": "said no to every input",
}


def test_settled():
    texts = [(HERE / f"questions/{name}.py").read_text(encoding="utf-8") for name in SETTLED]
    with ThreadPoolExecutor(2) as pool:
        for name, found in zip(SETTLED, pool.map(ask, texts)):
            assert found["verdict"] == SETTLED[name], (name, found)


def test_16_bits():
    for name, verdict in IN_16_BITS.items():
        found = ask((HERE / f"questions/{name}.py").read_text(encoding="utf-8"))
        assert found["verdict"] == verdict, (name, found)


STOPS = PLAIN.replace("bits = 16", "bits = 16\nstops_at_largest = True") + "def after(x): return "
MEASURED = {  # on Intel's NPU, which gives its largest number where others give infinity
    ("x * 2", 60000): 65504,
    ("x * 2", -60000): -65504,
    ("x + x", 60000): 65504,
    ("x * 2 * 0.5", 60000): 32752,
    ("x * 1", np.inf): np.inf,
}


def test_stops_at_largest():
    for (formula, x), right in MEASURED.items():
        q = load(STOPS + formula)
        assert q.calculate(q.real, "after", {"x": np.float16([x])}) == right, (formula, x)
    for formula in ("sum(x)", "x @ x", "dot(x, x)", "einsum('i,i->', x, x)"):  # only the finished sum stops
        q = load(STOPS + formula)
        assert q.calculate(q.real, "after", {"x": np.float16([60000, 60000])}) == 65504, formula
    halfway = "x * 2 * 0.5"  # looks normal and is wrong, where others give infinity
    assert ask(STOPS + halfway)["verdict"] == "broken"


def test_sums_of_products():
    """-91.5 * 1024 is too large for 16 bits. By itself it stops at -65504, and in a matrix multiply it's added up first."""
    text = STOPS.replace("x': ('n',)", "x': (), 'y': ()").replace("before(x): return x", "before(x, y): return x + y")
    text = text.replace("after(x): return ", "after(x, y): return sum(array([x, y]) * full(2, 1024)) / 1024")
    given = {"x": np.float16(-91.5), "y": np.float16(40)}
    for question, right in ((text, -23.96875), (joined(text), -51.5)):
        q = load(question)
        assert q.calculate(q.real, "after", given) == right, question


MISSED = {  # wrong rewrites that an earlier version of the search didn't notice, found by a reviewer
    "a quotient as times 1/y, 16 bits": ("bits = 16\ninputs = {'x': (), 'y': ()}\n", "x, y", "x / y", "x * (1 / y)"),
    "a quotient as times 1/y, 32 bits": ("bits = 32\ninputs = {'x': (), 'y': ()}\n", "x, y", "x / y", "x * (1 / y)"),
    "-0 under a 1": ("bits = 32\ninputs = {'x': ()}\n", "x", "1 / (x + 0.0)", "1 / x"),
    "a long sum in 16 bits": ("bits = 16\nsizes = {'n': 4096}\ninputs = {'x': ('n',)}\ndef applies(x): return all(x >= 0)\n", "x",
                              "sum(x)", "cumsum(x)[-1]"),
    "small numbers left out": ("bits = 32\neach = True\ninputs = {'x': ('n',)}\n", "x", "x * 1", "where(abs(x) < 0.009, 0, x)"),
}


def test_no_longer_missed():
    for name, (about, names, before, after) in MISSED.items():
        found = ask(f"{about}def before({names}): return {before}\ndef after({names}): return {after}\n")
        assert found["verdict"] == "broken", (name, found)


def test_right_answer_unknown():
    """The new version is the better one here, and 64 bits aren't enough for the old one."""
    found = ask("bits = 32\ninputs = {'x': ()}\ndef applies(x): return x >= 1e9 and isfinite(x)\n"
                "def before(x): return sqrt(x + 1) - sqrt(x)\ndef after(x): return 1 / (sqrt(x + 1) + sqrt(x))\n")
    assert found["verdict"] == "nothing found" and found["no known right answer"], found


def test_example():
    """A program can read the example: plain JSON, every number in full, and infinity as a word."""
    found = ask(PLAIN + "def after(x): return x * 60000 / 60000")
    example = json.loads(json.dumps(found["example"], allow_nan=False))
    assert found["verdict"] == "broken" and example["inputs"]["x"] and "inf" in str(example["after"]), found


def test_refused():
    for text, why in REFUSED.items():
        found = ask(text)
        assert found["verdict"] == "error" and why in found["problem"], (text, found)


def test_never_ends():
    found = ask(PLAIN + "def after(x):\n    while True: x = x + 1", seconds=5)
    assert found["verdict"] == "error" and "stopped" in found["problem"], found


if __name__ == "__main__":
    test_settled()
    test_16_bits()
    test_stops_at_largest()
    test_sums_of_products()
    test_no_longer_missed()
    test_right_answer_unknown()
    test_example()
    test_refused()
    test_never_ends()
    print("The search agrees with Lean on four settled claims, and refuses what it should.")
