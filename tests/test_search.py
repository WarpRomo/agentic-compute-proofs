"""The search has to agree with what Lean settled, and refuse questions that do more than calculate."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from search import ask  # noqa: E402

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
    test_example()
    test_refused()
    test_never_ends()
    print("The search agrees with Lean on four settled claims, and refuses what it should.")
