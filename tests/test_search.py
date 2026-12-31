"""The search has to agree with what Lean settled, and refuse questions that do more than calculate."""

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
PLAIN = "inputs = {'x': ('n',)}\ndef before(x): return x\n"
REFUSED = {
    "import os\n" + PLAIN + "def after(x): return x": "can't use import",
    PLAIN + "def after(x): return x.__class__": "can't use .__class__",
    PLAIN + "def after(x): return open('a')": "NameError",
    PLAIN + "def after(x): return np.load('a')": "can't use .load",
    PLAIN: "has no `after`",
    PLAIN + "def after(x): return x\ndef allowed(x): return False": "said no to every input",
}


def test_settled():
    texts = [(HERE / f"questions/{name}.py").read_text(encoding="utf-8") for name in SETTLED]
    with ThreadPoolExecutor(2) as pool:
        for name, found in zip(SETTLED, pool.map(ask, texts)):
            assert found["verdict"] == SETTLED[name], (name, found)


def test_refused():
    for text, why in REFUSED.items():
        found = ask(text)
        assert found["verdict"] == "error" and why in found["problem"], (text, found)


def test_never_ends():
    found = ask(PLAIN + "def after(x):\n    while True: x = x + 1", seconds=5)
    assert found["verdict"] == "error" and "stopped" in found["problem"], found


if __name__ == "__main__":
    test_settled()
    test_refused()
    test_never_ends()
    print("The search agrees with Lean on four settled claims, and refuses what it should.")
