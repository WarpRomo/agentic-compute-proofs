"""bridge/CompareMasks.lean has to accept real formulas from skip_masked and one_kernel, and refuse damaged ones."""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import check  # noqa: E402


def compare(masks):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "masks.jsonl"
        path.write_text("".join(json.dumps(m) + "\n" for m in masks), encoding="utf-8")
        good, said = check.run("lake", "env", "lean", "--run", "bridge/CompareMasks.lean", str(path))
    return good, said.splitlines()[-1]


def damaged(m):
    """A formula that is off by a block, one that is the other way round, and one that always skips."""

    def later(x):  # a < b becomes a + 64 < b, in the first comparison. Positions go in steps of up to 64
        if x[0] == "less":
            return ["less", ["add", x[1], ["num", 64]], x[2]]
        return [x[0], later(x[1]), *x[2:]]

    for needed in (later(m["needed"]), ["not", m["needed"]], ["always", False]):
        yield m | {"needed": needed}


def test_all():
    masks = [json.loads(line) for line in open(HERE / "masks.jsonl", encoding="utf-8")]
    bad = [d for m in masks for d in damaged(m)]
    good, said = compare(masks)
    assert good and said.startswith(f"{len(masks)} formulas agree") and said.endswith(" 0 didn't"), said
    good, said = compare(bad)
    assert not good and said.startswith("0 formulas agree") and said.endswith(f" {len(bad)} didn't"), said


if __name__ == "__main__":
    test_all()
    print("The mask check accepts real formulas and refuses damaged ones.")
