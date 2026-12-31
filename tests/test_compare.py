"""bridge/Compare.lean has to accept real graphs from tinygrad and refuse damaged ones."""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import check  # noqa: E402


def compare(graphs):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "graphs.jsonl"
        path.write_text("".join(json.dumps(g) + "\n" for g in graphs), encoding="utf-8")
        good, said = check.run("lake", "env", "lean", "--run", "bridge/Compare.lean", str(path))
    return good, said.splitlines()[-1]


def damaged(graph):
    """Three ways to be wrong: a loop with a different length, a step missing at the end, a loop number used twice."""
    for way in range(3):
        g = json.loads(json.dumps(graph))
        if way == 0:
            loop = next(n for n in g["after"] if n[0] == "loop")
            loop[2] = ["add", loop[2], ["num", 1]]
        elif way == 1:
            g["after"].pop()
        elif "cuts" in g:
            g["cuts"][0][2] = g["cuts"][0][0]
        else:
            g["swaps"][0][1] = g["swaps"][1][1]
        yield g


def test_all():
    graphs = [json.loads(line) for line in open(HERE / "graphs.jsonl", encoding="utf-8")]
    bad = [g for graph in graphs for g in damaged(graph)]
    assert compare(graphs) == (True, f"{len(graphs)} steps came out the same, 0 didn't")
    assert compare(bad) == (False, f"0 steps came out the same, {len(bad)} didn't")


if __name__ == "__main__":
    test_all()
    print("The comparison accepts real graphs and refuses damaged ones.")
