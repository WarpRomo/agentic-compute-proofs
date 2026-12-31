"""Look for an input where the faster version gives another answer. It takes seconds, so ask this first.

    python tools/search.py QUESTION.py [--json]

A question is a small Python file, with NumPy's functions at hand and no imports:

    inputs = {"score": ("n",), "hidden": ("n", bool), "scale": ()}   # sizes, and bool or int if not a number
    def allowed(score, hidden, scale): return scale > 0              # what the pass checks first. May be left out
    def before(score, hidden, scale): ...
    def after(score, hidden, scale): ...

"Broken" means it found such an input. Finding none proves nothing: then it's a question for Lean.
"""

import argparse
import ast
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np

SPECIAL = {
    "ordinary numbers": [],
    "infinity or NaN": [np.inf, -np.inf, np.nan],
    "very large or tiny numbers": [1e300, -1e300, 1e-300, -1e-300],
}
WORDS = """abs all any arange argmax argsort array bool_ ceil clip concatenate cos cumsum diag dot einsum empty_like
    exp exp2 eye float64 floor full full_like inf int64 isfinite isinf isnan log log2 logical_and logical_not
    logical_or max maximum mean min minimum nan ones ones_like outer pad prod repeat reshape sign sin sqrt stack
    sum tanh tile tril triu where zeros zeros_like""".split()
PYTHON = {x.__name__: x for x in (bool, enumerate, float, int, len, list, range, reversed, tuple, zip)}
METHODS = {"T", "shape", "size", "ndim", "copy", "astype", "reshape", "append", *WORDS}
CLOSE = 1e-6


def load(text):
    """The question's functions. Only plain calculating is allowed, since an agent wrote this."""
    tree = ast.parse(text)
    for x in ast.walk(tree):
        if isinstance(x, (ast.Import, ast.ImportFrom, ast.Global, ast.ClassDef, ast.With, ast.Try)):
            raise ValueError(f"line {x.lineno}: a question can't use {type(x).__name__.lower()}")
        if isinstance(x, ast.Attribute) and x.attr not in METHODS:
            raise ValueError(f"line {x.lineno}: a question can't use .{x.attr}")
        if isinstance(x, ast.Name) and x.id.startswith("_"):
            raise ValueError(f"line {x.lineno}: a question can't use {x.id}")
    names = {"__builtins__": PYTHON} | {x: getattr(np, x) for x in WORDS} | {"np": np}
    exec(compile(tree, "question", "exec"), names)  # noqa: S102
    for x in ("inputs", "before", "after"):
        if x not in names:
            raise ValueError(f"the question has no `{x}`")
    return names


def draw(random, inputs, special):
    """One random input. Small sizes, and few different numbers, so that ties and zeros happen."""
    sizes, found = {}, {}
    for name, shape in inputs.items():
        kind = shape[-1] if shape and shape[-1] in (bool, int) else float
        shape = [s if isinstance(s, int) else sizes.setdefault(s, int(random.integers(1, 5)))
                 for s in shape if s not in (bool, int)]  # fmt: skip
        if kind is bool:
            found[name] = random.random(shape) < random.choice([0.2, 0.5, 0.8])
        elif kind is int:
            found[name] = random.integers(0, 5, shape)
        else:
            x = random.choice([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0], shape)
            if special:
                x = np.where(random.random(shape) < random.choice([0, 0.2, 0.5]), random.choice(special, shape), x)
            found[name] = x
        if not shape:
            found[name] = found[name].item() if kind is not float else np.float64(found[name])
        elif kind is not float:
            found[name] = np.asarray(found[name])
    return found


def differ(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return True
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    size = np.maximum(1, np.maximum(np.abs(a), np.abs(b)))
    return not np.all(same | (np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) <= CLOSE * size)))


def breaks(q, given):
    """(before, after) if this input is allowed and the answers differ, or None."""
    with np.errstate(all="ignore"):
        if "allowed" in q and not np.all(q["allowed"](**copy(given))):
            return None
        a, b = q["before"](**copy(given)), q["after"](**copy(given))
        return (a, b) if differ(a, b) else "same"


def copy(given):
    return {k: np.copy(v) if isinstance(v, np.ndarray) else v for k, v in given.items()}


def simpler(q, given):
    """Turn numbers into 1 or 0 one by one as long as it stays broken, so the example is easy to read."""
    for name, x in given.items():
        if not isinstance(x, np.ndarray) or x.dtype == bool:
            continue
        for at in np.ndindex(x.shape):
            for plain in (1, 0):
                trial = copy(given)
                trial[name][at] = plain
                if isinstance(breaks(q, trial), tuple):
                    given = trial
                    break
    return given


def search(text, tries=4000):
    q, random, allowed = load(text), np.random.default_rng(0), 0
    for kind, special in SPECIAL.items():
        smallest = None
        for _ in range(tries):
            given = draw(random, q["inputs"], special)
            found = breaks(q, given)
            allowed += found is not None
            size = sum(np.size(x) for x in given.values())
            if isinstance(found, tuple) and (smallest is None or size < smallest[0]):
                smallest = size, given
        if smallest:
            given = simpler(q, smallest[1])
            a, b = breaks(q, given)
            show = {k: np.asarray(v).tolist() for k, v in given.items()}
            return {"verdict": "broken", "with": kind, "input": show,
                    "before": np.asarray(a).tolist(), "after": np.asarray(b).tolist()}  # fmt: skip
    if not allowed:
        return {"verdict": "error", "problem": "`allowed` said no to every input we tried"}
    return {"verdict": "nothing found", "inputs tried": allowed}


def answer(text, queue):
    try:
        queue.put(search(text))
    except Exception as error:  # the question's own mistake, which its writer has to see
        queue.put({"verdict": "error", "problem": f"{type(error).__name__}: {error}"})


def ask(text, seconds=60):
    """Search in a process of its own, so a question that never ends can be stopped."""
    queue = multiprocessing.Queue()
    worker = multiprocessing.Process(target=answer, args=(text, queue), daemon=True)
    worker.start()
    try:
        return queue.get(timeout=seconds)
    except Exception:
        return {"verdict": "error", "problem": f"stopped after {seconds} seconds"}
    finally:
        worker.kill()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args()
    found = ask(Path(options.question).read_text(encoding="utf-8"))
    if options.json:
        print(json.dumps(found))
    elif found["verdict"] == "broken":
        print(f"BROKEN, with {found['with']}:")
        print(*(f"  {k} = {v}" for k, v in found["input"].items()), sep="\n")
        print(f"  before: {found['before']}\n  after:  {found['after']}")
        if found["with"].startswith("very"):
            print("Only rounding or overflow may be to blame. Look at the example before you give up the idea.")
    elif found["verdict"] == "error":
        print(f"The question doesn't work yet. {found['problem']}")
    else:
        print(f"Nothing found in {found['inputs tried']} inputs. That's no proof: it's a question for Lean.")
    raise SystemExit(2 if found["verdict"] == "error" else 0)


if __name__ == "__main__":
    main()
