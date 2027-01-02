"""tools/speed.py has to measure the program that the question says. So JAX's answers are compared with the ones of tools/search.py, on the CPU.
Needs JAX. `python tests/test_speed.py` uses the Python that PROOFS_JAX names, if it's set."""

import ast
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import search  # noqa: E402
import speed  # noqa: E402

LOOPS = {
    "nested": "    a, y = 0.0, zeros(m.shape)\n    for i, r in enumerate(m):\n        t = 0.0\n        for v in r:\n            a = a + v\n            t = maximum(t, abs(v))\n        y[i] = r / (1 + t)\n    return y * a",
    "branches": "    a, b = 0.0, 1.0\n    for v, h in zip(x, x[::-1]):\n        if v > 0 and not h > 0:\n            a = a + v\n        elif -1 < v <= 0 or h > 1:\n            b = b * 0.5\n        else:\n            a = a - h if v < h else a\n    return a * b",
    "add into": "    y = zeros(len(x))\n    for i, v in enumerate(x):\n        y[i] = v\n        y[i] += a\n    return y",
    "table state": "    t = zeros((m.shape[1], m.shape[1]))\n    for r in m: t = 0.5 * t + outer(r, r)\n    return t @ m.T",
    "shrink": "    for v in x: a *= 0.5\n    return a",
}
NO = {"while": "    while a < 1: a = a + 1\n    return a", "return inside": "    for v in x: return v\n    return a", "nothing": "    for v in x: t = v\n    return a"}


def same(text, name, sizes):
    import jax

    q = search.load(text)
    given = speed.example(q, sizes, np.random.default_rng(1))
    kind = {16: np.float16, 32: np.float32, 64: np.float64}[q.bits]
    for version, f in zip(("before", "after"), speed.functions(text, kind)):
        right, found = np.asarray(q.calculate(q.exact, version, given), np.float64), np.asarray(f(**given), np.float64)
        assert right.shape == found.shape and np.allclose(right, found, rtol=1e-2 if q.bits == 16 else 1e-4, atol=1e-6, equal_nan=True), (name, version, right, found)
    return jax.__version__


def test_same():
    import jax

    jax.config.update("jax_enable_x64", True)
    sizes = {"n": 6, "m": 5, "d": 3, "f": 4}
    for path in sorted((HERE / "questions").glob("*.py")):
        same(path.read_text(encoding="utf-8"), path.stem, sizes)
    for path in sorted((HERE.parent / "kernels").glob("*.py")):
        kernel = path.read_text(encoding="utf-8")
        before = next(x for x in ast.parse(kernel).body if getattr(x, "name", "") == "before")
        same(kernel + "\n\n" + ast.unparse(before).replace("def before(", "def after(", 1) + "\n", path.stem, sizes)
    for path in sorted((HERE / "speed").glob("*.py")):
        same(path.read_text(encoding="utf-8"), path.stem, sizes)
    start = "bits = 64\ninputs = {'x': ('n',), 'm': ('n', 'd'), 'a': ()}\n"
    for name, body in LOOPS.items():
        same(f"{start}def before(x, m, a):\n{body}\ndef after(x, m, a):\n{body}\n", name, sizes)
    for name, body in NO.items():
        try:
            speed.functions(f"{start}def before(x, m, a):\n{body}\ndef after(x, m, a):\n{body}\n", np.float64)
        except ValueError:
            continue
        raise AssertionError(name)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if os.environ.get("PROOFS_JAX") and "--here" not in sys.argv:
        sys.exit(speed.elsewhere(os.environ["PROOFS_JAX"], [str(Path(__file__).resolve())]))
    test_same()
    print("JAX calculates what the questions say.")
