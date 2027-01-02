"""Every step on the short list in tools/steps.py, in Lean, in our Python and in plain NumPy: with 0 and -0, infinity and NaN, in short and long rows,
and for one number, rows and tables. A step that isn't tried here isn't allowed to be on the list.

    python tests/test_steps.py
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import steps  # noqa: E402
import translate  # noqa: E402

REAL = "bits = 64\ninputs = {'x': ('n',), 'y': ('n',), 'm': ('k', 'n'), 'a': (), 'h': ('n', bool), 'f': (bool,)}\n"
WHOLE = "bits = 'KIND'\ninputs = {'x': ('n',), 'y': ('n',), 'm': ('k', 'n'), 'a': (), 'h': ('n', bool)}\n"
BOTH = """x + y; x - y; x * y; -x; -a; x + a; m + x; m * x - a; x + 2; 3 - x; x * 4; x**2; x**3; x**4; abs(x); square(x); x < y; x <= a; x > 1; m >= x; x == y; x != 0
sum(x); sum(m, axis=0); sum(m, axis=1, keepdims=True); m.sum(); max(x); max(m, axis=0); min(x); min(m, axis=-1); prod(x); cumsum(x); cumsum(m, axis=0); cumsum(m, axis=1)
any(h); all(h); any(m > 0, axis=0); all(m > 0, axis=1); maximum(x, y); maximum(x, 0); minimum(x, a); minimum(m, x); clip(x, 1, 3); clip(x, a, 3)
where(h, x, y); where(h, x, 0); where(x > 0, 1, x); where(h, x > 0, y > 0); logical_and(h, x > 0); logical_or(h, x > 0); logical_not(h); h & (x > 0); h | (x > 0); h ^ (x > 0); ~h
zeros_like(x) + x; ones_like(m) * x; full_like(x, 3) - x; x.copy() + 1; array(x) * 2; x[0]; x[-1]; m[0]; m[:, 0]; m[:, -1] * m[0, 0]; m[:, ::-1]; x[::-1]; x[1:]; x[:-1]; m[1:]; m[:, 1:]; x[None] + m
m.T; m @ x; x @ y; m @ m.T; matmul(m, m.T); outer(x, y); tril(outer(x, y)); triu(m); m.reshape(len(m), 1, -1); x.reshape(-1, 1) + y; reshape(x, (1, len(x)))
concatenate([x[1:], x[0].reshape(1)]) if False else x; concatenate([m[1:], m[0][None]]); concatenate([m[0][None], m[:-1]], axis=0); x if a > 0 else y; x if a > 0 and x[0] > 1 else y; x if a > 0 or not x[0] > 1 else -y
x if 0 < a < 2 else y"""
ONLY_REAL = """x / y; x / 2; 1 / x; a / 3.0; x / (1 + y); x * h; h * 2.5; f * a; exp(x); exp2(-x); log(x); log2(x); sqrt(x); sqrt(abs(a)); 2**x; 0.9 ** x; 1.5 ** a; isnan(x); isinf(x); isfinite(x); isnan(a)
mean(x); mean(m, axis=0); mean(m, axis=1, keepdims=True); x.mean(); inf - x; nan * x; x * len(x); len(x) - x; a * m.shape[0]; x + arange(len(x)); arange(len(x)) * 1.0; x * (len(m) * 1.0); float(len(x)) * a; float(a)
where(arange(len(x)) < 2, x, 0.0); where(arange(len(x)).reshape(-1, 1) >= arange(len(x)), 1.0, 0.0); where(h, 1.0, 0.0); zeros(len(x)) + x; ones((len(m), 2)); full(len(x), 2.5); full(3, a); len(x) ** -0.5 * x; sqrt(len(x)) * x
where(f, a, 1.0); x if f else y; 1 / maximum(x, 1); 1 / (1 + square(x)); x / sum(exp(x)); where(len(x) > 2, x, y); maximum(x, 0.5) * 0.5"""
ONLY_WHOLE = """x // y; x // 3; x % y; x % 5; x & y; x | 3; x ^ y; ~x; ~a; x << 2; x >> 1; x << maximum(y % 5, 0 * y); divide_toward_0(x, y); rest_toward_0(x, 3); where(h, x // 2, y)"""
LOOPS = {
    "REAL": ["s = 0.0; for v in x: s = s * 0.5 + v; return s", "s = 0; for v in x: s = s + v; return s", "s = a; for v in x: s = where(v > s, v, s); return s",
             "s = 1.0; for i in range(len(x)): s = s + x[i] * i; return s", "s = 0.0; for i, v in enumerate(reversed(x)): s = s + v * i; return s",
             "s = zeros(len(x)); for r in m: s = s * 0.5 + r; return s", "s = 0.0; for v in x[1:]: s = s + abs(v); return s", "s, t = 0.0, a; for v, w in zip(x, y): s, t = t, v * w; return s - t",
             "w = zeros(m.shape); for i in range(len(m)): w[i] = m[i] * 2; return w", "s = 0.0; for i in range(3): s = s + a * i; return s",
             "s = a; if a > 0: s = s * 2; return s", "s, t = a, x; if a > 0: s, t = 1.0, y; return s * t"],
    "WHOLE": ["s = 0; for v in x: s = s * a + v; return s", "s = 0; for v in x: s = s + v; return s", "s = a; for i in range(len(x)): s = s + x[i]; return s * 2", "s = a; if a > 0: s = s * 2; return s"],
}


def questions(head, all_steps, loops):
    for line in loops:
        parts = [p.strip() for p in line.split(";")]
        yield head, "\n".join(["def before(ARGS):", *(f"    {p}" for p in parts)])
    for step in all_steps:
        yield head, f"def before(ARGS): return {step}"


def parts(head, all_steps, loops, count):
    args = ", ".join(re.findall(r"'(\w+)': ", head))
    for head_, code in questions(head, all_steps, loops):
        text = head_ + code.replace("ARGS", args) + "\nafter = before\n"
        try:
            claim, q, results, _ = translate.translate(text)
        except ValueError as problem:
            raise AssertionError(f"{code}: {problem}") from None
        results = {"before": results["before"]}
        cases = translate.inputs(q, count, seconds=2)[0]
        long = [x for x in cases if max(x[0].values()) > 20][:1]  # one long row is enough for one step
        yield claim, q, results, [x for x in cases if max(x[0].values()) <= 20] + long


def split(text):
    return [x.strip() for x in re.split(r";|\n", text) if x.strip()]


def test_nothing_is_missing():
    """Every function and operator on the list is in this file."""
    tried = " ".join([BOTH, ONLY_REAL, ONLY_WHOLE, *sum(LOOPS.values(), [])])
    elsewhere = {"cast", "must_fit"}  # tests/whole
    missing = {name for name in {*steps.CALLS, *steps.OVER} - elsewhere if not re.search(rf"\b{name}\(", tried)}
    assert not missing, missing


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    test_nothing_is_missing()
    tried, kinds = 0, [(REAL, ONLY_REAL, "REAL")] + [(WHOLE.replace("KIND", kind), ONLY_WHOLE, "WHOLE") for kind in ("int8", "uint8", "int32")]
    for head, own, loops in kinds:
        found = list(parts(head, split(BOTH) + split(own), LOOPS[loops], 32))
        problem, _ = translate.together_in_lean(found)
        assert problem is None, problem
        tried += len(found)
        print(f"{head.splitlines()[0]}: {len(found)} steps, {sum(len(x[3]) for x in found)} inputs", flush=True)
    print(f"All {tried} steps mean the same in Lean, in our Python and in NumPy.")


if __name__ == "__main__":
    main()
