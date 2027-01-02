"""The translation into Lean has to say what the Python says, and its test has to notice if it doesn't."""

import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import check  # noqa: E402
import steps  # noqa: E402
import translate  # noqa: E402

ONE = "inputs = {'x': ('n',), 'y': ('n',), 'h': ('n', bool), 'm': ('k', 'n'), 'a': ()}\nbits = 16\n"
MANY = ONE + """
half = 1 / 2
def double(t): return t + t
def before(x, y, h, m, a):
    "Everything that a question can say, once."
    p = where(h, x, -y) * half + double(x) / 3 - a ** 2
    q = m @ x + m.sum(axis=1) * mean(y) + (m - m.max(-1, keepdims=True)).min(axis=-1)
    r = outer(q, p) * (m >= 0) + m.T[:, 0][None] + tril(m) - triu(m)
    top, last, count = -inf, x[0], 0.0
    for i, (s, skip) in enumerate(zip(x[::-1], h)):
        if not skip and s > top:
            top = s
            count = count + 1
        elif isnan(s):
            last = last - i
        last = y[-1] + last * 0.5
    for row in m:
        for v in row:
            a = maximum(a, abs(v))
    z = clip(r, -50, a) + sqrt(square(top)) + last + count + exp(minimum(a, 2) - 3) + 2 ** -abs(a)
    z = z + 1.5 ** a + sqrt(len(x)) + cumsum(x) + len(x) * ones(m.shape) + arange(x.shape[0]) + full(len(x), 2.5) + zeros_like(x)
    u = log(abs(a) + 1) if (a < 1 or a == 2) and isfinite(a) else 0.25
    w = any(h & ~(x > y)) | all(x != y) | isinf(a)
    return where(w, z * u, z / (1 + sum(square(q)))) + prod(x) + x @ y
after = before
"""
REFUSED = {
    "def before(x): return sort(x)": "sort()",
    "def before(x): return x[1]": "may be outside the table",
    "def before(x): return x[argmax(x)]": "argmax",
    "def before(x):\n    while sum(x) > 1: x = x / 2\n    return x": "while",
    "def before(x):\n    x[0] = 1\n    return x": "a change inside a table",
    "def before(x): return before(x)": "calls itself",
    "def before(x): return x + ones(3)": "together",
    "def before(x):\n    if sum(x) > 0: y = 1\n    return x + y": "no value here",
    "def before(x):\n    for v in x: t = v\n    return x + t": "changes nothing",
}
WHOLE_REFUSED = {
    "def before(x): return x / 2": "don't have",
    "def before(x): return x + 200": "no int8 number",
    "def before(x): return exp(x)": "don't have",
    "def before(x): return x.mean()": "don't have",
    "def before(x): return x + 0.5": "don't have",
}
# How many comparisons no input tried at the border. There < and <= give the same, or only differ if exp gives exactly 2^-12
HARMLESS = {"skip_masked_max": 1, "skip_masked_max_right": 1, "tiny_weights": 1, "softmax_of_half_squared": 2, "divide_at_the_end": 2}
# A wrong word in the translation, as a mistake in translate.py would make it
MISTAKES = [(" + ", " - "), (" * ", " + "), (" / ", " * "), ("sum n", "sum (n - 1)"), ("largest n", "smallest n"), ("larger", "smaller"),
            ("Calc.less", "atMost"), ("then", "then Calc.nan else if false then"), ("Calc.exp ", "Calc.exp2 "), (" - ", " + ")]  # fmt: skip
NUMBERS = """import Model.Asked
open ComputeProofs Asked
instance : Functions ℚ := ⟨fun _ => 1, fun _ => 1, fun _ => 0, fun _ => 0, fun _ => 1, fun x y => x ^ y.num, fun x => x.den == 1,
  fun x => x.den == 1 && x.num % 2 != 0⟩
def float : Ieee ℚ → Float
  | .real q => Calc.rat q | .minusZero => -0.0 | .inf => 1 / 0 | .minusInf => -1 / 0 | .nan => 0 / 0
def same (a : Ieee ℚ) (b : Float) : Bool := (float a).toBits == b.toBits || (float a).isNaN && b.isNaN
def all : List (Ieee ℚ) := [.real 0, .minusZero, .real 1, .real (-1), .real 2, .real (-4), .real (1 / 2), .inf, .minusInf, .nan]
def two (f : {F : Type} → [Calc F] → F → F → F) : Bool := all.all fun a => all.all fun b => same (f a b) (f (float a) (float b))
def asks (f : {F : Type} → [Calc F] → F → F → Bool) : Bool := all.all fun a => all.all fun b => f a b == f (float a) (float b)
/-- exp(0) = 1, log(1) = 0 and sqrt(1) = 1 are the only ordinary numbers that ℚ can try here. -/
def one (f : {F : Type} → [Calc F] → F → F) (at_ : List (Ieee ℚ)) : Bool := at_.all fun a => same (f a) (f (float a))
/-- Ordinary numbers only have a power in ℚ if the exponent is whole. -/
def powers : Bool := all.all fun a => all.all fun b =>
  (decide (0 < a.val) && b.val.den != 1) || same (Calc.pow a b) (Calc.pow (float a) (float b))
def special : List (Ieee ℚ) := [.minusZero, .inf, .minusInf, .nan]
#eval [two Calc.add, two Calc.sub, two Calc.mul, two Calc.div, two larger, two smaller, asks Calc.less, asks Calc.equal, asks atMost,
  one Calc.neg all, one Calc.abs all, one Calc.exp (.real 0 :: special), one Calc.exp2 (.real 0 :: special),
  one Calc.log (.real 1 :: .real 0 :: .real (-1) :: special), one Calc.log2 (.real 1 :: .real 0 :: .real (-1) :: special),
  one Calc.sqrt (.real 1 :: .real (-1) :: special), asks fun a _ => isNaN a, asks fun a _ => isInf a, asks fun a _ => isFinite a, powers]
"""


def test_numbers():
    """The exact numbers and Lean's 64-bit ones agree on everything that needs no rounding, also on -0."""
    with tempfile.TemporaryDirectory() as folder, check.alone():
        (Path(folder) / "Numbers.lean").write_text(NUMBERS, encoding="utf-8")
        lean, path = check.lean_home()
        worked, said = check.run(str(lean / "lean"), "Numbers.lean", folder=folder, LEAN_PATH=path)
    assert worked and said.count("true") == 20 and "false" not in said, said


def test_questions():
    for path in sorted((HERE / "questions").glob("*.py")):
        found = translate.claim_for(path.read_text(encoding="utf-8"))
        assert "claim" in found and len(never_tried(found)) <= HARMLESS.get(path.stem, 0), (path.name, found)


def test_whole():
    """Whole numbers. Lean runs the claim's own definitions here, and has to give exactly what Python gives."""
    for path in sorted((HERE / "whole").glob("*.py")):
        found = translate.claim_for(path.read_text(encoding="utf-8"))
        assert "claim" in found and not never_tried(found), (path.name, found)
    for code, why in WHOLE_REFUSED.items():
        found = without_list(translate.claim_for, f"bits = 'int8'\ninputs = {{'x': ('n',)}}\n{code}\ndef after(x): return x\n")
        assert why in found.get("problem", ""), (code, found)


def without_list(f, *given):
    """What the translation says on its own. The short list refuses most of this before, and the translation has to refuse it too."""
    listed = steps.check
    try:
        steps.check = lambda *_, **__: None
        return f(*given)
    finally:
        steps.check = listed


def never_tried(found):
    """Comparisons that no input decided. The general limits of the tests are always said, and fine."""
    return [x for x in found["missed"] if "was never" in x]


def test_claims():
    """The claims that came from a question are still its translation."""
    asked = [(x, x, False) for x in ("softmax_of_half_squared", "divide_at_the_end")]
    for name, question, within in (("tiny_weights", "tiny_weights", True), ("skip_masked_asked", "skip_masked", False), *asked):
        text = (HERE / f"questions/{question}.py").read_text(encoding="utf-8")
        claim = (HERE.parent / f"claims/{name}/Claim.lean").read_text(encoding="utf-8")
        assert translate.translate(text, within)[0].replace(" (F := F)", "") == claim.replace(" (F := F)", ""), name  # older claims leave out which numbers a comparison is about


def test_many():
    found = translate.claim_for(MANY)
    assert "claim" in found, found["problem"]


TABLES = {  # loops that keep a table, tables that are filled step by step, and directions of size 1
    'row state': '    t = zeros(m.shape[1])\n    for r in m: t = 0.5 * t + r\n    return t',
    'fill': '    y, = (zeros(len(x)),)\n    return y',
    'rows': '    y = zeros(m.shape)\n    t = zeros(m.shape[1])\n    for i in range(len(m)):\n        t = t + m[i]\n        y[i] = t * x[i]\n    return y',
    'outer': '    t = zeros((m.shape[1], m.shape[1]))\n    for r in m: t = t + outer(r, r)\n    return t @ m.T',
    'reshape': '    return (x.reshape(-1, 1) - x).reshape(len(x), 1, -1) * m.T.reshape(1, m.shape[1], len(x))',
    'cumsum': '    return cumsum(m, axis=0) + cumsum(m, axis=1)',
    'cumsum3': '    return cumsum(m.reshape(len(m), -1, 1) * m.reshape(len(m), 1, -1), axis=0)',
    'scalar in loop': '    y, = (x,)\n    z = zeros(len(x))\n    for i, v in enumerate(x):\n        z[i] = v * 2\n        z[i] = z[i] + 1\n    return z + sum(z)',
}
TABLES |= {  # one row less, and one more
    "shifted": "    return concatenate([zeros((len(m), 1)), cumsum(m[:, :-1], axis=1)], axis=1) + concatenate([m[1:], m[0][None]])",
    "steps": "    return (x[1:] - x[:-1]) ** 2",
    "last at the end": "    return concatenate([x[1:], x[-1].reshape(1)]) * x",
}
NO_TABLES = {  # mostly where NumPy changes a table that has another name too
    'alias': ('    y = zeros(len(x))\n    z = y\n    for i in range(len(x)): y[i] = x[i]\n    return z', 'another name'),
    'input': ('    for i in range(len(x)): x[i] = 1\n    return x', 'made with'),
    'alias of input': ('    y = x\n    for i in range(len(x)): y[i] = 1\n    return y', 'made with'),
    'rebound': ('    y = zeros(len(x))\n    y = x\n    for i in range(len(x)): y[i] = 1\n    return y', 'made with'),
    'view': ('    y = zeros(m.shape)\n    z = y.T\n    for i in range(len(m)): y[i] = m[i]\n    return z', 'another name'),
    'row view': ('    y = zeros(m.shape)\n    t = zeros(m.shape[1])\n    for i in range(len(m)):\n        y[i] = m[i]\n        t = y[i]\n    return y + t', 'another name'),
    'other size': ('    y = zeros(len(x))\n    for i in range(m.shape[1]): y[i] = 1\n    return y', 'counts a loop'),
    "two sizes": ("    return concatenate([x, x])", "Only one row"),
    "two less": ("    return x[2:]", "a part of a table"),
    "sizes that differ": ("    return x[1:] + x", "together"),
    'flat': ('    return m.reshape(-1)', 'size 1'),
    'constant place': ('    y = zeros(len(x))\n    y[0] = 1\n    return y', 'counts a loop'),
    'size changes': ('    t = 0.0\n    for r in m: t = t + r\n    return t', 'something else'),
}


def with_tables(body):
    return f"bits = 32\ninputs = {{'x': ('n',), 'm': ('n', 'd')}}\ndef before(x, m):\n{body}\ndef after(x, m):\n{body}\n"


def test_tables():
    for name, body in TABLES.items():
        found = translate.claim_for(with_tables(body))
        assert "claim" in found, (name, found["problem"])
    for name, (body, why) in NO_TABLES.items():
        try:
            without_list(translate.translate, with_tables(body))
        except translate.CantTranslate as problem:
            assert why in str(problem), (name, problem)
        else:
            raise AssertionError(name)


def test_refused():
    for code, why in REFUSED.items():
        found = without_list(translate.claim_for, f"bits = 16\ninputs = {{'x': ('n',)}}\n{code}\ndef after(x): return x\n")
        assert why in found.get("problem", ""), (code, found)


def test_notices():
    """Put a mistake into each translation. All of them have to be noticed, unless nothing changes."""
    tried, missed = 0, []
    for name in ("softmax_no_maximum", "skip_masked", "add_in_another_order_small"):
        claim, q, results, _ = translate.translate((HERE / f"questions/{name}.py").read_text(encoding="utf-8"))
        head, rest = claim[: claim.index("def before")], claim[claim.index("def before") :]
        end = rest.index("/-- Without rounding")
        for old, new in MISTAKES:
            places = [m.start() for m in re.finditer(re.escape(old), rest[:end])]
            for at in places[:2]:
                wrong = head + rest[:at] + new + rest[at + len(old) :]
                problem, *_ = translate.test(wrong, q, results)
                tried += 1
                if problem is None:
                    missed.append((name, old, new, rest[max(0, at - 60) : at + 40]))
    return tried, missed


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    test_numbers()
    test_questions()
    test_whole()
    test_claims()
    test_many()
    test_tables()
    test_refused()
    tried, missed = test_notices()
    assert all("(Calc.rat (0)))) +" in x[3] or "b k" in x[3] for x in missed), missed  # b + 0 and b - 0 are the same
    print(f"The translation agrees with Python, and {tried - len(missed)} of {tried} mistakes in it were noticed.")
    for x in missed:
        print("  missed:", *x)
