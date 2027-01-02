"""Ways that a reviewer found to get "proved" for something false. Each one has to be refused, or noticed.

    python tests/test_ways_around.py [--quick]     --quick leaves out what needs Lean
"""

import ast
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "tools"), str(HERE.parent / "loop")]
import loop  # noqa: E402
import rounding  # noqa: E402
import steps  # noqa: E402
import translate  # noqa: E402

ROW = "bits = 32\ninputs = {'x': ('n',)}\n"
INTS = "bits = 'int32'\ninputs = {'x': ('n',)}\n"
ADD_UP = "def before(x):\n    s = 0\n    for v in x: s = s + v\n    return s + maximum(0 - 100, 0)\n"
REFUSED = {  # a question whose two versions differ in rows of 200 numbers, and why it's refused
    "the loop's name is a constant too": (
        INTS + "i = 0\n" + ADD_UP + "def after(x):\n    s = 0\n    for i in range(len(x)): s = s + x[i]\n    return s + maximum(i - 100, 0)\n", "`i`"),
    "dropped after an if": (
        ROW + "t = 0.0\ndef before(x): return sum(x)\ndef after(x):\n    if sum(x) > 0: t = len(x)\n    return sum(x) + maximum(t - 100, 0)\n", "`t`"),
    "a local inf": (ROW + "def before(x): return sum(x)\ndef after(x):\n    for inf in x: s = inf\n    return sum(x) + 0 * inf\n", "`inf`"),
    "a local sum": (ROW + "def before(x): return sum(x)\ndef after(x):\n    for sum in x: y = sum\n    return sum(x)\n", "`sum`"),
    "a number or a row": (
        ROW + "def before(x): return sum(x)\ndef after(x):\n    y = x if sum(x) > 0 else 1.0\n    return sum(y)\n", "size depends on an if"),
    "not of Python's True": (ROW + "def before(x): return sum(x) + 1\ndef after(x): return sum(x) + where(~True, 1, 0)\n", "`~"),
    "not of a length": (ROW + "def before(x): return sum(x) + 1\ndef after(x):\n    short = len(x) < 100\n    return sum(x) + where(~short, 1, 0)\n", "`~"),
    "not of not": (ROW + "def before(x): return sum(x)\ndef after(x): return sum(x) + where(~(not x[0] > 1), 1, 0)\n", "`~"),
    "not of a flag": (
        ROW + "def before(x): return sum(x)\ndef after(x):\n    f = False\n    for v in x: f = True\n    return sum(x) + where(~f, 1, 0)\n", "`~"),
    "a function twice": (ROW + "def f(x): return sum(x) + 1\ndef before(x): return sum(x)\nafter = f\ndef f(x): return sum(x)\n", "twice"),
    "a constant twice": (ROW + "c = 1.0\ndef before(x): return sum(x) + c\nc = 2.0\ndef after(x): return sum(x) + 2.0\n", "twice"),
}
HIDDEN = "maximum(sum(ones_like(x)) - 1000, 0)"  # 0 in every table that was tried, and above 0 in longer ones
SAME = "def before(x): return x\n"
REFUSED |= {  # a second reader's
    "true as a number": ("bits = 'int32'\ninputs = {'a': ('n', bool)}\ndef before(a): return where(~max(a), 1, 0)\ndef after(a): return 1\n", "true and false"),
    "adding Python's true": (INTS + "def before(x): return (len(x) > 1) + (len(x) > 1)\ndef after(x): return where(len(x) > 1, 1, 0)\n", "Python's own true"),
    "whole numbers wrap around": ("bits = 32\ninputs = {'b': ('n', bool)}\ndef before(b): return sum(b) * 2.0**55\ndef after(b): return sum(b) * 2**55\n", "wrap around"),
    "a sum of large ones": ("bits = 32\ninputs = {'b': ('n', bool)}\ndef before(b): return sum(b) * 2.0**55\ndef after(b): return sum(where(b, 2**55, 0))\n", "too large"),
    "no minus zero": ("bits = 32\ninputs = {'b': ('n', bool)}\ndef before(b): return 1 / -(sum(b) * 1.0)\ndef after(b): return 1 / -sum(b)\n", "no -0"),
    "its own range": (ROW + "def range(n): return arange(n)[:1000]\n" + SAME + "def after(x): return x\n", "`range` already means"),
    "its own zeros": (ROW + "def zeros(x): return x\n" + SAME + "def after(x): return x\n", "`zeros` already means"),
    "a second name": (ROW + SAME + f"def after(x):\n    y = zeros(len(x))\n    y, z = x, 0\n    for i in range(len(x)): y[i] = y[i] + {HIDDEN}\n    return x\n", "another name"),
    "a second name by a loop": (ROW + SAME + "def after(x):\n    t = 0.0\n    y = zeros(len(x))\n    for y in x: t = t + y\n    for i in range(len(x)): y[i] = 1.0\n    return x\n", "nothing from outside"),
    "a name with a kind": (ROW + SAME + "def after(x):\n    y: float = x\n    return y\n", "annassign"),
    ":= outside": (ROW + f"def f(x): return x + {HIDDEN}\n" + SAME + "def after(x): return x\nc = [after := f, 1.0][1]\n", "namedexpr"),
    "two cuts": ("bits = 32\ninputs = {'x': ('n',)}\ndef before(x): return len(x[1:][1:])\ndef after(x): return len(x) - 2\n", "cuts a table twice"),
    "keepdims of a number": ("bits = 32\ninputs = {'x': ('n', 'n')}\ndef before(x): return x + max(x, axis=1)\n"
                             "def after(x): return x + max(x, axis=1, keepdims=not not maximum(sum(ones_like(x)) - 100000, 0))\n", "keepdims"),
}
NEAR = "def near(y): return maximum(1 - abs(y - 1.3 - 0.07123) / 0.000001, 0)\n"  # 0 for every y but 1.37123
LAST = "def f(a): return cumsum(cumsum(cumsum(cumsum(a))))\n"
REFUSED |= {  # a third reader's
    "sums of sums of whole numbers": (ROW + LAST + "def before(x): return x * f(f(arange(len(x))))\ndef after(x): return x * f(f(arange(len(x)) * 1.0))\n", "wrap around"),
    "a large sum of places": (ROW + "def before(x): return x * sum(arange(len(x)) * 2**20)\ndef after(x): return x\n", "wrap around"),
    "not of or": (ROW + "def before(x): return x\ndef after(x): return where(~((len(x) > 4*4*4*4) or (x[0] > 0)), 0 * x, x)\n", "`~"),
    "a complex number": (ROW + "def before(x): return x\ndef after(x): return x * where(isnan((4*4*4*4 - len(x)) ** 1.5), 2.0, 1.0)\n", "complex"),
    "a loop that never runs": (ROW + "def before(x): return sum(x)\ndef after(x):\n    s = 0\n    for v in x[1:]: s = s + abs(v)\n    return sum(x) / -s\n", "no -0"),
    "the sign of the largest": (ROW + "def before(x): return 1 / max(x)\ndef after(x): return 1 / max(x[::-1])\n", "0 or -0"),
    "the sign of a cumsum": (ROW + "def before(x): return 1 / cumsum(x)\ndef after(x): return 1 / cumsum(x)\n", "0 or -0"),
    "Python's own numbers": (INTS + "def before(x): return x\ndef after(x):\n    c = 2**30 if x[0] > 0 else 2**30\n    return x + (c * 4 // 4)\n", "never wrap around"),
    "a length that wraps": ("bits = 'int32'\ninputs = {'x': (3,)}\ndef before(x): return x * (len(x) * 2**30 // 3)\ndef after(x): return x * 2**30\n", "the chip does"),
    "+= on an input": ("bits = 32\ninputs = {'y': ()}\n" + NEAR + "def before(y): return y\ndef after(y):\n    z = y\n    z += near(y)\n    return y\n", "may be an input"),
    "is": (ROW + "def before(x): return x\ndef after(x): return x if x is x else 2 * x\n", "can't use is"),
}
ONE_NUMBER = "bits = 64\ninputs = {'s': ()}\n" + NEAR + "def u(s): return s - 1.25 - 0.0703125\n"
FOURTH = [  # a fourth reader's: these got past the translation, and made us write the short list
    "bits = 'uint8'\ninputs = {'x': ('n',)}\ndef before(x): return where(x < -len(x), 1, 0 * x)\ndef after(x): return where(x < 0 * x - len(x), 1, 0 * x)\n",
    INTS + "def before(x): return x * 2.0\ndef after(x): return x * 2\n",
    INTS + "def before(x): return x + (x > 0)\ndef after(x): return x + where(x > 0, 1, 0 * x)\n",
    "bits = 'int8'\ninputs = {'x': ('n',)}\ndef before(x): return where(len(x) > 100, x, 0)\ndef after(x): return x\n",
    "bits = 64\ninputs = {'x': ('n',), 's': ()}\ndef before(x, s): return x ** s\ndef after(x, s): return x ** (s * ones(len(x)))\n",
    ONE_NUMBER + "def before(s): return s\ndef after(s):\n    y = where(s > 0, s, s / 2)\n    z = y\n    z += near(s)\n    return y\n",
    ONE_NUMBER + "def before(s): return s\ndef after(s):\n    z = 0.0\n    for i in range(3):\n        z += near(s)\n        z = s\n    return s\n",
    "bits = 64\ninputs = {'x': (3,)}\ndef before(x): return sum(x)\ndef after(x):\n    f = x[0] > 0\n    t = 0.0\n    for v in x:\n"
    "        t = t + where(~f, v, 0)\n        f = not (x[1] > 0.5)\n    return t\n",
    ONE_NUMBER + "def before(s): return 1 / clip(1.0, 1, maximum(u(s), u(s) / -1))\ndef after(s): return 1 / clip(1.0, 1, abs(u(s)))\n",
    "bits = 64\ninputs = {'x': ('n',)}\ndef before(x): return 1 / abs(x)\ndef after(x):\n    y = zeros(len(x))\n    for i in range(len(x)): y[i] = maximum(x[i], x[i] / -1)\n    return 1 / y\n",
    ONE_NUMBER + "def before(s): return 1 / (u(s) / -1)\ndef after(s): return 1 / sum(u(s) / -1)\n",
    # a fifth one's: adding up over no direction, and a condition that is only true with rounding
    ONE_NUMBER + "def before(s): return 1 / sum(reshape(-u(s), 1), axis=())\ndef after(s): return 1 / reshape(-u(s), 1)\n",
    ONE_NUMBER + "def applies(s): return (s < 1) | (1000 + abs(u(s)) == 1000)\ndef before(s): return where(s < 1, 0.0, abs(u(s)) * 1e17)\ndef after(s): return 0.0 * (s < 1)\n",
    # a sixth one's: a table that may be the caller's, NumPy's dot, which leaves out infinity times 0, and a number that NumPy rounds
    "bits = 64\ninputs = {'x': ('n',)}\ndef g(y, w):\n    if not (w[0] > 1.32031 and w[0] < 1.32032): y = zeros(len(w))\n"
    "    for i in range(len(w)): y[i] = 7.0\n    return sum(y) * 0.0\ndef before(x): return x\ndef after(x):\n    t = g(x, x)\n    return x + t\n",
    "bits = 64\ninputs = {'m': ('k', 'n'), 'x': ('n',)}\ndef before(m, x): return dot(m, x)\ndef after(m, x): return m @ x\n",
    "bits = 64\ninputs = {'x': ()}\ndef before(x): return where((x == 2**53) & (x == 9007199254740993), 1.0, 0.0)\ndef after(x): return 0.0 * x\n",
    # a seventh one's: the same numbers, worked out and not written, also in a constant and with decimal numbers
    "bits = 64\ninputs = {'x': ()}\ndef applies(x): return (x < 1) | ((x == 2**53) & (x == 2**53 + 1))\ndef before(x): return x\ndef after(x): return minimum(x, 1)\n",
    "bits = 64\ninputs = {'x': ()}\nc = 2**53 + 1\ndef applies(x): return (x < 1) | ((x == 2**53) & (x == c))\ndef before(x): return x\ndef after(x): return minimum(x, 1)\n",
    "bits = 64\ninputs = {'x': ()}\ndef applies(x): return (x < 1) | ((x == 2.0**53) & (x == 2.0**53 + 1.0))\ndef before(x): return x\ndef after(x): return minimum(x, 1)\n",
    "bits = 64\ninputs = {'x': ()}\ndef before(x): return where(x > 0, 2**90 + 2**36, x) - 2.0**90\ndef after(x): return where(x > 0, 2.0**36, x - 2.0**90)\n",
    "bits = 64\ninputs = {'x': ('n',), 'f': (bool,)}\ndef before(x, f): return where(f, x, 0)\ndef after(x, f): return where(~f, 0, x)\n",
]
# A claim that no input can reach, since `applies` is only true with rounding
NEVER = ("bits = 32\ninputs = {'x': ('n',), 's': ()}\ndef applies(x, s): return s * 0 + 0.1 + 0.2 == 0.30000000000000004\n"
         f"def before(x, s): return x\ndef after(x, s): return x + {HIDDEN}\n")
# A mistake in the translation that only shows in long rows: it has to be seen
LONG = ROW + "def before(x): return sum(x) + maximum(len(x) * 1.0 - 100, 0)\ndef after(x): return sum(x) + maximum(len(x) * 1.0 - 100, 0)\n"
LONG_INTS = LONG.replace("32", "'whole'").replace(" * 1.0", "")
ORDER = '''bits = 16
loops = {"n": 1}
inputs = {"small": (0, 1, "n"), "large": (0, 1000, "n")}
def kernel(large, small): return large * 0.1 + 0 * small
'''


def test_refused():
    """The short list refuses them, and the translation would too if the list let them through."""
    listed = steps.check
    for text in FOURTH:
        try:
            translate.translate(text)
        except steps.NotSupported:
            continue
        raise AssertionError(f"translated: {text}")
    for name, (text, why) in REFUSED.items():
        for check in (listed, lambda *_, **__: None):
            steps.check = check
            try:
                translate.translate(text)
            except ValueError as problem:
                assert check is listed or why in str(problem), (name, problem)
            else:
                raise AssertionError(f"{name}: translated")
            finally:
                steps.check = listed


def test_places():
    """The claim's own names for places are never the name of a size or an input."""
    claim = translate.translate("bits = 32\ninputs = {'x': ('i0',)}\ndef before(x): return x\ndef after(x): return x * 2\n")[0]
    assert "∀ i0_ < i0, " in claim and "∀ i0 <" not in claim
    claim = translate.translate("bits = 'int32'\ninputs = {'x': ('n',), 'i0': ()}\ndef before(x, i0): return x + i0\ndef after(x, i0): return x\n")[0]
    assert "∀ i0_ < n, Whole" in claim


def test_each():
    """Where every number counts for itself, the claim says so."""
    text = "bits = 32\nerror = 0.01\neach = True\ninputs = {'x': ('n',)}\ndef before(x): return x\ndef after(x): return where(abs(x) < 0.001 * max(abs(x)), 0, x)\n"
    assert "∃" not in translate.translate(text, within=True)[0] and "∃ j0" in translate.translate(text.replace("each = True\n", ""), within=True)[0]


def test_variants():
    """A difference can't hide behind a large number or one side of a where(): a wrong translation there is seen in a variant."""
    hidden = ROW + f"def before(x): return where(HIDDEN > 0, cumsum(x), 0)\ndef after(x): return where(x[0] == 123456, x[::-1], x)\n".replace("HIDDEN", HIDDEN)
    texts = [q.text for _, q, _ in translate.variants(hidden)]
    assert len(texts) >= 8 and any("- 2, 0)" in x for x in texts) and any("x[::-1], x[::-1]" in x for x in texts), texts
    assert any("1000 and more" in x for x in translate.inputs(translate.translate(hidden)[1])[1])


def test_long_rows():
    """Every size gets long rows too. So a translation that leaves out the length of a long row isn't right."""
    for text in (LONG, LONG_INTS):
        q = translate.translate(text)[1]
        assert max(len(given["x"]) for _, given in translate.inputs(q)[0]) > 100
    small = translate.translate(LONG.replace("bits", "sizes = {'n': 8}\nbits", 1))[1]
    assert max(len(given["x"]) for _, given in translate.inputs(small)[0]) == 8


def test_names_of_a_kernel():
    """A kernel gets each input by its name, in any order."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "order.py"
        for text in (ORDER, ORDER.replace("large, small", "small, large")):
            path.write_text(text, encoding="utf-8")
            found = rounding.answer(path, 1, quick=True)
            assert found["worst found"] > 0.01, found  # 1,000 times a rounded 0.1


def test_kernel_in_python():
    """Every kernel is also run as plain Python, and a tool that reads it in another way notices."""
    for path in sorted((HERE / "rounding").glob("*.py")):
        assert rounding.answer(path, 1, quick=True)["verdict"] != "error", path
    plain = rounding.Question.exp
    try:
        rounding.Question.exp = lambda self, a: plain(self, a) + 1e-3
        assert "another way" in rounding.answer(HERE / "rounding/attention.py", 1, quick=True).get("why", "")
    finally:
        rounding.Question.exp = plain


def renamed(text, names):
    """The same question, with other names for what its functions calculate."""
    class Other(ast.NodeTransformer):
        def visit_FunctionDef(self, code):
            own = [a.arg for a in code.args.args]
            new = [x.id for x in ast.walk(code) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)]
            self.names = dict(zip(dict.fromkeys(x for x in new if x not in own), names))
            return self.generic_visit(code)

        def visit_Name(self, x):
            return ast.Name(self.names.get(x.id, x.id), x.ctx) if hasattr(self, "names") else x

    tree = Other().visit(ast.parse(text))
    return ast.unparse(tree)


def test_names():
    """Names that Lean or our own translation also use don't change what a question says."""
    odd = ["fun_", "s", "i", "k", "loop", "n1", "e1", "test", "F", "Calc", "list", "Claim", "h", "x1", "total_", "base", "rat", "s1", "i2", "k3"]
    for name in ("skip_masked", "softmax_of_half_squared", "divide_at_the_end", "tiny_weights"):
        text = (HERE / f"questions/{name}.py").read_text(encoding="utf-8")
        for names in (odd, odd[::-1]):
            other = renamed(text, [x for x in names if x not in ("n",)])
            claim, q, results, _ = translate.translate(other)
            yield name, claim, q, results


def test_assumed_facts():
    """A fact that nobody proved is part of the verdict, not a note at the end."""
    said = rounding.in_words({"verdict": "proved if", "limit": 0.1, "rel": 0.1, "abs": 0, "tried": 1, "worst found": 0, "facts": ["x is small"]})
    assert said.startswith("PROVED, IF THIS IS TRUE: x is small") and "Then the answer" in said


def test_words_of_a_claim():
    """The plain words belong to the claim. Nobody can change them during a run."""
    with tempfile.TemporaryDirectory() as folder:
        run = Path(folder)
        (run / "claim").mkdir()
        (run / "claim/Claim.lean").write_text("def Claim : Prop := True\n", encoding="utf-8")
        (run / "claim/claim.toml").write_text('says = "Almost nothing."\n', encoding="utf-8")
        for began, fine in ((loop.fingerprints(run / "claim"), True), ({"fingerprint": loop.fingerprints(run / "claim")["fingerprint"]}, True)):
            (run / "run.json").write_text(json.dumps({"claim": loop.ASKED} | began), encoding="utf-8")
            assert loop.same_claim(run) and fine
        (run / "run.json").write_text(json.dumps({"claim": loop.ASKED} | loop.fingerprints(run / "claim")), encoding="utf-8")
        (run / "claim/claim.toml").write_text('says = "Everything."\n', encoding="utf-8")
        try:
            loop.same_claim(run)
        except SystemExit as problem:
            assert "words" in str(problem)
        else:
            raise AssertionError("other words, and nobody noticed")


def test_with_lean():
    LIMITED = "bits = 64\nsizes = {'n': 2}\ninputs = {'x': ('n',)}\ndef before(x): return sum(x)\ndef after(x): return where(len(x) > 2, 0.0, sum(x))\n"
    assert "Only for n up to 2" in translate.translate(LIMITED)[3]
    about = translate.translate("bits = 'int8'\ninputs = {'x': ('n',)}\ndef applies(x): return all(x > 0)\ndef before(x): return x\nafter = before\n")[1].about()
    assert all(x in about for x in ("the smallest number by -1", "all bits or more", "nothing wraps around in it")), about
    listed = steps.check
    try:  # the list refuses it, and without the list the test notices
        steps.check = lambda *_, **__: None
        claim, q, results, _ = translate.translate(NEVER)
        assert "no to every input" in translate.test(claim, q, results)[0]
    finally:
        steps.check = listed
    # A claim that keeps a table the wrong way around on a side that no input reaches
    claim, q, results, _ = translate.translate(ROW + "def before(x): return where(x[0] == 1234567.5, x[::-1], x)\ndef after(x): return x\n")
    plain = translate.Function.part
    try:
        translate.Function.part = lambda self, x, names: self.value(x.value, names) if isinstance(x.slice, translate.ast.Slice) else plain(self, x, names)
        wrong = translate.translate(q.text)
        assert "variant" in (translate.test(wrong[0], wrong[1], wrong[2])[0] or ""), "a mistake on a hidden side wasn't noticed"
    finally:
        translate.Function.part = plain
    for name, claim, q, results in test_names():
        problem, count, _ = translate.test(claim, q, results)
        assert problem is None and count, (name, problem)
    for text in (LONG, LONG_INTS):
        claim, q, results, _ = translate.translate(text)
        problem, count, _ = translate.test(claim, q, results)
        assert problem is None and count, problem
        for old in ("100", "-100"):
            if old in claim:
                wrong = claim.replace(f"({old})", f"({old}1)")
                assert wrong != claim and translate.test(wrong, q, results)[0], "a limit of 1001 instead of 100 wasn't noticed"
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "order.py"
        path.write_text(ORDER, encoding="utf-8")
        found = rounding.answer(path, 1)
        assert found["verdict"] == "proved" and found["limit"] >= found["worst found"] > 0.01, found


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    bad = 0
    for name, test in list(globals().items()):
        if name.startswith("test_") and not (name == "test_with_lean" and "--quick" in sys.argv):
            try:
                list(test() or ())
            except (AssertionError, AttributeError, KeyError, TypeError) as problem:
                bad += 1
                print(f"{name}: {type(problem).__name__} {str(problem)[:300]}")
    assert not bad
    print(f"{len(REFUSED) + len(FOURTH)} questions with a hidden difference are refused, and the other ways around are closed too.")
