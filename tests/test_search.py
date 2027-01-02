"""The search has to agree with what Lean settled, and refuse questions that do more than calculate."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import whole  # noqa: E402
from search import ask, joined, load, search  # noqa: E402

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


WHOLE = {
    "cast_there_and_back": "nothing found", "cast_too_narrow": "broken", "cast_high_half": "nothing found", "add_in_fewer_bits": "broken",  # worked out by hand
    "everything_unlimited": "nothing found",
    "avg_or_form": "broken",  # a + b wraps around, and the new version is the better one
    "cancel_times_2": "broken",
    "cancel_if_it_fits": "nothing found",
    "divide_twice": "nothing found",
    "divide_twice_wraps": "broken",
    "cancel_times_2_strict": "nothing found",
    "everything": "nothing found",
    "everything_strict": "nothing found",
    "reorder_strict": "broken",
    "mask_for_rest": "nothing found",
    "move_to_other_side": "broken",
    "shift_for_c_division": "broken",
    "shift_for_floor": "nothing found",
    "sum_times_2": "nothing found",
}


def test_whole():
    texts = {path.stem: path.read_text(encoding="utf-8") for path in (HERE / "whole").glob("*.py")}
    assert set(texts) == set(WHOLE)
    with ThreadPoolExecutor(2) as pool:
        for name, found in zip(texts, pool.map(ask, texts.values())):
            assert found["verdict"] == WHOLE[name], (name, found)


def test_casts():
    """A cast keeps what NumPy keeps, for each pair of kinds. Only words that name a kind are allowed, and inputs fit into theirs."""
    kinds = [x for x in whole.KINDS if x != "whole"]
    random = np.random.default_rng(0)
    for a in kinds:
        q = load(f'bits = "whole"\ninputs = {{"x": ("n", "{a}"), "y": ("n", "uint8")}}\nsizes = {{"n": 40}}\ndef before(x, y): return x\ndef after(x, y): return x\n')
        for _ in range(30):
            given = q.draw(random)
            assert all(q.kinds[x].wrap(int(v)) == v for x in given for v in given[x].ravel()), (a, given)
            x = np.array([int(v) for v in given["x"]], a)
            for b in kinds:
                for word, right in (("cast", [int(v) for v in x.astype(b)]), ("must_fit", [int(v) if int(x.astype(b)[i]) == int(v) else None for i, v in enumerate(x)])):
                    found = whole.words(whole.Free)[word](given["x"], b)
                    assert [None if v != v else int(v) for v in np.asarray(found).ravel().tolist()] == right, (word, a, b, given["x"])
    for a, b in ((-(2**63), 3), (2**63 - 1, -2), (-(2**63), -1), (2**64 - 1, 7), (-7, 2), (7, -2), (-8, 2)):
        right = abs(a) // abs(b) * (1 if (a < 0) == (b < 0) else -1)
        for word, x in (("divide_toward_0", right), ("rest_toward_0", a - right * b)):
            assert int(whole.words(whole.Free)[word](a, b)) == x, (word, a, b)
    start = 'bits = "whole"\ninputs = {"x": ("n", "int8")}\ndef before(x): return x\ndef after(x): return '
    for bad in (start + "cast(x, 'whole')", start + "cast(x, 'float')", start + "cast(x, x)", (start + "x").replace('"whole"', '"int32"'), 'bits = "int8"\ninputs = {"x": ()}\ndef before(x): return x\ndef after(x): return cast(x, "int8")'):
        try:
            found = load(bad).search(1)
        except (TypeError, ValueError):
            continue
        raise AssertionError((bad, found))


NO_ANSWER = {  # mostly found by a reviewer: kind, overflow, inputs, names, old and new version, and what is right
    'and in applies': ('int32', 'wraps', "{'x':(),'y':()}", 'x,y', 'return x % y', 'return x\ndef applies(x, y):\n    return 0 <= x // y and x // y <= 0', 'nothing found'),
    'true + true': ('int32', 'wraps', "{'h':(bool,),'g':(bool,)}", 'h,g', 'return h + g', 'return h | g', 'nothing found'),
    'true * true': ('int32', 'wraps', "{'h':(bool,),'g':(bool,)}", 'h,g', 'return h * g', 'return h ^ g', 'broken'),
    'guard removed': ('int32', 'wraps', "{'x':(),'y':()}", 'x,y', 'return where(y != 0, x // y > 3, False)', 'return x // y > 3', 'broken'),
    'x+1<x strict': ('int32', 'no answer', "{'x':()}", 'x', 'return False', 'return x + 1 < x', 'broken'),
    'x+1>x strict': ('int32', 'no answer', "{'x':()}", 'x', 'return x + 1 > x', 'return True', 'nothing found'),
    'x+1>x wraps': ('int32', 'wraps', "{'x':()}", 'x', 'return x + 1 > x', 'return True', 'broken'),
    'flip unsigned': ('uint8', 'no answer', "{'x':()}", 'x', 'return where(x > 5, ~x, x)', 'return where(x > 5, 0, x)', 'broken'),
    '+= wraps 1': ('int32', 'wraps', "{'a':(),'b':()}", 'a,b', 'return (a & b) + ((a ^ b) >> 1)', 'a += b\n    return a >> 1', 'broken'),
    '+= wraps 2': ('int32', 'wraps', "{'a':(),'b':()}", 'a,b', 'return (a + b) >> 1', 'a += b\n    return a >> 1', 'nothing found'),
    'alias': ('int32', 'wraps', "{'x':()}", 'x', 'y = x\n    x += 1\n    return y', 'return x', 'nothing found'),
    'dot strict': ('int8', 'no answer', "{'x':('n',),'y':('n',)}", 'x,y', 'return dot(x, y)', 'return sum(x * y)', 'nothing found'),
    'bool input': ('int8', 'wraps', "{'h':(bool,)}", 'h', 'return (h*100 + h*100) // 2', 'return h*100', 'broken'),
    '1 // bool': ('int32', 'wraps', "{'h':(bool,)}", 'h', 'return 1 // (h*1)', 'return 1', 'nothing found'),
    'len': ('int8', 'wraps', "{'x':('n',)}", 'x', 'return len(x)*100//100', 'return len(x)', 'broken'),
    'range': ('int8', 'wraps', "{'x':('n',)}", 'x', 't = 0\n    for i in range(len(x)): t = t + i*100//100\n    return t', 't = 0\n    for i in range(len(x)): t = t + i\n    return t', 'broken'),
    'sizes compare': ('int32', 'wraps', "{'x':('n',)}", 'x', 'return where(len(x) < 5, x[0], 0)', 'return where(len(x) <= 4, x[0], 0)', 'nothing found'),
    'bool minus': ('int32', 'wraps', "{'h':(bool,)}", 'h', 'return where(h*1 - 1 < 0, 1, 0)', 'return 1 - h*1', 'nothing found'),
    'large whole': ('whole', 'wraps', "{'x':()}", 'x', 'return x', 'return where(x > 2000000, 0, x)', 'broken'),
    'mask whole': ('whole', 'wraps', "{'x':()}", 'x', 'return x', 'return x & 4194303', 'broken'),
    'const': ('int8', 'wraps', "{'x':()}", 'x', 'return x < 200', 'return True', 'error'),
    'sizes 64': ('int32', 'wraps', "{'x':('n',)}", 'x', 'return sum(x)', 'return sum(x) if len(x) < 5 else 0', 'broken'),
    'free': ('int32', 'wraps', "{'x':()}", 'x', 'return free(x)', 'return x + 1', 'nothing found'),
    'and': ('int32', 'wraps', "{'x':(),'y':()}", 'x,y', 'return where((y != 0) and (x // y > 3), 1, 0)', 'return where(y != 0, where(x // y > 3, 1, 0), 0)', 'nothing found'),
    'if missing': ('int32', 'wraps', "{'x':(),'y':()}", 'x,y', 'return 1 if x // y > 3 else 0', 'return where(x // y > 3, 1, 0)', 'error'),
    'all': ('int32', 'wraps', "{'x':('n',),'y':()}", 'x,y', 'return all(x // y > 3)', 'return min(x // y) > 3', 'nothing found'),
    'bool table out': ('int32', 'wraps', "{'x':('n',)}", 'x', 'return ~(x > 3)', 'return x <= 3', 'nothing found'),
    'int8 inputs kind int': ('int32', 'wraps', "{'x':('n',)}", 'x', 'return where(x == max(x), 1, 0).sum()', 'return sum((x == max(x)) * 1)', 'nothing found'),
}


def test_no_answer():
    """"No answer" has to go through comparisons, and every step has to wrap around, also +=, len and true * 100."""
    for name, (kind, overflow, inputs, names, before, after, right) in NO_ANSWER.items():
        text = f"bits = {kind!r}\noverflow = {overflow!r}\nsizes = {{'n': 64}}\ninputs = {inputs}\ndef free(x): return x + 1\n"
        try:
            found = load(f"{text}def before({names}):\n    {before}\ndef after({names}):\n    {after}\n").search(4)["verdict"]
        except (TypeError, ValueError):
            found = "error"
        assert found == right, (name, found)


REVIEWED = {  # from another reviewer: what's right, and the question
    "dot_small": ("nothing found", """bits = "int8"
inputs = {"x": (2,), "y": (2,)}
def before(x, y): return sum(x * y) > 5
def after(x, y): return x.dot(y) > 5
"""),
    "dot_method": ("nothing found", """bits = "int32"
inputs = {"x": ("n",), "y": ("n",)}
def before(x, y): return x.dot(y)
def after(x, y): return sum(x * y)
"""),
    "view_write": ("nothing found", """bits = 32
inputs = {"x": ("n",)}
def applies(x): return all(isfinite(x))
def before(x):
    y = zeros(len(x)) + x
    y[0] = 0
    return y
def after(x):
    y = zeros(len(x)) + x
    first = y[:1]
    first[0] = 0
    return y
"""),
    "mean_self": ("nothing found", """bits = 16
inputs = {"x": (2,)}
def applies(x): return all(isfinite(x))
def before(x): return x[0] / 2 + x[1] / 2
def after(x): return mean(x)
"""),
    "max_list_nan": ("broken", """bits = 32
inputs = {"a": (), "b": ()}
def before(a, b): return max([a, b])
def after(a, b): return where(a > b, a, b)
"""),
    "avg_guard": ("broken", """bits = 16
inputs = {"a": (), "b": ()}
def applies(a, b): return 0 <= a <= 50000 and 0 <= b <= 50000
def before(a, b): return a / 2 + b / 2
def after(a, b): return (a + b) / 2
"""),
    "avg32": ("broken", """bits = 16
inputs = {"x": (4,)}
def applies(x): return all(abs(x) <= 30000)
def before(x): return sum(x / 4)
def after(x): return sum(x) / 4
"""),
    "uniform_guard": ("broken", """bits = "int32"
inputs = {"x": ()}
def applies(x): return 0 <= x < 65536
def before(x): return x // 7
def after(x): return (x * 9363) >> 16
"""),
    "matmul32": ("nothing found", """bits = 32
inputs = {"a": (3,), "b": (3,)}
def before(a, b): return einsum("i,i->", a, b)
def after(a, b): return a @ b
"""),
    "store_loop": ("nothing found", """bits = "int32"
inputs = {"x": ("n",)}
def before(x): return x * 2
def after(x):
    y = zeros(len(x))
    for i in range(len(x)):
        y[i] = x[i] * 2
    return y
"""),
    "wrap_const": ("nothing found", """bits = "int8"
inputs = {"x": ("n",)}
def before(x): return sum(x) + x.size * 50
def after(x): return sum(x) + len(x) * 50
"""),
    "trunc_int": ("nothing found", """bits = 32
inputs = {"x": ()}
def before(x): return where(x >= 0, floor(x), ceil(x))
def after(x): return int(x)
"""),
    "err0": ("nothing found", """bits = 32
error = 0
inputs = {"x": (), "y": ()}
def before(x, y): return x * y
def after(x, y): return y * x
"""),
    "relu_max_wrong": ("error", """bits = 32
inputs = {"x": ()}
def before(x): return x
def after(x): return max(x, 0)
"""),
    "any_gen_wrong": ("error", """bits = 32
inputs = {"x": ("n",)}
def before(x): return 1.0 if any(v > 0 for v in x) else 0.0
def after(x): return 1.0
"""),
    "max_initial_before": ("error", """bits = 32
inputs = {"x": ("n",)}
def before(x): return max(x, initial=0)
def after(x): return max(x)
"""),
    "sum_where": ("error", """bits = "int32"
inputs = {"x": ("n",), "h": ("n", bool)}
def before(x, h): return sum(where(h, x, 0))
def after(x, h): return sum(x, where=h)
"""),
}


def test_reviewed():
    """Writing to a part of a table, sizes up to a limit that `applies` names, NaN in a list, and words that Python and NumPy read differently."""
    for name, (right, text) in REVIEWED.items():
        try:
            q = load(text)
            found = (q.search(6) if isinstance(q.bits, str) else search(text, 6))["verdict"]
        except ValueError:
            found = "error"
        assert found == right, (name, found)


def test_what_was_tried():
    """The answer shows which numbers were tried, and counts no input twice."""
    found = search("bits = 32\ninputs = {'k': (int,)}\ndef before(k): return k\ndef after(k): return abs(k)\n", 2)
    assert found["inputs"] == 5 and found["numbers tried"] == {"k": (0, 4)} and "k below 0" in found["not covered"]
    found = search("bits = 32\ninputs = {'b': (), 'c': ()}\ndef applies(b, c): return b == c\ndef before(b, c): return 1 + (b - c)\ndef after(b, c): return (1 + b) - c\n", 3)
    assert found["inputs"] > 100 and found["forgiven"] and found["left out"]


def test_named_sizes():
    """A question that names a number needs rows that are longer than it, also if nobody gave `sizes`."""
    for start, end in (("sum(x)", "sum(x * (arange(len(x)) < 8))"), ("sum(x[:, :64], axis=1)", "sum(x[:, :32], axis=1)")):
        shape = "('n', 'm')" if "axis" in start else "('n',)"
        found = search(f"bits = 32\ninputs = {{'x': {shape}}}\ndef before(x): return {start}\ndef after(x): return {end}\n", 8)
        assert found["verdict"] == "broken", found


STOPS = PLAIN.replace("bits = 16", "bits = 16\nstops_at_largest = True") + "def after(x): return "
MEASURED = {  # on Intel's NPU, which gives its largest number where others give infinity
    ("x * 2", 60000): 65504,
    ("outer(x, x)[0] * 0.001", 300): 65.5,
    ("outer(x, x)[0]", 300): 65504,
    ("prod(x * ones(2)) * 0.001 * ones(1)", 300): 65.5,
    ("float(x[0]) * float(x[0]) * 0.001 * ones(1)", 300): 65.5,
    ("sum(x * 200 * ones(2)) * ones(1)", 300): 65504,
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


TIES = {  # wrong only where two numbers are exactly equal, or in one number beside a shaky one
    "rounding up as down plus 1": ("bits = 32\ninputs = {'n': (int,), 'k': (int,)}\ndef applies(n, k): return (k > 0) & (n > 0)\n", "n, k",
                                   "ceil(n / k)", "floor(n / k) + 1"),
    "above instead of at least": ("bits = 32\ninputs = {'q': (), 'k': ()}\n", "q, k", "where(q * k >= 1, 1.0, 0.0)", "where(q * k > 1, 1.0, 0.0)"),
    "the largest at a limit": ("bits = 16\ninputs = {'x': ('n',), 'a': (), 'b': ()}\n", "x, a, b", "where(max(x) > 1, a, b)", "where(max(x) >= 1, a, b)"),
    "beside a shaky number": ("bits = 64\neach = True\ninputs = {'x': ()}\ndef applies(x): return (abs(x) < 1000) & (abs(x) > 0.001)\n", "x",
                              "stack([x * 3, (x * 3 + 1e17) - 1e17])", "stack([x * 3.5, (x * 3 + 1e17) - 1e17])"),
}


def test_no_longer_missed():
    for name, (about, names, before, after) in (MISSED | TIES).items():
        found = ask(f"{about}def before({names}): return {before}\ndef after({names}): return {after}\n")
        assert found["verdict"] == "broken", (name, found)


BETTER = {  # the new version is the better one, and 64 bits aren't enough to see that
    "two roots": ("x >= 1e9 and isfinite(x)", "sqrt(x + 1) - sqrt(x)", "1 / (sqrt(x + 1) + sqrt(x))"),
    "softmax": ("isfinite(x) and abs(x) < 60000", "exp(array([x, 0])) / sum(exp(array([x, 0])))", "exp(array([x, 0]) - maximum(x, 0)) / sum(exp(array([x, 0]) - maximum(x, 0)))"),
    "a small number between large ones": ("(abs(x) < 10) & (abs(x) > 0.1)", "sum(array([1e17, x, -1e17]))", "x * 1"),
}


def test_better_than_before():
    for name, (applies, before, after) in BETTER.items():
        found = ask(f"bits = 32\ninputs = {{'x': ()}}\ndef applies(x): return {applies}\ndef before(x): return {before}\ndef after(x): return {after}\n")
        assert found["verdict"] == "nothing found", (name, found)


def test_right_answer_unknown():
    """No fixed number of digits can say if x / 3 * 3 is at least 1 for x = 1."""
    found = ask("bits = 64\ninputs = {'x': ()}\ndef applies(x): return x == 1\n"
                "def before(x): return where(x / 3 * 3 >= 1, 1, 0)\ndef after(x): return 0 * x\n")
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
    test_whole()
    test_casts()
    test_no_answer()
    test_reviewed()
    test_what_was_tried()
    test_named_sizes()
    test_stops_at_largest()
    test_sums_of_products()
    test_no_longer_missed()
    test_better_than_before()
    test_right_answer_unknown()
    test_example()
    test_refused()
    test_never_ends()
    print("The search agrees with Lean on four settled claims, and refuses what it should.")
