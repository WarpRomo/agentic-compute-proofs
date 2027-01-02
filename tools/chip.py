"""Find out how a chip calculates: how it rounds, and what it does with numbers that get too large or too small.

    python tools/chip.py tests FOLDER                write the test programs and their inputs
    python chips/run_openvino.py FOLDER NPU          run them on the chip. Any other program may do this too, see below
    python tools/chip.py read FOLDER --name NAME     work out the rules, and write them to chips/NAME.toml

A test program is a few steps on tables, all in one number type. FOLDER/tests.json has them, for example
    {"name": "multiply-16", "bits": 16, "inputs": [[256], [256]], "steps": [["multiply", 0, 1]]}
Here 0 and 1 are the two inputs, and each step's result gets the next number. The last one is the answer. Inputs are in
FOLDER/inputs.npz as NAME.0, NAME.1, and answers go to FOLDER/answers.npz as NAME. The steps are:
    multiply add subtract divide (place by place)   exp sqrt   matmul (A @ B)   sum (over the last direction)
    total (the same sum, but it stays a direction of length 1)
A program has to run as one piece, because some chips keep more digits between steps. The inputs aren't known when it's
compiled. The runner also writes FOLDER/about.json: {"chip": ..., "through": ...}.

This measures the chip together with its compiler, on a few hundred inputs for each rule. It can show that a rule is wrong. It can't show that it
always holds.
"""

import argparse
import datetime
import json
import sys
import tomllib
from fractions import Fraction
from pathlib import Path

import numpy as np

HOME = Path(__file__).resolve().parent.parent
KIND, WHOLE = {16: np.float16, 32: np.float32}, {16: np.uint16, 32: np.uint32}
CELLS, ROWS, LONG = 256, 32, 16  # places in a table, and the size of a matrix multiply
FEW, MANY = 8, (128, 2048)  # rows, and how many numbers a long sum adds up
ONE = "multiply", "add", "subtract", "divide", "exp", "sqrt"
WORK = {"multiply": lambda a, b: a * b, "add": lambda a, b: a + b, "subtract": lambda a, b: a - b}


def limits(bits):
    info = np.finfo(KIND[bits])
    return float(info.max), float(info.tiny), info.nmant, float(info.smallest_subnormal)


# ---- the tests


def pairs(step, bits, random):
    """Inputs for one step: ordinary numbers, then results that are too large or too small, then infinity and the like."""
    most, tiny, digits, least = limits(bits)
    far = np.log2(most) / 2
    a, b = (random.choice([-1, 1], CELLS) * random.uniform(1, 2, CELLS) * 2.0 ** random.integers(-5, 5, CELLS) for _ in "ab")
    large, small, odd = slice(96, 144), slice(144, 224), slice(224, CELLS)
    n = CELLS
    if step in ("exp", "sqrt"):
        a = random.uniform(-6, 6, n) if step == "exp" else np.abs(a)
        a[large] = np.log(most) + random.uniform(0.01, 3, 48) if step == "exp" else most * random.uniform(0.5, 1, 48)
        a[small] = np.log(tiny) + random.uniform(-7, 0.5, 80) if step == "exp" else tiny * 2.0 ** random.uniform(-9, 1, 80)
        a[odd] = np.resize([np.inf, -np.inf, np.nan, 0, -0.0, -1], 32)
        if step == "exp":  # many, because how far off it is depends on the input
            a = np.concatenate([a, np.linspace(np.log(tiny) + 0.01, np.log(most) - 0.01, 16 * CELLS - n)])
        return [a]
    if step in ("multiply", "divide"):
        a[large], b[large] = (2 ** (far + random.uniform(0.3, 2, 48)) for _ in "ab")
        a[small], b[small] = 2.0 ** random.uniform(-1, 1, 80), np.ones(80)
        a[small] *= 2.0 ** (np.log2(tiny) / 2)
        b[small] = 2.0 ** (np.log2(tiny) / 2 + random.uniform(-digits - 1, 2, 80))
        if step == "divide":
            b[large], b[small] = 1 / b[large], 1 / b[small]
    else:
        a[large] = most * random.uniform(0.6, 1, 48)
        b[large] = most * random.uniform(0.6, 1, 48) * (1 if step == "add" else -1)
        a[small] = tiny * random.uniform(1, 2, 80)  # the numbers are ordinary, only what's left is tiny
        b[small] = a[small].astype(KIND[bits]) - tiny * 2.0 ** random.uniform(-digits, 0, 80)
        b[small] *= -1 if step == "add" else 1
    special = [(np.inf, 1), (-np.inf, 2), (np.inf, -np.inf), (np.inf, np.inf), (0, np.inf), (np.nan, 1), (1, 0), (0, 0)]
    a[odd], b[odd] = np.resize(np.array(special).T, (2, 8)).repeat(4, axis=1)
    return [a, b]


def sums(bits, random):
    """Rows and columns for sums of products, as {name: (A, B)}. Each row belongs to the column with its number."""
    most, tiny, digits, _ = limits(bits)
    half = 2.0 ** int(np.log2(most) / 2 + 1)  # half * half is too large

    def empty():
        return np.zeros((ROWS, LONG)), np.zeros((LONG, ROWS))

    found = {"ordinary": (random.normal(size=(ROWS, LONG)), random.normal(size=(LONG, ROWS)))}
    a, b = empty()  # half * half - half * half + r. One product is too large, the answer isn't
    for i in range(ROWS):
        x, y, z = random.permutation(LONG)[:3]
        a[i, [x, y, z]], b[[x, y, z], i] = (half, half, 1), (half, -half, i + 1)
    found["too large on the way, in a product"] = a, b
    a, b = empty()  # most + most - most. Only adding up gets too large
    for i in range(ROWS):
        a[i, random.permutation(LONG)[:3]] = 1
        b[a[i] > 0, i] = np.array([1, 1, -1]) * most * 0.75
    found["too large on the way, adding up"] = a, b
    root = 2.0 ** (np.floor(np.log2(tiny) / 2) - 1)
    found["tiny products that add up"] = np.full((ROWS, LONG), root), root * random.uniform(0.5, 1, (LONG, ROWS))
    a, b = empty()
    a[:], b[:] = half / 4, half * random.uniform(0.5, 1, (LONG, ROWS))
    found["too large in the end"] = a, b
    a, b = empty()
    a[:, 0], b[0] = root * 2, root * 2.0 ** random.uniform(-digits + 2, 0, ROWS)
    found["too small in the end"] = a, b
    a, b = empty()  # 2^k + 1 - 2^k: how many digits does adding up keep?
    for i in range(ROWS):
        k, where = min(i + 2, 30), np.sort(random.permutation(LONG)[:3])
        a[i, where], b[where, i] = (2.0 ** (k // 2), 1, 2.0 ** (k // 2)), (2.0 ** (k - k // 2), 1, -(2.0 ** (k - k // 2)))
    found["digits kept"] = a, b
    return found


def tests(folder, kinds=(16, 32)):
    random, plan, inputs = np.random.default_rng(0), [], {}

    def add(name, bits, given, *steps):
        given = [np.asarray(x).astype(KIND[bits]) for x in given]
        plan.append({"name": f"{name}-{bits}", "bits": bits, "inputs": [list(x.shape) for x in given], "steps": list(steps)})
        inputs.update({f"{name}-{bits}.{i}": x for i, x in enumerate(given)})

    with np.errstate(all="ignore"):
        for bits in kinds:
            most, tiny, digits, _ = limits(bits)
            for step in ONE:
                given = pairs(step, bits, random)
                add(step, bits, given, [step, *range(len(given))])
            x = tiny * random.uniform(0.25, 0.95, CELLS)  # tiny inputs, but ordinary results
            for step, more in (("multiply", [1 / tiny / 4]), ("add", [tiny]), ("subtract", [-tiny]), ("divide", [tiny]), ("sqrt", [])):
                add(f"{step} of tiny numbers", bits, [x, *(np.full(CELLS, m) for m in more)], [step, *range(1 + len(more))])
            add("sum of tiny numbers", bits, [np.full((ROWS, LONG), tiny) * random.uniform(0.5, 0.95, (ROWS, LONG))], ["sum", 0])
            # More than one step: does the chip round, stop or drop something in between? c is b again, but it isn't told.
            x, big = random.uniform(1, 2, CELLS), 2.0 ** random.integers(1, digits + 1, CELLS)
            add("digits between steps", bits, [x, big, big], ["add", 0, 1], ["subtract", 3, 2])
            x, far = random.uniform(1, 2, CELLS), 2.0 ** random.uniform(0.6, 0.9, CELLS) * np.sqrt(most)
            add("large between steps", bits, [far, far, x / np.sqrt(most)], ["multiply", 0, 1], ["multiply", 3, 2])
            far = np.sqrt(tiny) * 2.0 ** random.uniform(-4, -1, CELLS)
            add("tiny between steps", bits, [far, far, x / np.sqrt(tiny)], ["multiply", 0, 1], ["multiply", 3, 2])
            for name, (a, b) in sums(bits, random).items():
                add(f"matmul, {name}", bits, [a, b], ["matmul", 0, 1])
                add(f"sum of products, {name}", bits, [a, b.T], ["multiply", 0, 1], ["sum", 2])
            # One 1, and many numbers that are too small to change it one at a time
            for n in MANY:
                a = np.full((FEW, n), 2.0 ** -(digits + 2))
                a[range(FEW), np.linspace(0, n - 1, FEW).astype(int)] = 1
                add(f"matmul, long {n}", bits, [a, np.ones((n, FEW))], ["matmul", 0, 1])
                add(f"sum of products, long {n}", bits, [a, np.ones((FEW, n))], ["multiply", 0, 1], ["sum", 2])
                add(f"sum, long {n}", bits, [a], ["sum", 0])
            # exp(x) / sum(exp(x)). Some compilers notice that this is softmax, and put their own in its place
            x = -np.linspace(1, 9, FEW)[:, None] * np.ones(MANY[-1])
            x[::2] *= random.uniform(0, 1, x[::2].shape)
            x[:, 0] = 0
            add("softmax written out", bits, [x], ["exp", 0], ["total", 1], ["divide", 1, 2])
        # A matrix multiply that only multiplies each column by one number, and then a step. Is the result in between stored?
        for bits in kinds:
            root, n = np.sqrt(limits(bits)[0]), LONG
            columns, c = np.diag(2.0 ** random.uniform(0.6, 0.9, n) * root), random.uniform(1, 2, (n, n)) / root
            add("large after a matmul", bits, [2.0 ** random.uniform(0.6, 0.9, (n, n)) * root, columns, c], ["matmul", 0, 1], ["multiply", 3, 2])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tests.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    np.savez(folder / "inputs.npz", **inputs)
    return plan


# ---- what the answers say


def right(step, bits, given):
    """The right results as exact fractions, or None where there is no number."""
    found = []
    for xs in zip(*(x.ravel() for x in given)):
        if not all(np.isfinite(xs)) or step == "divide" and xs[1] == 0 or step == "sqrt" and xs[0] < 0:
            found.append(None)
        elif step == "divide":
            found.append(Fraction(float(xs[0])) / Fraction(float(xs[1])))
        elif step in ("exp", "sqrt"):  # 64 bits are far more than the chip has
            found.append(Fraction(float(getattr(np, step)(np.longdouble(xs[0])))))
        else:
            found.append(WORK[step](*(Fraction(float(x)) for x in xs)))
    return found


def nearest(x, bits):
    """The closest number of this type, also for tiny ones, and the distance between neighbours there."""
    most, tiny, digits, least = limits(bits)
    size = abs(x)
    gap = Fraction(least)
    while size >= gap * 2 ** (digits + 1):
        gap *= 2
    return round(x / gap) * gap, gap  # round() goes to the even one in a tie


def one_step(step, bits, given, got):
    """The rules for a single step."""
    most, tiny, digits, least = limits(bits)
    exact, got = right(step, bits, given), got.ravel()
    usual = np.all([(np.abs(x.ravel()) >= tiny) | (x.ravel() == 0) for x in given], axis=0)  # tiny inputs have their own test
    inside = [(x, y) for x, y, fine in zip(exact, got, usual) if x and fine and tiny <= abs(x) <= most]
    off = [abs(Fraction(float(y)) - x) / nearest(x, bits)[1] if np.isfinite(y) else Fraction(10**6) for x, y in inside]
    even = sum(np.isfinite(y) and Fraction(float(y)) == nearest(x, bits)[0] for x, y in inside)
    rules = {"tested": len(inside), "rounds": "to the nearest" if even == len(inside) else "not always to the nearest"}
    rules["off by at most"] = float(f"{float(max(off)):.3g}")  # in gaps between neighbours
    rules["relative error"] = float(f"{float(max(abs(Fraction(float(y)) - x) / abs(x) if np.isfinite(y) else 1 for x, y in inside)):.3g}")
    over = [float(abs(y)) for x, y in zip(exact, got) if x and nearest(x, bits)[0].__abs__() > Fraction(most)]
    if over:
        rules["too large"] = outcome(over, most)
    below = [(float(abs(x)), float(abs(y))) for x, y in zip(exact, got) if x and least <= abs(x) < tiny * (1 - 2.0**-digits)]
    if below:
        gone = [x for x, y in below if y == 0 and x > least]
        kept = [x for x, y in below if y != 0]
        rules["too small"] = ("keeps them" if not gone else "becomes 0" if not kept else
                              f"becomes 0 below about {max(gone):.3g}" if max(gone) <= min(kept) else "sometimes becomes 0")  # fmt: skip
    with np.errstate(all="ignore"):
        usual = np.asarray(getattr(np, step)(*given)).ravel()
    odd = [i for i, x in enumerate(exact) if x is None]
    wrong = [i for i in odd if not (usual[i] == got[i] or np.isnan(usual[i]) and np.isnan(got[i]))]
    rules["infinity and NaN"] = "as usual" if not wrong else "; ".join(dict.fromkeys(
        f"{step}({', '.join(f'{float(x.ravel()[i]):g}' for x in given)}) = {float(got[i]):g}" for i in wrong))  # fmt: skip
    return rules


def outcome(values, most):
    """What numbers that should be too large became."""
    kinds = {"infinity" if np.isinf(v) else "NaN" if np.isnan(v) else "the largest number" if v == most else "something else" for v in values}
    return f"becomes {kinds.pop()}" if len(kinds) == 1 else "differs: " + ", ".join(sorted(kinds))


def between(name, bits, given, got):
    """Does a program of two steps round after the first one?"""
    a, b, c = given
    b = np.diagonal(b) if name.endswith("matmul") else b
    most, tiny, _, _ = limits(bits)
    first, second = ("add", "subtract") if name.startswith("digits") else ("multiply", "multiply")
    with np.errstate(all="ignore"):
        once = getattr(np, second)(getattr(np, first)(a, b), c)
        more = getattr(np, second)(getattr(np, first)(a.astype(np.float64), b.astype(np.float64)), c.astype(np.float64)).astype(KIND[bits])
        stopped = KIND[bits](most) * c if name.startswith("large") else 0 * c
    tell = ~((once == more) | np.isnan(once))  # where the two differ
    said = {"after every step": once, "only at the end": more}
    if not name.startswith("digits"):
        said["stops in between" if name.startswith("large") else "becomes 0 in between"] = stopped
    near = {k: float(np.mean(np.isclose(got[tell], v[tell], rtol=3 * float(np.finfo(KIND[bits]).eps), atol=0))) for k, v in said.items()}
    best = max(near, key=near.get)
    return {"tested": int(tell.sum()), "rounds": best if near[best] == 1 else f"unclear ({', '.join(f'{k}: {v:.0%}' for k, v in near.items())})"}


def products(bits, answers, inputs, way):
    """The rules for a sum of products, done as a matrix multiply or in two steps."""
    most, tiny, digits, _ = limits(bits)
    rules = {}
    for name in sums(bits, np.random.default_rng(0)):
        full = f"{way}, {name}-{bits}"
        if full not in answers:
            continue
        a, b = inputs[f"{full}.0"], inputs[f"{full}.1"]
        b = b if way == "matmul" else b.T
        got = np.diagonal(answers[full]) if way == "matmul" else answers[full]
        got = np.asarray(got, np.float64).ravel()
        exact = [sum(Fraction(float(x)) * Fraction(float(y)) for x, y in zip(row, column)) for row, column in zip(a, b.T)]
        real = np.array([float(x) for x in exact])
        close = np.isclose(got, real, rtol=4 * LONG * 2.0**-digits, atol=0)
        if name == "ordinary":
            size = np.array([float(np.sum(np.abs(row.astype(float) * column))) for row, column in zip(a, b.T)])
            rules["relative error"] = float(f"{np.max(np.abs(got - real) / size):.3g}")
            rules["rounded once at the end"] = bool(all(Fraction(float(y)) == nearest(x, bits)[0] for x, y in zip(exact, got)))
        elif name == "too large in the end":
            rules["too large"] = outcome(list(np.abs(got)), most)
        elif name == "too small in the end":
            rules["too small"] = "becomes 0" if np.all(got == 0) else "keeps them" if np.all(got[real >= 4 * limits(bits)[3]] != 0) else "sometimes becomes 0"
        elif name == "digits kept":
            kept = [i + 2 for i in range(ROWS) if got[i] != 1]
            own = way != "matmul" and bits == 16 and min(kept, default=0) == 16  # the product 2^16 itself was too large
            rules["digits while adding up"] = "at least 15" if own else min(kept) if kept else "at least 30"
        else:
            rules[name] = "fine" if close.all() else f"wrong in {np.sum(~close)} of {len(close)}"
    return rules


def long_sums(bits, answers, way):
    """Do many small numbers count if they're added to a large one?"""
    digits, rules = limits(bits)[2], {}
    for n in MANY:
        if (got := answers.get(f"{way}, long {n}-{bits}")) is not None:
            got = np.asarray(np.diagonal(got) if way == "matmul" else got, np.float64)
            part = (got - 1) / ((n - 1) * 2.0 ** -(digits + 2))  # of what the small ones add up to
            rules[f"{n - 1} small numbers next to a large one"] = (
                "counted" if np.all(np.abs(part - 1) < 0.1) else "lost" if np.all(part < 0.1) else f"wrong, {part.min():.2f} to {part.max():.2f} times their sum"
            )
    return rules


def read(folder):
    plan = json.loads((folder / "tests.json").read_text(encoding="utf-8"))
    with np.load(folder / "inputs.npz") as f:
        inputs = {k: f[k] for k in f}
    with np.load(folder / "answers.npz") as f:
        answers = {k: f[k] for k in f}
    found = {}
    for bits in KIND:
        rules = found[bits] = {}
        for x in plan:
            name = x["name"].rsplit("-", 1)[0]
            if x["bits"] != bits or x["name"] not in answers:
                continue
            given = [inputs[f"{x['name']}.{i}"] for i in range(len(x["inputs"]))]
            if name in ONE:
                rules[name] = one_step(name, bits, given, answers[x["name"]])
            elif name.endswith("of tiny numbers"):
                step, got = name.split()[0], np.asarray(answers[x["name"]], np.float64).ravel()
                with np.errstate(all="ignore"):
                    wide = [v.astype(np.float64) for v in given]
                    kept, gone = (wide[0].sum(-1) if step == "sum" else getattr(np, step)(v, *wide[1:]) for v in (wide[0], wide[0] * 0))
                    if step == "sum":
                        gone = kept * 0
                near = [bool(np.allclose(got, v, rtol=0.01, atol=0)) for v in (kept, gone)]
                rules.setdefault(step, {})["tiny inputs"] = "counted" if near[0] else "taken as 0" if near[1] else "sometimes taken as 0"
            elif name.endswith(("between steps", "after a matmul")):
                rules[name] = between(name, bits, given, answers[x["name"]])
        for way in ("matmul", "sum of products", "sum"):
            got = products(bits, answers, inputs, way) | long_sums(bits, answers, way)
            if got:
                rules.setdefault(way, {}).update(got)
        if f"softmax written out-{bits}" in answers and "exp" in rules:
            x = inputs[f"softmax written out-{bits}.0"].astype(np.float64)
            right = np.exp(x) / np.exp(x).sum(-1, keepdims=True)
            clear = right > 1000 * limits(bits)[1]  # smaller weights have fewer digits
            off = float(np.max(np.abs(answers[f"softmax written out-{bits}"] - right)[clear] / right[clear]))
            rules["softmax written out"] = {"relative error": float(f"{off:.3g}")}
            if bits == 16:  # in 32 bits, adding up 2,048 numbers has an error of its own
                steps = 2 * rules["exp"]["relative error"] + rules["divide"]["relative error"] + 2.0**-11
                rules["softmax written out"]["as good as its steps"] = off <= steps
    return found, [x["name"] for x in plan if x["name"] not in answers]


def settings(name, bits):
    """What the search and the rounding tool need to know about a chip, from its file. A rule that didn't hold everywhere counts
    as the more dangerous one."""
    path = HOME / f"chips/{name}.toml"
    if not path.exists():
        raise ValueError(f"no chip called {name}. There are: {', '.join(sorted(x.stem for x in (HOME / 'chips').glob('*.toml')))}")
    file = tomllib.loads(path.read_text(encoding="utf-8"))
    if file["32 bits are really 16"] and bits == 32:
        raise ValueError(f"{name} calculates 32-bit numbers in 16 bits, so ask with bits = 16")
    rules = file.get(str(bits))
    if not rules:
        raise ValueError(f"{name} wasn't measured with {bits}-bit numbers")
    steps, both = {k: v for k, v in rules.items() if k in (*ONE, "matmul", "sum")}, rules["sum of products"]
    zero = {k for k, v in steps.items() if v.get("too small", "keeps them") != "keeps them"}
    if both["too small"] != "keeps them" or both["tiny products that add up"] != "fine":
        zero.add("multiply")  # not alone, but before a sum
    if mixed := [k for k, v in steps.items() if str(v.get("too large", "")).startswith("differs")]:
        raise ValueError(f"on {name}, a result that gets too large isn't always the same in: {', '.join(mixed)}. Describe the chip by hand instead")
    few = {k for k, v in (("matmul", rules["matmul"]), ("sum", both)) if bits == 16 and v["digits while adding up"] in range(14)}
    few |= {k for k in ("matmul", "sum") for x, v in steps.get(k, {}).items() if "small numbers" in x and v != "counted"}
    softmax = rules["softmax written out"]
    notes = [((k,), f"on {name}, {v['infinity and NaN']}") for k, v in steps.items() if v.get("infinity and NaN", "as usual") != "as usual"]
    if not softmax.get("as good as its steps", True):
        notes.append((("exp", "sum"), f"on {name}, exp(x) / sum(exp(x)) in one program was up to {softmax['relative error']:.1%} off, more than "
                      "its steps alone. The compiler probably puts its own softmax there"))  # fmt: skip
    between = {rules[x]["rounds"] for x in rules if x.endswith("between steps")}
    return {
        "zero": zero,
        "adds in 16 bits": few,
        "digits": {k: int(str(v["digits while adding up"]).split()[-1]) for k, v in (("matmul", rules["matmul"]), ("sum", both))},  # surely kept
        "more digits between steps": between == {"only at the end"},
        "also after a matmul": rules.get("large after a matmul", {}).get("rounds") == "only at the end",
        "relative error": max(v["relative error"] for k, v in steps.items() if k in ONE and k != "exp"),
        "not covered": notes,  # (if a question has all these words, a sentence)
        "zero inputs": {k for k, v in steps.items() if v.get("tiny inputs", "counted") != "counted"},
        "stops": {k for k, v in steps.items() if v.get("too large") == "becomes the largest number"}
                 | ({"sum"} if both.get("too large") == "becomes the largest number" else set()),
        "exp error": steps["exp"]["relative error"] * 1.5,  # a few thousand inputs may have missed the worst one
        "chip": file["chip"], "through": file["through"],
    }  # fmt: skip


def value(x):
    return json.dumps(x, ensure_ascii=False)


def narrow(found):
    """Some compilers take 32-bit numbers and calculate in 16 bits."""
    return found.get(32, {}).get("add", {}).get("relative error", 0) > 2.0**-16


ASSUMED = [
    "Inputs that weren't tried follow the same rules. Each rule was tried on 8 to a few thousand inputs.",
    "Other shapes and sizes, and longer programs, follow the same rules.",
    "The compiler replaces no other pattern of steps by its own. Only exp(x) / sum(exp(x)) was tried.",
    "Other versions and settings of the software follow the same rules. They belong to the chip and the software together.",
    "The search treats log, tanh, sin, cos and powers like exp, and averages like sums. They weren't measured.",
    "A limit on rounding errors takes exp to be at most 1.5 times as far off as measured. Steps that don't round to the nearest number, too.",
    "A limit on rounding errors counts on as many digits while adding up as were measured. For \"at least 15\", that's one row of 16 numbers for each count of digits from 2 to 15.",
]


def write(found, missing, about, path):
    lines = [f"# How this chip calculates, measured by tools/chip.py on {datetime.date.today()}. Don't change it by hand.",
             f"chip = {value(about['chip'])}", f'"32 bits are really 16" = {value(narrow(found))}', f"through = {value(about['through'])}",
             f"settings = {value(about.get('settings', 'default'))}", "assumed = [  # not measured", *(f"    {value(x)}," for x in ASSUMED), "]", f"not_run = {value(missing)}"]  # fmt: skip
    for bits, rules in found.items():
        if bits == 32 and narrow(found):
            continue
        for name, said in rules.items():
            lines += ["", f'[{bits}.{value(name)}]', *(f"{value(k)} = {value(v)}" for k, v in said.items())]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("do", choices=["tests", "read"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--name")
    options = parser.parse_args()
    if options.do == "tests":
        print(f"{len(tests(options.folder))} small programs in {options.folder}")
        return
    found, missing = read(options.folder)
    about = json.loads((options.folder / "about.json").read_text(encoding="utf-8"))
    path = HOME / f"chips/{options.name}.toml"
    write(found, missing, about, path)
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
