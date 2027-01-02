"""How far off can a kernel be because of rounding? It takes seconds, and Lean proves the answer.

    python tools/rounding.py QUESTION.py [--json] [--quick]

A question is a small Python file, or a .md file with one ```python block:

    bits = 16                # the chip's numbers, 16 or 32
    chip = "intel-npu"       # use the rules measured on this chip, see chips/. Or describe one with the next lines
    zero_below = 2**-14      # a rule of the chip: smaller results become 0. May be left out
    stops_at_largest = True  # a rule of the chip: too large becomes the largest number, not infinity. May be left out
    sums = 32                # numbers that the chip adds up in. Without it, the same as bits
    exp_error = 2**-9        # how far off exp can be, as a part of the result. Without it, like other steps
    loops = {"key": 128}     # the most steps of each loop
    inputs = {"score": (-8, 8, "key"), "value": (-1, 1, "key")}    # smallest, largest, and its loops
    exact = ["key"]          # loops that always have all their steps. May be left out
    adds = {"key": 7}        # if the chip adds in a tree: the most additions that one number goes through. Taken on your word
    within = 0.02            # how far off is still fine. May be left out

    def kernel(score, value):
        weight = exp(score - top(score, "key"))
        return total(weight * value, "key") / total(weight, "key")

It can use + - * / and exp, sqrt, abs, square, maximum(a, b), total(x, loop), top(x, loop) for the largest, and
dot(x, y, loop) for a sum whose products aren't rounded first. It recognises averages such as softmax by itself.
- row_size(x, loop, least) is sqrt(mean(x * x) + least * least), safe from overflow.
- afresh(x): from here on, the error of x counts as a part of x itself, and not of larger numbers that cancelled
  on the way. Try it if the limit is large.
- known(x, lo, hi, size) is a fact about the exact x that the ranges don't show. It is tested, not proved.

PROVED is a limit for every input in the ranges. BROKEN is an input that is further off than `within`. NOT SETTLED
is everything else, and says which step stopped it. ERROR means it couldn't be read. The limit holds for a chip
that rounds as said above, and only if this kernel is the one that runs.
"""

import argparse
import hashlib
import inspect
import json
import os
import re
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402
import chip as chips  # noqa: E402
import search as tests  # noqa: E402

KINDS = {16: np.float16, 32: np.float32}
WORK = Path(os.environ.get("PROOFS_WORK", check.HOME / "work")) / "rounding-rule"


class Rule:
    """How one kind of step rounds: the same as `Rule` in Model/Rounding.lean."""

    def __init__(self, bits, zero_below=0, error=None, name=None, stops=False):
        self.kind, self.zero_below, self.error = KINDS[bits], zero_below, error
        part, tiny, most = {16: (11, 25, 65504), 32: (24, 126, 2**127)}[bits]
        self.part = max(Fraction(1, 2**part), Fraction(error or 0))
        self.tiny, self.most = max(Fraction(1, 2**tiny), Fraction(zero_below)), most
        self.name, self.stops = name, stops  # the proof doesn't need `stops`: a limit says that nothing gets too large

    def lean(self):
        return f"⟨{lean(self.part)}, {lean(self.tiny)}, {lean(self.most)}⟩"

    def store(self, x):
        """What a chip like this stores for x, which is in 64 bits. An `error` that exp may have isn't imitated."""
        with np.errstate(all="ignore"):
            x, whole = np.asarray(x).astype(self.kind).astype(np.float64), np.asarray(x)
            if self.stops:
                x = np.where(np.isfinite(whole), np.clip(x, -float(self.most), float(self.most)), x)
            return np.where(np.abs(x) < self.zero_below, 0.0, x)


def lean(q):
    q = Fraction(q)
    return f"({q.numerator} : ℚ)" if q.denominator == 1 else f"({q.numerator} / {q.denominator} : ℚ)"


class Step:
    """One step of the kernel. `chip` and `exact` work it out in numbers, `text` is the step in Lean."""

    def __init__(self, q, text, run, *parts, says=""):
        self.q, self.text, self.run, self.parts, self.says = q, text, run, parts, says
        self.library = self.fact = self.seen = None  # for row_size, for known(), and for facts that we recognise

        self.word, *self.more = text.split()

    def __add__(self, b):
        return self.q.two("add", self, b, np.add, "+")

    def __sub__(self, b):
        return self.q.minus(self, self.q.step(b))

    def __mul__(self, b):
        return self.q.times(self, self.q.step(b))

    def __truediv__(self, b):
        return self.q.divide(self, self.q.step(b))

    def __radd__(self, a):
        return self.q.step(a) + self

    def __rsub__(self, a):
        return self.q.step(a) - self

    def __rmul__(self, a):
        return self.q.step(a) * self

    def __rtruediv__(self, a):
        return self.q.step(a) / self

    def __neg__(self):
        return self * -1

    def __pow__(self, n):
        if n != 2:
            raise TypeError("only ** 2 works")
        return self.q.square(self)

    def __abs__(self):
        return self.q.abs(self)

    def decides(self, *_):
        raise TypeError("a kernel can't decide by a number here (if, and, or, not, ==). Use maximum(a, b), or ask about each side by itself")

    __bool__ = __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = decides
    __hash__ = object.__hash__


def under(step):
    """The step itself, below roundings and facts, which don't change its exact value or size."""
    while step.word in ("round", "known"):
        step = step.parts[0]
    return step


def same(a, b):
    """Surely the same exact value."""
    a, b = under(a), under(b)
    plain = lambda step: [x for x in step.text.split() if x not in ("chip", "adding", "summing", "forExp", "unrounded", "taken")]
    return a is b or plain(a) == plain(b) and len(a.parts) == len(b.parts) and all(map(same, a.parts, b.parts))


def reciprocal(step):
    """The step y, if this is 1 / y."""
    step = under(step)
    return under(step.parts[1]) if step.word == "div" and under(step.parts[0]).text == f"const {lean(1)}" else None


def quotient(step):
    """(a, y, False) for a / y, and (a, y, True) for a * (1 / y)."""
    if step.word == "div":
        return step.parts[0], under(step.parts[1]), False
    if step.word == "mul" and (below := reciprocal(step.parts[1])) is not None:
        return step.parts[0], below, True
    return None


def never_below_0(step):
    """Surely not below 0, and nothing cancels on the way. Lean checks it again."""
    word, parts = step.word, step.parts
    if word in ("input", "const"):
        return not step.text.split()[1 + (word == "input")].startswith("(-")
    if word in ("square", "abs"):
        return nothing_cancels(parts[0])
    return word in ("exp", "sqrt") or word not in ("sub", "afresh") and all(map(never_below_0, parts[:1] if word == "known" else parts))


def nothing_cancels(step):
    word, parts = step.word, step.parts
    if word in ("input", "const"):
        return True
    return word in ("round", "abs", "mul", "div", "square") and all(map(nothing_cancels, parts)) or never_below_0(step)


def in_python(text, given, axes):
    """The same kernel once more, in NumPy's 64-bit numbers and without any of our steps. Both have to say the same."""
    def wide(x, loop):
        at, x = axes.index(loop), np.asarray(x, np.float64)
        x = x.reshape(x.shape or (1,) * len(axes))
        return np.broadcast_to(x, [n if i == at else m for i, (n, m) in enumerate(zip(given[None], x.shape))]), at

    def over(work):
        def found(x, loop):
            x, at = wide(x, loop)
            return work(x, axis=at, keepdims=True)
        return found

    total, top = over(np.sum), over(np.max)
    words = {"exp": np.exp, "sqrt": np.sqrt, "abs": np.abs, "square": np.square, "maximum": np.maximum, "total": total, "top": top,
             "dot": lambda a, b, loop: total(a * b, loop), "known": lambda x, *_, **__: x, "afresh": lambda x: x,
             "row_size": lambda x, loop, least: np.sqrt(over(np.mean)(x * x, loop) + least * least)}  # fmt: skip
    space = words | {"__builtins__": tests.PYTHON}
    exec(tests.only_calculates(text), space)  # noqa: S102
    with np.errstate(all="ignore"):
        return np.asarray(space["kernel"](**{name: x for name, x in given.items() if name is not None}), np.float64)


def differ(python, ours, given):
    """Both add up in 64 bits, in another order. So the last digits may differ."""
    try:
        python, ours = np.broadcast_arrays(python, ours)
    except ValueError:
        return True
    scale = max([1.0, *(float(np.max(np.abs(x))) ** 2 for name, x in given.items() if name is not None)])
    fine = np.isfinite(python) & np.isfinite(ours)
    off = np.abs(python[fine] - ours[fine])
    return bool(np.any(off > 1e-7 * np.maximum(scale, np.abs(ours[fine]))) or np.any(np.isfinite(python) != np.isfinite(ours)))


class Question:
    def __init__(self, path):
        self.given = {}
        words = "afresh exp sqrt abs square maximum total top dot known row_size".split()
        space = {name: getattr(self, name) for name in words} | {"__builtins__": tests.PYTHON}
        exec(tests.only_calculates(Path(path).read_text(encoding="utf-8")), space)  # noqa: S102
        for name in ("loops", "inputs", "kernel"):
            if name not in space:
                raise ValueError(f"the question has no `{name}`")
        if "chip" in space:  # the rules measured on this chip, as careful as they have to be for every step
            if {"zero_below", "stops_at_largest", "exp_error"} & set(space):
                raise ValueError("say `chip`, or describe it with the other rules, but not both")
            found = chips.settings(space["chip"], space.get("bits", 16))
            tiny = float(np.finfo(np.float16 if space.get("bits", 16) == 16 else np.float32).tiny)
            space |= {"zero_below": Fraction(tiny) if found["zero"] | found["zero inputs"] else 0, "exp_error": found["exp error"],
                      "stops_at_largest": bool(found["stops"]), "sums": space.get("bits", 16) if found["adds in 16 bits"] else 32}  # fmt: skip
            worst = found["relative error"] * 1.5 if found["relative error"] > 2.0 ** -(10 if space.get("bits", 16) == 16 else 23) / 2 else None
        bits, zero = space.get("bits", 16), space.get("zero_below", 0)
        sums = space.get("sums", bits)
        if bits not in KINDS or sums not in KINDS:
            raise ValueError("`bits` and `sums` have to be 16 or 32")
        whole = [*space["loops"].values(), *space.get("adds", {}).values()]
        if not all(type(n) is int and n > 0 for n in whole):
            raise ValueError("loops need whole numbers of steps")
        if not all(str(name).isidentifier() for name in [*space["loops"], *space["inputs"]]):
            raise ValueError("names may only have letters, digits and _")
        if any(len(x) < 2 or x[0] > x[1] or set(x[2:]) - set(space["loops"]) for x in space["inputs"].values()):
            raise ValueError("an input is (smallest, largest, and its loops)")
        most = 65504 if bits == 16 else float(np.finfo(np.float32).max)
        if large := [name for name, x in space["inputs"].items() if max(abs(x[0]), abs(x[1])) > most]:
            raise ValueError(f"{large[0]} can be larger than {most:,.6g}, the largest {bits}-bit number")
        self.loops, self.within = dict(space["loops"]), space.get("within")
        self.deep = dict(space.get("adds", {}))  # the kernel can't change it while it runs
        if self.deep and sums < bits:
            raise ValueError("`adds` doesn't go with `sums` that have fewer bits than `bits`")
        stops = bool(space.get("stops_at_largest", False))
        text = Path(path).read_text(encoding="utf-8")
        self.notes = [said for words, said in found["not covered"] if len(words) > 1 and words[0] in text] if "chip" in space else []
        self.plain = Rule(bits, zero, worst if "chip" in space else None, name="chip", stops=stops)
        self.adding = Rule(sums, zero if sums == bits else 0, name="adding", stops=stops)
        if self.deep:
            self.notes.append(f"this takes your word that no number goes through more additions than `adds` says: {self.deep}")
        self.summing = self.adding  # total() may keep fewer digits than dot()
        if "chip" in space:
            self.adding.part, few = max(self.adding.part, Fraction(1, 2 ** found["digits"]["matmul"])), Fraction(1, 2 ** found["digits"]["sum"])
            if few > self.adding.part:
                self.summing = Rule(sums, zero if sums == bits else 0, name="summing", stops=stops)
                self.summing.part = few
                if re.search(r"\btotal\b", text):
                    self.notes.append(f"total() is only known to keep {found['digits']['sum']} digits while adding up, so the limit counts no more")
            self.notes.append("exp, and steps that don't round to the nearest number, count as 1.5 times as far off as measured. They could still be worse")
        self.for_exp = Rule(bits, zero, space.get("exp_error"), name="forExp", stops=stops)
        self.taken = Rule(bits, zero, name="taken", stops=stops)  # a tiny input that a step takes as 0. Nothing else is rounded there
        self.taken.part, self.takes_as_0 = Fraction(0), found["zero inputs"] if "chip" in space else set()
        self.looking = True  # for averages and the like
        self.axes, self.facts, self.exact = list(self.loops), [], set(space.get("exact", ()))  # loops that always have all steps
        self.ranges = space["inputs"]
        steps = [self.input(i, name, *said) for i, (name, said) in enumerate(self.ranges.items())]
        self.python = lambda given: in_python(text, given, self.axes)
        self.result = self.step(space["kernel"](**dict(zip(self.ranges, steps))))  # by name, so the order doesn't matter

    # ---- the words of a kernel

    def input(self, i, name, lo, hi, *loops):
        return Step(self, f"input {i} {lean(lo)} {lean(hi)}", lambda given, chip: given[name], says=name)

    def step(self, x):
        if isinstance(x, Step):
            return x
        stored = Fraction(float(self.plain.store(float(x))))
        const = Step(self, f"const {lean(Fraction(x))}", lambda given, chip: np.float64(x), says=f"{x}")
        return const if stored == Fraction(x) else self.rounded(self.plain, const)

    def rounded(self, rule, a, says=None):
        store = lambda given, chip, a: rule.store(a) if chip else a
        return Step(self, f"round {rule.name} {{0}}", store, a, says=says or a.says)

    def as_taken(self, name, a):
        """This input as the step sees it: some chips take tiny inputs as 0, in some steps."""
        name = {"div": "divide", "sub": "subtract", "mul": "multiply", "square": "multiply"}.get(name, name)
        large = a.word == "const" and abs(a.run(None, False)) >= self.taken.zero_below
        return a if name not in self.takes_as_0 or large else self.rounded(self.taken, a)

    def one(self, name, rule, a, work, says=None):
        a = self.as_taken(name, self.step(a))
        run = lambda given, chip, a: rule.store(work(a)) if chip else work(a)
        return Step(self, f"{name} {rule.name} {{0}}", run, a, says=says or f"{name}({a.says})")

    def two(self, name, a, b, work, sign):
        rule, a, b = self.plain, self.as_taken(name, self.step(a)), self.as_taken(name, self.step(b))
        run = lambda given, chip, a, b: rule.store(work(a, b)) if chip else work(a, b)
        return Step(self, f"{name} {rule.name} {{0}} {{1}}", run, a, b, says=f"({a.says} {sign} {b.says})")

    def exp(self, a):
        return self.one("exp", self.for_exp, a, np.exp)

    def sqrt(self, a):
        return self.one("sqrt", self.plain, a, np.sqrt)

    def square(self, a):
        return self.one("square", self.plain, a, np.square)

    def abs(self, a):
        return Step(self, "abs {0}", lambda given, chip, a: np.abs(a), self.step(a), says=f"abs({self.step(a).says})")

    def maximum(self, a, b):
        a, b = self.step(a), self.step(b)
        return Step(self, "max {0} {1}", lambda given, chip, a, b: np.maximum(a, b), a, b, says=f"maximum({a.says}, {b.says})")

    def top(self, a, loop):
        a, at = self.step(a), self.axes.index(loop)
        return Step(self, f"top {at} {{0}}", lambda given, chip, a: self.wide(given, a, at).max(at, keepdims=True), a, says=f"top({a.says})")

    def wide(self, given, a, at):
        """A number that doesn't change along a loop is still added up once per step."""
        a = np.asarray(a).reshape(np.shape(a) or (1,) * len(self.axes))
        shape = list(a.shape)
        shape[at] = given[None][at]
        return np.broadcast_to(a, shape)

    def total(self, a, loop, says=None, rule=None):
        a, at = self.step(a), self.axes.index(loop)
        rule, most, deep = rule or self.summing, self.loops[loop], self.deep.get(loop, self.loops[loop])

        if self.share_of(under(a), at, 1) and not self.share_of(under(a), at, 0):
            a = self.turned(a)

        def run(given, chip, a):
            a = self.wide(given, a, at)
            if not chip:
                return a.sum(at, keepdims=True)
            with np.errstate(all="ignore"):  # one after the other, in the numbers that the chip adds up in
                return rule.store(np.take(np.cumsum(a, at, dtype=rule.kind), [-1], at))

        added = Step(self, f"sum {rule.name} {at} {most} {deep} {{0}}", run, a, says=says or f"total({a.says})")
        return self.summed(added if rule.kind is self.plain.kind else self.rounded(self.plain, added), a, at)

    def dot(self, a, b, loop):
        a, b = self.step(a), self.step(b)
        product = Step(self, "mul unrounded {0} {1}", lambda given, chip, a, b: a * b, a, b, says=f"{a.says} * {b.says}")
        return self.total(product, loop, f"dot({a.says}, {b.says})", self.adding)

    def known(self, a, lo, hi, size=None):
        """A fact about the exact value. If `a` is a step that rounds, the fact comes before its rounding."""
        a, size = self.step(a), max(abs(lo), abs(hi)) if size is None else size
        late = a.text.split()
        rounds = late[0] in ("add", "sub", "mul", "div", "square") and late[1] == "chip"
        inner = self.exactly(a) if rounds else a
        text = f"known {lean(lo)} {lean(hi)} {lean(size)} {{0}}"
        fact = Step(self, text, lambda given, chip, x: x, inner, says=a.says)
        fact.fact = len(self.facts)
        self.facts.append((inner, lo, hi, size, f"{a.says} is between {lo} and {hi}, and its size at most {size}"))
        return self.rounded(self.plain, fact) if rounds else fact

    # ---- kernels that bring their facts along, with proofs

    def from_library(self, step, text, *parts):
        """`step` is this kernel from Model/RoundedKernels.lean. Lean checks that it is the same."""
        step.library = text, parts
        return step

    def row_size(self, x, loop, least):
        if self.takes_as_0 & {"divide", "sqrt", "multiply"}:
            raise TypeError("the proof about row_size isn't for a chip that takes tiny inputs as 0. Write the steps out instead")
        if self.plain.store(least) != least or least <= 0:
            raise TypeError("least has to be a number that the chip stores exactly, like 2**-8")
        if self.plain.store(float(self.loops[loop])) != self.loops[loop]:
            raise TypeError(f"this kernel divides by {self.loops[loop]}, which the chip can't store exactly")
        x, n, at, number = self.afresh(x), self.loops[loop], self.axes.index(loop), lean(least)
        self.exact.add(loop)
        self.looking = False
        least = self.step(least)
        largest = self.maximum(self.top(self.abs(x), loop), least)
        small = self.rounded(self.plain, self.fact_from("-1", "1", "1", self.exactly(x / largest)))
        rest = self.rounded(self.plain, self.fact_from("0", "1", "1", self.exactly(least / largest)))
        count = Step(self, f"const ({n} : ℕ)", lambda given, chip: np.float64(n), says=str(n))
        mean = self.exactly(self.again(self.total(self.square(small), loop)) / count + self.square(rest))
        mean = self.rounded(self.plain, self.fact_from(f"1 / ({n} : ℕ)", "2", "2", mean))
        text = f"scaledRowSize chip adding {at} {n} {self.deep.get(loop, n)} {number} (afresh {{0}})"
        self.looking = True
        return self.from_library(largest * self.sqrt(mean), text, *x.parts)

    def afresh(self, a):
        a = self.step(a)
        return Step(self, "afresh {0}", lambda given, chip, x: x, a, says=a.says)

    def fact_from(self, lo, hi, size, a, *about):
        """A fact that the library has a proof of."""
        return Step(self, f"known ({lo}) ({hi}) ({size}) {{0}}", lambda given, chip, x, *_: x, a, *about, says=a.says)

    def exactly(self, a):
        """The same step, before its rounding."""
        run = lambda given, chip, *parts: a.run(given, False, *parts)
        return Step(self, a.text.replace(" chip ", " unrounded ", 1), run, *a.parts, says=a.says)

    def again(self, a):
        """Round a sum to the chip's numbers, if `total` hasn't done that already."""
        return a if a.text.startswith("round") else self.rounded(self.plain, a)

    # ---- averages and the like, which ranges alone don't show. tools/Rounding.lean has the proofs

    def seeing(self, lemma, at, step, *about, times=False):
        """A proved fact about the exact value of `step`, in a kernel that uses it without saying so."""
        low, high, size = {
            "below": ("Rounding.lowOf {0}", "0", "Rounding.sizeOf {0}"),
            "from_one": ("1", "Rounding.highOf {0}", "Rounding.sizeOf {0}"),
            "from_least": ("Rounding.lowOf {1}", "Rounding.highOf {0}", "Rounding.sizeOf {0}"),
            "share": ("0", "1", "1"),
        }.get(lemma, ("-Rounding.sizeOf {2}", "Rounding.sizeOf {2}", "Rounding.sizeOf {2}"))
        found = self.fact_from(low, high, size, step, *about)
        found.seen = lemma, at, about, times
        return found

    def minus(self, a, b):
        step, top = self.two("sub", a, b, np.subtract, "-"), under(b)
        if self.looking and top.word == "top" and same(top.parts[0], a):
            return self.rounded(self.plain, self.seeing("below", top.more[0], self.exactly(step), a))
        return step

    def turned(self, a):
        """The same product with its sides swapped."""
        return Step(self, a.text, a.run, *(reversed(a.parts) if a.word == "mul" else map(self.turned, a.parts)), says=a.says)

    def share_of(self, product, at, side):
        """(the weight w, is it a product), if this side of a product is w divided by the sum of all w."""
        if product.word == "mul" and (found := quotient(under(product.parts[side]))):
            weight, below, times = found
            if below.word == "sum" and below.more[1] == str(at) and same(below.parts[0], weight) and never_below_0(weight):
                return weight, times
        return None

    def summed(self, step, a, at):
        if not self.looking:
            return step
        weight, score = under(a), None
        if weight.word == "exp":
            score = under(weight.parts[0])
        if score is not None and score.word == "sub" and (top := under(score.parts[1])).word == "top":
            if top.more[0] == str(at) and same(top.parts[0], score.parts[0]):
                return self.seeing("from_one", at, step, score.parts[0])
        if share := self.share_of(weight, at, 0):
            return self.seeing("average_of_shares", at, step, share[0], weight.parts[1], times=share[1])
        return self.seeing("from_least", at, step, a) if never_below_0(a) else step

    def divide(self, a, b):
        return self.over(self.two("div", a, b, np.divide, "/"))

    def times(self, a, b):
        if reciprocal(a) is not None and reciprocal(b) is None:
            a, b = b, a
        return self.over(self.two("mul", a, b, np.multiply, "*"))

    def over(self, step):
        """A division, or a product with 1 / something."""
        if not self.looking or not (found := quotient(step)):
            return step
        a, below, times = found
        if below.word != "sum" or not never_below_0(below.parts[0]):
            return step
        lemma, above, weight, at = None, under(a), below.parts[0], below.more[1]
        if same(a, weight):
            lemma, about = "share", [a]
        elif above.word == "sum" and above.more[1] == at and (product := under(above.parts[0])).word == "mul":
            if same(product.parts[1], weight) and not same(product.parts[0], weight):
                a = self.turned(a)
                step, product = Step(self, step.text, step.run, a, step.parts[1], says=step.says), under(under(a).parts[0])
            if same(product.parts[0], weight):
                lemma, about = "average", product.parts
        return self.rounded(self.plain, self.seeing(lemma, at, self.exactly(step), *about, times=times)) if lemma else step

    # ---- numbers

    def work_out(self, given, chip):
        done = {}

        def value(step):
            if id(step) not in done:
                done[id(step)] = step.run(given, chip, *map(value, step.parts))
            return done[id(step)]

        with np.errstate(all="ignore"):
            result = value(self.result)
            wrong = None

            def size(step):
                """If nothing cancelled: the same as `size` in Model/Rounding.lean."""
                word, parts = step.text.split()[0], step.parts
                if word in ("input", "const", "exp", "sqrt", "afresh"):
                    return np.abs(value(step))
                first = size(parts[0])
                if word in ("add", "sub"):
                    return first + size(parts[1])
                if word == "div":
                    return first / np.abs(value(parts[1]))
                if word == "max":
                    return np.maximum(first, size(parts[1]))
                return first if word in ("round", "abs", "known") else step.run(given, False, first, *map(size, parts[1:]))

            for step, lo, hi, most, says in [] if chip else self.facts:
                x = value(step)
                fine = (x >= lo - 1e-9 * abs(lo)) & (x <= hi + 1e-9 * abs(hi))
                if not np.all(fine) or not np.all(size(step) <= most * (1 + 1e-9)):
                    wrong = says
        return result, wrong

    def steps(self):
        """Every step once, each after the steps it uses."""
        found = {}

        def visit(step):
            if id(step) not in found:
                for part in step.parts:
                    visit(part)
                found[id(step)] = step

        visit(self.result)
        return list(found.values())


def search(q, seconds):
    """The furthest off that we can find: first random inputs, then small changes to the worst one."""
    random, end = np.random.default_rng(0), time.time() + seconds
    worst, best, tried, wrong = -1.0, None, 0, None

    def draw(lo, hi, shape):
        way = random.integers(5)
        if way == 0:
            return random.uniform(lo, hi, shape)
        if way == 1:
            return random.choice([lo, hi, (lo + hi) / 2, lo / 2, hi / 3], shape)
        if way == 2:  # all about the same
            return np.clip(random.uniform(lo, hi) + random.normal(0, (hi - lo) / 1000, shape), lo, hi)
        if way == 3:  # one large, the others small
            return np.where(random.random(shape) < 2 / max(2, np.size(np.empty(shape))), hi, lo + (hi - lo) * random.random())
        return np.clip(random.choice([-1, 1], shape) * max(abs(lo), abs(hi)) * 10.0 ** random.uniform(-6, 0, shape), lo, hi)

    def stored(x, lo, hi):
        """An input as the chip's memory has it. Tiny ones stay: only a step may take them as 0."""
        with np.errstate(over="ignore"):
            return np.clip(np.asarray(x).astype(q.plain.kind).astype(np.float64), lo, hi)

    while time.time() < end or not tried:
        if best is None or random.random() < 0.5:
            counts = [n if a in q.exact or random.random() < 0.7 else int(random.integers(1, n + 1)) for a, n in q.loops.items()]
            given = {None: counts}
            for name, (lo, hi, *loops) in q.ranges.items():
                shape = tuple(n if a in loops else 1 for a, n in zip(q.axes, counts))
                given[name] = stored(draw(lo, hi, shape), lo, hi)
        else:
            given = dict(best)
            name = list(q.ranges)[random.integers(len(q.ranges))]
            lo, hi, *_ = q.ranges[name]
            x = given[name]
            part = random.random(x.shape) < random.choice([0.02, 0.2, 1])
            given[name] = stored(np.where(part, x + random.normal(0, (hi - lo) * 10.0 ** random.uniform(-4, 0), x.shape), x), lo, hi)
        tried += 1
        right, problem = q.work_out(given, False)
        wrong = wrong or problem
        if tried <= 300 and differ(q.python(given), right, given):
            raise ValueError("this tool reads the kernel in another way than Python does. Please report it")
        with np.errstate(invalid="ignore"):
            found = np.max(np.abs(q.work_out(given, True)[0] - right))
        found = np.inf if np.isnan(found) else float(found)
        if found > worst:
            worst, best = found, given
            if q.within is not None and worst > q.within:
                break
            if np.isinf(worst):
                break
    return worst, best, tried, wrong


def rule_files(names=("rounding", "ranges", "average_facts", "row_size_facts")):
    """The finished proofs as compiled files. Made once, then again only if something changed."""
    lean, path = check.lean_home()
    texts = [(check.HOME / "claims" / n / f).read_bytes() for n in names for f in ("Claim.lean", "Proof.lean")]
    texts += [(check.HOME / "Model" / f"{f}.lean").read_bytes() for f in ("Rounding", "RoundedKernels")]
    texts += [(check.HOME / "tools/Rounding.lean").read_bytes(), inspect.getsource(rule_files).encode()]
    folder = WORK / hashlib.sha256(b"".join(texts)).hexdigest()[:16]
    if not (folder / "done").exists():
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for name in names:
            for file in ("Claim", "Proof"):
                text = (check.HOME / "claims" / name / f"{file}.lean").read_text(encoding="utf-8")
                # agents choose the same names for their lemmas, so everything a file declares gets its own ending
                made = re.findall(r"^(?:@\[.*?\]\s*)?(?:private |noncomputable )*(?:theorem|lemma|def|abbrev|structure|inductive)\s+([\w']+)", text, re.MULTILINE)
                for word in {"Claim", *made}:
                    text = re.sub(rf"(?<![\w'.]){re.escape(word)}(?![\w'])", f"{word}_{name}", text)
                files.append(f"{file}_{name}")
                (folder / f"{files[-1]}.lean").write_text(text, encoding="utf-8")
        files.append("Rounding")
        (folder / "Rounding.lean").write_text((check.HOME / "tools/Rounding.lean").read_text(encoding="utf-8"), encoding="utf-8")
        problem, _ = check.compile_files(folder, files, 900, lean, path)
        if problem:
            raise SystemExit(problem)
        (folder / "done").touch()
    return folder


def in_lean(q):
    """(the kernel as Lean definitions, a name for each step, a line that prints the limits of each)"""
    lines = [f"def {r.name} : Rule := {r.lean()}" for r in (q.plain, q.adding, *([q.summing] if q.summing is not q.adding else []), q.for_exp, *([q.taken] if q.takes_as_0 else []))]
    steps = q.steps()
    names = {id(s): f"s{i}" for i, s in enumerate(steps)}
    lines += [f"def {names[id(s)]} : Program := {s.text.format(*(names[id(p)] for p in s.parts))}" for s in steps]
    lines += [f"def kernel : Program := {names[id(q.result)]}", ""]
    show = 's!"{a.rel.num} {a.rel.den} {a.size.num} {a.size.den} {a.abs.num} {a.abs.den}"'
    ask = f'#eval ([{", ".join(names.values())}].map fun p => match limits p with | some a => {show} | none => "none")'
    return lines, names, ask


def conditions(q, names):
    """What the answer rests on, and a proof for each step that it `Fits` if they hold."""
    loops = range(len(q.loops))
    inside = " ∧ ".join(f"at_ {i} < g.count {i}" for i in loops)
    lines = ["/-- `at_` says which step of each loop we look at. -/", f"def Inside (g : Given) (at_ : ℕ → ℕ) : Prop := {inside}", ""]
    for i in loops:
        keeps = ", ".join("by simpa [Inside] using h" if i == j else f"by simpa [Inside] using k{'.2' * j}{'.1' if j < len(loops) - 1 else ''}" for j in loops)
        lines += [f"theorem inside{i} {{g : Given}} {{at_ : ℕ → ℕ}} (k : Inside g at_) (i : ℕ) (h : i < g.count {i}) :",
                  f"    Inside g (Function.update at_ {i} i) := {f'⟨{keeps}⟩' if len(loops) > 1 else keeps}", ""]  # fmt: skip
    lines += ["/-- Everything this answer rests on, besides how the chip rounds. -/", "structure Conditions (g : Given) : Prop where"]
    for i, (name, (lo, hi, *_)) in enumerate(q.ranges.items()):
        lines += [f"  /-- {name} -/", f"  input{i} : ∀ at_, Inside g at_ → (({lean(lo)} : ℚ) : ℝ) ≤ g.value {i} at_ ∧ g.value {i} at_ ≤ (({lean(hi)} : ℚ) : ℝ)"]
    for i, (name, n) in enumerate(q.loops.items()):
        lines += [f"  /-- steps of the loop {name} -/", f"  some{i} : 0 < g.count {i}"]
        lines += [f"  most{i} : g.count {i} {'=' if name in q.exact else '≤'} {n}"]
    for i, (step, lo, hi, size, says) in enumerate(q.facts):
        x = f"g {names[id(step)]} at_"
        low, high, most = (f"(({lean(k)} : ℚ) : ℝ)" for k in (lo, hi, size))
        lines += [f"  fact{i} : ∀ at_, Inside g at_ → {low} ≤ exact {x} ∧ exact {x} ≤ {high} ∧ size {x} ≤ {most}"]
    lines.append("")
    done = set()

    def fits(part):
        return f"fits_{names[id(part)]} g c at_ k"

    def in_loop(part, i):
        """The same in every step of loop number i."""
        return f"(fun i h => fits_{names[id(part)]} g c _ (inside{i} k i h))"

    def visit(step):
        if id(step) in done:
            return
        done.add(id(step))
        me = names[id(step)]
        claim = f"theorem fits_{me} (g : Given) (c : Conditions g) (at_ : ℕ → ℕ) (k : Inside g at_) : Fits g {me} at_ :="
        if step.library:
            text, (x,) = step.library
            visit(x)
            i, name = text.split()[3], text.format(names[id(x)])
            lines.append(f"theorem same_{me} : {me} = {name} := rfl")
            lines.append(f"{claim} by\n  rw [same_{me}]\n  exact (proof_row_size_facts _ _ _ _ _ _ _ g at_ (by norm_num) c.most{i} "
                         f"(by norm_num) (c.most{i} ▸ {in_loop(x, i)}) (by decide +kernel)).1")  # fmt: skip
            return
        for part in step.parts:
            visit(part)
        word, more = step.word, step.more
        inside = [fits(p) for p in step.parts]
        if step.seen:
            lemma, i, about, times = step.seen
            inner, w = names[id(step.parts[0])], names[id(about[0])]
            at_step = "k" + ".2" * int(i) + (".1" if int(i) < len(loops) - 1 else "")
            good, found = "(by decide +kernel)", "(by decide +kernel)"
            given = {
                "below": f"(s := {w}) {{}} {found} {at_step} rfl",
                "from_one": f"(s := {w}) {{}} {found} c.some{i} rfl",
                "from_least": f"(w := {w}) {{}} {found} c.some{i} {in_loop(about[0], i)} {good} rfl",
                "share": f"(w := {w}) {{}} {at_step} {in_loop(about[0], i)} {good} rfl rfl",
            }.get(lemma)
            if not given:
                given = f"(w := {w}) (v := {names[id(about[1])]}) {{}} c.some{i} {in_loop(about[0], i)} {good} {in_loop(about[1], i)} {found} rfl rfl"
            if times and lemma == "average_of_shares":
                lemma += "_times"
            elif times:
                given = given.removesuffix("rfl rfl") + "(times _ _) (times_size _ _)"
            proof = f"{lemma} (p := {inner}) (loop := {i}) {given.format(f'({inside[0]})')}"
        elif word == "input":
            proof = f"c.input{more[0]} at_ k"
        elif word == "const":
            proof = "trivial"
        elif word == "sum":
            i = more[1]
            proof = f"⟨{'le_of_eq ' if q.axes[int(i)] in q.exact else ''}c.most{i}, {in_loop(step.parts[0], i)}⟩"
        elif word == "top":
            proof = f"⟨c.some{more[0]}, {in_loop(step.parts[0], more[0])}⟩"
        elif word == "known":
            proof = f"⟨{inside[0]}, c.fact{step.fact} at_ k⟩"
        else:
            proof = inside[0] if len(inside) == 1 else f"⟨{', '.join(inside)}⟩"
        lines.append(f"{claim} {proof}")

    visit(q.result)
    return [*lines, ""]


def prove(q):
    """What Lean says: {"limit", "rel", "size", "abs", "lean"} or {"stopped at"}."""
    steps = q.steps()
    lines = [f"import {name}" for name in ("Proof_rounding", "Proof_row_size_facts", "Rounding")]
    lines += ["import Model.RoundedKernels", "open ComputeProofs Rounding Program", ""]
    defined, names, ask = in_lean(q)
    lines += defined
    folder = rule_files()
    lean_, path = check.lean_home()
    path += os.pathsep + str(folder)
    with tempfile.TemporaryDirectory() as own:
        own = Path(own)
        (own / "Answer.lean").write_text("\n".join([*lines, ask]), encoding="utf-8")
        worked, said = check.run(str(lean_ / "lean"), "Answer.lean", folder=own, LEAN_PATH=path)
        found = re.findall(r"none|-?\d+(?: -?\d+){5}", said)
        if not worked or len(found) != len(steps):
            raise SystemExit(said)
        if found[-1] == "none":
            return {"stopped at": next(s.says for s, x in zip(steps, found) if x == "none")}
        n = list(map(int, found[-1].split()))
        rel, size, more = Fraction(n[0], n[1]), Fraction(n[2], n[3]), Fraction(n[4], n[5])
        limit = rel * size + more
        digits = Fraction(10) ** (2 - int(np.floor(np.log10(float(limit))))) if limit else 1
        short = Fraction(-(-limit * digits // 1)) / digits  # three digits, rounded up
        facts = f"a.off ≤ {lean(short)} ∧ a.rel = {lean(rel)} ∧ a.abs = {lean(more)}"
        lines += conditions(q, names)
        lines += [f"""/-- Whatever a chip like this answers, it is at most this far off. The second part says it as a part of the
result's size, which is |result| if nothing cancels. -/
theorem answer (g : Given) (c : Conditions g) (at_ : ℕ → ℕ) (k : Inside g at_) (v : ℝ)
    (run : Runs g kernel at_ v) :
    |v - exact g kernel at_| ≤ (({lean(short)} : ℚ) : ℝ) ∧
    |v - exact g kernel at_| ≤ (({lean(rel)} : ℚ) : ℝ) * size g kernel at_ + (({lean(more)} : ℚ) : ℝ) := by
  have h : ∃ a, limits kernel = some a ∧ {facts} := by
    have : (limits kernel).any (fun a => decide ({facts})) = true := by decide +kernel
    simpa [Option.any_eq_true] using this
  obtain ⟨a, h1, h2, h3, h4⟩ := h
  have h5 := (proof_rounding kernel g at_ v a (fits_{names[id(q.result)]} g c at_ k) run h1).2
  exact ⟨h5.2.trans (by exact_mod_cast h2), h3 ▸ h4 ▸ h5.1⟩
"""]
        (own / "Answer.lean").write_text("\n".join(lines), encoding="utf-8")
        problem, _ = check.compile_files(own, ["Answer"], 900, lean_, path)
        if problem:
            raise SystemExit(problem)
        (seen,) = check.inspect("Answer", "answer", LEAN_PATH=path + os.pathsep + str(own))
        if problem := check.wrong(seen):
            raise SystemExit(problem)
    return {"limit": float(short), "rel": float(rel), "size": float(size), "abs": float(more), "lean": "\n".join(lines)}


def answer(path, seconds=3, quick=False):
    try:
        q = Question(path)
    except (ArithmeticError, AttributeError, LookupError, NameError, SyntaxError, TypeError, ValueError) as problem:
        return {"verdict": "error", "why": f"{type(problem).__name__}: {problem}"}
    try:
        worst, best, tried, wrong = search(q, seconds)
    except ValueError as problem:
        return {"verdict": "error", "why": str(problem)}
    found = {"worst found": worst, "tried": tried, "within": q.within, "facts": [x[-1] for x in q.facts]}
    if q.notes:
        found["not covered"] = "; ".join(q.notes)
    if wrong:
        return found | {"verdict": "not settled", "why": f"this fact is false: {wrong}"}
    if q.within is not None and worst > q.within:
        example = {k: np.squeeze(v).tolist() for k, v in best.items() if k is not None}
        return found | {"verdict": "broken", "example": example}
    if quick:
        return found | {"verdict": "not settled", "why": "Lean wasn't asked"}
    found |= check.in_turn(lambda: prove(q))
    if "limit" not in found:
        why = f"no limit: `{found['stopped at']}` may be too large for the chip's numbers, divide by something near 0, or the like"
        return found | {"verdict": "not settled", "why": why}
    if worst > found["limit"] * (1 + 1e-9):  # this must never happen. Then a rule or `adds` is wrong, or this tool is
        why = f"an input was found that is off by {worst:.3g}, more than the proved limit of {found.pop('limit'):.3g}. So don't trust that limit"
        return found | {"verdict": "not settled", "why": why}
    if q.within is not None and found["limit"] > q.within:
        return found | {"verdict": "not settled", "why": "the proved limit is larger than that, but no input was found that is"}
    return found | {"verdict": "proved if" if found["facts"] else "proved"}


def in_words(x):
    lines, sure = [x["verdict"].upper()], x["verdict"] != "proved if"
    if not sure:
        lines[0] = f"PROVED, IF THIS IS TRUE: {'; '.join(x['facts'])}. Nobody proved that, it was only tested."
    if "why" in x:
        lines[0] += f": {x['why']}"
    if "limit" in x:
        lines.append(f"{'The' if sure else 'Then the'} answer is off by at most {x['limit']:.3g}, for every input in these ranges, and nothing overflows.")
        more = f" plus {x['abs']:.2g}" if x["abs"] else ""
        lines.append(f"Or: {np.ceil(x['rel'] * 1e4) / 100:.2f}% of the result{more}, if nothing cancels on the way.")
    if x["verdict"] == "error":
        return lines[0]
    lines.append(f"The furthest off in {x['tried']:,} tried inputs: {x['worst found']:.3g}")
    if "example" in x:
        lines.append(f"With: {json.dumps(x['example'])[:600]}")
    for fact in x["facts"] if sure else ():
        lines.append(f"Assumed, not proved: {fact}")
    if "not covered" in x:
        lines.append(f"Careful: {x['not covered']}.")
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--quick", action="store_true", help="only try inputs, without Lean")
    parser.add_argument("--seconds", type=float, default=3, help="how long to try inputs")
    options = parser.parse_args()
    found = answer(options.question, options.seconds, options.quick)
    print(json.dumps(found, ensure_ascii=False, indent=1) if options.json else in_words(found))


if __name__ == "__main__":
    main()
