"""How far off can a kernel be because of rounding? It takes seconds, and Lean proves the answer.

    python tools/rounding.py QUESTION.py [--json] [--quick]

A question is a small Python file, or a .md file with one ```python block:

    bits = 16                # the chip's numbers, 16 or 32
    zero_below = 2**-14      # a rule of the chip: smaller results become 0. May be left out
    sums = 32                # numbers that the chip adds up in. Without it, the same as bits
    exp_error = 2**-9        # how far off exp can be, as a part of the result. Without it, like other steps
    loops = {"key": 128}     # the most steps of each loop
    inputs = {"score": (-8, 8, "key"), "value": (-1, 1, "key")}    # smallest, largest, and its loops
    exact = ["key"]          # loops that always have all their steps. May be left out
    within = 0.02            # how far off is still fine. May be left out

    def kernel(score, value):
        weight = exp(score - top(score, "key"))
        return total(weight * value, "key") / total(weight, "key")

It can use + - * / and exp, sqrt, abs, square, maximum(a, b), total(x, loop), top(x, loop) for the largest,
dot(x, y, loop) for a sum whose products aren't rounded first, and known(x, lo, hi, size) for a fact about
the exact x that the ranges don't show. afresh(x) says that the error of x counts as a part of x itself from here
on, and not of larger numbers that cancelled on the way. Try it if the limit is large. `softmax(score, value, loop)` and `row_size(x, loop, least)` bring their
facts along, with proofs.

Answers: PROVED is a limit for every input in the ranges. BROKEN is an input that is further off than `within`.
NOT SETTLED is everything else, and says which step stopped it. ERROR means it couldn't be read. The limit holds for a chip that rounds as said
above, and only if this kernel is the one that runs. Nobody has proved the facts you give with known().
"""

import argparse
import hashlib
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
import search as tests  # noqa: E402

KINDS = {16: np.float16, 32: np.float32}
WORK = Path(os.environ.get("PROOFS_WORK", check.HOME / "work")) / "rounding-rule"


class Rule:
    """How one kind of step rounds: the same as `Rule` in Model/Rounding.lean."""

    def __init__(self, bits, zero_below=0, error=None, name=None):
        self.kind, self.zero_below, self.error = KINDS[bits], zero_below, error
        part, tiny, most = {16: (11, 25, 65504), 32: (24, 126, 2**127)}[bits]
        self.part = max(Fraction(1, 2**part), Fraction(error or 0))
        self.tiny, self.most = max(Fraction(1, 2**tiny), Fraction(zero_below)), most
        self.name = name

    def lean(self):
        return f"⟨{lean(self.part)}, {lean(self.tiny)}, {lean(self.most)}⟩"

    def store(self, x):
        """What a chip like this stores for x, which is in 64 bits. An `error` that exp may have isn't imitated."""
        with np.errstate(all="ignore"):
            x = np.asarray(x).astype(self.kind).astype(np.float64)
            return np.where(np.abs(x) < self.zero_below, 0.0, x)


def lean(q):
    q = Fraction(q)
    return f"({q.numerator} : ℚ)" if q.denominator == 1 else f"({q.numerator} / {q.denominator} : ℚ)"


class Step:
    """One step of the kernel. `chip` and `exact` work it out in numbers, `text` is the step in Lean."""

    def __init__(self, q, text, run, *parts, says=""):
        self.q, self.text, self.run, self.parts, self.says = q, text, run, parts, says
        self.library = self.fact = None  # for kernels from Model/RoundedKernels.lean, and for known()

    def __add__(self, b):
        return self.q.two("add", self, b, np.add, "+")

    def __sub__(self, b):
        return self.q.two("sub", self, b, np.subtract, "-")

    def __mul__(self, b):
        return self.q.two("mul", self, b, np.multiply, "*")

    def __truediv__(self, b):
        return self.q.two("div", self, b, np.divide, "/")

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


class Question:
    def __init__(self, path):
        self.given = {}
        words = "afresh exp sqrt abs square maximum total top dot known softmax row_size".split()
        space = {name: getattr(self, name) for name in words} | {"__builtins__": tests.PYTHON}
        exec(tests.only_calculates(Path(path).read_text(encoding="utf-8")), space)  # noqa: S102
        for name in ("loops", "inputs", "kernel"):
            if name not in space:
                raise ValueError(f"the question has no `{name}`")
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
        self.loops, self.within = dict(space["loops"]), space.get("within")
        self.deep = space.get("adds", {})
        self.plain = Rule(bits, zero, name="chip")
        self.adding = Rule(sums, zero if sums == bits else 0, name="adding")
        self.for_exp = Rule(bits, zero, space.get("exp_error"), name="forExp")
        self.axes, self.facts, self.exact = list(self.loops), [], set(space.get("exact", ()))  # loops that always have all steps
        self.ranges = space["inputs"]
        steps = [self.input(i, name, *said) for i, (name, said) in enumerate(self.ranges.items())]
        self.result = self.step(space["kernel"](*steps))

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

    def one(self, name, rule, a, work, says=None):
        a = self.step(a)
        run = lambda given, chip, a: rule.store(work(a)) if chip else work(a)
        return Step(self, f"{name} {rule.name} {{0}}", run, a, says=says or f"{name}({a.says})")

    def two(self, name, a, b, work, sign):
        rule, a, b = self.plain, self.step(a), self.step(b)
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

    def total(self, a, loop, says=None):
        a, at = self.step(a), self.axes.index(loop)
        rule, most, deep = self.adding, self.loops[loop], self.deep.get(loop, self.loops[loop])

        def run(given, chip, a):
            a = self.wide(given, a, at)
            if not chip:
                return a.sum(at, keepdims=True)
            with np.errstate(all="ignore"):  # one after the other, in the numbers that the chip adds up in
                return rule.store(np.take(np.cumsum(a, at, dtype=rule.kind), [-1], at))

        added = Step(self, f"sum {rule.name} {at} {most} {deep} {{0}}", run, a, says=says or f"total({a.says})")
        return added if rule.kind is self.plain.kind else self.rounded(self.plain, added)

    def dot(self, a, b, loop):
        a, b = self.step(a), self.step(b)
        product = Step(self, "mul unrounded {0} {1}", lambda given, chip, a, b: a * b, a, b, says=f"{a.says} * {b.says}")
        return self.total(product, loop, f"dot({a.says}, {b.says})")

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

    # ---- kernels from Model/RoundedKernels.lean, whose facts are proved

    def from_library(self, step, text, claim, *parts):
        """`step` is this kernel from the library. Lean checks that it is the same."""
        step.library = text, claim, parts
        return step

    def softmax(self, score, value, loop):
        score, value, n, at = self.step(score), self.step(value), self.loops[loop], self.axes.index(loop)
        below = self.fact_from("-(2 * Rounding.sizeOf {1})", "0", "2 * Rounding.sizeOf {1}", self.exactly(score - self.top(score, loop)), score)
        weight = self.exp(self.rounded(self.plain, below))
        added = self.fact_from("1", f"({n} : ℕ)", f"({n} : ℕ)", self.again(self.total(weight, loop)))
        average = self.exactly(self.again(self.dot(weight, value, loop)) / added)
        found = self.rounded(self.plain, self.fact_from("-Rounding.sizeOf {1}", "Rounding.sizeOf {1}", "Rounding.sizeOf {1}", average, value))
        text = f"softmax chip forExp adding {at} {n} {self.deep.get(loop, n)} {{0}} {{1}}"
        return self.from_library(found, text, "softmax_facts", score, value)

    def row_size(self, x, loop, least):
        if self.plain.store(least) != least or least <= 0:
            raise TypeError("least has to be a number that the chip stores exactly, like 2**-8")
        x, n, at, number = self.afresh(x), self.loops[loop], self.axes.index(loop), lean(least)
        self.exact.add(loop)
        least = self.step(least)
        largest = self.maximum(self.top(self.abs(x), loop), least)
        small = self.rounded(self.plain, self.fact_from("-1", "1", "1", self.exactly(x / largest)))
        rest = self.rounded(self.plain, self.fact_from("0", "1", "1", self.exactly(least / largest)))
        count = Step(self, f"const ({n} : ℕ)", lambda given, chip: np.float64(n), says=str(n))
        mean = self.exactly(self.again(self.total(self.square(small), loop)) / count + self.square(rest))
        mean = self.rounded(self.plain, self.fact_from(f"1 / ({n} : ℕ)", "2", "2", mean))
        text = f"scaledRowSize chip adding {at} {n} {self.deep.get(loop, n)} {number} (afresh {{0}})"
        return self.from_library(largest * self.sqrt(mean), text, "row_size_facts", *x.parts)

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
        return np.clip(q.plain.store(x), lo, hi)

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


def rule_files(names):
    """The finished proofs as compiled files. Made once, then again only if something changed."""
    lean, path = check.lean_home()
    texts = [(check.HOME / "claims" / n / f).read_bytes() for n in names for f in ("Claim.lean", "Proof.lean")]
    texts += [(check.HOME / "Model" / f"{f}.lean").read_bytes() for f in ("Rounding", "RoundedKernels")]
    folder = WORK / hashlib.sha256(b"".join(texts)).hexdigest()[:16]
    if not (folder / "done").exists():
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for name in names:  # two claims can't both be called Claim, so each gets its own name here
            for file in ("Claim", "Proof"):
                text = (check.HOME / "claims" / name / f"{file}.lean").read_text(encoding="utf-8")
                text = re.sub(r"\bClaim\b", f"Claim_{name}", text)
                text = re.sub(r"\btheorem proof\b", f"theorem proof_{name}", text)
                files.append(f"{file}_{name}")
                (folder / f"{files[-1]}.lean").write_text(text, encoding="utf-8")
        problem, _ = check.compile_files(folder, files, 900, lean, path)
        if problem:
            raise SystemExit(problem)
        (folder / "done").touch()
    return folder


def in_lean(q):
    """(the kernel as Lean definitions, a name for each step, a line that prints the limits of each)"""
    lines = [f"def {r.name} : Rule := {r.lean()}" for r in (q.plain, q.adding, q.for_exp)]
    steps = q.steps()
    names = {id(s): f"s{i}" for i, s in enumerate(steps)}
    lines += [f"def {names[id(s)]} : Program := {s.text.format(*(names[id(p)] for p in s.parts))}" for s in steps]
    lines += [f"def kernel : Program := {names[id(q.result)]}", ""]
    show = 's!"{a.rel.num} {a.rel.den} {a.size.num} {a.size.den} {a.abs.num} {a.abs.den}"'
    ask = f'#eval ([{", ".join(names.values())}].map fun p => match limits p with | some a => {show} | none => "none")'
    return lines, names, ask


def conditions(q, names):
    """What the answer rests on, and a proof for each step that it `Fits` if they hold."""
    lines = ["/-- Everything this answer rests on, besides how the chip rounds. -/", "structure Conditions (g : Given) : Prop where"]
    for i, (name, (lo, hi, *_)) in enumerate(q.ranges.items()):
        lines += [f"  /-- {name} -/", f"  input{i} : ∀ at_, (({lean(lo)} : ℚ) : ℝ) ≤ g.value {i} at_ ∧ g.value {i} at_ ≤ (({lean(hi)} : ℚ) : ℝ)"]
    for i, (name, n) in enumerate(q.loops.items()):
        lines += [f"  /-- steps of the loop {name} -/", f"  some{i} : 0 < g.count {i}"]
        lines += [f"  most{i} : g.count {i} {'=' if name in q.exact else '≤'} {n}"]
    for i, (step, lo, hi, size, says) in enumerate(q.facts):
        x = f"g {names[id(step)]} at_"
        low, high, most = (f"(({lean(k)} : ℚ) : ℝ)" for k in (lo, hi, size))
        lines += [f"  fact{i} : ∀ at_, {low} ≤ exact {x} ∧ exact {x} ≤ {high} ∧ size {x} ≤ {most}"]
    lines.append("")
    done = set()

    def visit(step):
        if id(step) in done:
            return
        done.add(id(step))
        me, at = names[id(step)], lambda part, where="at_": f"fits_{names[id(part)]} g c {where}"
        claim = f"theorem fits_{me} (g : Given) (c : Conditions g) (at_ : ℕ → ℕ) : Fits g {me} at_ :="
        if step.library:
            text, name, parts = step.library
            for part in parts:
                visit(part)
            i, holes = text.split()[4 if name == "softmax_facts" else 3], 8 if name == "softmax_facts" else 7
            facts = [f"(fun i _ => {at(part, '_')})" for part in parts] + ["(by decide +kernel)"] * len(parts)
            start = [f"c.some{i}", f"c.most{i}"] if name == "softmax_facts" else ["(by norm_num)", f"c.most{i}", "(by norm_num)"]
            proof = f"(proof_{name} {'_ ' * holes}g at_ {' '.join(start + facts)})" + (".1" if name == "row_size_facts" else "")
            lines.append(f"theorem same_{me} : {me} = {text.format(*(names[id(p)] for p in parts))} := rfl")
            lines.append(f"{claim} by\n  rw [same_{me}]\n  exact {proof}")
            return
        for part in step.parts:
            visit(part)
        word, *more = step.text.split()
        inside = [at(p) for p in step.parts]
        if word == "input":
            proof = f"c.input{more[0]} at_"
        elif word == "const":
            proof = "trivial"
        elif word == "sum":
            i = more[1]
            proof = f"⟨{'le_of_eq ' if q.axes[int(i)] in q.exact else ''}c.most{i}, fun _ _ => {at(step.parts[0], '_')}⟩"
        elif word == "top":
            proof = f"⟨c.some{more[0]}, fun _ _ => {at(step.parts[0], '_')}⟩"
        elif word == "known":
            proof = f"⟨{inside[0]}, c.fact{step.fact} at_⟩"
        else:
            proof = inside[0] if len(inside) == 1 else f"⟨{', '.join(inside)}⟩"
        lines.append(f"{claim} {proof}")

    visit(q.result)
    return [*lines, ""]


def prove(q):
    """What Lean says: {"limit", "rel", "size", "abs", "lean"} or {"stopped at"}."""
    steps = q.steps()
    library = sorted({s.library[1] for s in steps if s.library})
    lines = [f"import Proof_{name}" for name in ["rounding", *library]]
    lines += ["import Model.RoundedKernels", "open ComputeProofs Rounding Program", ""]
    defined, names, ask = in_lean(q)
    lines += defined
    folder = rule_files(["rounding", *library])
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
theorem answer (g : Given) (c : Conditions g) (at_ : ℕ → ℕ) (v : ℝ) (run : Runs g kernel at_ v) :
    |v - exact g kernel at_| ≤ (({lean(short)} : ℚ) : ℝ) ∧
    |v - exact g kernel at_| ≤ (({lean(rel)} : ℚ) : ℝ) * size g kernel at_ + (({lean(more)} : ℚ) : ℝ) := by
  have h : ∃ a, limits kernel = some a ∧ {facts} := by
    have : (limits kernel).any (fun a => decide ({facts})) = true := by decide +kernel
    simpa [Option.any_eq_true] using this
  obtain ⟨a, h1, h2, h3, h4⟩ := h
  have h5 := (proof_rounding kernel g at_ v a (fits_{names[id(q.result)]} g c at_) run h1).2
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
    worst, best, tried, wrong = search(q, seconds)
    found = {"worst found": worst, "tried": tried, "within": q.within, "facts": [x[-1] for x in q.facts]}
    if wrong:
        return found | {"verdict": "not settled", "why": f"this fact is false: {wrong}"}
    if q.within is not None and worst > q.within:
        example = {k: np.squeeze(v).tolist() for k, v in best.items() if k is not None}
        return found | {"verdict": "broken", "example": example}
    if quick:
        return found | {"verdict": "not settled", "why": "Lean wasn't asked"}
    with check.alone():
        found |= prove(q)
    if "limit" not in found:
        why = f"no limit: `{found['stopped at']}` may be too large for the chip's numbers, divide by something near 0, or the like"
        return found | {"verdict": "not settled", "why": why}
    if q.within is not None and found["limit"] > q.within:
        return found | {"verdict": "not settled", "why": "the proved limit is larger than that, but no input was found that is"}
    return found | {"verdict": "proved"}


def in_words(x):
    lines = [x["verdict"].upper()]
    if "why" in x:
        lines[0] += f": {x['why']}"
    if "limit" in x:
        lines.append(f"The answer is off by at most {x['limit']:.3g}, for every input in these ranges, and nothing overflows.")
        more = f" plus {x['abs']:.2g}" if x["abs"] else ""
        lines.append(f"Or: {np.ceil(x['rel'] * 1e4) / 100:.2f}% of the result{more}, if nothing cancels on the way.")
    if x["verdict"] == "error":
        return lines[0]
    lines.append(f"The furthest off in {x['tried']:,} tried inputs: {x['worst found']:.3g}")
    if "example" in x:
        lines.append(f"With: {json.dumps(x['example'])[:600]}")
    for fact in x["facts"]:
        lines.append(f"Assumed, not proved: {fact}")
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
