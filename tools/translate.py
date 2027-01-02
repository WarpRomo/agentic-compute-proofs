"""Turn a question for the search into a claim in Lean, so that nobody has to write the claim.

    python tools/translate.py QUESTION [--within]    prints the claim, after testing it

The claim is always the same sentence: for every input that `applies` allows, `after` gives the same numbers as
`before`, if nothing is rounded. With --within, they may differ by the question's `error`, compared with the largest answer.
Infinity and NaN in the inputs are included. The words are in Model/Asked.lean.

For whole numbers (bits = "int32" and so on, see tools/whole.py) it says: where `before` has an answer, `after` has the same. There nothing
is left out, and Lean runs the claim's own definitions. The words are in Model/Whole.lean.

Is the translation right? Lean runs it too, in 64-bit numbers, on random inputs with zeros, infinity and NaN. NumPy
has to give the same on all of them, or there is no claim.

Not every question can be translated. Then this says which part it doesn't know.
"""

import argparse
import ast
import functools
import itertools
import json
import math
import operator
import re
import struct
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402
import search  # noqa: E402
import whole  # noqa: E402

TESTS = 120
MOST = {16: "65504", 32: "(2 ^ 128 - 2 ^ 104)", 64: "(2 ^ 1024 - 2 ^ 971)"}
LEAN = """Type Prop Sort at axiom by calc class def deriving do else end example export extends from fun have if import in
    inductive instance let local macro match mutual namespace notation open opaque private protected return scoped section show
    structure suffices syntax termination_by then theorem universe using variable where with F Calc Ieee before after applies sum
    product largest smallest larger smaller every some atMost isNaN isInf isFinite rat inf nan add sub mul div neg abs exp exp2 log
    log2 sqrt pow less equal WholeCalc Whole Kind divide rest left right both either oneOf flip of max min Same Agree Fits not and or xor true false Claim pi""".split()
ONE = {"exp": "exp", "exp2": "exp2", "log": "log", "log2": "log2", "sqrt": "sqrt", "abs": "abs"}
ASK = {"isnan": "isNaN", "isinf": "isInf", "isfinite": "isFinite"}
TWO = {"maximum": "larger", "minimum": "smaller"}
OVER = {"sum": ("sum", "number"), "prod": ("product", "number"), "max": ("largest", "number"), "min": ("smallest", "number"),
        "all": ("every", "bool"), "any": ("some", "bool")}  # fmt: skip
PLAIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.Pow: operator.pow,
         ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
         ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor}  # fmt: skip
WHOLE = {ast.FloorDiv: "divide", ast.Mod: "rest", ast.LShift: "left", ast.RShift: "right", ast.BitAnd: "both", ast.BitOr: "either",
         ast.BitXor: "oneOf"}  # fmt: skip
# true and false in questions about whole numbers, where a comparison may have no answer
TESTS_OF_WHOLE = {"Calc.less (F := F) {0} {1}": "WholeCalc.below {0} {1}", "Calc.less (F := F) {1} {0}": "WholeCalc.below {1} {0}",
                  "atMost (F := F) {0} {1}": "WholeCalc.atMost {0} {1}", "atMost (F := F) {1} {0}": "WholeCalc.atMost {1} {0}",
                  "Calc.equal (F := F) {0} {1}": "WholeCalc.same {0} {1}", "!Calc.equal (F := F) {0} {1}": "WholeCalc.differ {0} {1}",
                  "{} && {}": "WholeCalc.also {} {}", "{} || {}": "WholeCalc.orElse {} {}", "xor {} {}": "WholeCalc.differ {} {}",
                  "!{}": "WholeCalc.opposite {}", "if {} then {} else {}": "WholeCalc.choose {} {} {}", "larger {} {}": "WholeCalc.larger {} {}",
                  "smaller {} {}": "WholeCalc.smaller {} {}", "smaller (larger {} {}) {}": "WholeCalc.smaller (WholeCalc.larger {} {}) {}"}  # fmt: skip
NOT_WHOLE = r" / |(?<!Whole)Calc\.(inf|nan|exp2?|log2?|sqrt|pow|less|equal)\b|isNaN|isInf|isFinite|(?<![.\w])atMost|&&|\|\||\bthen Calc"


class CantTranslate(ValueError):
    pass


def no(what, node=None):
    line = f"line {node.lineno}: " if hasattr(node, "lineno") else ""
    raise CantTranslate(f"{line}can't translate {what}")


def rational(x):
    x = Fraction(x)
    return f"({x.numerator})" if x.denominator == 1 else f"({x.numerator} / {x.denominator})"


class Table:
    """A number or a table. `at` gives the Lean text for one place. Sizes are names, or numbers that are known."""

    whole = False  # is this a question about whole numbers?

    def __init__(self, shape, kind, at, known=None, sure=False):
        self.shape, self.kind, self.at, self.known = tuple(shape), kind, at, known
        self.sure = sure or known is not None or kind == "size"  # does it have an answer for every input? Only matters for whole numbers

    def number(self):
        """As numbers. True is 1."""
        if self.kind == "number" or self.kind == "bool" and Table.whole:
            return Table(self.shape, "number", self.at, None if self.kind == "bool" else self.known, self.sure)
        if self.kind == "size":
            return Table(self.shape, "number", lambda *i: f"(Calc.rat ({self.at(*i)} : ℚ))", sure=True)
        return Table(self.shape, "number", lambda *i: f"(if {self.at(*i)} then Calc.rat 1 else Calc.rat 0)")

    def bool(self):
        if self.kind == "bool":
            return self
        x = self.number()
        if Table.whole:
            return Table(x.shape, "bool", lambda *i: f"(WholeCalc.differ {x.at(*i)} (Calc.rat 0))", sure=x.sure)
        return Table(x.shape, "bool", lambda *i: f"(!Calc.equal (F := F) {x.at(*i)} (Calc.rat 0))")


def constant(x):
    """A number that is written in the question. It means what Python makes of it, in 64 bits."""
    if isinstance(x, bool):
        word = "true" if x else "false"
        return Table((), "bool", lambda: f"(WholeCalc.truth {word})" if Table.whole else word, x)
    if math.isnan(x):
        return Table((), "number", lambda: "Calc.nan", x)
    if math.isinf(x):
        return Table((), "number", lambda: "Calc.inf" if x > 0 else "(-Calc.inf)", x)
    if x == 0 and math.copysign(1, x) < 0:
        return Table((), "number", lambda: "(-Calc.rat 0)", x)
    return Table((), "number", lambda: f"(Calc.rat {rational(x)})", x)


def together(node, *tables):
    """The shape that NumPy gives these tables together, and each of them at a place of it."""
    shape = []
    for sizes in itertools.zip_longest(*(reversed(t.shape) for t in tables), fillvalue=1):
        real = {s for s in sizes if s != 1}
        if len(real) > 1:
            no(f"tables of sizes {' and '.join(map(str, sorted(real, key=str)))} together", node)
        shape.append(real.pop() if real else 1)
    shape = tuple(reversed(shape))

    def part(t):
        def at(*i):
            i = i[len(i) - len(t.shape) :]
            return t.at(*("0" if s == 1 else x for s, x in zip(t.shape, i)))

        return at

    return shape, [part(t) for t in tables]


def each(node, kind, text, *tables, sure=True):
    """One step for every place. `text` has a {} for each table. `sure`: does it always have an answer if its inputs have one?"""
    shape, parts = together(node, *tables)
    text = TESTS_OF_WHOLE.get(text, text) if Table.whole else text
    return Table(shape, kind, lambda *i: "(" + text.format(*(p(*i) for p in parts)) + ")", sure=sure and all(t.sure for t in tables))


class Function:
    """Follows one Python function and writes it down in Lean."""

    def __init__(self, question):
        self.question, self.count, self.lines = question, itertools.count(1), []
        self.used = set(LEAN) | {size for size in question.sizes} | {question.names[x] for x in question.inputs}

    def fresh(self, name="i"):
        name = re.sub(r"\W", "", name, flags=re.ASCII).strip("_") or "x"
        if not name[0].isalpha():
            name = "x" + name
        while name in self.used:
            name = f"{name.rstrip('0123456789')}{next(self.count)}"
        self.used.add(name)
        return name

    def keep(self, name, x):
        """Give a value a name in Lean, so that it isn't written out everywhere."""
        if x.known is not None or x.kind == "size":
            return x
        name, places = self.fresh(name), [self.fresh() for _ in x.shape]
        kind = " → ".join(["ℕ"] * len(places) + [self.type(x.kind)])
        start = f"fun {' '.join(places)} => " if places else ""
        self.lines.append(f"let {name} : {kind} := {start}{x.at(*places)}")
        return Table(x.shape, x.kind, lambda *i: f"({' '.join([name, *i])})" if i else name, sure=x.sure)

    def type(self, kind):
        return "Bool" if kind == "bool" and not self.question.whole else "F"

    def first(self, x, both, a, b):
        """Python's `and` and `or` don't look at b if a already settles it. So b may have no answer then."""
        self.decided(a, x, "and/or")
        other = constant(not both)
        return each(x, "bool", "if {} then {} else {}", a, *((b, other) if both else (other, b)))

    def decided(self, test, x, what="an if"):
        """Python has to know which way to go. So the test needs an answer, whatever the input is. In `applies`, the input just doesn't count."""
        if self.question.whole and not test.sure and self.question.may_miss and not self.question.rule:
            no(f"{what} that may have no answer. Use where(), & or |, which can", x)
        return test

    # ---- statements

    def run(self, code, names):
        """Follow statements. Gives the returned value, if they end in a return."""
        for at, x in enumerate(code):
            if isinstance(x, ast.Return):
                if at != len(code) - 1:
                    no("code after a return", x)
                return self.value(x.value, names)
            if isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant):
                continue  # a comment in quotes
            if isinstance(x, ast.Assign):
                found = self.value(x.value, names)
                for target in x.targets:
                    self.assign(target, found, names)
            elif isinstance(x, ast.AnnAssign) and x.value:
                self.assign(x.target, self.value(x.value, names), names)
            elif isinstance(x, ast.AugAssign):
                if not isinstance(x.target, ast.Name):
                    no("a change inside a table", x)
                new = self.value(ast.copy_location(ast.BinOp(ast.Name(x.target.id), x.op, x.value), x), names)
                old = names.get(x.target.id)
                if isinstance(old, Table) and old.shape != new.shape:
                    no("a change of a table's size", x)  # and NumPy would change the table that others may use too
                if isinstance(old, Table) and old.shape:
                    no("+= on a table. Write x = x + ...", x)
                self.assign(x.target, new, names)
            elif isinstance(x, ast.If):
                self.choose(x, names)
            elif isinstance(x, ast.For):
                self.loop(x, names)
            elif not isinstance(x, ast.Pass):
                no(f"`{type(x).__name__.lower()}`", x)
        return None

    def assign(self, target, found, names):
        if isinstance(target, (ast.Tuple, ast.List)):
            if not isinstance(found, tuple) or len(found) != len(target.elts):
                no("this assignment", target)
            for t, x in zip(target.elts, found):
                self.assign(t, x, names)
        elif isinstance(target, ast.Name):
            names[target.id] = self.keep(target.id, found) if isinstance(found, Table) else found
        else:
            no("a change inside a table", target)

    def changed(self, code):
        """The names that these statements give a new value, in order."""
        found = [t.id for x in code for t in ast.walk(x) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store)]
        return list(dict.fromkeys(found))

    def choose(self, x, names):
        """`if`: work out both sides, and take one for every name that changes."""
        if any(isinstance(y, ast.Return) for part in (x.body, x.orelse) for z in part for y in ast.walk(z)):
            no("a return inside an if. Use where(), or give the value a name first", x)
        test = self.value(x.test, names)
        if not isinstance(test, Table) or test.shape:
            no("an if about a whole table", x)
        if test.known is not None:
            self.run(x.body if test.known else x.orelse, names)
            return
        test, sides = self.keep("test", self.decided(test.bool(), x)), []
        for part in (x.body, x.orelse):
            side = dict(names)
            self.run(part, side)
            sides.append(side)
        for name in self.changed([x]):
            a, b = (side.get(name) for side in sides)
            if not isinstance(a, Table) or not isinstance(b, Table):
                names.pop(name, None)  # only known on one side, so using it later is an error here too
                continue
            if a.shape != b.shape:
                no(f"`{name}`, whose size depends on an if", x)
            names[name] = self.keep(name, self.where(x, test, a, b))

    def loop(self, x, names):
        if x.orelse or any(isinstance(y, (ast.Break, ast.Continue, ast.Return, ast.While)) for y in ast.walk(x)):
            no("break, continue, return or while in a loop", x)
        size, places = self.steps(x.iter, names)
        state = [n for n in self.changed(x.body) if n in names]
        for name in state:
            if not isinstance(names[name], Table) or names[name].shape or names[name].kind == "size":
                no(f"a loop that changes `{name}`, which isn't one number", x)
        if not state:
            no("a loop that changes nothing from outside", x)
        kinds = ["number"] * len(state)
        for _ in range(2):  # a number can't turn into true or false on the way
            kinds = [names[n].kind if names[n].kind == "bool" else "number" for n in state]
        held, step, outside = self.fresh("s"), self.fresh(), self.lines
        self.question.counters[step] = str(size)
        self.lines, inside = [], dict(names)
        for i, name in enumerate(state):
            part = held + ".2" * i + (".1" if i < len(state) - 1 else "") if len(state) > 1 else held
            inside[name] = Table((), kinds[i], lambda part=part: part)
        for target, place in zip(*self.targets(x.target, places(step))):
            self.assign(target, place, inside)
        self.run(x.body, inside)
        last = [inside[n] for n in state]
        for name, a, kind in zip(state, last, kinds):
            if a.shape or (kind == "bool") != (a.kind == "bool"):
                no(f"a loop in which `{name}` turns into something else", x)
        tuple_ = lambda xs: ", ".join((t if k == "bool" else t.number()).at() for t, k in zip(xs, kinds))  # noqa: E731
        body, self.lines = "; ".join([*self.lines, f"({tuple_(last)})"]), outside
        kind = " × ".join(map(self.type, kinds))
        found = self.fresh("loop")
        start = f"({tuple_([names[n] for n in state])})"
        self.lines.append(f"let {found} : {kind} := (List.range {size}).foldl (fun ({held} : {kind}) {step} => {body}) {start}")
        for name in {*self.changed(x.body), *self.changed([ast.Expr(x.target)])} - set(state):
            names.pop(name, None)
        for i, name in enumerate(state):
            part = found + ".2" * i + (".1" if i < len(state) - 1 else "") if len(state) > 1 else found
            names[name] = Table((), kinds[i], lambda part=part: part)

    def targets(self, target, places):
        if isinstance(target, ast.Tuple):
            if not isinstance(places, tuple) or len(places) != len(target.elts):
                no("this loop", target)
            return target.elts, places
        return [target], [places]

    def steps(self, x, names):
        """How often a loop runs, and what it gives in each step."""
        if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id not in names:
            if x.func.id == "range" and len(x.args) == 1:
                size = self.size(x.args[0], names)
                return size, lambda i: Table((), "size", lambda: i)
            if x.func.id in ("zip", "enumerate", "reversed") and not x.keywords:
                parts = [self.steps(a, names) for a in x.args]
                if len({str(size) for size, _ in parts}) != 1:
                    no("zip of different sizes", x)
                size = parts[0][0]
                if x.func.id == "zip":
                    return size, lambda i: tuple(p(i) for _, p in parts)
                if len(parts) != 1:
                    no("this loop", x)
                if x.func.id == "enumerate":
                    return size, lambda i: (Table((), "size", lambda: i), parts[0][1](i))
                return size, lambda i: parts[0][1](f"({size} - 1 - {i})")
        found = self.value(x, names)
        if not isinstance(found, Table) or not found.shape:
            no("this loop", x)
        return found.shape[0], lambda i: Table(found.shape[1:], found.kind, lambda *more: found.at(i, *more), sure=found.sure)

    def size(self, x, names):
        found = self.value(x, names)
        if isinstance(found, Table) and found.kind == "size" and not found.shape:
            return found.at()
        if isinstance(found, Table) and isinstance(found.known, int) and found.known >= 0:
            return found.known
        no("this size. Use a whole table's size", x)

    # ---- values

    def value(self, x, names):
        if isinstance(x, ast.Constant):
            if not isinstance(x.value, (int, float)):
                no(f"{x.value!r}", x)
            return constant(x.value)
        if isinstance(x, ast.Name):
            if x.id in names:
                return names[x.id]
            if x.id in self.question.constants:
                return self.question.constants[x.id]
            if x.id in ("inf", "nan"):
                return constant(float(x.id))
            no(f"`{x.id}`, which may have no value here", x)
        if isinstance(x, (ast.Tuple, ast.List)):
            return tuple(self.value(y, names) for y in x.elts)
        if isinstance(x, ast.UnaryOp):
            a = self.one(x.operand, names)
            if isinstance(x.op, ast.USub):
                return constant(-a.known) if a.known is not None else each(x, "number", "-{}", a.number(), sure=self.question.fits)
            if isinstance(x.op, ast.UAdd):
                return a
            if isinstance(x.op, ast.Invert) and a.kind != "bool" and self.question.whole:
                return each(x, "number", "WholeCalc.flip {}", a.number())
            if a.shape and isinstance(x.op, ast.Not) or isinstance(x.op, ast.Invert) and a.kind != "bool":
                no("this `not`", x)
            return each(x, "bool", "!{}", a.bool())
        if isinstance(x, ast.BinOp):
            return self.binary(x, self.one(x.left, names), self.one(x.right, names))
        if isinstance(x, ast.Compare):
            found, left = None, self.one(x.left, names)
            for op, right in zip(x.ops, x.comparators):
                right = self.one(right, names)
                text = {ast.Lt: "Calc.less (F := F) {0} {1}", ast.Gt: "Calc.less (F := F) {1} {0}", ast.LtE: "atMost (F := F) {0} {1}",
                        ast.GtE: "atMost (F := F) {1} {0}", ast.Eq: "Calc.equal (F := F) {0} {1}", ast.NotEq: "!Calc.equal (F := F) {0} {1}"}.get(type(op))  # fmt: skip
                if text is None:
                    no("this comparison", x)
                new = each(x, "bool", text, left.number(), right.number())
                if found and (found.shape or new.shape):
                    no("a < b < c with tables", x)
                found, left = new if found is None else each(x, "bool", "{} && {}", found, new) if not self.question.whole else self.first(x, True, found, new), right
            return found
        if isinstance(x, ast.BoolOp):
            parts = [self.one(y, names) for y in x.values]
            if any(p.shape or p.kind != "bool" for p in parts):
                no("and/or with something else than true or false", x)
            if self.question.whole:
                return functools.reduce(lambda a, b: self.first(x, isinstance(x.op, ast.And), a, b), parts)
            sign = "&&" if isinstance(x.op, ast.And) else "||"
            return functools.reduce(lambda a, b: each(x, "bool", f"{{}} {sign} {{}}", a, b), parts)
        if isinstance(x, ast.IfExp):
            test = self.one(x.test, names)
            if test.shape:
                no("an if about a whole table", x)
            return self.where(x, self.decided(test.bool(), x), self.one(x.body, names), self.one(x.orelse, names))
        if isinstance(x, ast.Subscript):
            return self.part(x, names)
        if isinstance(x, ast.Attribute):
            if isinstance(x.value, ast.Name) and x.value.id == "np" and x.attr in ("inf", "nan"):
                return constant(float(x.attr))
            a = self.one(x.value, names)
            if x.attr == "T":
                return Table(a.shape[::-1], a.kind, lambda *i: a.at(*i[::-1]), sure=a.sure)
            if x.attr == "shape":
                return tuple(self.length(s) for s in a.shape)
            no(f".{x.attr}", x)
        if isinstance(x, ast.Call):
            return self.call(x, names)
        no(f"`{ast.unparse(x)}`", x)

    def one(self, x, names):
        found = self.value(x, names)
        if not isinstance(found, Table):
            no(f"`{ast.unparse(x)}` as a table", x)
        return found

    def length(self, size):
        return constant(size) if isinstance(size, int) else Table((), "size", lambda: size)

    def binary(self, x, a, b):
        op = type(x.op)
        if op is ast.MatMult:
            return self.multiply(x, a, b)
        if a.known is not None and b.known is not None and op in PLAIN:
            try:
                return constant(PLAIN[op](a.known, b.known))
            except (ArithmeticError, TypeError, ValueError):
                no("this constant", x)
        if op in (ast.BitAnd, ast.BitOr, ast.BitXor) and a.kind == b.kind == "bool":
            return each(x, "bool", {ast.BitAnd: "{} && {}", ast.BitOr: "{} || {}", ast.BitXor: "xor {} {}"}[op], a, b)
        if a.kind == b.kind == "bool" and self.question.whole and op in (ast.Add, ast.Mult):  # as in NumPy
            return each(x, "bool", "{} || {}" if op is ast.Add else "{} && {}", a, b)
        if a.kind == b.kind == "bool":
            no("calculating with true and false. Multiply by 1 first", x)
        a, b = a.number(), b.number()
        if op in WHOLE and self.question.whole:
            safe = op in (ast.BitAnd, ast.BitOr, ast.BitXor) or op in (ast.FloorDiv, ast.Mod) and b.known is not None and b.known > 0
            return each(x, "number", f"WholeCalc.{WHOLE[op]} {{}} {{}}", a, b, sure=safe)
        if op in (ast.Add, ast.Sub, ast.Mult, ast.Div):
            return each(x, "number", {ast.Add: "{} + {}", ast.Sub: "{} - {}", ast.Mult: "{} * {}", ast.Div: "{} / {}"}[op], a, b, sure=self.question.fits)
        if op is ast.Pow and a.known == 2:
            return each(x, "number", "Calc.exp2 {}", b)
        if op is ast.Pow and b.known in (1, 2, 3, 4):
            a = self.keep("base", a)
            return functools.reduce(lambda p, q: each(x, "number", "{} * {}", p, q, sure=self.question.fits), [a] * int(b.known))
        if op is ast.Pow and b.known in (0.5, -1):
            no(f"`{ast.unparse(x)}`. NumPy and chips do this in different ways, so write {'sqrt(x)' if b.known == 0.5 else '1 / x'}", x)
        if op is ast.Pow:
            return each(x, "number", "Calc.pow {} {}", a, b)
        no(f"`{ast.unparse(x)}`", x)

    def where(self, x, test, a, b):
        if a.kind == b.kind == "bool":
            return each(x, "bool", "if {} then {} else {}", test, a, b)
        return each(x, "number", "if {} then {} else {}", test, a.number(), b.number())

    def multiply(self, x, a, b):
        if not a.shape or not b.shape or len(a.shape) > 2 or len(b.shape) > 2:
            no("this matrix multiply", x)
        a, b = a.number(), b.number()
        inner = a.shape[-1]
        if inner != b.shape[0]:
            no(f"a matrix multiply of sizes {a.shape} and {b.shape}", x)
        rows = len(a.shape) - 1

        def at(*i):
            k = self.fresh("k")
            return f"(sum {inner} fun {k} => {a.at(*i[:rows], k)} * {b.at(k, *i[rows:])})"

        return Table((*a.shape[:-1], *b.shape[1:]), "number", at)

    def part(self, x, names):
        a = self.value(x.value, names)
        places = x.slice.elts if isinstance(x.slice, ast.Tuple) else [x.slice]
        if isinstance(a, tuple):
            i = self.value(x.slice, names)
            if not isinstance(i, Table) or not isinstance(i.known, int) or not -len(a) <= i.known < len(a):
                no(f"`{ast.unparse(x)}`", x)
            return a[i.known]
        shape, give, left = [], [], list(a.shape)  # give: how to find the old place from the new one
        for p in places:
            if isinstance(p, ast.Constant) and p.value is None:
                shape.append(1)
                give.append(None)
                continue
            if not left:
                no(f"`{ast.unparse(x)}`", x)
            size = left.pop(0)
            if isinstance(p, ast.Slice):
                back = p.step is not None and self.one(p.step, names).known == -1
                if p.lower or p.upper or (p.step is not None and not back):
                    no("a part of a table other than [:] or [::-1]", x)
                shape.append(size)
                give.append((lambda i, size=size: f"({size} - 1 - {i})") if back else (lambda i: i))
                continue
            i = self.one(p, names)
            if i.shape or i.kind == "bool":
                no("places from another table", x)
            if i.kind == "size":
                give.append(i.at())  # it comes from a loop, and is checked below
                if not self.inside(p, size, names):
                    no(f"`{ast.unparse(x)}`, which may be outside the table", x)
            elif isinstance(i.known, int) and isinstance(size, int) and -size <= i.known < size:
                give.append(str(i.known % size))
            elif i.known == 0:
                give.append("0")  # every size is at least 1
            elif i.known == -1:
                give.append(f"({size} - 1)")
            else:
                no(f"`{ast.unparse(x)}`, which may be outside the table", x)
        shape += left

        def at(*i):
            i, old = list(i), []
            for g in give:
                if g is None:
                    i.pop(0)
                elif callable(g):
                    old.append(g(i.pop(0)))
                else:
                    old.append(g)
            return a.at(*old, *i)

        return Table(shape, a.kind, at, sure=a.sure)

    def inside(self, place, size, names):
        """Only a loop's own counter is allowed, and only if the loop runs over this size."""
        found = self.value(place, names)
        return self.question.counters.get(found.at()) == str(size)

    def call(self, x, names):
        if isinstance(x.func, ast.Attribute):
            if isinstance(x.func.value, ast.Name) and x.func.value.id == "np":
                name, args = x.func.attr, list(x.args)
            else:
                name, args = x.func.attr, [x.func.value, *x.args]
        elif isinstance(x.func, ast.Name):
            name, args = x.func.id, list(x.args)
        else:
            no(f"`{ast.unparse(x)}`", x)
        if name in names or name in self.question.functions and isinstance(x.func, ast.Name):
            return self.own(name, x, names)
        more = {k.arg: k.value for k in x.keywords}
        if name in OVER or name == "mean":
            return self.over(name, x, args, more, names)
        if more:
            no(f"{name}({', '.join(f'{k}=' for k in more)})", x)
        if name == "range":
            no("range outside a for", x)
        if name == "len" and len(args) == 1:
            a = self.value(args[0], names)
            return self.length(a.shape[0]) if isinstance(a, Table) and a.shape else no("len of one number", x)
        if name in ("zeros", "ones") and len(args) == 1 or name == "full" and len(args) == 2:
            shape = self.value(args[0], names)
            shape = [self.named(s, x) for s in (shape if isinstance(shape, tuple) else [shape])]
            fill = self.one(args[1], names).number() if name == "full" else constant(float(name == "ones"))
            if fill.shape:
                no("full with a table", x)
            return Table(shape, "number", lambda *i: fill.at())
        if name == "arange" and len(args) == 1:
            return Table([self.named(self.value(args[0], names), x)], "size", lambda i: i)
        parts = [self.one(a, names) for a in args]
        if name in ("zeros_like", "ones_like") and len(parts) == 1:
            fill = constant(float(name == "ones_like"))
            return Table(parts[0].shape, "number", lambda *i: fill.at())
        if name == "full_like" and len(parts) == 2 and not parts[1].shape:
            return Table(parts[0].shape, "number", lambda *i: parts[1].number().at())
        if name in ONE and len(parts) == 1:
            return each(x, "number", f"Calc.{ONE[name]} {{}}", parts[0].number(), sure=self.question.fits)
        if name in ASK and self.question.whole:
            no(f"{name} of a whole number", x)
        if name in ASK and len(parts) == 1:
            return each(x, "bool", f"{ASK[name]} (F := F) {{}}", parts[0].number())
        if name == "square" and len(parts) == 1:
            a = self.keep("base", parts[0].number())
            return each(x, "number", "{} * {}", a, a)
        if name in ("divide_toward_0", "rest_toward_0") and len(parts) == 2 and self.question.whole:
            word = "divideToward0" if name[0] == "d" else "restToward0"
            return each(x, "number", f"WholeCalc.{word} {{}} {{}}", *(p.number() for p in parts), sure=parts[1].known is not None and parts[1].known > 0)
        if name in TWO and len(parts) == 2:
            return each(x, "number", f"{TWO[name]} {{}} {{}}", *(p.number() for p in parts))
        if name == "clip" and len(parts) == 3:
            a, low, high = (p.number() for p in parts)
            return each(x, "number", "smaller (larger {} {}) {}", a, low, high)
        if name == "where" and len(parts) == 3:
            return self.where(x, parts[0].bool(), *parts[1:])
        if name in ("logical_and", "logical_or") and len(parts) == 2:
            return each(x, "bool", "{} && {}" if name == "logical_and" else "{} || {}", *(p.bool() for p in parts))
        if name == "logical_not" and len(parts) == 1:
            return each(x, "bool", "!{}", parts[0].bool())
        if name in ("dot", "matmul") and len(parts) == 2:
            return self.multiply(x, *parts)
        if name in ("float", "array", "copy") and len(parts) == 1 and (name != "float" or not parts[0].shape):
            if name == "float" and self.question.whole:
                no("float() of a whole number", x)
            return parts[0].number() if name == "float" else parts[0]
        if name == "outer" and len(parts) == 2 and all(len(p.shape) == 1 for p in parts):
            a, b = (p.number() for p in parts)
            return Table((*a.shape, *b.shape), "number", lambda i, j: f"({a.at(i)} * {b.at(j)})")
        if name in ("tril", "triu") and len(parts) == 1 and len(parts[0].shape) == 2:
            a, sign = parts[0].number(), "≤" if name == "tril" else "≥"
            return Table(a.shape, "number", lambda i, j: f"(if {j} {sign} {i} then {a.at(i, j)} else Calc.rat 0)")
        if name == "cumsum" and len(parts) == 1 and len(parts[0].shape) == 1:
            a, k = parts[0].number(), self.fresh("k")
            return Table(a.shape, "number", lambda i: f"(sum ({i} + 1) fun {k} => {a.at(k)})")
        no(f"{name}()", x)

    def named(self, size, x):
        if isinstance(size, Table) and not size.shape:
            if size.kind == "size":
                return size.at()
            if isinstance(size.known, int) and size.known > 0:
                return size.known
        no("this size", x)

    def over(self, name, x, args, more, names):
        """sum, max and so on, over everything or along one direction."""
        if len(args) == 2 and "axis" not in more:
            more["axis"] = args.pop()
        if len(args) != 1 or set(more) - {"axis", "keepdims"}:
            no(f"`{ast.unparse(x)}`", x)
        a = self.value(args[0], names)
        if not isinstance(a, Table):
            no(f"{name} of a list", x)
        keep = "keepdims" in more and self.one(more["keepdims"], names).known
        if "axis" in more and not (isinstance(more["axis"], ast.Constant) and more["axis"].value is None):
            axis = self.value(more["axis"], names)
            axes = [t.known if isinstance(t, Table) else None for t in (axis if isinstance(axis, tuple) else (axis,))]
            if any(not isinstance(t, int) or not -len(a.shape) <= t < len(a.shape) for t in axes):
                no("this axis", x)
            axes = {t % len(a.shape) for t in axes}
        else:
            axes = set(range(len(a.shape)))
        word, kind = OVER["sum" if name == "mean" else name]
        word = f"WholeCalc.{word}" if self.question.whole and name in ("max", "min", "all", "any") else word
        a = a.bool() if kind == "bool" else a.number()
        rest = [s for i, s in enumerate(a.shape) if i not in axes]

        def at(*i):
            i, full, loops = list(i), [], []
            for d, s in enumerate(a.shape):
                if d in axes:
                    if keep:
                        i.pop(0)
                    k = self.fresh("k")
                    loops.append((s, k))
                    full.append(k)
                else:
                    full.append(i.pop(0))
            text = a.at(*full)
            for s, k in reversed(loops):
                text = f"({word} {s} fun {k} => {text})"
            return text

        found = Table([1 if i in axes else s for i, s in enumerate(a.shape)] if keep else rest, kind, at, sure=a.sure and (self.question.fits or name in ("max", "min", "all", "any")))
        if name != "mean":
            return found
        sizes = [a.shape[i] for i in sorted(axes)] or [1]
        return each(x, "number", f"{{}} / Calc.rat ({' * '.join(f'({s} : ℚ)' for s in sizes)})", found)

    def own(self, name, x, names):
        """A function that the question defines itself: follow it here."""
        if name in names or x.keywords:
            no(f"this use of {name}", x)
        code = self.question.functions[name]
        spec = code.args
        if spec.vararg or spec.kwarg or spec.kwonlyargs or spec.defaults or len(spec.args) != len(x.args):
            no(f"this use of {name}", x)
        self.question.deep += 1
        if self.question.deep > 20:
            no(f"{name}, which calls itself", x)
        inside = {}
        for a, given in zip(spec.args, x.args):
            self.assign(ast.Name(a.arg, ast.Store()), self.value(given, names), inside)
        found = self.run(code.body, inside)
        self.question.deep -= 1
        return found if found is not None else no(f"{name}, which returns nothing", x)


class Question:
    def __init__(self, text):
        self.text, self.loaded = text, search.load(text)
        self.sizes_most, self.bits = self.loaded.sizes, self.loaded.bits
        self.error, self.whole = self.loaded.error, getattr(self.loaded, "whole", None)
        Table.whole = bool(self.whole)
        self.may_miss = self.whole and (not self.loaded.chip.wraps or bool(re.search(r"//|%|<<|>>|toward_0", ast.unparse(search.read(text)))))
        self.kind = self.whole and (f".{self.whole}" if self.loaded.chip.wraps else f"(.strict .{self.whole})")
        if any(type(most) is not int or most < 1 for most in self.sizes_most.values()):
            no("sizes that aren't whole numbers from 1 on")  # a limit of 0 would make every claim true
        if not 0 < self.error < 1:
            no(f"an allowed error of {self.error}")
        self.functions, self.constants, self.counters, self.deep = {}, {}, {}, 0
        self.inputs, aliases = {}, {}
        for x in search.read(text).body:
            if isinstance(x, ast.FunctionDef):
                if x.decorator_list:
                    no("a decorator", x)
                self.functions[x.name] = x
            elif isinstance(x, ast.Assign) and len(x.targets) == 1 and isinstance(x.targets[0], ast.Name):
                name = x.targets[0].id
                if name in ("before", "after", "applies") and isinstance(x.value, ast.Name):
                    aliases[name] = x.value.id
                elif name not in ("bits", "inputs", "sizes", "error", "chip", "zero_below", "stops_at_largest", "overflow"):
                    self.constants[name] = None  # filled in below
            elif not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant)):
                no("this line outside a function", x)
        self.functions |= {new: self.functions[old] for new, old in aliases.items() if old in self.functions}
        for name in self.constants:
            found = self.loaded.exact[name]
            if not isinstance(found, (int, float)):
                no(f"`{name}`, which isn't one number")
            self.constants[name] = constant(found)
        taken = set(LEAN)
        self.sizes, self.names = {}, {}
        for name, shape in self.loaded.inputs.items():
            for s in shape:
                if s is int:
                    no("inputs that are whole numbers")
                if isinstance(s, str) and s not in self.sizes:
                    if not re.fullmatch(r"[a-zA-Z]\w*", s, re.ASCII):
                        no(f"the size {s!r}")
                    self.sizes[s] = self.free(s, taken)
        for name in self.loaded.inputs:
            self.names[name] = self.free(name, taken)
        for name, shape in self.loaded.inputs.items():
            kind = "bool" if shape and shape[-1] is bool else "number"
            self.inputs[name] = [self.sizes.get(s, s) for s in shape if s is not bool], kind
        self.sizes = {lean: most for s, lean in self.sizes.items() for most in [self.sizes_most.get(s)]}

    @staticmethod
    def free(name, taken):
        name = re.sub(r"\W", "", name, flags=re.ASCII).strip("_") or "x"
        while name in taken:
            name += "_"
        taken.add(name)
        return name

    def table(self, name):
        shape, kind = self.inputs[name]
        lean = self.names[name]
        plain = lambda *i: f"({' '.join([lean, *i])})" if i else lean  # noqa: E731
        return Table(shape, kind, (lambda *i: f"(WholeCalc.truth {plain(*i)})") if kind == "bool" and self.whole else plain, sure=True)

    def as_whole(self, name):
        """The input's whole numbers, as numbers of this kind."""
        (shape, kind), lean = self.inputs[name], self.names[name]
        if kind == "bool":
            return lean
        places = " ".join(f"i{d}" for d in range(len(shape)))
        return f"(fun {places} => .of ({lean} {places}))" if shape else f"(.of {lean})"

    def function(self, name):
        """(shape and kind of the result, Lean's definition)"""
        code, follow = self.functions.get(name), Function(self)
        self.rule = name == "applies"
        self.fits = self.rule or not self.whole or self.loaded.chip.wraps or not self.loaded.chip.bits  # does every sum have an answer?
        if code is None:
            no(f"`{name}`, which isn't a plain function")
        if [a.arg for a in code.args.args] != list(self.inputs) or code.args.defaults or code.args.vararg or code.args.kwarg or code.args.kwonlyargs:
            no(f"`{name}`, whose inputs aren't {', '.join(self.inputs)} in this order")
        found = follow.run(code.body, {x: self.table(x) for x in self.inputs})
        if not isinstance(found, Table):
            no(f"`{name}`, which doesn't give one number or table")
        found = found.bool() if name == "applies" else found.number()
        if name == "applies" and found.shape:
            no("`applies`, which doesn't give one true or false")
        places = [follow.fresh() for _ in found.shape]
        kind = follow.type("bool") if name == "applies" else " → ".join(["ℕ"] * len(places) + ["F"])
        last = (f"fun {' '.join(places)} => " if places else "") + found.at(*places)
        body = "\n  ".join([*follow.lines, last])
        if self.whole:
            self.only_whole(name, body)
        return found, f"def {name} {{F : Type}} [{'WholeCalc' if self.whole else 'Calc'} F] {self.given('F')} : {kind} :=\n  {body}"

    def about(self):
        if not self.whole:
            return "exact ones, with infinity, NaN and -0, by the rules of IEEE 754. Nothing is rounded"
        if not self.loaded.chip.bits:
            return "whole numbers that never get too large"
        wraps = "wrap around" if self.loaded.chip.wraps else "have no answer"
        return f"{self.whole}. Results that don't fit {wraps}, and dividing by 0 has no answer"

    def only_whole(self, name, body):
        found = re.search(NOT_WHOLE, body)
        if found:
            no(f"`{found.group().strip()}` in `{name}`, which whole numbers don't have")
        low, high = self.loaded.chip.range()
        for x in map(int, re.findall(r"Calc\.rat \((-?\d+)\)", body)):
            if name != "applies" and self.loaded.chip.bits and not low <= x <= high:
                no(f"{x} in `{name}`, which is no {self.whole} number")

    def given(self, number):
        sizes = [f"({' '.join(self.sizes)} : ℕ)"] if self.sizes else []
        kinds = {x: " → ".join(["ℕ"] * len(shape) + ["Bool" if kind == "bool" else number]) for x, (shape, kind) in self.inputs.items()}
        return " ".join([*sizes, *(f"({self.names[x]} : {kind})" for x, kind in kinds.items())])


def translate(text, within=False):
    """The claim's file, and the question."""
    q = Question(text)
    names = ["before", "after", *(["applies"] if "applies" in q.functions else [])]
    found = {name: q.function(name) for name in names}
    shape = found["before"][0].shape
    if shape != found["after"][0].shape:
        no(f"an old version that gives a table of {shape} and a new one of {found['after'][0].shape}")
    given = " ".join([*q.sizes, *(q.names[x] for x in q.inputs)])
    rules = []
    for size, most in q.sizes.items():
        rules.append(f"1 ≤ {size}" + (f" → {size} ≤ {most}" if most else ""))
    for x, (sizes, kind) in q.inputs.items():
        if kind == "number" and q.whole:
            if q.loaded.chip.bits:
                places, (low, high) = [f"i{d}" for d in range(len(sizes))], q.loaded.chip.range()
                every, at = "".join(f"∀ {p} < {s}, " for p, s in zip(places, sizes)), " ".join([q.names[x], *places])
                rules.append(f"({every}{low} ≤ {at} ∧ {at} ≤ {high})")
        elif kind == "number":
            places = [f"i{d}" for d in range(len(sizes))]
            every = "".join(f"∀ {p} < {s}, " for p, s in zip(places, sizes))
            rules.append(f"({every}({' '.join([q.names[x], *places])}).Fits {MOST[q.bits]})")
    if q.whole:
        given = " ".join([*q.sizes, *(q.as_whole(x) for x in q.inputs)])
    if "applies" in names:
        rules.append(f"(applies (F := Whole .whole) {given}).value = .some 1" if q.whole else f"applies {given} = true")
    places = [f"i{d}" for d in range(len(shape))]
    every = "".join(f"∀ {p} < {s}, " for p, s in zip(places, shape))
    sides = [f"({' '.join([side, given, *places])})" for side in ("before", "after")]
    if q.whole:
        if within:
            no("--within for whole numbers. They are either equal or not")
        sides = [side.replace(f"({name} ", f"({name} (F := Whole {q.kind}) ") for name, side in zip(("before", "after"), sides)]
        end = f"{every}Whole.Agree\n      {sides[0]}\n      {sides[1]}"
        says = "Where the old version has an answer, the new one has the same"
    elif within:
        other = [f"j{d}" for d in range(len(shape))]
        largest = "".join(f"∃ {p} < {s}, " for p, s in zip(other, shape))
        end = (f"{every}Ieee.Same {' '.join(sides)} ∨\n      {sides[0]}.finite = true ∧ {sides[1]}.finite = true ∧ "
               f"{largest}(before {' '.join([given, *other])}).finite = true ∧\n        |{sides[0]}.val - {sides[1]}.val| ≤ "
               f"{rational(Fraction(str(q.error)))} * |(before {' '.join([given, *other])}).val|")  # fmt: skip
        says = f"Without rounding, the new version is off by at most {q.error:g} of the largest answer"
    else:
        end = f"{every}Ieee.Same {' '.join(sides)}"
        says = "Without rounding, the new version gives the same numbers as the old one"
    says += ", for every input that the question allows" + ("." if q.whole else ", also with infinity and NaN.")
    bound = q.given("ℤ" if q.whole else "Ieee ℝ")
    lines = [f"import Model.{'Whole' if q.whole else 'Asked'}", "", "open ComputeProofs Asked", "", "/-- The old version. -/", found["before"][1], "",
             "/-- The new version. -/", found["after"][1], ""]  # fmt: skip
    if "applies" in names:
        lines += ["/-- What has to be true before the new version is used. -/", found["applies"][1], ""]
    lines += [f"/-- {says} -/", "def Claim : Prop :=", f"  ∀ {bound},", *(f"    {r} →" for r in rules), f"    {end}", ""]
    return "\n".join(lines), q, {name: x[0] for name, x in found.items()}, says


# ---- is the translation right?


def literal(x):
    if isinstance(x, (bool, np.bool_)) or getattr(x, "dtype", None) == bool:
        return "true" if x else "false"
    if isinstance(x, (int, np.integer)):
        return f"(.of ({x}))"
    return f"(Float.ofBits {struct.unpack('<Q', struct.pack('<d', float(x)))[0]})"


def as_function(x):
    """A table in Lean, as a function of its places."""
    if not x.ndim:
        return literal(x[()])
    places = [f"i{d}" for d in range(x.ndim)]
    at, sizes = places[0], x.shape
    for p, s in zip(places[1:], sizes[1:]):
        at = f"({at} * {s} + {p})"
    nothing = "false" if x.dtype.kind == "b" else "(.of 0)" if x.dtype.kind in "iO" else "(0 : Float)"
    return f"(fun {' '.join(places)} => (#[{', '.join(literal(y) for y in x.ravel())}] : Array _).getD {at} {nothing})"


class Watched(ast.NodeTransformer):
    """Notes what comes out of every comparison, so that the tests can take both ways. Or swaps < and <= in one of them, which
    the tests have to notice."""

    SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt}

    def __init__(self, swap=None):
        self.lines, self.swap = [], swap

    def visit_Compare(self, x):
        text = ast.unparse(x)
        self.generic_visit(x)
        self.lines.append((x.lineno, text, [i for i, op in enumerate(x.ops) if type(op) in self.SWAP]))
        number = len(self.lines) - 1
        if self.swap is None:
            return ast.Call(ast.Name("watch", ast.Load()), [ast.Constant(number), x], [])
        if self.swap[0] == number:
            x.ops[self.swap[1]] = self.SWAP[type(x.ops[self.swap[1]])]()
        return x

    @classmethod
    def version(cls, q, swap=None):
        """(the notes, the question's functions with this change)"""
        self = cls(swap)
        tree = ast.fix_missing_locations(self.visit(search.read(q.text)))
        return self, (whole if q.whole else search).on(q.loaded.exact_chip, search.compiled(tree))


def same(a, b):
    return np.shape(a) == np.shape(b) and all(x == y or x != x and y != y for x, y in zip(np.ravel(a), np.ravel(b)))


def inputs(q, count=TESTS, tries=4000, seconds=10):
    """Small random inputs, some with infinity and NaN, until every comparison was once true and once false, and the result
    depended on whether it says < or <=. Gives them, and the comparisons for which that never happened."""
    random, found, seen, now, most = np.random.default_rng(0), [], set(), set(), {16: 65504}.get(q.bits, 1e6)
    until, (watched, names) = time.time() + seconds, Watched.version(q)
    signs = {(i, sign): Watched.version(q, (i, sign))[1] for i, (*_, signs) in enumerate(watched.lines) for sign in signs}
    wanted = {(i, str(way)) for i in range(len(watched.lines)) for way in (True, False)} | set(signs)
    own = [x.value for x in ast.walk(search.read(q.text)) if isinstance(x, ast.Constant) and type(x.value) in (int, float)]
    own = [sign * x for x in own if 0 < abs(x) <= most for sign in (1, -1)] or [1.0]  # the question's own numbers

    def watch(number, x):
        now.update((number, str(bool(y))) for y in np.ravel(np.asarray(x)) if y == y)
        return x

    names["watch"] = watch
    if q.whole:
        names[whole.FREE]["watch"] = watch
    for at in range(tries):
        if len(found) >= count and (seen >= wanted or time.time() > until):
            break
        sizes, given = {}, {}
        special = [[], [], [np.inf, -np.inf, np.nan], [0.0, -0.0, 1.0], [most, -most, most / 2], [most], own, [random.choice(own), 0.0]][at % 8]
        for name, shape in q.loaded.inputs.items():
            dims = [s if isinstance(s, int) else sizes.setdefault(s, int(random.integers(1, min(4, q.sizes_most.get(s, 4)) + 1)))
                    for s in shape if s is not bool]  # fmt: skip
            if q.inputs[name][1] == "bool":
                given[name] = np.asarray(random.random(dims) < random.choice([0.2, 0.5, 0.8]))
                continue
            x = np.round(random.normal(0, random.choice([1, 4]), dims), int(random.integers(0, 4)))
            if random.random() < 0.15:  # around the limits that questions often have
                x = x * random.choice([1e-4, 1e3, 1e4])
            if special and random.random() < 0.7:
                x = np.where(random.random(dims) < random.choice([0.3, 0.9]), random.choice(special, dims), x)
            given[name] = np.asarray(np.clip(x, -most, most) if np.isfinite(x).all() else x, np.float64)
        if q.whole:
            given = q.loaded.draw(random)
            sizes = {s: n for x, shape in q.loaded.inputs.items() for s, n in zip(shape, given[x].shape) if isinstance(s, str)}
        now.clear()
        try:
            for name in ("applies", "before", "after"):
                if name in names and len(watched.lines):
                    right = q.loaded.calculate(names, name, given)
                    for i, other in signs.items():
                        if i not in seen and not same(right, q.loaded.calculate(other, name, given)):
                            now.add(i)
        except whole.TooLarge:
            continue
        if len(found) < count or now - seen:
            found.append((sizes, given))
        seen |= now
    words = {"True": "was never true", "False": "was never false"}
    missing = [f"line {watched.lines[i][0]}, `{watched.lines[i][1]}` {words.get(str(way), 'was never between equal numbers, where < and <= differ')}"
               for i, way in sorted(wanted - seen, key=str)]  # fmt: skip
    return found, missing


def differ(a, b, scale):
    """Do NumPy and Lean disagree? Both round, in a different order, so the last digits may."""
    if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
        return not (a == b or math.isnan(a) and math.isnan(b))
    return abs(a - b) > 1e-9 * max(1, scale, abs(a))


def test(claim, q, results, count=TESTS):
    """Run the Lean text in 64-bit numbers, and the Python too. Gives (a complaint or None, how many inputs, what they missed)."""
    how = '{k : Kind} (x : Whole k) : String := (x.value.map toString).getD "none"' if q.whole else "(x : Float) : String := toString x.toBits"
    (cases, missing), lines = inputs(q, count), [claim, f"def bits {how}",
                                      'def yes (x : Bool) : String := if x then "1" else "0"']  # fmt: skip
    for sizes, given in cases:
        named = {lean: sizes[s] for s, lean in zip(dict.fromkeys(s for shape in q.loaded.inputs.values() for s in shape if isinstance(s, str)), q.sizes)}
        words = " ".join([*(str(named[s]) for s in q.sizes), *(as_function(given[x]) for x in q.inputs)])
        for name, result in results.items():
            dims = [named.get(s, s) for s in result.shape]
            show = "yes" if name == "applies" and not q.whole else "bits"
            places = [f"i{d}" for d in range(len(dims))]
            kind = f" (F := Whole {'.whole' if name == 'applies' else q.kind})" if q.whole else ""
            text = f"[{show} ({name}{kind} {words} {' '.join(places)})]"
            for p, s in reversed(list(zip(places, dims))):
                text = f"((List.range {s}).flatMap fun {p} => {text})"
            lines.append(f'#eval IO.println ("RESULT " ++ " ".intercalate {text})')
    with tempfile.TemporaryDirectory() as folder, check.alone():
        (Path(folder) / "Test.lean").write_text("\n".join(lines), encoding="utf-8")
        lean, path = check.lean_home()
        worked, said = check.run(str(lean / "lean"), "Test.lean", folder=folder, seconds=300, LEAN_PATH=path)
    found = [x.split()[1:] for x in said.splitlines() if x.startswith("RESULT")]
    if not worked or len(found) != len(cases) * len(results):
        return f"Lean can't read the translation:\n{said[:3000]}", 0, []
    found, allowed = iter(found), 0
    for _, given in cases:
        for name in results:
            python = np.asarray(q.loaded.calculate(q.loaded.exact, name, given))
            if q.whole:
                python, lean = [str(int(x)) if x == x else "none" for x in python.ravel()], next(found)
                if python != lean:
                    return f"the translation of `{name}` isn't right. For { {k: v.tolist() for k, v in given.items()} } Python gives {python} and Lean {lean}", 0, []
                allowed += name == "applies" and python[0] == "1"
                continue
            lean = [float(x) if name == "applies" else struct.unpack("<d", struct.pack("<Q", int(x)))[0] for x in next(found)]
            python = [float(x) for x in np.ravel(python)]
            scale = max([abs(float(x)) for v in given.values() for x in np.ravel(v) if np.isfinite(x)] or [1]) ** 2
            if len(python) != len(lean) or any(differ(a, b, scale) for a, b in zip(python, lean)):
                shown = {k: v.tolist() for k, v in given.items()}
                return f"the translation of `{name}` isn't right. For {shown} Python gives {python} and Lean {lean}", 0, []
            allowed += name == "applies" and bool(python[0])
    if "applies" in results and not allowed:
        return "`applies` said no to every input, so this tested nothing", 0, []
    return None, len(cases), missing


def refuted(q, results, example):
    """The Lean proof that a claim about whole numbers is wrong, from an input that the search found. Lean only has to calculate."""
    given = {k: np.asarray(v, bool if q.inputs[k][1] == "bool" else object) for k, v in example["inputs"].items()}
    sizes = {s: n for x, shape in q.loaded.inputs.items() for s, n in zip(shape, given[x].shape) if isinstance(s, str)}
    named = dict(zip(q.sizes, (sizes[s] for s in dict.fromkeys(s for shape in q.loaded.inputs.values() for s in shape if isinstance(s, str)))))

    def table(x):
        if x.dtype == bool or not x.ndim:
            return as_function(x) if x.ndim else f"({str(x.item()).lower()})"
        return as_function(x).replace("(.of ", "(")

    before, after = (q.loaded.calculate(q.loaded.exact, side, given) for side in ("before", "after"))
    at = next(i for i in np.ndindex(before.shape) if before[i] == before[i] and before[i] != after[i])
    ranges = len([1 for _, kind in q.inputs.values() if kind == "number" and q.loaded.chip.bits])
    sized = sum(1 + bool(most) for most in q.sizes.values())
    small, here = "(by first | decide | decide +kernel)", ""
    here = "".join(f" {i} (by decide)" for i in at)
    words = " ".join([*map(str, named.values()), *(table(given[x]) for x in q.inputs)])
    rules = " ".join([small] * (sized + ranges + ("applies" in results)))
    return f"theorem broken : ¬ Claim := fun h =>\n  absurd (h {words} {rules}{here})\n    {small}\n"


def claim_for(text, within=False):
    """{"claim": Lean's text, "says": ..., "tested": how many inputs, "missed": [...]} or {"problem": ...}"""
    try:
        claim, q, results, says = translate(text, within)
        problem, count, missing = test(claim, q, results)
        if problem:
            return {"problem": problem}
    except (ArithmeticError, LookupError, NameError, SyntaxError, TypeError, ValueError) as problem:
        return {"problem": str(problem) if isinstance(problem, CantTranslate) else f"{type(problem).__name__}: {problem}"}
    return {"claim": claim, "says": says, "tested": count, "missed": missing, "numbers": q.about()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--within", action="store_true")
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args()
    found = claim_for(Path(options.question).read_text(encoding="utf-8"), options.within)
    if options.json:
        print(json.dumps(found, ensure_ascii=False))
    else:
        print(found.get("claim") or f"No claim. {found['problem']}")
        if "claim" in found:
            print(f"-- Same as the Python on {found['tested']} inputs.", *(f"Not reached: {x}." for x in found["missed"]))
    raise SystemExit(0 if "claim" in found else 2)


if __name__ == "__main__":
    main()
