"""Look for an input where the faster version is wrong. It takes seconds, so ask this first.

    python tools/search.py QUESTION [--json]

A question is a small Python file, or a .md file with one ```python block. NumPy's functions are there
without an import.

    bits = 16              # the chip's numbers: 16, 32 or 64. Whole numbers are "int32" and so on, see tools/whole.py
    chip = "intel-npu"     # use the rules measured on this chip, see chips/. Or describe one with the next two lines
    zero_below = 2**-14    # a rule of the chip: smaller results become 0. May be left out
    stops_at_largest = True    # a rule of the chip: results that get too large become its largest number, not
                               # infinity. May be left out
    error = 0.01           # how far off an answer may be, compared with the largest one. May be left out
    each = True            # compare every number of the answer with itself instead. Without it, small ones beside a large
                           # one may be lost
    sizes = {"n": 2048}    # the largest size to try. Without it 4, or a bit more than a number from 3 to 62 that the question names
    inputs = {"score": ("n",), "hidden": ("n", bool), "scale": ()}    # sizes, and bool or int if not a number.
                                                                      # Those with int are only tried from 0 to 4

    def applies(score, hidden, scale): return scale > 0    # what the pass checks first. May be left out
    def before(score, hidden, scale): ...
    def after(score, hidden, scale): ...

The right answer is `before` in 64 bits, and with about 60 digits where the two versions differ, see tools/digits.py. Where even
that doesn't settle it, the input doesn't count, and the answer says how many there were. `after` runs with the chip's numbers
and rules. If it's right as math, then an error that rounding the inputs would cause too isn't blamed on it.

Some compilers keep more digits between steps, until they store a result. If that was measured on `chip`, both ways are tried, and
one where the new version breaks is enough for "broken". The answer says if they differ.

Some words mean something else in NumPy than in Python, such as `max(x, 0)`. Those are refused, with what to write instead.

`sum(a * b)` rounds every product, and `a @ b` only the finished sum. That can decide whether an idea breaks, so
write what the program really does. A question with `sum(a * b)` is tried both ways, and the answer says if they differ.

"Broken" means there is an input where `after` is wrong and `before` isn't, on the chip. "Wrong before too"
means that `before` was about as wrong wherever `after` was. Finding none is no proof: that's a question for Lean.
"""

import argparse
import ast
import functools
import json
import multiprocessing
import operator
import os
import re
import sys
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check  # noqa: E402
import chip as chips  # noqa: E402

WORDS = """abs all any arange argmax argsort array ceil clip concatenate cos cumsum diag dot einsum empty_like exp
    exp2 eye floor full full_like isfinite isinf isnan log log2 logical_and logical_not logical_or matmul max
    maximum mean min minimum ones ones_like outer pad prod repeat reshape sign sin sqrt square stack sum tanh tile tril
    triu where zeros zeros_like""".split()
PYTHON = {x.__name__: x for x in (bool, enumerate, float, int, len, list, range, reversed, tuple, zip)}
TAKEN = {*WORDS, *PYTHON, "np", "cast", "must_fit", "divide_toward_0", "rest_toward_0"}  # names that a question can't give to something else
REDUCE = {"sum", "mean", "cumsum", "max", "min", "prod", "any", "all", "argmax", "argsort"}  # also as x.sum()
METHODS = {"T", "shape", "size", "ndim", "copy", "append", "inf", "nan", *WORDS}
ERROR = {16: 1e-2, 32: 1e-4, 64: 1e-6}
LARGE = {16: 6e4, 32: 3e38, 64: 1e300}
MEMORY = 2 * 1024**3


# What a NumPy function is on a chip, for rules that only hold for some steps. Functions that only choose or copy have no entry
STEPS = {"multiply": "multiply", "square": "multiply", "outer": "multiply", "add": "add", "subtract": "subtract", "divide": "divide", "true_divide": "divide",
         "matmul": "matmul", "dot": "matmul", "einsum": "matmul", "sum_of_products": "matmul", "sqrt": "sqrt", "sum": "sum", "mean": "sum", "cumsum": "sum",
         **dict.fromkeys(("exp", "exp2", "log", "log2", "tanh", "sin", "cos", "power"), "exp")}  # fmt: skip


class Chip(np.ndarray):
    """A table of a chip's numbers. Every result is rounded to its type, and may be turned into 0. `zero`, `zero_inputs` and
    `stop` are the steps that turn tiny results into 0, take tiny inputs as 0, and stop at the largest number. None: all steps.
    `stores` are the steps whose inputs and results are stored, if `works` is set. `narrow` are the sums that are rounded after every number, and not only at the end."""

    kind, zero_below, stops = np.float64, 0.0, False
    zero, zero_inputs, stop, narrow, notes = None, (), None, (), ()
    wider, works, stores = False, None, ()  # a compiler may calculate in `works`, and round to `kind` only when it stores a result

    def __array_ufunc__(self, ufunc, method, *given, out=None, **more):
        step = STEPS.get(ufunc.__name__) if method == "__call__" else {"add": "sum"}.get(ufunc.__name__)
        given = [self.without_tiny(self.plain(x, step), step) for x in given]
        if step == "matmul" and step not in self.narrow:  # NumPy's own rounds while adding up
            given, more = [self.in_64_bits(x) for x in given], {k: v for k, v in more.items() if k != "dtype"}
        with np.errstate(all="ignore"):
            if step in self.narrow and method in ("__call__", "reduce"):
                found = one_by_one(*given, **more)
            else:
                found = getattr(ufunc, method)(*given, **more)
        found = self.stopped(found, getattr(ufunc, method), given, {k: v for k, v in more.items() if k != "dtype"}, step)
        if out:
            out[0].view(np.ndarray)[...] = self.plain(self.make(found, step))
            return out[0]
        return tuple(map(self.make, found)) if isinstance(found, tuple) else self.make(found, step)

    @classmethod
    def without_tiny(cls, x, step):
        if step in cls.zero_inputs and isinstance(x, np.ndarray) and x.dtype.kind == "f":
            return np.where(np.abs(x) < cls.zero_below, np.copysign(cls.kind(0), x), x)
        return x

    @classmethod
    def rounded(cls, x, step=None):
        """Numbers as the chip has them after this step."""
        if cls.works is None or step in cls.stores:
            x = x.astype(cls.kind)
        return x.astype(cls.works or cls.kind)

    @classmethod
    def plain(cls, x, step=None):
        if isinstance(x, (np.ndarray, np.generic)):
            x = np.asarray(x).view(np.ndarray)
            with np.errstate(all="ignore"):
                return cls.rounded(x, step) if x.dtype.kind == "f" else x
        return x

    @classmethod
    def make(cls, x, step=None):
        if not isinstance(x, (np.ndarray, np.generic, float)):
            return x
        x = np.asarray(x).view(np.ndarray)
        if x.dtype.kind == "f":
            with np.errstate(all="ignore"):
                x = cls.rounded(x, step)
                if cls.zero is None or step in cls.zero:
                    x = np.where(np.abs(x) < cls.zero_below, np.copysign(cls.kind(0), x), x)
        return x.view(cls)

    @classmethod
    def stopped(cls, found, f, given, more, step=None):
        """Some chips turn a result that gets too large into their largest number. Infinity from the inputs stays."""
        if not cls.stops or cls.stop is not None and step not in cls.stop or not isinstance(found, (np.ndarray, np.generic)) or found.dtype.kind != "f":
            return found
        with np.errstate(all="ignore"):
            found = np.asarray(found).view(np.ndarray)
            if np.isfinite(found.astype(cls.kind)).all():
                return found
            exact = np.asarray(f(*map(cls.in_64_bits, given), **{k: cls.in_64_bits(v) for k, v in more.items()}))
            most = np.finfo(cls.kind).max
            return np.where(np.isfinite(exact), np.clip(found, -most, most), found)

    @classmethod
    def in_64_bits(cls, x):
        if isinstance(x, (list, tuple)):
            return type(x)(map(cls.in_64_bits, x))
        x = cls.plain(x)
        return x.astype(np.float64) if isinstance(x, np.ndarray) and x.dtype.kind == "f" else x

    def __getitem__(self, at):
        found = super().__getitem__(at)
        return found if isinstance(found, np.ndarray) else self.make(found)  # a row is still a part of the table, so writing to it changes both

    def __iter__(self):
        return (self[i] for i in range(len(self)))


def one_by_one(a, b=None, axis=0, keepdims=False, dtype=None, **more):
    """A sum, or a matrix multiply if there are two tables, that is rounded after every number."""
    if b is None:
        axes = range(a.ndim) if axis is None else [axis] if isinstance(axis, int) else axis
        for d in axes:
            a = np.take(np.add.accumulate(a, axis=d), [-1], axis=d) if a.shape[d] else a.sum(axis=d, keepdims=True)
        return a if keepdims else a.squeeze(tuple(axes))[()]
    left, right = a[None] if a.ndim == 1 else a, b[:, None] if b.ndim == 1 else b
    total = np.zeros((*left.shape[:-1], *right.shape[:-2], right.shape[-1]), a.dtype)
    for k in range(left.shape[-1]):
        total = total + left[..., :, k, None] * right[..., None, k, :]
    total = total[0] if a.ndim == 1 else total
    return total[..., 0] if b.ndim == 1 else total


def only_numpy(name, *more):
    """NumPy loads parts of itself when a question writes x.sum(). A question can't import anything."""
    if name.split(".")[0] != "numpy":
        raise ImportError(name)
    return __import__(name, *more)


def on(chip, code, more=()):
    """The question's functions, calculating with this chip's numbers."""

    def wrap(f):
        @functools.wraps(f)
        def g(*a, **k):
            if f.__name__ in REDUCE and a and isinstance(a[0], (list, tuple)):  # a list of single numbers
                a = (chip.make(np.asarray(a[0])), *a[1:])
            step = STEPS.get(f.__name__)
            if chip.works and step in chip.stores:
                a = [chip.make(x, step) if isinstance(x, np.ndarray) else x for x in a]
            if step in chip.zero_inputs:
                a = [chip.make(chip.without_tiny(chip.plain(x), step)) if isinstance(x, np.ndarray) else x for x in a]
            with np.errstate(all="ignore"):
                return chip.make(chip.stopped(f(*a, **k), f, a, k, step), step)

        return g

    names = {x: wrap(getattr(np, x)) for x in WORDS} | {"inf": np.inf, "nan": np.nan}
    names["sum_of_products"] = wrap(sum_of_products)
    if chip.zero is None:  # one step. A chip that was measured adds up first, and may round that
        names["mean"] = wrap(mean)
    names["dot"], names["prod"] = wrap(dot), wrap(product)
    if "matmul" not in chip.narrow:  # NumPy's own rounds while adding up, and a matrix multiply doesn't
        names["einsum"] = wrap(einsum)
    names |= {"_changed": changed, "_shape": np.shape, "_size": np.size, "_float": lambda x: chip.make(np.asarray(x, chip.kind)) if isinstance(x, np.ndarray | np.generic) and np.ndim(x) == 0 else float(x), "_int": whole_part} | dict(more)
    names |= {"np": types.SimpleNamespace(**names), "_np": types.SimpleNamespace(**names), "__builtins__": PYTHON | {k: v for k, v in dict(more).items() if k in PYTHON} | {"__import__": only_numpy}}
    exec(code, names)  # noqa: S102
    return names


def in_numpy(text):
    """The question's functions in plain NumPy, without any of our kinds of numbers."""
    names = {x: getattr(np, x) for x in WORDS} | {"inf": np.inf, "nan": np.nan, "__builtins__": PYTHON | {"__import__": only_numpy}}
    names["np"] = types.SimpleNamespace(**names)
    only_calculates(text)
    exec(compile(read(text), "question", "exec"), names)  # noqa: S102
    return names


def mean(x, *more, **named):
    return np.mean(Chip.in_64_bits(x), *more, **named)


def product(x, axis=None, keepdims=False):
    """One factor after the other, each rounded like any product on this chip."""
    for d in range(np.ndim(x)) if axis is None else [axis] if isinstance(axis, int) else axis:
        x = functools.reduce(np.multiply, [np.take(x, [i], d) for i in range(x.shape[d])]) if x.shape[d] else np.prod(x, axis=d, keepdims=True)
    return x if keepdims else np.squeeze(x, None if axis is None else axis)[()]


def dot(a, b):
    return a * b if not np.ndim(a) or not np.ndim(b) else np.matmul(a, b) if np.ndim(b) <= 2 else np.dot(a, b)


def whole_part(x):
    """int() of a number. Infinity and NaN have none, and that shouldn't stop the search."""
    return int(x) if np.isfinite(x) else float(x)


class Joined(ast.NodeTransformer):
    """Turns every sum(a * b) into one step that only rounds the finished sum, like a matrix multiply."""

    found = False

    def visit_Call(self, x):
        self.generic_visit(x)
        if isinstance(x.func, ast.Name) and x.func.id == "sum" and x.args:
            if isinstance(x.args[0], ast.BinOp) and isinstance(x.args[0].op, ast.Mult):
                self.found, x.func.id = True, "sum_of_products"
                x.args[:1] = [x.args[0].left, x.args[0].right]
        return x


def sum_of_products(a, b, *more, **named):
    return np.sum(np.multiply(Chip.in_64_bits(a), Chip.in_64_bits(b)), *more, **named)


def einsum(*given, **named):
    return np.einsum(*map(Chip.in_64_bits, given), **named)


def joined(text):
    """The same question with its sums of products joined, or None if it has none."""
    change = Joined()
    tree = change.visit(read(text))
    return ast.unparse(tree) if change.found else None


def read(text):
    block = re.search(r"```python\n(.*?)```", text, re.DOTALL)
    return ast.parse(block.group(1) if block else text)


# The part of Python that a question may use. Everything else is refused, so nobody has to think of every way to hide something
ALLOWED = (ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign, ast.For, ast.While, ast.If, ast.Break, ast.Continue,
           ast.Pass, ast.Expr, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Lambda, ast.IfExp, ast.Dict, ast.ListComp, ast.GeneratorExp, ast.comprehension,
           ast.Compare, ast.Call, ast.keyword, ast.Constant, ast.Attribute, ast.Subscript, ast.Starred, ast.Name, ast.List, ast.Tuple, ast.Slice,
           ast.expr_context, ast.boolop, ast.operator, ast.unaryop,
           ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)  # fmt: skip


def only_calculates(text):
    """The question as compiled code. Only plain calculating is allowed, since an agent wrote this."""
    tree = read(text)
    for x in ast.walk(tree):
        if not isinstance(x, ALLOWED) or getattr(x, "decorator_list", None):
            raise ValueError(f"line {getattr(x, 'lineno', '?')}: a question can't use {type(x).__name__.lower()}")
        new = x.name if isinstance(x, ast.FunctionDef) else x.arg if isinstance(x, ast.arg) else x.id if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store) else None
        if new in TAKEN:
            raise ValueError(f"line {x.lineno}: `{new}` already means something in Python or NumPy. Use another name")
        if isinstance(x, ast.Attribute) and x.attr not in METHODS:
            raise ValueError(f"line {x.lineno}: a question can't use .{x.attr}")
        if isinstance(x, ast.Name) and x.id.startswith("_"):
            raise ValueError(f"line {x.lineno}: a question can't use {x.id}")
        if isinstance(x, ast.Call) and (instead := two_meanings(x)):
            raise ValueError(f"line {x.lineno}: {instead}")
    return compiled(tree)


def two_meanings(x):
    """What to write instead of a call that reads differently in Python and in NumPy."""
    name, plain = getattr(x.func, "id", getattr(x.func, "attr", "")), isinstance(x.func, ast.Name)
    if name in REDUCE:
        for k in x.keywords:
            if k.arg in ("initial", "where"):
                return f"{name}() with {k.arg}=. Write " + ("sum(where(test, x, 0)), for example" if k.arg == "where" else "maximum(max(x), 0) or 5 + sum(x), for example")
        if x.args and isinstance(x.args[0], ast.GeneratorExp) and name != "sum":
            return f"{name}(... for ...) is always one thing in NumPy. Write {name}(x > 0), for example"
    if plain and name in ("max", "min", "sum") and len(x.args) > 1:
        other = {"max": "maximum(a, b)", "min": "minimum(a, b)", "sum": "b + sum(a)"}[name]
        return f"{name}(a, b) isn't clear. Write {other}, or {name}(a, axis=b) for one direction of a table"


def constant(x):
    """The number that a piece of code such as 2**-14 or (1 << 16) - 1 stands for, or None."""
    if isinstance(x, ast.Constant) and type(x.value) in (int, float):
        return x.value
    if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub) and (a := constant(x.operand)) is not None:
        return -a
    if isinstance(x, ast.BinOp) and None not in (ab := (constant(x.left), constant(x.right))):
        a, b = ab
        try:
            if isinstance(x.op, (ast.Pow, ast.LShift)) and abs(b) > 2000:
                return None
            return {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
                    ast.Pow: operator.pow, ast.LShift: operator.lshift, ast.RShift: operator.rshift}[type(x.op)](a, b)  # fmt: skip
        except (ArithmeticError, KeyError, TypeError, ValueError):
            return None


def limits(text):
    """Numbers that the question names. Its inputs may go up to one of them, so the search tries that range too."""
    found = {abs(c) for x in ast.walk(read(text)) if (c := constant(x)) is not None and not isinstance(c, complex)}
    return sorted(c for c in found if c and np.isfinite(float(min(c, 1e300))))


class Plainer(ast.NodeTransformer):
    """x += 1 gives one number a new value, and doesn't change others that are the same number. `x.sum()` is sum(x), and `x.shape`, int()
    and float() are functions of ours, so that every kind of number can have its own."""

    def visit_Call(self, x):
        self.generic_visit(x)
        f = x.func
        if isinstance(f, ast.Attribute) and f.attr in REDUCE | {"dot", "clip"} and not (isinstance(f.value, ast.Name) and f.value.id in ("np", "_np")):
            return ast.copy_location(ast.Call(ast.Attribute(ast.Name("_np", ast.Load()), f.attr, ast.Load()), [f.value, *x.args], x.keywords), x)
        if isinstance(f, ast.Name) and f.id in ("int", "float"):
            x.func = ast.Name(f"_{f.id}", ast.Load())
        return x

    def visit_AugAssign(self, x):
        self.generic_visit(x)
        if not isinstance(x.target, ast.Name):
            return x
        old = ast.Name(x.target.id, ast.Load())
        new = ast.Call(ast.Name("_changed", ast.Load()), [old, ast.BinOp(old, x.op, x.value)], [])
        return ast.copy_location(ast.Assign([x.target], new), x)

    def visit_Attribute(self, x):
        self.generic_visit(x)
        return ast.copy_location(ast.Call(ast.Name(f"_{x.attr}", ast.Load()), [x.value], []), x) if x.attr in ("shape", "size") and isinstance(x.ctx, ast.Load) else x


def changed(old, new):
    """+= changes a table in place, for everybody who has it, as in NumPy. A single number is just a new one."""
    if isinstance(old, np.ndarray) and old.ndim:
        old.view(np.ndarray)[...] = new
        return old
    return new


def compiled(tree):
    return compile(ast.fix_missing_locations(Plainer().visit(tree)), "question", "exec")


def load(text, keeps=False):
    """The question, ready to calculate. With `keeps`, the chip keeps more digits until a result is stored."""
    code = only_calculates(text)
    exact = type("Exact", (Chip,), {})
    names = on(exact, code)
    for x in ("bits", "inputs", "before", "after"):
        if x not in names:
            raise ValueError(f"the question has no `{x}`")
    if isinstance(names["bits"], str):
        import whole

        if names["bits"] not in whole.KINDS:
            raise ValueError(f"`bits` has to be 16, 32, 64 or one of {', '.join(whole.KINDS)}")
        return whole.Question(text, code, names["bits"])
    if names["bits"] not in ERROR:
        raise ValueError("`bits` has to be 16, 32 or 64")
    kind = {16: np.float16, 32: np.float32, 64: np.float64}[names["bits"]]
    if "chip" in names:
        if "zero_below" in names or "stops_at_largest" in names:
            raise ValueError("say `chip`, or describe it with `zero_below` and `stops_at_largest`, but not both")
        found = chips.settings(names["chip"], names["bits"])
        rules = {"zero_below": float(np.finfo(kind).tiny), "zero": found["zero"], "zero_inputs": found["zero inputs"],
                 "stops": bool(found["stops"]), "stop": found["stops"], "name": names["chip"], "narrow": found["adds in 16 bits"],
                 "wider": found["more digits between steps"] and names["bits"] == 16, "notes": found["not covered"]}  # fmt: skip
        if keeps:
            rules |= {"works": np.float32, "stores": () if found["also after a matmul"] else ("matmul",)}
    else:
        rules = {"zero_below": float(names.get("zero_below", 0)), "stops": bool(names.get("stops_at_largest", False))}
    chip = type("Real", (Chip,), {"kind": kind, **rules})
    import digits

    return Question(names, on(chip, code), exact, chip, digits.Answer(code), limits(text))


class Question:
    def __init__(self, exact, real, exact_chip, chip, digits, limits):
        self.limits, self.forgiven, self.ranges, self.seen = [float(min(x, 1e300)) for x in limits], 0, {}, set()
        self.exact, self.real, self.exact_chip, self.chip, self.digits = exact, real, exact_chip, chip, digits
        self.usual = max([4, *(int(x) + 2 for x in self.limits if 3 <= x <= 62)])  # "the first 8" needs a row of more than 8
        self.each, self.unknown, self.tried = bool(exact.get("each", False)), 0, {}  # inputs without a known right answer, and sizes that counted
        self.bits, self.inputs, self.sizes = exact["bits"], exact["inputs"], exact.get("sizes", {})
        self.error = float(exact.get("error", ERROR[self.bits]))

    def draw(self, random, special):
        """One random input. Mostly small, with few different numbers, so that ties and zeros happen."""
        sizes, found, large = {}, {}, random.random() < (0.05 if self.usual == 4 else 0.2)
        spread, scale = random.choice([1, 10, 50]), random.choice(self.limits) if self.limits else 0
        shape_of_it = random.choice(["any", "never negative", "all the same", "all the same and not negative"], p=[0.6, 0.2, 0.1, 0.1])
        for name, shape in self.inputs.items():
            kind = shape[-1] if shape and shape[-1] in (bool, int) else float
            dims = []
            for s in (s for s in shape if s not in (bool, int)):
                most = self.sizes.get(s, self.usual) if large else min(4, self.sizes.get(s, 4))
                n = most if large and random.random() < 0.5 else int(random.integers(1, most + 1))
                dims.append(s if isinstance(s, int) else sizes.setdefault(s, n))
            if kind is bool:
                x = random.random(dims) < random.choice([0.2, 0.5, 0.8])
            elif kind is int:
                x = random.integers(0, 5, dims)
            else:
                x = random.choice([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0], dims)
                if (way := random.random()) < 0.35:
                    x = random.normal(size=dims) * spread
                elif way < 0.6:  # up to a limit that the question names, or to any size
                    most = scale if scale and random.random() < 0.8 else 10 ** random.uniform(-3, np.log10(np.finfo(self.chip.kind).max))
                    x = random.uniform(-1, 1, dims) * most
                if special:
                    x = np.where(random.random(dims) < random.choice([0, 0.2, 0.5]), random.choice(special, dims), x)
                if random.random() < 0.05:  # all at the largest number, or a few steps below: rounding up is too large
                    most = float(np.finfo(self.chip.kind).max)
                    x = np.full(dims, most * (1 - random.integers(0, 4) * float(np.finfo(self.chip.kind).eps) / 2))
                x = np.asarray(x).astype(self.chip.kind)
                if "same" in shape_of_it and x.size:
                    x = np.full(dims, x.reshape(-1)[0])
                if "negative" in shape_of_it:
                    x = np.abs(x)
            found[name] = np.asarray(x)
        return self.some_equal(random, found)

    @staticmethod
    def some_equal(random, found):
        """Sometimes two inputs are the same, which hardly ever happens by chance."""
        names = list(found)
        if len(names) > 1 and random.random() < 0.1:
            a, b = random.choice(len(names), 2, replace=False)
            a, b = names[a], names[b]
            if found[a].shape == found[b].shape and found[a].dtype == found[b].dtype:
                found[b] = found[a].copy()
        return found

    def new(self, given):
        """Is this input different from all before?"""
        known = hash(tuple((x.shape, tuple(x.ravel()) if x.dtype.kind == "O" else x.tobytes()) for x in given.values()))
        return not (known in self.seen or self.seen.add(known))

    def note(self, given):
        """This input counts. Remember the sizes and numbers that were tried."""
        for name, x in given.items():
            for size, n in zip((s for s in self.inputs[name] if s not in (bool, int)), x.shape):
                if isinstance(size, str):
                    self.tried[size] = max(n, self.tried.get(size, 0))
            fine = x[np.isfinite(x)] if x.dtype.kind == "f" else x
            if x.dtype.kind != "b" and fine.size:
                low, high = self.ranges.get(name, (np.inf, -np.inf))
                self.ranges[name] = min([low, *fine.ravel().tolist()]), max([high, *fine.ravel().tolist()])

    def calculate(self, names, what, given):
        chip = self.chip if names is self.real else self.exact_chip
        found = np.asarray(names[what](**{k: chip.make(v.copy()) for k, v in given.items()})).view(np.ndarray)
        with np.errstate(all="ignore"):
            return (found.astype(chip.kind) if found.dtype.kind == "f" else found).astype(float)  # the answer is always stored

    def look(self, given):
        """None if the pass wouldn't act on this input, or what went wrong, which may be nothing."""
        if "applies" in self.real and not np.all(self.calculate(self.real, "applies", given)):
            return None
        right, most = self.calculate(self.exact, "before", given), float(np.finfo(self.chip.kind).max)
        fine = right[np.isfinite(right)]
        if fine.size and np.abs(fine).max() > most:
            return None  # the chip has no number for the right answer
        after = self.calculate(self.real, "after", given)
        if right.shape != after.shape:
            raise ValueError(f"`before` gives a table of {right.shape} and `after` one of {after.shape}")
        if not self.wrong(right, after)[0].any():
            return {}
        better = self.digits.work_out("before", given, most)
        if better is None:
            self.unknown += 1
            return None
        known, doubt, large = better
        if large:
            return None
        off = self.blame(known, doubt, after, right, given, self.digits.work_out("after", given, most))
        if not off:
            unclear = np.isinf(doubt) | self.wrong(known, known + 10 * np.where(np.isinf(doubt), 0, doubt))[0]
            if np.any(unclear & (self.wrong(right, after)[0] | self.wrong(known, after)[0])):
                self.unknown += 1
                return None
            self.forgiven += bool(self.wrong(known, after, doubt)[0].any())
            return {}
        now = self.calculate(self.real, "before", given)
        if not self.error and np.array_equal(now, after, equal_nan=True):
            return {}  # nothing may change, and nothing does
        too = self.blame(known, doubt, now, right, given, None) * 2 >= off  # about as wrong as before
        return {"right": known, "after": after, "before": now, "too": too, "off": off}

    def wrong(self, right, found, doubt=0):
        """Which numbers are further off than allowed, and how far, compared with the largest answer. `doubt` is how well `right` is known."""
        tiny, both = float(np.finfo(self.chip.kind).tiny), np.isfinite(right) & np.isfinite(found)
        other_kind = ~(both | (right == found) | (np.isnan(right) & np.isnan(found)))
        size = np.maximum(np.abs(np.where(both, right, 0)), tiny)
        if not self.each:
            size = size.max(initial=tiny)
        with np.errstate(all="ignore"):
            gap = np.where(both, np.abs(np.where(both, right, 0) - np.where(both, found, 0)), 0)
            far = (other_kind | (gap > self.error * size + 10 * doubt)) & np.isfinite(doubt)
            return far, np.where(other_kind, np.inf, gap / size)

    def blame(self, right, doubt, found, in_64, given, as_math):
        """How far off `found` is, or 0 if that's fine. `as_math` is the same version without rounding. If that is right, then
        an error isn't blamed on it that rounding the inputs would cause too."""
        far, part = self.wrong(right, found, doubt)
        if not far.any():
            return 0
        sure = self.wrong(right, as_math[0], doubt + as_math[1])[0] if as_math else np.zeros(right.shape, bool)
        if np.any(far & ~sure):
            excused = ~self.wrong(right, found, doubt + self.moved(in_64, given))[0]
            far = far & (sure | ~excused)
        return float(np.max(np.where(far, part, 0)))

    def moved(self, right, given):
        """How much the right answer moves if the inputs are rounded a little differently. Few numbers are
        moved one by one, so that nothing cancels, and many all at once."""
        given = {k: v.astype(float) if v.dtype.kind == "f" else v for k, v in given.items()}
        places = [(k, at) for k, v in given.items() if v.dtype.kind == "f" for at in range(v.size)]
        few, total, random = len(places) <= 16, 0, np.random.default_rng(0)
        eps = np.finfo(self.chip.kind).eps
        for step in places if few else range(8):
            near = {k: v.copy() for k, v in given.items()}
            with np.errstate(all="ignore"):
                if few:
                    near[step[0]].reshape(-1)[step[1]] *= 1 + eps
                else:
                    for k, v in near.items():
                        if v.dtype.kind == "f":
                            near[k] = v * (1 + eps * random.choice([-1, 1], v.shape))
                by = np.abs(self.calculate(self.exact, "before", near) - right)
            by = np.where(np.isfinite(by), by, 0)
            total = total + by if few else np.maximum(total, by)
        return total

    def simpler(self, given, until):
        """Turn numbers into 1 or 0 as long as `after` stays wrong, so the example is easy to read."""
        for name, x in given.items():
            for at in np.ndindex(x.shape) if x.dtype.kind == "f" and x.size < 50 else ():
                for plain in (1, 0):
                    trial = {k: v.copy() for k, v in given.items()}
                    trial[name][at] = plain
                    found = self.look(trial)
                    if found and not found["too"] and time.time() < until:
                        given = trial
                        break
        return given


def show(x):
    x = np.asarray(x)
    return x.tolist() if x.size <= 50 else f"{x.size} numbers from {x.min():.4g} to {x.max():.4g}"


def in_full(x):
    """Every number as it is, for a program. JSON has no infinity or NaN, so those are words."""
    if isinstance(x, list):
        return [in_full(y) for y in x]
    return x if not isinstance(x, float) or np.isfinite(x) else str(x)


def example(q, given, right):
    """An input with what comes out, so that another program can run it, on the real chip for instance."""
    found = {"before": (q.real, "before"), "after": (q.real, "after")}
    sizes = {name: n for k, v in given.items() for name, n in zip(q.inputs[k], v.shape) if isinstance(name, str)}
    out = {k: in_full(q.calculate(*how, given).tolist()) for k, how in found.items()}
    return {"sizes": sizes, "inputs": {k: in_full(v.tolist()) for k, v in given.items()}, "right": in_full(right.tolist())} | out


def search(text, seconds=30, tries=3000, keeps=False):
    q, random, tried, left_out = load(text, keeps), np.random.default_rng(0), 0, 0
    large, about_0 = LARGE[q.bits], np.finfo(q.chip.kind)
    least = [float(about_0.tiny), float(about_0.tiny) / 8, -float(about_0.tiny) / 8, float(about_0.smallest_subnormal)]
    special = {
        "ordinary numbers": [],
        "infinity, NaN or -0": [np.inf, -np.inf, np.nan, -0.0],
        "very large or tiny numbers": [large, -large, large**0.5, 1 / large, -1 / large, *least],
    }
    if q.chip.zero is not None:
        rules = [f"{q.bits}-bit numbers as measured on {q.chip.name}"]
        for which, change in ((q.chip.zero, f"below {q.chip.zero_below:g} become 0"), (q.chip.stop, f"that get too large become {np.finfo(q.chip.kind).max:.6g}")):
            rules += [f"results {change} in: {', '.join(sorted(which))}"] if which else []
        if q.chip.works:
            rules += ["results are kept in 32 bits" + (", and only stored in 16 bits around a matrix multiply and at the end" if q.chip.stores else " until the end")]
        elif q.chip.wider:
            rules += ["every step is rounded"]
        rules += [f"every single addition is treated as rounded to {q.bits} bits in: {', '.join(sorted(q.chip.narrow))}"] if q.chip.narrow else []
    else:
        rules = [f"{q.bits}-bit numbers"] + ([f"results below {q.chip.zero_below:g} become 0"] if q.chip.zero_below else [])
        rules += [f"results that get too large become {np.finfo(q.chip.kind).max:.6g}"] if q.chip.stops else []
    about = {"rules": rules, "error allowed": q.error} | ({"each": True} if q.each else {})
    more = [said for words, said in q.chip.notes if all(x in text for x in words)]
    if q.chip.wider:
        more.append("where the compiler cuts the program into kernels. If it cuts the new version in another place, a result may be rounded "
                    "there that the old version kept")  # fmt: skip
    if whole := [k for k, v in q.inputs.items() if v and v[-1] is int]:
        more.append(f"{' and '.join(whole)} below 0 or above 4")
    if more:
        about["not covered"] = "; ".join(more)
    start, best = time.time(), None
    for i, (kind, numbers) in enumerate(special.items(), 1):
        for _ in range(tries):
            if time.time() > start + seconds * i / 3:
                break
            given = q.draw(random, numbers)
            if not q.new(given):
                continue
            found = q.look(given)
            left_out += found is None
            if found is not None:
                tried += 1
                q.note(given)
            if found:  # best is an example where the old version was right, then a small one
                rank = found["too"], i, sum(x.size for x in given.values())
                if best is None or rank < best[0]:
                    best = rank, given, kind
        if best and not best[0][0]:
            break
    if best:
        (too, *_), given, kind = best
        if not too:
            given = q.simpler(given, time.time() + 5)
        found = q.look(given)
        return {"verdict": "wrong before too" if too else "broken", "with": kind,
                "input": {k: show(v) for k, v in given.items()}, "right": show(found["right"]),
                "after": show(found["after"]), "before": show(found["before"]), "off by": found["off"],
                "example": example(q, given, found["right"])} | about  # fmt: skip
    if not tried and not q.unknown:
        return {"verdict": "error", "problem": "`applies` said no to every input we tried"}
    about |= {"largest sizes tried": q.tried} if q.tried else {}
    about |= {"no known right answer": q.unknown} if q.unknown else {}
    about |= {"numbers tried": q.ranges} if q.ranges else {}
    about |= {"forgiven": q.forgiven} if q.forgiven else {}
    about |= {"left out": left_out - q.unknown} if left_out > q.unknown else {}
    return {"verdict": "nothing found", "inputs": tried} | about


def limit_memory():
    """A question can't take more than 2 GB from the computer."""
    if os.name != "nt":
        import resource

        return resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
    import ctypes

    windows = ctypes.WinDLL("kernel32", use_last_error=True)
    windows.CreateJobObjectW.restype = windows.GetCurrentProcess.restype = ctypes.c_void_p
    job, limits = windows.CreateJobObjectW(None, None), bytearray(144)
    limits[16:20] = (0x100).to_bytes(4, "little")  # the limit is on this process's memory
    limits[112:120] = MEMORY.to_bytes(8, "little")
    limits = (ctypes.c_char * 144).from_buffer(limits)
    worked = windows.SetInformationJobObject(ctypes.c_void_p(job), 9, limits, 144)
    if not worked or not windows.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(windows.GetCurrentProcess())):
        raise OSError("can't limit the memory")


def both_ways(text):
    """The answer to the question as it's written, and what changes if its sums of products are matrix multiplies, or if the
    chip keeps more digits between steps. Some chips do that in one place and not in another, so both count."""
    q = load(text)
    if isinstance(q.bits, str):
        return q.search()
    other, wider = joined(text), q.chip.wider
    found = search(text, {0: 30, 1: 20, 2: 14}[bool(other) + wider])
    if found["verdict"] == "error":
        return found
    more = {"as a matrix multiply": search(other, 14 if wider else 20)["verdict"]} if other else {}
    if wider:
        kept = search(text, 14 if other else 20, keeps=True)
        more["digits"] = {"every step is rounded": found["verdict"], "more digits are kept": kept["verdict"]}
        if kept["verdict"] == "broken" != found["verdict"]:
            found = kept
    return found | more


def answer(text, queue):
    try:
        limit_memory()
        queue.put(both_ways(text))
    except (Exception, MemoryError) as error:  # the question's own mistake, which its writer has to see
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


def differs(x):
    """What else the answer depends on, in words."""
    said = {True: "it breaks", False: "we found no input where only the new version is wrong"}
    digits, lines = x.get("digits", {}), []
    first = digits.get("every step is rounded", x["verdict"])
    other = x.get("as a matrix multiply", first)
    if (other == "broken") != (first == "broken"):
        lines.append(f"The answer depends on how sum(a * b) is done. If it's one matrix multiply, a @ b, {said[other == 'broken']}.")
    if len({v == "broken" for v in digits.values()}) == 2:
        lines.append("The answer depends on what the compiler does between steps. " +
                     " ".join(f"If {k}, {said[v == 'broken']}." for k, v in digits.items()))  # fmt: skip
    return "\n".join(lines)


def in_words(x):
    if x["verdict"] == "error":
        return f"The question doesn't work yet. {x['problem']}"
    rules = f"Rules used: {', '.join(x['rules'])}. " + ("Both have to give the same." if not x["error allowed"] else f"An answer may be off by {x['error allowed']:g} of {'itself' if x.get('each') else 'the largest one'}.")
    if other := differs(x):
        rules += "\n" + other
    if "not covered" in x:
        rules += f"\nNot covered: {x['not covered']}."
    if x["verdict"] == "nothing found":
        if sizes := x.get("largest sizes tried"):
            rules += f"\nLargest sizes tried: {', '.join(f'{k} = {n}' for k, n in sizes.items())}."
        if ranges := x.get("numbers tried"):
            rules += f"\nNumbers tried: {', '.join(f'{k} from {low:.6g} to {high:.6g}' for k, (low, high) in ranges.items())}, but not every size in between."
        if more := x.get("forgiven"):
            rules += f"\n{more} times the new version was further off, but rounding the inputs a little would have changed the right answer as much. That counts as fine."
        if more := x.get("no known right answer"):
            rules += f"\nOn {more} more inputs the new version gave something else, but we couldn't work out the right answer well enough."
        if more := x.get("left out"):
            rules += f"\n{more} more inputs didn't count, because `applies` says no or the old version has no answer there that fits."
        return f"NOTHING FOUND in {x['inputs']} different inputs. That's no proof.\n{rules}"
    first = "BROKEN" if x["verdict"] == "broken" else "WRONG, BUT NO WORSE THAN BEFORE"
    lines = [f"{first}, with {x['with']}:", *(f"  {k} = {v}" for k, v in x["input"].items())]
    lines += [f"  right answer:         {x['right']}", f"  after, on the chip:   {x['after']}"]
    lines += [f"  before, on the chip:  {x['before']}"] if "before" in x else []
    if x["verdict"] != "broken":
        lines.append("On every example we found, the old version is about as wrong on the chip.")
    return "\n".join([*lines, rules])


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--json", action="store_true")
    options = parser.parse_args()
    with check.quiet():
        found = ask(Path(options.question).read_text(encoding="utf-8"))
    print(json.dumps(found) if options.json else in_words(found))
    raise SystemExit(2 if found["verdict"] == "error" else 0)


if __name__ == "__main__":
    main()
