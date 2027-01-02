"""Questions about whole numbers, such as 32-bit ones. They are part of tools/search.py and tools/translate.py.

    bits = "int32"         # or int8, int16, int64, uint8, uint16, uint32, uint64. Or "whole": numbers that never get too large
    inputs = {"x": ("n",), "d": ()}
    def applies(x, d): return d > 0    # worked out without a limit, so x + d can't get too large here
    def before(x, d): return x // d
    def after(x, d): return ...

**Several kinds of numbers,** and casts between them: say `bits = "whole"`, name the kind of each input, and say after each step what is kept:

    bits = "whole"
    inputs = {"x": ("n", "int8"), "y": ("uint32",)}
    def before(x, y): return cast(cast(x, "int32") + 1, "int8")

`cast(x, "int8")` wraps around. `must_fit(x, "int8")` has no answer if x doesn't fit. Without one of them, a result has no limit.

The rules, the same as in Model/Whole.lean: a result that gets too large wraps around. With `overflow = "no answer"` it has no answer, as for
C's numbers with a sign, where compilers may count on it. `//` and `%` round down, as in Python. C and most chips
round towards 0: that's `divide_toward_0(a, b)` and `rest_toward_0(a, b)`. Dividing by 0, a quotient that doesn't fit, and
shifting by less than 0 or by all bits or more have no answer. Whatever calculates with "no answer" has no answer either, and a
comparison such as `x // 0 > 3` has none. Only `where` may ignore one, on the side that it doesn't take. Python's own `if`, `and` and
`or` have to know which way to go, so they can't depend on a number that may have no answer. In `applies` they can: then that input
doesn't count. With true and false, `+` is "or" and `*` is "and", as in NumPy.
Where `before` has no answer, `after` may give anything. Everywhere else both have to be equal.

In this file NaN stands for "no answer". Every step is rounded to the kind of number, as on a chip. C does int8 and int16 in 32 bits, so
write those as int32 and shorten the result yourself.
"""

import ast
import functools
import itertools
import operator
import time

import numpy as np
import search

KINDS = {"int8": (8, True), "int16": (16, True), "int32": (32, True), "int64": (64, True), "uint8": (8, False), "uint16": (16, False),
         "uint32": (32, False), "uint64": (64, False), "whole": (None, True)}  # fmt: skip
ASKS = ("less", "less_equal", "greater", "greater_equal", "equal", "not_equal")
STEPS = {"add", "subtract", "multiply", "negative", "absolute", "square", "maximum", "minimum"}
BITS = {"bitwise_and", "bitwise_or", "bitwise_xor", "invert"}


FREE = "numbers without a limit"  # no name in Python, so a question can't have it too


class Undecided(ValueError):
    """An if, and, or or not that depends on a number without an answer."""


class TooLarge(Exception):
    """A shift by thousands of bits, in numbers that have no limit."""


def numbers(random, low, high, dims):
    """Random whole numbers from low to high. NumPy's own stop at 64 bits."""
    if -(2**63) <= low and high < 2**63:
        return random.integers(low, high, dims, endpoint=True)
    found = np.empty(dims, object)
    for at in np.ndindex(found.shape):
        found[at] = low + int.from_bytes(random.bytes(16), "little") % (high - low + 1)
    return found


def kept(name, strict):
    """What numbers of this kind keep of a number."""
    if name not in KINDS or name == "whole":
        raise ValueError(f"cast and must_fit need a kind of number, one of {', '.join(x for x in KINDS if x != 'whole')}")
    return type(name, (Whole,), {"bits": KINDS[name][0], "signed": KINDS[name][1], "wraps": not strict})


def missing(x):
    return np.array([v != v for v in x.ravel()], bool).reshape(x.shape)


def each(f, x):
    found = np.empty(x.shape, object)
    for at in np.ndindex(x.shape):
        found[at] = f(x[at])
    return found


def is_truth(x):
    """Only true, false and "no answer"? If there is only "no answer", it makes no difference."""
    return x.dtype.kind == "b" or x.dtype.kind == "O" and x.size > 0 and any(isinstance(v, (bool, np.bool_)) for v in x.ravel()) and all(
        isinstance(v, (bool, np.bool_)) or v != v for v in x.ravel())  # fmt: skip


def yes(x):
    return np.asarray(x, bool)


def pick(test, a, b):
    """np.where, also for numbers of more than 64 bits. NumPy can't put one of those next to its own kind."""
    a, b = (np.asarray(x) if not isinstance(x, np.ndarray) else x for x in (a, b))
    return np.where(test, a.astype(object), b.astype(object)) if "O" in (a.dtype.kind, b.dtype.kind) else np.where(test, a, b)


class Whole(search.Chip):
    """A table of Python's whole numbers, which have no limit of their own. NaN is "no answer"."""

    bits, signed, wraps = None, True, True

    @classmethod
    def range(cls):
        if cls.bits is None:
            return -(2**20), 2**20  # only for the numbers that we try
        return (-(2 ** (cls.bits - 1)), 2 ** (cls.bits - 1) - 1) if cls.signed else (0, 2**cls.bits - 1)

    @classmethod
    def wrap(cls, x):
        if cls.bits is None:
            return x
        low = cls.range()[0]
        return (x - low) % 2**cls.bits + low

    def __bool__(self):
        x = np.asarray(self).view(np.ndarray)
        if x.dtype.kind == "O" and missing(x).any():
            raise Undecided("an if, and, or or not about a number that has no answer. Use where(), &, | or ~")
        return bool(x)

    def __index__(self):
        x = np.asarray(self).view(np.ndarray)
        if x.ndim or missing(x).any():
            raise TypeError("this isn't one whole number")
        return int(x[()])

    @staticmethod
    def places(at):
        """NumPy can't find a place by one of our numbers, so make them its own."""

        def place(i):
            if not isinstance(i, np.ndarray) or i.dtype.kind != "O":
                return i
            if is_truth(i) and not missing(i).any():
                return i.view(np.ndarray).astype(bool)
            return operator.index(i) if not i.ndim else np.array([operator.index(v) for v in i.ravel()], int).reshape(i.shape)

        return tuple(map(place, at)) if isinstance(at, tuple) else place(at)

    def __getitem__(self, at):
        return super().__getitem__(self.places(at))

    def __setitem__(self, at, x):
        x = np.asarray(self.make(np.asarray(x))).view(np.ndarray)
        if not is_truth(np.asarray(self).view(np.ndarray)) and is_truth(x):
            x = each(lambda v: int(v) if v == v else v, x)
        super().__setitem__(self.places(at), x)

    def __array_ufunc__(self, ufunc, method, *given, out=None, **more):
        name = ufunc.__name__
        more = {k: v for k, v in more.items() if k not in ("dtype", "casting", "initial") and not (k == "where" and v is True)}
        found = self.step(ufunc, name, method, [self.make(x).view(np.ndarray) for x in given], more)
        if out:
            raise TypeError("a question can't change a table in place")
        return self.keep(found)

    @classmethod
    def step(cls, ufunc, name, method, given, more):
        none = [missing(x) for x in given]
        truth = all(is_truth(x) for x in given)
        if truth and (name in ("absolute", "negative", "positive", "square", "power", "matmul", "clip") or name in ("maximum", "minimum", "multiply") and method != "__call__"
                      or name == "add" and method == "accumulate"):  # fmt: skip
            raise TypeError(f"{name} of true and false. Write any() or all(), or multiply by 1 first")
        if name.startswith("logical") or name in BITS and truth:
            return cls.logic(name.replace("bitwise", "logical").replace("invert", "logical_not"), method, given, more)
        if truth and name in ("add", "multiply") and method == "__call__":  # as in NumPy: + is or, and * is and
            return cls.logic({"add": "logical_or", "multiply": "logical_and"}[name], method, given, more)
        if truth and name not in ASKS and len(given) > 1:
            raise TypeError("calculating with true and false. Multiply by 1 first")
        whole = [pick(n, 1, x).astype(object) if n.any() else x.astype(object) for n, x in zip(none, given)]
        whole = [each(int, x) if is_truth(x) else x for x in whole]
        f = getattr(ufunc, method)
        if not cls.wraps and (name == "matmul" or method in ("reduce", "accumulate") and name in ("add", "multiply")):
            return cls.slowly(name, method, [pick(n, np.nan, x) for n, x in zip(none, whole)], **more)
        if method in ("reduce", "accumulate") and name in ("add", "multiply", "maximum", "minimum"):
            return cls.gone(getattr(np.logical_or, method)(none[0], **more), f(whole[0], **more))
        if name == "matmul" and method == "__call__":
            ones = [np.ones(x.shape, int) for x in given]
            return cls.gone(none[0].astype(int) @ ones[1] + ones[0] @ none[1].astype(int) > 0, f(*whole))
        if method != "__call__":
            raise TypeError(f"whole numbers don't have {name}.{method}")
        gone = np.logical_or.reduce(np.broadcast_arrays(*none))
        if name in ASKS:
            return cls.gone(gone, np.asarray(ufunc(*whole)).astype(bool))
        if name == "invert":  # never too large, also without a minus sign
            return cls.gone(gone, each(cls.wrap, np.asarray(-whole[0] - 1, object)))
        if name in STEPS | BITS:
            return cls.gone(gone, f(*whole))
        if name == "clip":
            return cls.gone(gone, np.minimum(np.maximum(*whole[:2]), whole[2]))
        if name in ("floor_divide", "remainder"):
            return cls.divide(*whole, gone, down=True, rest=name == "remainder")
        if name == "power":
            if not yes((whole[1] >= 0) & (whole[1] <= 64)).all():
                raise TypeError("for whole numbers, ** needs a power from 0 to 64")
            return cls.gone(gone, f(*whole))
        if name in ("left_shift", "right_shift"):
            x, by = np.broadcast_arrays(*whole)
            gone = gone | yes(by < 0) | (False if cls.bits is None else yes(by >= cls.bits))
            by = pick(gone, 0, by)
            if yes(by > 5000).any():
                raise TooLarge
            return cls.gone(gone, x * 2**by if name == "left_shift" else x // 2**by)
        raise TypeError("whole numbers have no /. Write //, or divide_toward_0(a, b)" if name == "divide" else f"whole numbers don't have {name}")

    @classmethod
    def logic(cls, name, method, given, more):
        """True and false. If one of them has no answer, the result has none."""
        none = [missing(x) for x in given]
        plain = [yes(pick(n, False, x != 0)) for n, x in zip(none, given)]
        f = getattr(np, name)
        if method != "__call__":
            return cls.gone(np.logical_or.reduce(none[0], **more), getattr(f, method)(plain[0], **more))
        return cls.gone(np.logical_or.reduce(np.broadcast_arrays(*none)), f(*plain))

    @classmethod
    def slowly(cls, name, method, given, axis=0, keepdims=False, initial=None, **more):
        """One after the other, since a number on the way may not fit."""
        if name == "matmul":
            a, b = given[0][None] if given[0].ndim == 1 else given[0], given[1][:, None] if given[1].ndim == 1 else given[1]
            a, b = a.view(cls), b.view(cls)
            found = functools.reduce(np.add, [a[:, k, None] * b[None, k, :] for k in range(a.shape[1])])
            found = found[0] if given[0].ndim == 1 else found
            return np.asarray(found[..., 0] if given[1].ndim == 1 else found).view(np.ndarray)
        x, step = given[0].view(cls), np.add if name == "add" else np.multiply
        axes = range(x.ndim) if axis is None else axis if isinstance(axis, tuple) else (axis,)
        axes = sorted((d % x.ndim for d in axes), reverse=True)  # the last one is inside, as in the translation
        for d in axes:
            parts = list(itertools.accumulate((np.asarray(np.take(x.view(np.ndarray), i, axis=d), object).view(cls) for i in range(x.shape[d])), step))
            x = np.stack([np.asarray(p).view(np.ndarray) for p in parts], axis=d).view(cls) if method == "accumulate" else parts[-1]
            if keepdims:
                x = np.expand_dims(np.asarray(x).view(np.ndarray), d).view(cls)
        return np.asarray(x).view(np.ndarray)

    @classmethod
    def gone(cls, where, found):
        found = np.asarray(found)
        return pick(where, np.nan, found.astype(object)) if np.any(where) else found

    @classmethod
    def divide(cls, a, b, gone, down, rest):
        a, b = np.broadcast_arrays(a, b)
        by_0 = yes(b == 0)
        b = pick(by_0, 1, b)
        q = a // b
        if not down:  # one more, if it isn't exact and below 0
            q = pick(yes(a % b != 0) & (yes(a < 0) != yes(b < 0)), q + 1, q)
        return cls.gone(gone | by_0 | yes(cls.wrap(q) != q), a - q * b if rest else q)

    @classmethod
    def toward_0(cls, rest):
        def f(a, b):
            a, b = (cls.make(np.asarray(x)).view(np.ndarray) for x in (a, b))
            none = missing(a) | missing(b)
            return cls.make(cls.divide(*(pick(missing(x), 1, x) for x in (a, b)), none, False, rest))

        return f

    @classmethod
    def keep(cls, x):
        """What the chip stores of a result. This is where it wraps around."""
        x = np.asarray(x).view(np.ndarray)
        if is_truth(x):
            return x.view(cls)
        return each(lambda v: v if v != v or cls.wraps else np.nan if cls.wrap(v) != v else v, each(lambda v: v if v != v else cls.wrap(int(v)) if cls.wraps else int(v), x)).view(cls)

    @classmethod
    def make(cls, x, step=None):
        """Numbers from outside, such as a constant. They have to fit."""
        if isinstance(x, cls) or not isinstance(x, (np.ndarray, np.generic, float, int)):
            return x
        x = np.asarray(x).view(np.ndarray)
        if x.dtype.kind == "O":  # a list of numbers that were calculated
            x = each(lambda v: v.item() if isinstance(v, np.ndarray) else v, x)
        if is_truth(x):
            return x.view(cls)

        def one(v):
            if v != v:
                return np.nan
            if v in (np.inf, -np.inf) or v != int(v):
                raise ValueError(f"{v} isn't a whole number")
            if cls.wrap(int(v)) != v:
                raise ValueError(f"{int(v)} is no {cls.__name__} number")
            return int(v)

        return each(one, x).view(cls)

    @classmethod
    def plain(cls, x, step=None):
        return x

    @classmethod
    def stopped(cls, found, f, given, more, step=None):
        return found


class Free(Whole):
    """`applies` is worked out in these."""


def words(kind):
    """What a question says for whole numbers, where NumPy's own doesn't do."""

    def table(x):
        return kind.make(np.asarray(x))

    def where(test, a, b):
        test, a, b = (np.asarray(table(x)).view(np.ndarray) for x in (test, a, b))
        none = missing(test)
        found = pick(yes(pick(none, False, test != 0)), a.astype(object), b.astype(object))
        if not (is_truth(a) and is_truth(b)):
            found = each(lambda v: int(v) if isinstance(v, (bool, np.bool_)) else v, found)
        return table(kind.gone(none, found))

    def dot(a, b):
        a, b = table(a), table(b)
        return a * b if not a.ndim or not b.ndim else a @ b

    def order(f):
        def g(x, *a, **k):
            x = np.asarray(table(x)).view(np.ndarray)
            if missing(x).any():
                raise ValueError("the order of numbers of which one has no answer")
            return table(f(x, *a, **k))

        return g

    def refuse(what):
        def f(*a, **k):
            raise TypeError(what)

        return f

    def cumsum(x, axis=None, **k):
        return np.add.accumulate(table(x).reshape(-1) if axis is None else table(x), axis=axis or 0)

    def one(x):
        return table(x)

    def cast(strict):
        def f(x, name):
            x = np.asarray(table(x)).view(np.ndarray)
            if kind.bits is not None:
                raise TypeError('cast and must_fit need `bits = "whole"`, with a kind for each input')
            return table(np.asarray(kept(name, strict).keep(each(int, x) if is_truth(x) and not missing(x).any() else x)).view(np.ndarray))

        return f

    return {"cast": cast(False), "must_fit": cast(True), "divide_toward_0": kind.toward_0(False), "rest_toward_0": kind.toward_0(True), "where": where, "dot": dot, "cumsum": cumsum, "arange": lambda *a: table(np.arange(*map(int, a))), "outer": lambda a, b: table(a).reshape(-1, 1) * table(b).reshape(1, -1),
            "einsum": refuse("einsum of whole numbers. Use @ or sum(x * y)"), "mean": refuse("whole numbers have no mean. Write sum(x) // len(x)"),
            "argsort": order(functools.partial(np.argsort, kind="stable")), "argmax": order(np.argmax), "_float": one, "_int": one, "_size": lambda x: one(np.size(x)), "len": lambda x: one(len(x)),
            "range": lambda *a: [one(i) for i in range(*map(int, a))], "enumerate": lambda x: [(one(i), v) for i, v in enumerate(x)],
            "_shape": lambda x: tuple(map(one, np.shape(x)))}  # fmt: skip


def on(chip, code):
    """The question's functions in these numbers. `applies` comes from numbers without a limit."""
    names = search.on(chip, code, words(chip))
    names[FREE] = search.on(Free, code, words(Free))  # in the same dictionary, which the question's functions look names up in
    return names


class Question(search.Question):
    def __init__(self, text, code, kind):
        self.whole, (bits, signed) = kind, KINDS[kind]
        overflow = search.on(Free, code, words(Free)).get("overflow", "wraps")
        if overflow not in ("wraps", "no answer"):
            raise ValueError('`overflow` has to be "wraps" or "no answer"')
        self.chip = self.exact_chip = type(kind, (Whole,), {"bits": bits, "signed": signed, "wraps": overflow == "wraps"})
        self.real = self.exact = on(self.chip, code)
        self.bits, self.sizes, self.error = kind, self.exact.get("sizes", {}), 0.5
        named = {x: shape[-1] for x, shape in self.exact["inputs"].items() if shape and isinstance(shape[-1], str) and shape[-1] in KINDS}
        if named and kind != "whole":
            raise ValueError('inputs of different kinds need `bits = "whole"`')
        self.kinds = {x: kept(name, False) for x, name in named.items() if name != "whole"}
        self.inputs = {x: shape[:-1] if x in named else shape for x, shape in self.exact["inputs"].items()}
        self.tried, self.ranges, self.seen = {}, {}, set()
        for word in ("error", "chip", "zero_below", "stops_at_largest", "each"):
            if word in self.exact:
                raise ValueError(f"a question about whole numbers can't say `{word}`")
        self.own = [x for x in search.limits(text) if isinstance(x, int) and x < 2**64]

    def calculate(self, names, what, given):
        chip = Free if what == "applies" else self.exact_chip
        f = (names[FREE] if what == "applies" else names)[what]
        try:
            found = chip.make(np.asarray(f(**{k: chip.make(v.copy()) for k, v in given.items()})))
        except Undecided:
            if what != "applies":
                raise
            return np.array(np.nan, object)  # nobody can say that it applies, so the input doesn't count
        return np.asarray(found).view(np.ndarray)

    def draw(self, random, sizes=()):
        sizes, found = dict(sizes), {}
        most_of_all, below = int(random.choice(self.own)) if self.own else 0, random.random() < 0.3
        near, large = int(random.choice([3, 10, 300])), random.random() < 0.05
        for name, shape in self.inputs.items():
            dims = [s if isinstance(s, int) else sizes.setdefault(s, int(random.integers(1, self.sizes.get(s, 4) + 1 if large else min(4, self.sizes.get(s, 4)) + 1)))
                    for s in shape if s not in (bool, int)]  # fmt: skip
            if shape and shape[-1] is bool:
                found[name] = np.asarray(random.random(dims) < 0.5)
                continue
            low, high, edges = self.edges(self.kinds.get(name, self.chip))
            x, way = random.integers(max(low, -near), min(high, near) + 1, dims), random.random()
            if way < 0.35:
                x = pick(random.random(dims) < 0.7, np.asarray(edges[random.integers(len(edges), size=dims)], edges.dtype), x)
            elif way < 0.5:
                x = numbers(random, low, high, dims)
            elif way < 0.75:  # up to a limit that the question names, or to any size
                most = most_of_all if most_of_all and random.random() < 0.8 else int(2 ** random.uniform(1, np.log2(float(high))))
                x = numbers(random, max(low, -most if below else 0), min(high, most), dims)
            found[name] = np.asarray(x)
        found = self.some_equal(random, found)
        for name, kind in self.kinds.items():  # a copy of another input may not fit into this one's kind
            if found[name].dtype.kind != "b":
                found[name] = np.asarray(each(lambda v, kind=kind: kind.wrap(int(v)), found[name]), object if kind.range()[1] >= 2**63 else np.int64)
        return found

    @functools.lru_cache(None)  # noqa: B019
    def edges(self, chip):
        """(smallest, largest, numbers near which things go wrong) for this kind of number."""
        low, high = chip.range()
        edges = [low, low + 1, high, high - 1, low // 2, high // 2, 0, 1, -1, 2, -2, 3, 7, 8]
        edges += [x + d for x in (*(2**k for k in range(1, 32)), *self.own, *(-x for x in self.own)) for d in (-1, 0, 1)]
        edges += [d + x for x in ([2**k for k in range(32, 64)] if (chip.bits or 0) > 32 or self.kinds else []) for d in (-1, 0, 1)]
        if chip.bits is None:
            low, high, edges = -(2**62), 2**62, [*edges, *(sign * 2**k + d for k in range(20, 62, 3) for d in (-1, 0, 1) for sign in (1, -1))]
        edges = [x for x in edges if low <= x <= high]
        return low, high, np.array(edges, object if high >= 2**63 else np.int64)

    def look(self, given):
        """None if this input doesn't count, {} if both are equal, or what is different."""
        try:
            if "applies" in self.exact and not self.yes(self.calculate(self.exact, "applies", given)):
                return None
            right, after = (self.calculate(self.exact, x, given) for x in ("before", "after"))
        except TooLarge:
            return None
        if right.shape != after.shape:
            raise ValueError(f"`before` gives a table of {right.shape} and `after` one of {after.shape}")
        known = ~missing(right)
        if not known.any():
            return None  # no answer that `after` could get wrong
        return {"right": right, "after": after} if np.any(known & (right != after)) else {}

    @staticmethod
    def yes(x):
        return not missing(x).any() and bool(np.all(x != 0))

    def simpler(self, given, until):
        for name, x in given.items():
            for at in np.ndindex(x.shape) if x.dtype.kind != "b" and x.size < 50 else ():
                for plain in (0, 1, 2, -1):
                    trial = {k: v.copy() for k, v in given.items()}
                    trial[name][at] = max(plain, self.kinds.get(name, self.chip).range()[0])
                    if time.time() < until and self.look(trial):
                        given = trial
                        break
        return given

    def search(self, seconds=30, tries=20000):
        random, tried, left_out, start, best, fit = np.random.default_rng(0), 0, 0, time.time(), None, []
        kind = f"{self.whole} numbers, which {'wrap around' if self.chip.wraps else 'have no answer if they get too large'}" if self.chip.bits else "whole numbers that never get too large"
        kind += f", with casts that wrap around and inputs of these kinds: {', '.join(f'{x} {k.__name__}' for x, k in self.kinds.items())}" if self.kinds else ""
        about = {"rules": [kind, "where the old version has no answer, such as x // 0, the new one may give anything"], "error allowed": 0}
        for _ in range(tries):
            if time.time() > start + seconds:
                break
            given = self.draw(random)
            if fit and left_out > tried and random.random() < 0.7:  # few inputs fit `applies`, so change a part of one that does
                old, part = fit[random.integers(len(fit))], random.random()
                given = {k: given[k] if given[k].shape == v.shape and random.random() < part else v for k, v in old.items()}
            if not self.new(given):
                continue
            found = self.look(given)
            tried, left_out = tried + (found is not None), left_out + (found is None)
            if found is not None:
                self.note(given)
                fit = [*fit[-49:], given]
            if found:
                best = given
                break
        if best is None:
            about |= ({"largest sizes tried": self.tried} if self.tried else {}) | ({"left out": left_out} if left_out else {})
            about |= {"numbers tried": self.ranges} if self.ranges else {}
            return {"verdict": "nothing found", "inputs": tried} | about if tried else {"verdict": "error", "problem": "no input we tried fits `applies` and has an answer"}
        given = self.simpler(best, time.time() + 5)
        found = self.look(given)
        plain = lambda x: [v if v == v else "no answer" for v in x.ravel().tolist()] if x.ndim else (x.item() if x.item() == x.item() else "no answer")  # noqa: E731
        right, after, inputs = plain(found["right"]), plain(found["after"]), {k: v.tolist() for k, v in given.items()}
        sizes = {name: n for k, v in given.items() for name, n in zip(self.inputs[k], v.shape) if isinstance(name, str)}
        return {"verdict": "broken", "with": "whole numbers", "input": inputs, "right": right, "after": after,
                "example": {"sizes": sizes, "inputs": inputs, "right": right, "before": right, "after": after}} | about  # fmt: skip
