"""The right answer with about 60 digits, where 64 bits may not be enough. Part of tools/search.py.

It works out the same Python with the numbers of Python's `decimal`. Every calculation is done four times, with a different number of
digits and rounded differently. Where the four differ, the right answer isn't known, and the search doesn't count it. That
happens at a step such as `1 / 3 * 3 >= 1`. Numbers can get far larger and smaller here than in 64 bits, so exp(1000) is a number."""

import decimal
import functools
from decimal import Decimal as D

import numpy as np
import search

INF, NAN = D("Infinity"), D("NaN")
WAYS = [(60, "ROUND_HALF_EVEN", 0), (56, "ROUND_UP", 1), (53, "ROUND_DOWN", -1), (47, "ROUND_HALF_EVEN", 1)]  # digits, rounding, and how constants are moved
MOST = 2_000_000  # steps with single numbers. More would take too long
WHOLE = {"add", "subtract", "multiply", "negative", "absolute", "square", "maximum", "minimum", "floor_divide", "remainder",
         "less", "less_equal", "greater", "greater_equal", "equal", "not_equal", "clip", "sign"}  # fmt: skip
ASKS = {"less": "__lt__", "less_equal": "__le__", "greater": "__gt__", "greater_equal": "__ge__", "equal": "__eq__", "not_equal": "__ne__"}


class TooLong(Exception):
    pass


def more_digits(n):
    return decimal.localcontext(prec=decimal.getcontext().prec + n)


def exp(x):
    if x.is_finite() and abs(x) > 2 * 10**18:  # beyond what decimal can hold: the largest or smallest number, or as if it were infinite
        rounding = decimal.getcontext().rounding
        if x > 0:
            return D((0, (9,), decimal.MAX_EMAX)) if rounding == "ROUND_DOWN" else INF
        return D((0, (1,), decimal.MIN_EMIN)) if rounding == "ROUND_UP" else D(0)
    return x.exp()


def power(x, y):
    if y == 0 or x == 1:
        return D(1)
    if x.is_nan() or y.is_nan():
        return NAN
    odd = y.is_finite() and y % 2 in (1, -1) if y.is_finite() and abs(y) < 10**40 else False
    if x == 0 or x.is_infinite():
        large = x.is_infinite() == (y > 0)
        found = INF if large else D(0)
        return found.copy_sign(x) if odd else found
    if y.is_infinite():
        return D(1) if abs(x) == 1 else INF if (abs(x) > 1) == (y > 0) else D(0)
    return x**y  # below 0 with a power that isn't whole, that's NaN


@functools.cache
def pi(digits):
    with decimal.localcontext(prec=digits + 10, rounding="ROUND_HALF_EVEN"):
        a, b, t, p = D(1), 1 / D(2).sqrt(), D("0.25"), D(1)
        for _ in range(12):
            a, b, t, p = (a + b) / 2, (a * b).sqrt(), t - p * ((a - b) / 2) ** 2, 2 * p
        return (a + b) ** 2 / (4 * t)


def wave(x, first):
    """sin for first = 1, cos for first = 0"""
    if not x.is_finite():
        return NAN
    if x == 0:
        return D(1) if first == 0 else x
    with more_digits(20 + max(0, x.adjusted())):
        rest = x.remainder_near(2 * pi(decimal.getcontext().prec))
        part = total = rest if first else D(1)
        k = first
        while part and part.adjusted() > total.adjusted() - decimal.getcontext().prec - 5 if total else part:
            part = -part * rest * rest / ((k + 1) * (k + 2))
            total, k = total + part, k + 2
    return +total


def tanh(x):
    if x.is_nan() or x == 0:
        return x
    if abs(x) > 200:
        return D(1).copy_sign(x)
    if abs(x) < D("1e-30"):
        return x - x**3 / 3
    with more_digits(40):
        e = (2 * x).exp()
        found = (e - 1) / (e + 1)
    return +found


def log2(x):
    return x.ln() / D(2).ln()


def whole_part(x, rounding):
    return x if not x.is_finite() else x.to_integral_value(rounding=rounding)


def sign(x):
    return x if x.is_nan() or x == 0 else D(1).copy_sign(x)


def larger(a, b):
    return a if a.is_nan() else b if b.is_nan() else b if a < b else a


def smaller(a, b):
    return a if a.is_nan() else b if b.is_nan() else b if b < a else a


def floor_divide(a, b):
    if not (a.is_finite() and b.is_finite()):
        raise TooLong("// and % with infinity or NaN")
    return whole_part(a / b, "ROUND_FLOOR")


ONE = {"exp": exp, "exp2": lambda x: power(D(2), x) if abs(x) < 10**18 or not x.is_finite() else exp(x), "log": lambda x: x.ln(), "log2": log2,
       "sqrt": lambda x: x.sqrt(), "square": lambda x: x * x, "tanh": tanh, "sin": lambda x: wave(x, 1), "cos": lambda x: wave(x, 0),
       "floor": lambda x: whole_part(x, "ROUND_FLOOR"), "ceil": lambda x: whole_part(x, "ROUND_CEILING"), "sign": sign,
       "negative": lambda x: x.copy_negate(), "absolute": lambda x: x.copy_abs(), "positive": lambda x: x}  # fmt: skip
TWO = {"add": lambda a, b: a + b, "subtract": lambda a, b: a - b, "multiply": lambda a, b: a * b, "divide": lambda a, b: a / b, "power": power,
       "maximum": larger, "minimum": smaller, "floor_divide": floor_divide,
       "remainder": lambda a, b: a - floor_divide(a, b) * b}  # fmt: skip
TESTS = {"isnan": lambda x: x.is_nan(), "isinf": lambda x: x.is_infinite(), "isfinite": lambda x: x.is_finite()}


def each(f, *tables, kind=object):
    tables = np.broadcast_arrays(*tables)
    found = np.empty(tables[0].shape, kind)
    found.reshape(-1)[:] = [f(*x) for x in zip(*(t.ravel().tolist() for t in tables))]
    return found


def short(x):
    """Is this constant surely what was meant? 0.5 and 1e17 are, and 0.1 and 1 / 3 are rounded already."""
    return not np.isfinite(x) or x == int(x) or abs(x) < 1e15 and (x * 2**24) == int(x * 2**24)


class Digits(search.Chip):
    """A table of numbers with many digits. Whole numbers and true or false stay what they are."""

    moved, steps = 0, 0

    @classmethod
    def count(cls, n):
        Digits.steps += n
        if Digits.steps > MOST:
            raise TooLong("too many steps")

    @classmethod
    def convert(cls, x, constant=True):
        x = np.asarray(x).view(np.ndarray)
        if x.dtype.kind == "O":
            x = each(lambda v: v.item() if isinstance(v, np.ndarray) else v, x)  # a list of single numbers
            return each(lambda v: v if isinstance(v, D) else D(v) if isinstance(v, int) else cls.number(float(v or 0)), x)
        cls.count(x.size)
        if x.dtype.kind in "bui":
            return each(lambda v: D(int(v)), x)
        return each(cls.number if constant else D, x)

    @classmethod
    def number(cls, v):
        return D(v) if not cls.moved or short(v) else D(v) * (1 + cls.moved * D(2) ** -53)

    def __array_ufunc__(self, ufunc, method, *given, out=None, **more):
        name = {"true_divide": "divide", "fabs": "absolute"}.get(ufunc.__name__, ufunc.__name__)
        more = {k: v for k, v in more.items() if k not in ("dtype", "casting", "initial") and not (k == "where" and v is True)}
        given = [np.asarray(x).view(np.ndarray) for x in given]
        kinds = {x.dtype.kind for x in given}
        if name.startswith("logical"):
            found = getattr(ufunc, method)(*(x if x.dtype.kind == "b" else x != 0 for x in given), **more)
        elif kinds <= {"b"} or kinds <= set("bui") and name in WHOLE | {"bitwise_and", "bitwise_or", "bitwise_xor", "invert"}:
            found = getattr(ufunc, method)(*given, **more)
        else:
            found = self.step(name, method, [self.convert(x) for x in given], **more)
        if out:
            out[0].view(np.ndarray)[...] = found
            return out[0]
        return self.make(found)

    @classmethod
    def step(cls, name, method, given, axis=0, keepdims=False, **more):
        if more:
            raise TooLong(f"{name} with {', '.join(more)}")
        if name == "matmul":
            cls.count(given[0].size * (given[1].shape[-1] if given[1].ndim > 1 else 1))
            return np.matmul(*given)
        if method == "__call__":
            cls.count(max(x.size for x in given))
            if name == "clip":
                return each(lambda x, low, high: smaller(larger(x, low), high), *given)
            if name in ASKS:
                return each(lambda a, b: bool(getattr(a, ASKS[name])(b)), *given, kind=bool)
            if name in TESTS:
                return each(TESTS[name], *given, kind=bool)
            return each((ONE if len(given) == 1 else TWO)[name], *given)
        x, f = given[0], TWO[name]
        cls.count(x.size)
        if method == "accumulate":
            return np.apply_along_axis(lambda row: cls.along(f, row), axis, x) if x.size else x
        if method != "reduce":
            raise TooLong(f"{name}.{method}")
        axes = tuple(range(x.ndim)) if axis is None else axis if isinstance(axis, tuple) else (axis,)
        for d in sorted((d % x.ndim for d in axes), reverse=True):
            x = np.moveaxis(x, d, 0)
            start = {"add": D(0), "multiply": D(1)}.get(name)
            if not len(x) and start is None:
                raise ValueError(f"{name} of no numbers")
            whole = functools.reduce(lambda a, b: each(f, a, b), list(x[i : i + 1] for i in range(len(x)))) if len(x) else np.full((1, *x.shape[1:]), start, object)
            x = np.moveaxis(whole, 0, d)
        return x if keepdims else x.reshape([n for d, n in enumerate(x.shape) if d not in {a % x.ndim for a in axes}])

    @staticmethod
    def along(f, row):
        found = np.empty(len(row), object)
        for i, x in enumerate(row):
            found[i] = f(found[i - 1], x) if i else x
        return found

    @classmethod
    def make(cls, x, step=None):
        if not isinstance(x, (np.ndarray, np.generic, float, D)):
            return x
        x = np.asarray(x).view(np.ndarray)
        return (x if x.dtype.kind in "bui" else cls.convert(x)).view(cls)

    @classmethod
    def plain(cls, x, step=None):
        return x

    @classmethod
    def in_64_bits(cls, x):
        return x

    @classmethod
    def stopped(cls, found, f, given, more, step=None):
        return found

    def places(self):
        """Whole numbers in the same order, with NaN as the largest, as NumPy sorts."""
        x = np.asarray(self).view(np.ndarray)
        if x.dtype.kind != "O":
            return x
        order = {v: i for i, v in enumerate(sorted({v for v in x.ravel() if not v.is_nan()}))}
        return each(lambda v: len(order) if v.is_nan() else order[v], x, kind=int)

    def argsort(self, *a, **k):
        return np.argsort(self.places(), *a, **{"kind": "stable"} | k)

    def argmax(self, *a, **k):
        return np.argmax(self.places(), *a, **k)

    def mean(self, axis=None, keepdims=False, **k):
        total = np.sum(self, axis=axis, keepdims=keepdims)
        return total / (self.size // max(1, np.size(total)))

    def cumsum(self, axis=None, **k):
        return np.add.accumulate(self.reshape(-1) if axis is None else self, axis=axis or 0)


def table(x):
    return x if isinstance(x, Digits) else Digits.make(np.asarray(x))


def sum_of_products(a, b, *more, **named):
    return np.sum(table(a) * b, *more, **named)


def einsum(how, *tables, **named):
    tables = [Digits.convert(t) for t in tables]
    Digits.count(int(np.prod([max(t.shape, default=1) for t in tables])) * 4)
    return np.einsum(how, *tables, **named)


def dot(a, b):
    a, b = table(a), table(b)
    return a * b if not a.ndim or not b.ndim else np.matmul(a, b) if b.ndim <= 2 else np.dot(np.asarray(a), np.asarray(b))


WORDS = {"argsort": lambda x, *a, **k: table(x).argsort(*a, **k), "argmax": lambda x, *a, **k: table(x).argmax(*a, **k),
         "mean": lambda x, *a, **k: table(x).mean(*a, **k), "cumsum": lambda x, *a, **k: table(x).cumsum(*a, **k),
         "outer": lambda a, b: table(a).reshape(-1, 1) * table(b).reshape(1, -1), "sum_of_products": sum_of_products, "einsum": einsum, "dot": dot}  # fmt: skip


class Answer:
    """`before` or `after` with many digits."""

    def __init__(self, code):
        self.names = search.on(Digits, code, WORDS)

    def work_out(self, what, given, most):
        """(the numbers in 64 bits, how far the four ways are apart, is one a number beyond `most`). Where even the kind of
        number isn't known, they are infinitely far apart. None if it takes too long, or can't be done."""
        found, Digits.steps = [], 0
        try:
            for digits, rounding, Digits.moved in WAYS:
                with decimal.localcontext(prec=digits, rounding=rounding, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN) as here:
                    here.clear_traps()
                    inputs = {k: (Digits.convert(v, False) if v.dtype.kind == "f" else v.copy()).view(Digits) for k, v in given.items()}
                    found.append(Digits.convert(self.names[what](**inputs)))
            with decimal.localcontext(prec=60, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN) as here:
                here.clear_traps()
                first = found[0]
                apart = np.zeros(first.shape)
                for other in found[1:]:
                    if other.shape != first.shape:
                        return None
                    apart = np.maximum(apart, each(self.apart, first, other, kind=float))
                large = bool(np.any(each(lambda x: x.is_finite() and abs(x) > D(most), first, kind=bool)))
                return each(float, first, kind=float), apart, large
        except (TooLong, TypeError, KeyError, AttributeError, decimal.DecimalException, MemoryError):
            return None

    @staticmethod
    def apart(a, b):
        if a.is_finite() and b.is_finite():
            return float(abs(a - b))
        return 0.0 if a == b or a.is_nan() and b.is_nan() else float("inf")
