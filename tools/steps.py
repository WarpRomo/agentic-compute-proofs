"""The short list: what a question may do if it is to become a claim in Lean. Everything else is "not supported".

The translation (tools/translate.py) turns Python into Lean. Reviewers kept finding Python that means something else than it looks like:
NumPy's whole numbers wrap around, ~True is -2, += changes an input. So this program goes through the question first, on its own, and follows
what kind of value everything is. A step is only allowed for the kinds that are listed here, and tests/test_steps.py tries every one of them.

    REAL    a decimal number, or a table of them
    BOOL    true or false, from a comparison or an input. It can be chosen with, and multiplied with a REAL
    WHOLE   a number of the question's own kind, such as int32, in questions about whole numbers
    PLACE   a size or the place in a loop. It can only find places, count loops and be compared, or become a REAL with * 1.0
    WRITTEN a whole number that is written in the question
    EITHER  may be Python's own whole number or one of the others, such as s in `s = 0` before a loop adds to it
"""

import ast
import math
from fractions import Fraction

REAL, BOOL, WHOLE, PLACE, WRITTEN, EITHER = "real", "true or false", "whole", "place", "written", "either"
SETTINGS = {"bits", "inputs", "sizes", "error", "chip", "zero_below", "stops_at_largest", "overflow", "each"}
COMPARES = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)
LOOPS = 6  # passes over a loop until the kinds stay the same


class NotSupported(ValueError):
    pass


class Value:
    """What is known about a value. `rank`: in how many directions it is a table. 0: one number.
    `settled`: if it's 0, is it clear if it's 0 or -0? `empty`: may it be a table without numbers? `number`: a number that is written."""

    def __init__(self, kind, rank=0, settled=False, empty=False, number=None):
        self.kind, self.rank, self.settled, self.empty, self.number = kind, rank, settled, empty, number

    def same(self, other):
        return isinstance(other, Value) and vars(self) == vars(other)


def no(what, x, instead=""):
    raise NotSupported(f"line {getattr(x, 'lineno', '?')}: `{ast.unparse(x)[:120]}` isn't supported: {what}." + (f" {instead}" if instead else ""))


class Steps:
    def __init__(self, tree, inputs, whole, limited):
        """`whole`: is it about whole numbers? `limited`: do they have a largest one?"""
        self.inputs, self.whole, self.limited, self.functions, self.constants, self.deep, self.exact, self.fresh = inputs, whole, limited, {}, {}, 0, False, set()
        for x in tree.body:
            if isinstance(x, ast.FunctionDef):
                self.functions[x.name] = x
            elif isinstance(x, ast.Assign) and len(x.targets) == 1 and isinstance(x.targets[0], ast.Name) and x.targets[0].id not in SETTINGS:
                name = x.targets[0].id
                if name in ("before", "after", "applies") and isinstance(x.value, ast.Name):
                    self.functions[name] = self.functions.get(x.value.id)
                else:
                    self.constants[name] = self.value(x.value, self.constants)
                    if self.constants[name].number is None:
                        no("a constant has to be one number", x)

    def check(self, name):
        code = self.functions.get(name)
        if code is None:
            raise NotSupported(f"`{name}` has to be a function")
        given = {}
        for x, shape in self.inputs.items():
            truth = bool(shape) and shape[-1] is bool
            given[x] = Value(BOOL if truth else WHOLE if self.whole else REAL, len(shape) - truth, settled=True)
        self.exact = name == "applies" and not self.whole  # a condition that is only true because of rounding isn't what the claim says
        self.fresh = self.made_here(code)
        found = self.run(code.body, {a.arg: given[a.arg] for a in code.args.args if a.arg in given})
        if not isinstance(found, Value) or found.kind == PLACE or name == "applies" and (found.kind != BOOL or found.rank):
            raise NotSupported(f"`{name}` has to give {'one true or false' if name == 'applies' else 'a number or a table'}, and no size or place")
        return found

    def made_here(self, code):
        """Tables that surely belong to this function alone: made once with zeros or ones, outside every if and loop. Only these may change in place."""
        stored = [x.id for x in ast.walk(code) if isinstance(x, ast.Name) and isinstance(x.ctx, ast.Store)] + [a.arg for a in code.args.args]
        made = [x.targets[0].id for x in code.body if isinstance(x, ast.Assign) and len(x.targets) == 1 and isinstance(x.targets[0], ast.Name)
                and isinstance(x.value, ast.Call) and isinstance(x.value.func, ast.Name) and x.value.func.id in ("zeros", "ones")]  # fmt: skip
        return {x for x in made if stored.count(x) == 1}

    # ---- statements

    def run(self, code, names):
        for i, x in enumerate(code):
            if isinstance(x, ast.Return) and x.value is not None and i == len(code) - 1:
                return self.value(x.value, names)
            if isinstance(x, ast.Assign):
                found = self.value(x.value, names)
                for target in x.targets:
                    self.assign(target, found, names, x)
            elif isinstance(x, ast.If):
                self.truth(x.test, names)
                one, other = dict(names), dict(names)
                self.run(x.body, one)
                self.run(x.orelse, other)
                self.no_return(x)
                for name in {*one, *other}:
                    both = self.either(one.get(name), other.get(name))
                    if both is None:
                        names.pop(name, None)
                    else:
                        names[name] = both
            elif isinstance(x, ast.For):
                self.loop(x, names)
            elif isinstance(x, ast.AugAssign):
                no("it can change a table or an input for everybody who has it", x, "Write x = x + ...")
            elif not (isinstance(x, ast.Pass) or isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant)):
                no("this statement isn't on the list", x)
        return None

    def no_return(self, x):
        for y in ast.walk(x):
            if isinstance(y, (ast.Return, ast.Break, ast.Continue, ast.While)):
                no("a return inside an if or a loop, break, continue and while aren't on the list", y)

    def assign(self, target, found, names, x):
        if isinstance(target, ast.Name):
            names[target.id] = found
        elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(found, tuple) and len(found) == len(target.elts):
            for t, v in zip(target.elts, found):
                self.assign(t, v, names, x)
        elif isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and isinstance(names.get(target.value.id), Value):
            if target.value.id not in self.fresh:
                no("only a table that this function makes once with zeros(...) or ones(...), outside every if and loop, can change", x)
            table, place = names[target.value.id], self.one(target.slice, names)
            if table.kind not in (REAL, WHOLE) or place.kind != PLACE or place.rank or not isinstance(found, Value) or found.rank >= table.rank:
                no("only one row of a table of numbers can change, at the place of a loop", x)
            if found.kind != table.kind and not (found.kind == WRITTEN and found.number is not None):
                no(f"the table has {table.kind} numbers, and this is {found.kind}", x)
            names[target.value.id] = Value(table.kind, table.rank, table.settled and found.settled, table.empty)
        else:
            no("this assignment isn't on the list", x)

    def either(self, a, b):
        """What is known if it's one of the two. None: then nobody may use it."""
        if isinstance(a, tuple) or isinstance(b, tuple) or a is None or b is None or a.rank != b.rank:
            return None
        if a.same(b):
            return a
        kind = a.kind
        if a.kind != b.kind:
            if {a.kind, b.kind} - {REAL, WHOLE, WRITTEN, EITHER}:
                return None
            kind = EITHER
        if kind == WRITTEN:
            kind = EITHER
        return Value(kind, a.rank, a.settled and b.settled and kind != EITHER, a.empty or b.empty)

    def loop(self, x, names):
        if x.orelse:
            no("else after a loop isn't on the list", x)
        self.no_return(x)
        gives, runs = self.steps(x.iter, names)
        start = dict(names)
        for _ in range(LOOPS):
            inside = dict(start)
            self.assign(x.target, gives, inside, x)
            self.run(x.body, inside)
            new = {n: self.either(v, inside.get(n)) for n, v in start.items()}
            new = {n: v for n, v in new.items() if v is not None}
            if new.keys() == start.keys() and all(v.same(new[n]) if isinstance(v, Value) else v is new[n] or True for n, v in start.items()):
                break
            tuples = {n: v for n, v in start.items() if isinstance(v, tuple) and inside.get(n) is v}
            start = new | tuples
        else:
            no("the kinds of its values don't settle", x)
        for name in list(names):
            if name not in start:
                del names[name]
            elif isinstance(names[name], Value):
                names[name] = inside[name] if runs else start[name]  # if it surely runs, what counts is how it ends

    def steps(self, x, names):
        """(what a loop gives in each step, does it surely run at least once?)"""
        if isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and not x.keywords:
            name = x.func.id
            if name == "range" and len(x.args) == 1:
                n = self.one(x.args[0], names)
                if n.rank or n.kind not in (PLACE, WRITTEN) or n.kind == WRITTEN and not (isinstance(n.number, int) and n.number > 0):
                    no("range needs a size, or a number above 0", x)
                return Value(PLACE, settled=True), not n.empty
            if name in ("zip", "enumerate", "reversed"):
                parts = [self.steps(a, names) for a in x.args]
                if name != "zip" and len(parts) != 1:
                    no("this loop isn't on the list", x)
                runs = all(r for _, r in parts)
                return (tuple(g for g, _ in parts) if name == "zip" else (Value(PLACE, settled=True), parts[0][0]) if name == "enumerate" else parts[0][0]), runs
        a = self.one(x, names)
        if not a.rank or a.kind not in (REAL, WHOLE, BOOL):
            no("a loop goes over range(), or over the rows of a table", x)
        return Value(a.kind, a.rank - 1, a.settled), not a.empty

    # ---- values

    def one(self, x, names):
        found = self.value(x, names)
        return found if isinstance(found, Value) else no("one number or table is needed here", x)

    def truth(self, x, names):
        found = self.one(x, names)
        if found.kind != BOOL or found.rank:
            no("this needs one true or false", x, "Write a comparison, such as x != 0, or use any() or all().")

    def number(self, x, names, kinds=None):
        found = self.one(x, names)
        if found.kind not in (kinds or (REAL, WHOLE)):
            no(f"this step isn't on the list for {found.kind}", x, "Write 1.0 and not 1, or multiply by 1.0 first." if not self.whole else "")
        return found

    def value(self, x, names):
        if isinstance(x, ast.Constant):
            if type(x.value) is bool:
                return Value(BOOL, settled=True, number=x.value)
            if type(x.value) is int:
                self.keeps(x.value, x)
                return Value(WRITTEN, settled=True, number=x.value)
            if type(x.value) is float and not self.whole:
                return Value(REAL, settled=True, number=x.value)
            no("only numbers can be written in a question" + (", and only whole ones here" if self.whole else ""), x)
        if isinstance(x, ast.Name):
            if x.id in names:
                return names[x.id]
            if x.id in self.constants:
                return self.constants[x.id]
            if x.id in ("inf", "nan") and not self.whole:
                return Value(REAL, settled=True, number=float(x.id))
            no("it has no value here, or one that depends on an if or a loop", x)
        if isinstance(x, (ast.Tuple, ast.List)):
            return tuple(self.value(y, names) for y in x.elts)
        how = getattr(self, f"_{type(x).__name__}", None)
        found = how(x, names) if how else no("this isn't on the list", x)
        if isinstance(found, Value) and type(found.number) is int:
            self.keeps(found.number, x)  # worked out, like 2**53 + 1
        if self.exact and isinstance(found, Value) and found.kind == REAL and found.number is None and rounds(x):
            no("`applies` can't calculate anything that rounds", x, "Compare inputs, or their abs, max and min, with numbers.")
        return found

    def keeps(self, number, x):
        """Calculating with decimal numbers, NumPy rounds large whole numbers first. The claim doesn't."""
        if not self.whole and (abs(number) >= 2**1000 or int(float(number)) != number):
            no("NumPy rounds this number", x)

    def _UnaryOp(self, x, names):
        a = self.one(x.operand, names)
        if isinstance(x.op, ast.USub) and a.kind in (REAL, WHOLE, WRITTEN):
            return Value(a.kind, a.rank, a.settled, a.empty, None if a.number is None else -a.number)
        if isinstance(x.op, ast.Not) and a.kind == BOOL and not a.rank:
            return Value(BOOL)
        if isinstance(x.op, ast.Invert) and (a.kind == BOOL and a.rank or a.kind == WHOLE):
            return Value(a.kind, a.rank, a.settled, a.empty)
        no(f"this step isn't on the list for {a.kind}", x, "Write `not` for one true or false." if isinstance(x.op, ast.Invert) else "")

    def _BinOp(self, x, names):
        a, b, op = self.one(x.left, names), self.one(x.right, names), type(x.op)
        rank, empty, kinds = max(a.rank, b.rank), a.empty or b.empty, {a.kind, b.kind}
        if op is ast.MatMult:
            return self.product(x, a, b)
        if a.number is not None and b.number is not None and BOOL not in kinds:
            try:
                number = eval(compile(ast.fix_missing_locations(ast.Expression(ast.BinOp(ast.Constant(a.number), x.op, ast.Constant(b.number)))), "", "eval"))  # noqa: S307
            except (ArithmeticError, TypeError, ValueError):
                no("this number can't be worked out", x)
            if type(number) not in (int, float) or self.whole and type(number) is not int:
                no("this gives another kind of number", x)
            if self.exact and type(number) is float and not exactly(a.number, x.op, b.number, number):
                no("`applies` can't calculate anything that rounds, and this number is rounded", x, "Write the finished number.")
            return Value(WRITTEN if type(number) is int else REAL, settled=True, number=number)
        if op in (ast.BitAnd, ast.BitOr, ast.BitXor) and kinds == {BOOL}:
            return Value(BOOL, rank, empty=empty)
        if self.whole:
            usual = WHOLE in kinds and kinds <= {WHOLE, WRITTEN, EITHER} | (set() if self.limited else {PLACE})
            free = not self.limited and kinds <= {WHOLE, WRITTEN, EITHER, PLACE}  # without a limit, all whole numbers are the same
            if op in (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift) and (usual or free):
                return Value(WHOLE, rank, True, empty)
            if op is ast.Pow and a.kind == WHOLE and b.number in (2, 3, 4):
                return Value(WHOLE, rank, True, empty)
            no(f"this step isn't on the list for {a.kind} and {b.kind}", x)
        if op in (ast.Add, ast.Sub, ast.Mult) and REAL in kinds and kinds <= {REAL, WRITTEN, PLACE, EITHER}:
            return Value(REAL, rank, a.settled and b.settled, empty)
        if op is ast.Mult and kinds == {REAL, BOOL}:
            return Value(REAL, rank, a.settled and b.settled or a.kind == REAL and a.settled or b.kind == REAL and b.settled, empty)
        if op is ast.Div and REAL in kinds and kinds <= {REAL, WRITTEN, PLACE}:
            if not b.settled:
                no("what is below the / may be 0 or -0, and NumPy and chips disagree which", x, "abs(), or maximum() with a number above 0, settles it.")
            return Value(REAL, rank, a.settled, empty)
        if op is ast.Pow and a.kind == REAL and b.number in (2, 3, 4) and a.number is None:
            return Value(REAL, rank, a.settled, empty)
        if op is ast.Pow and a.number is not None and 0 < a.number < float("inf") and b.kind == REAL:
            return Value(REAL, rank, True, empty)
        if op is ast.Pow and a.kind == PLACE and not a.rank and not a.empty and b.kind == REAL and b.number is not None:
            return Value(REAL, 0, True)
        no(f"this step isn't on the list for {a.kind} and {b.kind}", x, "Multiply by 1.0 first, or write sqrt(x), 1 / x or exp(y * log(x)) for a power.")

    def _Compare(self, x, names):
        parts = [self.one(y, names) for y in (x.left, *x.comparators)]
        limit = (REAL, WHOLE, WRITTEN, EITHER, *(() if self.whole and self.limited else (PLACE,)))
        if any(p.kind not in limit for p in parts) or not all(isinstance(op, COMPARES) for op in x.ops):
            no("only numbers can be compared" + (", and sizes don't wrap around like them" if self.whole else ""), x)
        if len(x.ops) > 1 and any(p.rank for p in parts):
            no("a < b < c is only for single numbers", x, "Write (a < b) & (b < c).")
        return Value(BOOL, max(p.rank for p in parts), empty=any(p.empty for p in parts))

    def _BoolOp(self, x, names):
        for y in x.values:
            self.truth(y, names)
        return Value(BOOL)

    def _IfExp(self, x, names):
        self.truth(x.test, names)
        found = self.either(self.one(x.body, names), self.one(x.orelse, names))
        return found or no("the two sides are of different kinds or sizes", x)

    def _Attribute(self, x, names):
        a = self.one(x.value, names)
        if x.attr == "T":
            return a
        if x.attr == "shape" and a.rank:
            return tuple(Value(PLACE, settled=True, empty=a.empty) for _ in range(a.rank))
        no("only .T and .shape are on the list", x)

    def _Subscript(self, x, names):
        a = self.value(x.value, names)
        places = x.slice.elts if isinstance(x.slice, ast.Tuple) else [x.slice]
        if isinstance(a, tuple):
            i = self.one(x.slice, names)
            if type(i.number) is not int or not -len(a) <= i.number < len(a):
                no("this place isn't clear", x)
            return a[i.number]
        rank, used, empty = a.rank, 0, a.empty
        if a.kind not in (REAL, WHOLE, BOOL):
            no(f"this step isn't on the list for {a.kind}", x)
        for p in places:
            if isinstance(p, ast.Constant) and p.value is None:
                rank += 1
                continue
            used += 1
            if isinstance(p, ast.Slice):
                number = [None if y is None else self.one(y, names).number for y in (p.lower, p.upper, p.step)]
                written = [y is not None for y in (p.lower, p.upper, p.step)]
                if written == [False] * 3 or written == [False, False, True] and number[2] == -1:
                    continue
                if (written == [True, False, False] and number[0] == 1 or written == [False, True, False] and number[1] == -1) and not a.empty:
                    empty = True
                    continue
                no("only [:], [::-1], [1:] and [:-1] are on the list, and a table can be cut once", x)
            i = self.one(p, names)
            if i.rank or i.kind != PLACE and type(i.number) is not int or a.empty and i.kind != PLACE:
                no("a place is a loop's, or a written number", x)
            rank -= 1
        if used > a.rank:
            no("the table has fewer directions", x)
        return Value(a.kind, rank, a.settled, empty and bool(rank))

    def product(self, x, a, b):
        if a.kind != b.kind or a.kind not in (REAL, WHOLE) or not 1 <= a.rank <= 2 or not 1 <= b.rank <= 2:
            no("this needs two tables of numbers", x)
        return Value(a.kind, a.rank + b.rank - 2, True, a.empty or b.empty)

    def _Call(self, x, names):
        f = x.func
        if isinstance(f, ast.Name):
            name, args = f.id, list(x.args)
            if name in names:
                no("a value can't be called", x)
            if name in self.functions:
                code = self.functions[name]
                if x.keywords or code.args.defaults or code.args.kwonlyargs or code.args.vararg or code.args.kwarg or len(code.args.args) != len(args):
                    no("only plain arguments are on the list", x)
                self.deep += 1
                if self.deep > 20:
                    no("it calls itself", x)
                inside = {a.arg: self.value(y, names) for a, y in zip(code.args.args, args)}
                outside, self.fresh = self.fresh, self.made_here(code)
                found = self.run(code.body, inside)
                self.fresh = outside
                self.deep -= 1
                return found if found is not None else no("it gives nothing", x)
        elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "np" and "np" not in names:
            name, args = f.attr, list(x.args)
        elif isinstance(f, ast.Attribute):
            name, args = f.attr, [f.value, *x.args]
            if name not in OVER | {"reshape", "copy"}:
                no("only sum, mean, max, min, prod, any, all, cumsum, reshape and copy can be written this way", x)
        else:
            no("this can't be called", x)
        more = {k.arg: k.value for k in x.keywords}
        if name in OVER:
            return self.over(x, name, args, more, names)
        if more and not (name == "concatenate" and more.keys() == {"axis"}):
            no("these named arguments aren't on the list", x)
        if name not in CALLS or len(args) not in CALLS[name][0] or any(isinstance(a, ast.Starred) for a in args):
            no("this function isn't on the list, or not with so many arguments", x)
        return CALLS[name][1](self, x, args, more, names)

    def over(self, x, name, args, more, names):
        if len(args) == 2 and "axis" not in more:
            more = more | {"axis": args.pop()}
        if len(args) != 1 or set(more) - {"axis", "keepdims"} or "keepdims" in more and (name == "cumsum" or not isinstance(more["keepdims"], ast.Constant) or type(more["keepdims"].value) is not bool):
            no("these arguments aren't on the list", x)
        a = self.one(args[0], names)
        if not a.rank or a.kind not in ((BOOL,) if name in ("any", "all") else (REAL, WHOLE)) or name == "mean" and self.whole:
            no(f"this step isn't on the list for {a.kind if a.rank else 'a single number'}", x, "Write where(test, 1.0, 0.0) to count." if a.kind == BOOL else "")
        axes = range(a.rank)
        if "axis" in more and not (isinstance(more["axis"], ast.Constant) and more["axis"].value is None):
            axis = self.value(more["axis"], names)
            axes = [t.number for t in (axis if isinstance(axis, tuple) else (axis,))]
            if not axes or any(type(t) is not int or not -a.rank <= t < a.rank for t in axes):
                no("this direction isn't clear", x)
            axes = {t % a.rank for t in axes}
        elif name == "cumsum" and a.rank != 1:
            no("a cumsum of a table needs axis=", x)
        if name == "cumsum":
            return Value(a.kind, a.rank, self.whole, a.empty) if len(axes) == 1 else no("one direction is needed", x)
        rank = a.rank if "keepdims" in more and more["keepdims"].value else a.rank - len(axes)
        kind = BOOL if name in ("any", "all") else a.kind
        return Value(kind, rank, name in ("sum", "mean") or name == "prod" and a.settled or self.whole, a.empty and bool(rank))


def exactly(a, op, b, found):
    """Is this number, which Python worked out with decimal numbers, the exact result?"""
    if not all(math.isfinite(v) for v in (a, b, found)):
        return True  # infinity and NaN follow the same rules in the claim
    a, b = Fraction(a), Fraction(b)
    if isinstance(op, ast.Pow):
        return b.denominator == 1 and abs(b) <= 1000 and a**int(b) == Fraction(found)
    step = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b, ast.Div: lambda: a / b}.get(type(op))
    return step is not None and step() == Fraction(found)


def rounds(x):
    """May this step give a rounded number?"""
    name = getattr(x.func, "id", getattr(x.func, "attr", "")) if isinstance(x, ast.Call) else ""
    return isinstance(x, ast.BinOp) or name in {"sum", "mean", "prod", "cumsum", "exp", "exp2", "log", "log2", "sqrt", "square", "dot", "matmul", "outer", "float"}


OVER = {"sum", "mean", "max", "min", "prod", "any", "all", "cumsum"}


def each(settles, kind=None):
    """A step for every number: exp, abs, isnan and so on."""

    def f(self, x, args, more, names):
        root = ast.unparse(x.func).split(".")[-1] == "sqrt" and not self.whole
        a = self.number(args[0], names, (REAL, PLACE) if root else None)
        if a.kind == PLACE and (a.rank or a.empty):
            no("of places, only one size has a root here", x, "Multiply by 1.0 first.")
        if a.kind == PLACE:
            return Value(REAL, 0, True)
        if self.whole and ast.unparse(x.func).split(".")[-1] not in ("abs", "square"):
            no("whole numbers don't have it", x)
        return Value(kind or a.kind, a.rank, settles or a.settled, a.empty)

    return f


def larger(self, x, args, more, names):
    """maximum, minimum and clip. Which of 0 and -0 is larger isn't the same everywhere."""
    parts = [self.number(a, names, (REAL, WHOLE, WRITTEN, EITHER)) for a in args]
    name = ast.unparse(x.func).split(".")[-1]
    if not {REAL, WHOLE} & {p.kind for p in parts} or name == "clip" and parts[0].kind not in (REAL, WHOLE):
        no("at least one of these has to be a number from an input", x)
    away = {"maximum": lambda n: n > 0, "minimum": lambda n: n < 0}.get(name)
    settled = self.whole or away is not None and any(p.number is not None and away(p.number) for p in parts)
    return Value(WHOLE if self.whole else REAL, max(p.rank for p in parts), settled, any(p.empty for p in parts))


def where(self, x, args, more, names):
    test, a, b = (self.one(y, names) for y in args)
    rank, empty, kinds = max(test.rank, a.rank, b.rank), test.empty or a.empty or b.empty, {a.kind, b.kind}
    if test.kind != BOOL:
        no("the test has to be true or false", x, "Write x != 0.")
    if kinds == {BOOL}:
        return Value(BOOL, rank, empty=empty)
    own = WHOLE if self.whole else REAL
    if own in kinds and kinds <= {own, WRITTEN, EITHER} or self.whole and not self.limited and kinds <= {WHOLE, WRITTEN, EITHER}:
        return Value(own, rank, a.settled and b.settled, empty)
    no("one of the two has to be a number from an input" if self.whole else "one of the two has to be a decimal number", x, "" if self.whole else "Write 1.0 and not 1.")


def logic(self, x, args, more, names):
    parts = [self.number(a, names, (BOOL,)) for a in args]
    return Value(BOOL, max(p.rank for p in parts), empty=any(p.empty for p in parts))


def size(self, x, y, names):
    """How many directions a size such as n or (n, 4) stands for, and if one of them may be 0."""
    found = self.value(y, names)
    parts = found if isinstance(found, tuple) else (found,)
    for p in parts:
        if not isinstance(p, Value) or p.rank or p.kind != PLACE and not (type(p.number) is int and p.number > 0):
            no("this size isn't clear", x)
    return len(parts), any(p.empty for p in parts)


def made(self, x, args, more, names):
    """zeros, ones, full and arange. NumPy makes them decimal numbers, or its own whole ones."""
    name = ast.unparse(x.func).split(".")[-1]
    if self.whole and self.limited:
        no("NumPy gives these another kind of number", x, "Use zeros_like, ones_like or full_like.")
    rank, empty = size(self, x, args[0], names)
    if not rank:
        no("a table needs a size", x)
    if name == "arange":
        return Value(WHOLE if self.whole else PLACE, 1, True, empty) if rank == 1 else no("this size isn't clear", x)
    fill = self.number(args[1], names, (WHOLE, WRITTEN) if self.whole else (REAL,)) if name == "full" else None
    if fill and fill.rank:
        no("it needs one number", x)
    return Value(WHOLE if self.whole else REAL, rank, fill.settled if fill else True, empty)


def like(self, x, args, more, names):
    a = self.number(args[0], names)
    fill = self.number(args[1], names, (a.kind, WRITTEN)) if len(args) == 2 else None
    if not a.rank or fill and fill.rank:
        no("it needs a table, and one number", x)
    return Value(a.kind, a.rank, fill.settled if fill else True, a.empty)


def length(self, x, args, more, names):
    a = self.one(args[0], names)
    return Value(PLACE, settled=True, empty=a.empty) if a.rank else no("one number has no length", x)


def as_real(self, x, args, more, names):
    a = self.one(args[0], names)
    if self.whole or a.rank or a.kind not in (REAL, PLACE, WRITTEN):
        no("it needs one number", x)
    return Value(REAL, 0, a.settled, number=None if a.number is None else float(a.number))


def same(self, x, args, more, names):
    a = self.number(args[0], names, (REAL, WHOLE, BOOL))
    return a if a.rank else no("it needs a table", x)


def outer(self, x, args, more, names):
    a, b = (self.number(y, names) for y in args)
    return Value(a.kind, 2, a.settled and b.settled or self.whole, a.empty or b.empty) if a.rank == b.rank == 1 else no("it needs two rows", x)


def triangle(self, x, args, more, names):
    a = self.number(args[0], names)
    return a if a.rank == 2 else no("it needs a table with two directions", x)


def reshape(self, x, args, more, names):
    a = self.number(args[0], names, (REAL, WHOLE, BOOL, PLACE))
    sizes = self.value(args[1], names) if len(args) == 2 else tuple(self.one(y, names) for y in args[1:])
    sizes = sizes if isinstance(sizes, tuple) else (sizes,)
    if a.kind in (BOOL, PLACE) and not a.rank or a.empty or any(p.rank or p.empty or p.kind != PLACE and not (type(p.number) is int and (p.number > 0 or p.number == -1)) for p in sizes):
        no("this size isn't clear", x)
    return Value(a.kind, len(sizes), a.settled)


def concatenate(self, x, args, more, names):
    parts = self.value(args[0], names)
    if not isinstance(parts, tuple) or len(parts) != 2 or any(not isinstance(p, Value) or not p.rank for p in parts):
        no("it needs two tables", x)
    a, b = parts
    if a.kind != b.kind or a.kind not in (REAL, WHOLE, BOOL) or a.rank != b.rank:
        no("the two have to be of the same kind", x)
    if "axis" in more and not (type(n := self.one(more["axis"], names).number) is int and 0 <= n < a.rank):
        no("this direction isn't clear", x)
    return Value(a.kind, a.rank, a.settled and b.settled)


def kept(self, x, args, more, names):
    if not self.whole or self.limited or not (isinstance(args[1], ast.Constant) and isinstance(args[1].value, str)):
        no('it is for questions with bits = "whole"', x)
    a = self.number(args[0], names, (WHOLE, WRITTEN, EITHER, PLACE))
    return Value(WHOLE, a.rank, True, a.empty)


def toward_0(self, x, args, more, names):
    parts = [self.number(a, names, (WHOLE, WRITTEN, EITHER)) for a in args]
    if not self.whole or WHOLE not in {p.kind for p in parts}:
        no("it is for whole numbers", x)
    return Value(WHOLE, max(p.rank for p in parts), True, any(p.empty for p in parts))


def matmul(self, x, args, more, names):
    return self.product(x, *(self.one(a, names) for a in args))


CALLS = {
    **{name: ((1,), each(True)) for name in ("exp", "exp2", "log", "log2", "abs", "square")}, "sqrt": ((1,), each(False)),
    **{name: ((1,), each(False, BOOL)) for name in ("isnan", "isinf", "isfinite")},
    "maximum": ((2,), larger), "minimum": ((2,), larger), "clip": ((3,), larger), "where": ((3,), where),
    "logical_and": ((2,), logic), "logical_or": ((2,), logic), "logical_not": ((1,), logic),
    "zeros": ((1,), made), "ones": ((1,), made), "full": ((2,), made), "arange": ((1,), made),
    "zeros_like": ((1,), like), "ones_like": ((1,), like), "full_like": ((2,), like),
    "len": ((1,), length), "float": ((1,), as_real), "array": ((1,), same), "copy": ((1,), same),
    "matmul": ((2,), matmul), "outer": ((2,), outer), "tril": ((1,), triangle), "triu": ((1,), triangle),
    "reshape": ((2, 3, 4), reshape), "concatenate": ((1,), concatenate),
    "cast": ((2,), kept), "must_fit": ((2,), kept), "divide_toward_0": ((2,), toward_0), "rest_toward_0": ((2,), toward_0),
}  # fmt: skip


def check(tree, inputs, whole=False, limited=False):
    """Raises NotSupported, with the line and what to write instead, if the question does anything that isn't on the list."""
    steps = Steps(tree, inputs, whole, limited)
    for name in ("before", "after", *(["applies"] if "applies" in steps.functions else [])):
        steps.check(name)
