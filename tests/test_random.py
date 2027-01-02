"""Random questions from the steps that the short list allows, calculated by Lean, by our Python and by plain NumPy. All have to say the same.
A reviewer wrote the first version of this, and it found a step that meant something else in NumPy.

    python tests/test_random.py [--questions 300] [--seed 0]
"""

import argparse
import random
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import search  # noqa: E402
import steps  # noqa: E402
import translate  # noqa: E402

INPUTS = {"x": ("n",), "y": ("n",), "m": ("k", "n"), "p": ("n", "k"), "c": (3,), "a": (), "b": (), "f": (bool,), "h": ("n", bool), "t": ("k", "n", bool)}
HEAD = "bits = 64\ninputs = {" + ", ".join(f"'{x}': ({''.join(f'{s.__name__ if s is bool else repr(s)}, ' for s in shape)})" for x, shape in INPUTS.items()) + "}\n"
WRITTEN = ["0", "0.0", "-0.0", "1", "1.0", "2", "2.5", "-1", "0.5", "-2.0", "3", "inf", "-inf", "nan", "2**2", "1/2"]
SIZES = ["len(x)", "m.shape[0]", "m.shape[-1]", "len(m[0])", "len(x[1:])", "3"]
AXES = ["", "", ", axis=0", ", axis=-1", ", axis=1", ", axis=-2", ", axis=(0, 1)", ", axis=(0, -2)", ", axis=(-1,)", ", axis=None", ", 0", ", -1", ", axis=()"]
SPECIAL = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, -3.0, 1.5, np.inf, -np.inf, np.nan]
PER_QUESTION = 8


class Questions:
    """Writes random Python. Most of it isn't on the list, and is thrown away."""

    def __init__(self, seed):
        self.random = random.Random(seed)

    def one_of(self, *choices):
        return self.random.choice(choices)

    def size(self):
        return self.one_of(*SIZES, *self.places)

    def real(self, deep):
        if deep <= 0:
            return self.one_of(*self.numbers) if self.random.random() < 0.85 else self.one_of(*WRITTEN)
        r, axis, keep = (lambda: self.real(deep - 1 - self.random.randrange(2))), self.one_of(*AXES), self.one_of("", "", ", keepdims=True", ", keepdims=False")
        below = self.one_of(r(), f"abs({r()})", f"(1 + square({r()}))", f"sum({r()})", f"maximum({r()}, 0.5)")
        size, place, test = self.size(), self.one_of("0", "-1", *self.places * 3), self.test(deep - 1)
        cut = ", ".join(self.one_of(":", "::-1", "1:", ":-1", "None", place, ":") for _ in range(self.random.randint(1, 2)))
        return self.one_of(
            *[f"({r()} {self.one_of('+', '-', '*')} {r()})"] * 5, *[f"({r()} / {below})"] * 2, f"(-{r()})", *[f"where({test}, {r()}, {r()})"] * 2,
            *[f"{self.one_of('abs', 'exp', 'exp2', 'log', 'log2', 'square', 'sqrt')}({r()})"] * 2, f"({r()} ** {self.one_of('2', '3', '4')})", f"({self.one_of('2', '0.5', '3')} ** {r()})",
            *[f"{self.one_of('sum', 'mean', 'max', 'min', 'prod')}({r()}{axis}{keep})"] * 3, f"cumsum({r()}{self.one_of('', ', axis=0', ', axis=-1', ', axis=1')})",
            f"{self.one_of('maximum', 'minimum')}({r()}, {r()})", f"clip({r()}, {r()}, {r()})", f"{self.one_of('zeros_like', 'ones_like', 'array', 'float')}({r()})",
            f"full_like({r()}, {r()})", *[f"{r()}[{cut}]"] * 3, f"{r()}.T", f"({r()} @ {r()})", f"matmul({r()}, {r()})", f"outer({r()}, {r()})",
            f"{self.one_of('tril', 'triu')}({r()})", f"reshape({r()}, ({self.one_of('1', '-1', 'len(x)')}, {self.one_of('1', '-1', 'len(x)')}))",
            f"concatenate([{r()}[1:], {r()}[{self.one_of('0', '-1')}][None]])", f"concatenate([ones(1), {r()}[:-1]])", f"zeros({size})", f"full({size}, {r()})",
            f"({r()} {self.one_of('*', '+', '-')} {self.one_of(size, f'arange({size})')})", f"sqrt({size})", f"{size} ** -0.5", f"({r()} if {test} else {r()})", f"({r()} * {test})",
        )  # fmt: skip

    def test(self, deep):
        if deep <= 0:
            return self.one_of("f", "h", "t", "True")
        b, r = (lambda: self.test(deep - 1)), (lambda: self.real(deep - 1))
        compare = self.one_of("<", "<=", ">", ">=", "==", "!=")
        return self.one_of(
            *[f"({r()} {compare} {r()})"] * 4, f"({b()} {self.one_of('&', '|', '^')} {b()})", f"(~{b()})", f"(not {b()})", f"({b()} {self.one_of('and', 'or')} {b()})",
            f"{self.one_of('any', 'all')}({b()}{self.one_of(*AXES)})", f"{self.one_of('logical_and', 'logical_or')}({b()}, {b()})", f"{self.one_of('isnan', 'isinf', 'isfinite')}({r()})",
            f"(arange({self.size()}) {compare} {self.size()})", f"where({b()}, {b()}, {b()})", f"({r()} < {r()} <= {r()})",
        )  # fmt: skip

    def lines(self, indent, count):
        found, space = [], " " * indent
        for _ in range(count):
            kind, new, row = self.random.randrange(9), self.one_of("s", "s", "u"), f"v{self.random.randrange(9)}"
            if kind < 4 or indent > 8:
                found.append(f"{space}{new} = {self.real(self.random.randint(0, 2))}")
                self.numbers.append(new)
            elif kind == 4:
                found += [f"{space}if {self.test(2)}:", *self.lines(indent + 4, 1), f"{space}else:", *self.lines(indent + 4, 1)]
            elif kind == 5:
                table = f"w{self.random.randrange(9)}"
                found += [f"{space}{table} = {self.one_of('zeros', 'ones')}({self.one_of('len(x)', '(len(x), len(m))')})", f"{space}for i in range(len(x)):"]
                self.numbers.append(table)
                self.places.append("i")
                found.append(f"{space}    {table}[i] = {self.real(2)}")
                self.places.pop()
            else:
                found.append(f"{space}for i, {row} in enumerate({self.one_of('x', 'm', 'p', 'x[1:]', 'reversed(x)', 'm.T')}):")
                self.places.append("i")
                self.numbers.append(row)
                found += self.lines(indent + 4, self.random.randint(1, 2))
                self.places.pop()
                self.numbers.remove(row)
        return found

    def question(self):
        self.numbers, self.places = ["x", "y", "m", "p", "c", "a", "b"], []
        body = [f"    s = {self.one_of('0', '0.0', 'a', 'x', '1.0', '-0.0')}"]
        self.numbers += ["s"] * 3
        body += self.lines(4, self.random.randint(0, 3)) + [f"    return {self.real(self.random.randint(0, 3))}"]
        return f"{HEAD}def before({', '.join(INPUTS)}):\n" + "\n".join(body) + "\nafter = before\n"


class WholeQuestions(Questions):
    """The same for whole numbers of one kind, such as int8."""

    def real(self, deep):
        if deep <= 0:
            return self.one_of(*self.numbers) if self.random.random() < 0.85 else self.one_of("0", "1", "2", "3", "100", "127")
        r, axis, keep, test = (lambda: self.real(deep - 1 - self.random.randrange(2))), self.one_of(*AXES), self.one_of("", ", keepdims=True"), self.test(deep - 1)
        place = self.one_of("0", "-1", *self.places * 3)
        cut = ", ".join(self.one_of(":", "::-1", "1:", ":-1", "None", place, ":") for _ in range(self.random.randint(1, 2)))
        return self.one_of(
            *[f"({r()} {self.one_of('+', '-', '*', '//', '%', '&', '|', '^', '<<', '>>')} {r()})"] * 8, f"(-{r()})", f"(~{r()})", *[f"where({test}, {r()}, {r()})"] * 2, f"abs({r()})", f"square({r()})",
            f"({r()} ** {self.one_of('2', '3')})", *[f"{self.one_of('max', 'min')}({r()}{axis}{keep})"] * 2, f"{self.one_of('maximum', 'minimum')}({r()}, {r()})", f"clip({r()}, {r()}, {r()})",
            f"{self.one_of('zeros_like', 'ones_like')}({r()})", f"full_like({r()}, {r()})", *[f"{r()}[{cut}]"] * 3, f"{r()}.T", f"({r()} @ {r()})", f"outer({r()}, {r()})", f"({r()} if {test} else {r()})",
        )  # fmt: skip

    def question(self, kind):
        self.numbers, self.places = ["x", "y", "m", "p", "c", "a", "b"], []
        body = [f"    s = {self.one_of('0', 'a', 'x', '1')}"]
        self.numbers += ["s"] * 3
        body += self.lines(4, self.random.randint(0, 3)) + [f"    return {self.real(self.random.randint(0, 3))}"]
        text = "\n".join(body).replace("zeros(", "zeros_like(x)  # (").replace("ones(", "ones_like(x)  # (")
        return f"{HEAD.replace('bits = 64', f'bits = {kind!r}')}def before({', '.join(INPUTS)}):\n{text}\nafter = before\n"


def given_whole(random_, kind):
    """Whole numbers, often the largest and smallest of their kind."""
    sizes, found = given(random_)
    low, high = np.iinfo(kind).min, np.iinfo(kind).max
    numbers = np.array([low, low + 1, high, high - 1, 0, 0, 1, 2, 3, 7, high // 2, *([-1, -2, -7] if low else [])], object)
    return sizes, {k: v if v.dtype == bool else np.asarray(random_.choice(numbers, v.shape), object) for k, v in found.items()}


def given(random_):
    """(sizes, inputs): short rows, mostly of special numbers."""
    sizes = {"n": int(random_.choice([1, 1, 2, 3])), "k": int(random_.choice([1, 2, 3]))}
    numbers = [SPECIAL[:8], SPECIAL, [0.0, -0.0, 1.0, np.inf]][random_.integers(3)]
    found = {}
    for name, shape in INPUTS.items():
        dims = [sizes.get(s, s) for s in shape if s is not bool]
        found[name] = np.asarray(random_.random(dims) < 0.5) if bool in shape else np.asarray(random_.choice(numbers, dims), float)
    return sizes, found


def small(f, inputs):
    """Does NumPy answer, and with numbers that rounding can't spoil? Some of these questions stop with an error for a table without numbers."""
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            x = np.asarray(f(**{k: v.copy() for k, v in inputs.items()}), float)
        except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError):
            return False
    return not np.any(np.abs(x[np.isfinite(x)]) > 1e4)


def answers(q, inputs):
    try:
        q.loaded.calculate(q.loaded.exact, "before", inputs)
    except (ArithmeticError, AttributeError, LookupError, TypeError, ValueError):
        return False
    return True


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    warnings.simplefilter("ignore", SyntaxWarning)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--questions", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kind", default="", help="int8, uint8, int32 and so on. Without it: decimal numbers")
    options = parser.parse_args()
    make, random_, parts, made = (WholeQuestions if options.kind else Questions)(options.seed), np.random.default_rng(options.seed), [], 0
    while len(parts) < options.questions:
        text, made = make.question(*[options.kind] * bool(options.kind)), made + 1
        try:
            claim, q, results, _ = translate.translate(text)
        except (steps.NotSupported, translate.CantTranslate, ArithmeticError, AttributeError, LookupError, SyntaxError, TypeError, ValueError):
            continue
        if len(claim) > 20000:
            continue  # Lean would take minutes for this one
        if options.kind:
            cases = [x for x in (given_whole(random_, options.kind) for _ in range(PER_QUESTION)) if answers(q, x[1])]
            parts += [(claim, q, {"before": results["before"]}, cases)] if cases else []
            continue
        cases = [x for x in (given(random_) for _ in range(PER_QUESTION)) if small(search.in_numpy(text)["before"], x[1])]
        parts += [(claim, q, {"before": results["before"]}, cases)] if cases else []
    for at in range(0, len(parts), 100):
        problem, _ = translate.together_in_lean(parts[at : at + 100])
        assert problem is None, problem
    print(f"{len(parts)} random questions with {sum(len(x[3]) for x in parts)} inputs mean the same in Lean, in our Python and in NumPy. {made - len(parts)} others weren't supported.")


if __name__ == "__main__":
    main()
