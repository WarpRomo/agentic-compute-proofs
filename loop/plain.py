"""The rival without an agent: put small expressions together, smallest first, until some equal the kernel.

    python loop/plain.py KERNEL.py --size n=4096 [--on gpu] [--minutes 10] [--json OUT]

It starts with the kernel's inputs and adds one step at a time: + - * / on tables, matrix multiplies, sums and running sums along a direction, turned tables,
and tables with an extra direction of size 1. Two expressions that give the same numbers on two small random inputs count as the same, and only the smaller one
stays. What equals the kernel's answer goes through the same steps as an agent's idea: the search, the translation to a claim, and the chip.

This is how classic superoptimizers work. It needs no tokens, but the number of expressions grows very fast with their size.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import find  # noqa: E402
from loop import search  # noqa: E402

SMALL = [{"n": 5, "m": 6, "d": 3, "f": 4}, {"n": 4, "m": 7, "d": 2, "f": 5}]  # every name has its own size, so that wrong directions show
MOST = 4_000  # numbers in one table, at these sizes


def one(x):
    """Steps with one table: (text, result)"""
    name, tables = x[0], x[1]
    some = tables[0].ndim
    if some == 2:
        yield f"{name}.T", [t.T for t in tables]
        yield f"{name}.reshape(len({name}), 1, -1)", [t[:, None, :] for t in tables]
        yield f"{name}.reshape(len({name}), -1, 1)", [t[:, :, None] for t in tables]
    if some == 1:
        yield f"{name}.reshape(-1, 1)", [t[:, None] for t in tables]
    for d in range(some):
        yield f"cumsum({name}, axis={d})", [np.cumsum(t, axis=d) for t in tables]
        yield f"sum({name}, axis={d})", [np.sum(t, axis=d) for t in tables]
        yield f"sum({name}, axis={d}, keepdims=True)", [np.sum(t, axis=d, keepdims=True) for t in tables]
    yield f"({name} * {name})", [t * t for t in tables]


def two(a, b):
    """Steps with two tables."""
    for sign, f in (("+", np.add), ("-", np.subtract), ("*", np.multiply), ("/", np.divide)):
        yield f"({a[0]} {sign} {b[0]})", f, sign in "+*"
    if 1 <= a[1][0].ndim <= 2 and 1 <= b[1][0].ndim <= 2:
        yield f"({a[0]} @ {b[0]})", np.matmul, False


def key(tables):
    """Equal for tables with the same numbers, up to rounding in 64 bits."""
    if any(not np.all(np.isfinite(t)) or t.size > MOST for t in tables):
        return None
    with np.errstate(all="ignore"):
        digits = [np.where(t == 0, 0, np.round(t, 9 - np.clip(np.floor(np.log10(np.abs(t) + 1e-300)), -20, 20).astype(int).max(initial=-20))) + 0.0 for t in tables]
    return tuple((t.shape, t.tobytes()) for t in digits)


def equal(a, b):
    return all(x.shape == y.shape and np.allclose(x, y, rtol=1e-9, atol=1e-12) for x, y in zip(a, b))


def expressions(text, seconds):
    """Every new expression that equals the kernel's answer, as (text, size), smallest first. Ends after this many seconds."""
    end = time.time() + seconds
    q = search.load(text)
    given = []
    for at, sizes in enumerate(SMALL):
        random = np.random.default_rng(at)
        one_input = lambda shape: random.random([s if isinstance(s, int) else sizes[s] for s in shape if s is not bool])  # noqa: E731, B023
        given.append({name: one_input(shape) < 0.5 if bool in shape else one_input(shape) * 0.9 + 0.05 for name, shape in q.inputs.items()})
    right = [np.asarray(q.calculate(q.exact, "before", g), np.float64) for g in given]
    levels, seen = {1: []}, set()
    for name in q.inputs:
        yes = [(f"({name} * 1.0)", [g[name] * 1.0 for g in given]), (f"(1.0 - {name})", [1.0 - g[name] for g in given])]
        for x in yes if bool in q.inputs[name] else [(name, [g[name] for g in given])]:
            levels[1].append(x)
            seen.add(key(x[1]))
    for name in {s: n for n, shape in q.inputs.items() for s in shape[:1]}.values():  # the places 0, 1, 2 ... of each size that a table begins with
        x = (f"(arange(len({name})) * 1.0)", [np.arange(len(g[name])) * 1.0 for g in given])
        levels[1].append(x)
        seen.add(key(x[1]))
    for value in (1.0, 2.0, 0.5, 0.9):
        levels[1].append((str(value), [np.float64(value)] * len(given)))
    size, made = 1, 0
    while True:
        size += 1
        levels[size] = []

        def new(words, tables):
            nonlocal made
            made += 1
            k = key(tables)
            if k is None or k in seen and not equal(tables, right):
                return None
            seen.add(k)
            levels[size].append((words, tables))
            return equal(tables, right)

        for a in levels[size - 1]:
            if time.time() > end:
                return
            for words, tables in one(a):
                if new(words, tables):
                    yield words, size, made
        for left in range(1, size - 1):
            for a, b in itertools.product(levels[left], levels[size - 1 - left]):
                if time.time() > end:
                    return
                for words, f, swaps in two(a, b):
                    if swaps and left > size - 1 - left:
                        continue
                    try:
                        with np.errstate(all="ignore"):
                            tables = [f(x, y) for x, y in zip(a[1], b[1])]
                    except ValueError:  # the sizes don't fit
                        continue
                    if new(words, tables):
                        yield words, size, made


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("kernel")
    parser.add_argument("--size", action="append", default=[], metavar="n=4096")
    parser.add_argument("--on", choices=("cpu", "gpu"))
    parser.add_argument("--minutes", type=float, default=10)
    parser.add_argument("--most", type=int, default=12, help="how many of those that equal the kernel are tried on the chip, the smallest first")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    kernel = Path(args.kernel).read_text(encoding="utf-8")
    names, began, found = ", ".join(search.load(kernel + "\n\ndef after(*x): return 0\n").inputs), time.time(), []
    same = kernel + f"\n\ndef after({names}):\n    return 0\n"
    for words, size, made in expressions(same, args.minutes * 60):
        found.append({"after": words, "steps": size - 1, "expressions": made, "seconds": round(time.time() - began, 1)})
        print(f"{found[-1]['seconds']:>7} s, {made:,} expressions: {words}", flush=True)
    out = args.json.parent if args.json else Path(args.kernel).parent
    for x in found[: args.most] if args.json else []:
        x |= find.tested(find.together(kernel, f"def after({names}):\n    return {x['after']}\n"), out / "plain-idea.py", {"size": args.size, "on": args.on})
        print(f"{x['verdict']}, {x.get('gain')}x: {x['after']}", flush=True)
    if args.json:
        args.json.write_text(json.dumps(found, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"{len(found)} expressions equal the kernel.")


if __name__ == "__main__":
    main()
