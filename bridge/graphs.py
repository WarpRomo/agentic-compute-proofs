"""Writes tinygrad's graphs before and after agentic-attention's `shared_heads`, for bridge/Compare.lean.

    python bridge/graphs.py AGENTIC_ATTENTION OUT.jsonl [--programs 40] [--random 400]

Usually run by bridge/check.py.
Needs Linux, tinygrad 0.15.0 and NumPy. No GPU: tinygrad's NULL device compiles but runs nothing. The pass
itself is the original file. We only listen in on what it asks tinygrad to replace, and look at the graph
right after that, before tinygrad simplifies it.
"""

import argparse
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

os.environ.update(DEV="NULL", SCACHE="0", CCACHE="0", PARALLEL="0")
import tinygrad.codegen as codegen  # noqa: E402
from tinygrad import Tensor, UOp, dtypes  # noqa: E402
from tinygrad.uop.ops import AxisType, Ops  # noqa: E402


class CantSay(Exception):
    """The Lean model has no word for something in this graph."""


def write(graph, loops):
    """The graph as a list of nodes, inputs first. `loops` gives every loop a number, by its kind and id."""
    nodes, at = [], {}

    def put(*node):
        nodes.append(node)
        return len(nodes) - 1

    def chain(inputs):
        if len(inputs) <= 1:
            return inputs[0] if inputs else put("none")
        return put("op", ",", inputs[0], chain(inputs[1:]))

    sizes = {}
    for u in graph.toposort():
        if u.op is Ops.RANGE:
            if u.src[0].op is not Ops.CONST:
                raise CantSay("a loop of variable length")
            if sizes.setdefault(u.arg, u.src[0].val) != u.src[0].val:
                raise CantSay("two loops with one name")
            at[u] = put("at", loops.setdefault(u.arg, len(loops) + 1))
        elif u.op in (Ops.REDUCE, Ops.END):
            body = at[u.src[0]]
            for r in reversed(u.src[1:]):
                if r.op is not Ops.RANGE:
                    raise CantSay("a sum over something that isn't a loop")
                body = put("loop", loops[r.arg], int(r.src[0].val), body)
            at[u] = put("op", f"{u.op.name} {u.arg} {u.dtype}", body, put("none"))
        elif u.dtype is dtypes.weakint and u.op is Ops.CONST:
            at[u] = put("num", int(u.val))
        elif u.dtype is dtypes.weakint and u.op in (Ops.ADD, Ops.MUL):
            at[u] = put("op", u.op.name, *(at[s] for s in u.src))
        else:
            inputs = [at[s] for s in u.src]
            name = f"{u.op.name} {u.arg} {u.dtype}"
            at[u] = put("op", name, inputs[0] if inputs else put("none"), chain(inputs[1:]))
    return nodes


def out_of_order(graph):
    """Is there a sum whose loops won't run in the order the graph lists them? In the end tinygrad puts
    loops inside each other by their number, lowest outside (do_split_ends in its linearizer.py)."""
    sums = [[r.arg for r in u.src[1:]] for u in graph.toposort() if u.op is Ops.REDUCE]
    return any(loops != sorted(loops) for loops in sums)


class Listen:
    """Runs the pass and notes what goes in, what it asks to replace, and what comes out of that."""

    def __init__(self, folder):
        spec = importlib.util.spec_from_file_location("shared_heads", Path(folder) / "passes/shared_heads.py")
        self.code = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.code)
        self.found, self.seen, self.changed, self.reordered, self.unclear = [], 0, 0, 0, {}

    def __call__(self, ast, chip):
        heard, plain = [], UOp.substitute

        def substitute(graph, new, *a, extra_pm=None, **k):
            result = plain(graph, new, *a, extra_pm=extra_pm, **k)
            if extra_pm is self.code.pm_flatten_range:
                heard.append((graph, new, result))
            return result

        UOp.substitute = substitute
        try:
            result = self.code.early(ast, chip)
        finally:
            UOp.substitute = plain
        self.seen += 1
        if result is None or result is ast:
            return
        self.changed += 1
        if len(heard) != 1 or heard[0][0] is not ast:
            return self.cant_tell("the pass changed the graph, but not in one split that we recognise")
        for before, new, after in heard:
            self.reordered += out_of_order(before) or out_of_order(after)
            try:
                loops, cuts = {}, []
                nodes = write(before, loops)
                for r, step in new.items():  # step = piece * size + inside
                    try:
                        (piece, size), inside = step.src[0].src, step.src[1]
                        assert r.op is piece.op is inside.op is Ops.RANGE and size.op is Ops.CONST
                        assert step.op is Ops.ADD and step.src[0].op is Ops.MUL and piece.arg == r.arg
                    except (AssertionError, ValueError, IndexError):
                        raise CantSay("a loop was replaced by something else than piece * size + inside") from None
                    cuts.append([loops[r.arg], size.val, loops.setdefault(inside.arg, len(loops) + 1)])
                self.found.append({"cuts": cuts, "before": nodes, "after": write(after, loops)})
            except CantSay as why:
                self.cant_tell(str(why))

    def cant_tell(self, why):
        self.unclear[why] = self.unclear.get(why, 0) + 1


class AnyChip:
    code_for_op = {}


def attention(q, k, v, causal):
    share = q.shape[1] // k.shape[1]
    k, v = (x.repeat_interleave(share, dim=1) for x in (k, v))
    scores = q @ k.transpose(-1, -2) * q.shape[-1] ** -0.5
    if causal:
        scores = Tensor.ones(*scores.shape[-2:], dtype=dtypes.bool).tril().where(scores, -float("inf"))
    return scores.softmax(-1) @ v


def compile_programs(count, r):
    """Attention in which several query heads share a key head, with random sizes."""
    for _ in range(count):
        batch, heads, share = r.choice([1, 1, 2, 3]), r.choice([1, 2, 3, 4]), r.choice([2, 3, 4, 8])
        queries, keys, size = r.randint(1, 70), r.randint(2, 70), r.choice([4, 8, 24, 32, 64])
        shapes = (batch, heads * share, queries, size), (batch, heads, keys, size), (batch, heads, keys, size)
        kind = r.choice([dtypes.half, dtypes.float])
        attention(*(Tensor.empty(*s, dtype=kind) for s in shapes), r.random() < 0.5).realize()


def random_graph(r):
    """A random kernel: a few loops, some of them read at a division, some summed over, one table written."""
    loops = [UOp.range(r.choice([2, 3, 4, 6, 8, 12, 16, 24]), i, AxisType.WEAK) for i in range(r.randint(2, 5))]
    cut = r.choice([2, 3, 4])
    tables = [UOp.param(i + 1, dtypes.float, (4096,)) for i in range(3)]

    def place(depth=2):
        x = r.choice(loops)
        if r.random() < 0.4:
            x = x // (cut if r.random() < 0.8 else r.choice([2, 3, 4]))
        if r.random() < 0.3:
            x = x % r.choice([2, 3, 5])
        return x if depth == 0 or r.random() < 0.3 else x * r.randint(1, 9) + place(depth - 1)

    def value(depth):
        if depth == 0 or r.random() < 0.2:
            return r.choice(tables).index(place())
        x = value(depth - 1)
        kind = r.randrange(5)
        if kind == 0:
            return x.exp2()
        if kind == 1:
            return (x < value(depth - 1)).where(x, value(depth - 1))
        return x * value(depth - 1) if kind == 2 else x + value(depth - 1)

    body = value(3)
    summed = [x for x in loops[1:] if r.random() < 0.5] or loops[-1:]
    total = body.reduce(*summed, arg=(r.choice([Ops.ADD, Ops.MAX]), 0))
    if r.random() < 0.5:
        total = total + value(1).reduce(*summed, arg=(Ops.ADD, 0))
    left = [x for x in loops if x not in summed]
    where = sum((x * 7**i for i, x in enumerate(left)), start=UOp.const(0, dtypes.weakint))
    return UOp.param(0, dtypes.float, (4096,)).index(where).store(total).end(*left).sink()


def compile_theirs(folder):
    """The compiler's own practice and test programs, each kind and size once."""
    spec = importlib.util.spec_from_file_location("programs", Path(folder) / "programs.py")
    theirs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(theirs)
    programs = {(fn, str(shapes)): shapes for group in (theirs.PRACTICE, theirs.SMALL, theirs.EDGES)
                for fn, shapes in group.values()}  # fmt: skip
    for (fn, _), shapes in programs.items():
        out = fn(*(Tensor.empty(*s, dtype=dtypes.half) for s in shapes))
        Tensor.realize(*(out if isinstance(out, tuple) else (out,)))
    return len(programs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("folder", help="a copy of agentic-attention, or a folder with its passes/ and programs.py")
    parser.add_argument("out")
    parser.add_argument("--programs", type=int, default=40)
    parser.add_argument("--random", type=int, default=400)
    parser.add_argument("--seed", type=int, default=0)
    options = parser.parse_args()
    r, listen, plain = random.Random(options.seed), Listen(options.folder), codegen.apply_opts
    seen = changed = reordered = 0

    def report(what):
        nonlocal seen, changed, reordered
        print(f"{what}: {listen.seen - seen} kernels, the pass changed {listen.changed - changed}, "
              f"{listen.reordered - reordered} of them may add in another order")  # fmt: skip
        seen, changed, reordered = listen.seen, listen.changed, listen.reordered

    def apply_opts(ast, chip, **more):
        listen(ast, chip)
        return plain(ast, chip, **more)

    codegen.apply_opts = apply_opts
    if (Path(options.folder) / "programs.py").exists():
        report(f"{compile_theirs(options.folder)} programs of the compiler")
    compile_programs(options.programs, r)
    report(f"{options.programs} attention programs of random sizes")
    codegen.apply_opts = plain
    for _ in range(options.random):
        listen(random_graph(r), AnyChip)
    report("Random kernels")
    with open(options.out, "w", encoding="utf-8", newline="\n") as file:
        file.writelines(json.dumps(x) + "\n" for x in listen.found)
        file.writelines(json.dumps({"unclear": why, "times": n}) + "\n" for why, n in listen.unclear.items())


if __name__ == "__main__":
    sys.exit(main())
