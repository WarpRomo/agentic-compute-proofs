"""Writes down what agentic-attention's `one_kernel` skips, for bridge/CompareMasks.lean.

    python bridge/walk.py AGENTIC_ATTENTION OUT.jsonl

Usually run by bridge/check.py. The compiler's own programs are compiled with all of its NVIDIA passes. No
GPU and nothing from NVIDIA: we look at the kernel as the pass makes it, before it's turned into code for the chip.
We build the kernel without skipping, put the skipping in ourselves, and compare. Then we go through every lane and
every step of the kernel, to see that no skipped number was needed.
"""

import argparse
import importlib
import json
import os
import random
import sys
from pathlib import Path

os.environ["CHECK_ON"] = "NULL:CUDA:sm_120"
from masks import CantSay, Words, every, limits, need, programs_with_masks  # noqa: E402

import numpy as np  # noqa: E402
import tinygrad.runtime.support.compiler_cuda as nvidia  # noqa: E402
from tinygrad import Tensor, dtypes  # noqa: E402
from tinygrad.device import Compiler  # noqa: E402
from tinygrad.helpers import prod  # noqa: E402
from tinygrad.uop.ops import Ops, UOp  # noqa: E402

SAME_TWICE = {Ops.ADD: np.add, Ops.MUL: np.multiply, Ops.CMPLT: np.less, Ops.CMPNE: np.not_equal, Ops.CMPEQ: np.equal,
              Ops.AND: np.bitwise_and, Ops.OR: np.bitwise_or, Ops.XOR: np.bitwise_xor, Ops.MAX: np.maximum}  # fmt: skip


class Nothing(Compiler):
    """Stands in for NVIDIA's own compiler, which isn't needed for what we look at."""

    def __init__(self, *_, **__):
        super().__init__(None)

    def compile(self, src):
        return src.encode()


def value(u, at, seen):
    """What a formula is, for every place in `at` at once."""
    if u in at:
        return at[u]
    if u not in seen:
        x = [value(s, at, seen) for s in u.src] if u.op not in (Ops.CONST, Ops.RANGE, Ops.INDEX, Ops.LOAD) else []
        if u.op is Ops.CONST:
            seen[u] = np.asarray(u.val)
        elif u.op in SAME_TWICE:
            seen[u] = SAME_TWICE[u.op](*x)
        elif u.op is Ops.WHERE:
            seen[u] = np.where(*x)
        elif u.op is Ops.CAST and (dtypes.is_int(u.dtype) or u.dtype is dtypes.bool):
            seen[u] = x[0] != 0 if u.dtype is dtypes.bool else x[0].astype(np.int64)
        elif u.op is not Ops.FDIV and u.op.name.endswith(("DIV", "MOD")):
            need(np.all(x[0] >= 0) and np.all(x[1] > 0), "a division with negative numbers")
            seen[u] = x[0] // x[1] if "DIV" in u.op.name else x[0] % x[1]
        else:
            raise CantSay(f"a formula with {u.op.name} in it")
        if dtypes.is_int(u.dtype):  # we calculate in 64 bits, and the kernel in as many as it says
            low, high = limits(u.dtype)
            need(np.all(seen[u] >= low) and np.all(seen[u] <= high), f"a number that doesn't fit into {u.dtype}")
    return seen[u]


def is_hidden(u):
    u = u.src[0] if u.op is Ops.CAST else u
    return u.op is Ops.CONST and u.val == -float("inf")


def seen_where(u):
    """When is this score not minus infinity? Our own reading of the mask. Nothing if there's no mask."""
    if u.op is Ops.CAST:
        return seen_where(u.src[0])
    if u.op is not Ops.WHERE or not (is_hidden(u.src[1]) or is_hidden(u.src[2])):
        return None
    c, a, b = u.src
    here, score = (c.logical_not(), b) if is_hidden(a) else (c, a)
    more = seen_where(score)
    return here if more is None else here & more


def paired(plain, start, pair, short):
    """The kernel without skipping, with its loop over the keys cut into pairs of steps."""
    place, new = pair * 2 + short, {}
    for u in plain.toposort():
        # Where the loop starts and ends there are now two loops. Everywhere else its step is needed.
        loops = u.op in (Ops.AFTER, Ops.END)
        src = [x for s in u.src for x in ((pair, short) if s is start and loops else (place if s is start else new[s],))]
        new[u] = u if tuple(src) == u.src else u.replace(src=tuple(src))
    return new[plain]


def tiles(r):
    """A size that the kernel can do. It skips only if there are at least 4 blocks of 64 keys."""
    return r.choice([1, 2]), r.choice([1, 2, 3]), 64 * r.randint(4, 16), r.choice([16, 32, 48, 64, 128])


class Listen:
    def __init__(self, code):
        self.code, self.found, self.unclear, self.wrong = code, {}, {}, []
        self.kernels, self.skips, self.places, self.last = 0, 0, 0, None
        self.skipping, code.skipping = code.skipping, self.on_skipping
        self.kernel, code.kernel = code.kernel, self.on_kernel
        self.run, code.run = code.run, self.on_run

    def on_skipping(self, found):
        self.last = found, self.skipping(found)
        return self.last[1]

    def on_kernel(self, found, skip, out, *inputs):
        self.made = self.kernel(found, skip, out, *inputs), (out, *inputs)
        return self.made[0]

    def on_run(self, out, found):
        self.last = self.made = None
        result = self.run(out, found)
        self.kernels += 1
        try:
            need(self.made and self.last, "a kernel that was made in another way")
            (found, skip), (kernel, places) = self.last, self.made
            if any(r.op is Ops.RANGE and r.src[0].op is not Ops.CONST for r in kernel.toposort()) or skip:
                need(skip, "a loop of unknown length without skipping")
                self.look(found, skip, kernel, places, result.src[1].src[1:])
                self.skips += 1
        except CantSay as why:
            self.unclear[str(why)] = self.unclear.get(str(why), 0) + 1
        return result

    def look(self, found, skip, kernel, places, given):
        # 1. The formula, for Lean: does it follow from the mask?
        size, loops, words = found["size"], found["loops"], Words()
        team, step = skip["team"], skip["step"]
        rows, block = size["query"] // (team.vmax + 1), size["key"] // (step.vmax + 1)
        need(rows * (team.vmax + 1) == size["query"] and block * (step.vmax + 1) == size["key"], "blocks that don't fit")
        row, column = UOp.range(rows, 2000), UOp.range(block, 2001)
        need((mask := seen_where(found["change"])) is not None, "skipping without a mask")
        mask = mask.substitute({loops["query"]: team * rows + row, loops["key"]: step * block + column})
        line = {"kind": "walk", "mask": words.mask(mask), "needed": words.mask(skip["needed"])}
        line["block"] = sorted(words.loops[r.arg][0] for r in (row, column) if r.arg in words.loops)
        self.found[json.dumps(line | {"loops": sorted(words.loops.values())})] = None

        # 2. The kernel: nothing but the plain one, with pairs of steps and a test in front of each pair.
        short = [r for r in kernel.toposort() if r.op is Ops.RANGE and r.src[0].op is Ops.WHERE]
        need(len(short) == 1, "not exactly one loop that may be skipped")
        runs, two, none = short[0].src[0].src
        need(two.op is none.op is Ops.CONST and (two.val, none.val) == (2, 0), "a loop that isn't either whole or skipped")
        pairs = [r for r in runs.toposort() if r.op is Ops.RANGE]
        need(len(pairs) == 1, "a test that doesn't depend on just the pair")
        plain = self.kernel(found, None, places[0], *places[1:-1])
        start = [r for r in plain.toposort() if r.op is Ops.RANGE and r.arg == pairs[0].arg]
        need(len(start) == 1 and start[0].vmax + 1 == 2 * (pairs[0].vmax + 1), "pairs that don't cover all steps")
        ours = paired(plain, start[0], pairs[0], short[0])
        need(ours.src == kernel.src, "the pass did more than put a test in front of pairs of steps")

        # 3. The table: is it made from the same values, one entry for each run of them?
        v, table = given[3], given[-1]
        need(table.op is Ops.AFTER and table.src[1].op is Ops.STORE and table.src[1].src[0] is table.src[0], "a table we don't know")
        test, entries = table.src[1].src[1], prod(table.shape)
        run = prod(v.shape) // entries
        # The values may have been worked out into a place of their own first
        copies = [u for u in test.toposort() if u.op is Ops.AFTER and u.src[1].op is Ops.STORE and u.src[1].src[1] is v]
        rows = [x.reshape(entries, run) for x in (v, *copies)]
        need(any(test is x.cast(dtypes.float).isfinite().logical_not().cast(dtypes.int).max(-1) for x in rows),
             "a table that isn't the test for infinity and NaN")  # fmt: skip

        # 4. Every lane and every step: is a skipped score always hidden, and is its value in the entry we looked up?
        names = [u for u in kernel.toposort() if u.op is Ops.SPECIAL]
        axes = [*names, pairs[0], short[0]]
        lengths = [int(u.src[0].vmax) if u.op is Ops.SPECIAL else 2 if u is short[0] else u.vmax + 1 for u in axes]
        at = {u: np.arange(n).reshape(*(n if i == j else 1 for j in range(len(axes)))) for i, (u, n) in enumerate(zip(axes, lengths, strict=True))}
        flags = [u for u in runs.toposort() if u.op is Ops.LOAD]
        need(len(flags) == 1 and flags[0].src[0].op is Ops.INDEX and flags[0].src[0].src[0] is places[-1], "a test that reads something else")
        need(np.all(value(runs, at | {flags[0]: np.asarray(1)}, {})), "infinity or NaN in the values, and still skipped")
        skipped = ~value(runs, at | {flags[0]: np.asarray(0)}, {})
        entry, seen = value(flags[0].src[0].src[1], at, {}), {}
        scores = [u for u in kernel.toposort() if seen_where(u) is not None]
        inner = {x for u in scores for x in u.backward_slice}
        scores = [u for u in scores if u not in inner]
        bare = kernel.substitute({u: u.const_like(0) for u in scores}).toposort()
        need(scores and places[1] not in bare and places[2] not in bare, "a score that goes around the mask")
        for u in scores:
            if np.any(skipped & value(seen_where(u), at, seen)):
                self.wrong.append("the kernel skips a score that isn't hidden")
        reads = [u for u in kernel.toposort() if u.op is Ops.INDEX and u.src[0] is places[3]]
        need(reads, "values that are never read")
        for u in reads:
            position = 0
            for n, i in zip(places[3].shape, u.src[1:], strict=True):
                position = position * n + value(i, at, seen)
            if np.any(skipped & (position // run != entry)):
                self.wrong.append("the kernel skips a value that it didn't test")
        self.places += prod(lengths)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("folder", help="a copy of agentic-attention")
    parser.add_argument("out")
    parser.add_argument("--programs", type=int, default=20, help="programs of random sizes, besides the compiler's own")
    options = parser.parse_args()
    nvidia.NVRTCCompiler = Nothing
    sys.path.insert(0, options.folder)
    compiler, theirs = importlib.import_module("compiler"), importlib.import_module("programs")
    passes = [p for p in compiler.saved(Path(options.folder) / "passes") if "CUDA" in p.CHIPS]
    everything = {}
    for p in passes:
        p.CHIPS = ["NULL"]
        every(p, everything)
    for module in everything.values():
        if isinstance(getattr(module, "LANES", None), dict):
            module.LANES["NULL"] = module.LANES["CUDA"]
    listen = Listen(next(p for p in passes if p.__name__ == "one_kernel"))
    count, done = 0, set()
    with compiler.use(passes):
        for fn, shapes in programs_with_masks(theirs, random.Random(0), options.programs, tiles):
            if (fn, str(shapes)) in done:
                continue
            done.add((fn, str(shapes)))
            out = fn(*(Tensor.empty(*s, dtype=dtypes.half) for s in shapes))
            Tensor.realize(*(out if isinstance(out, tuple) else (out,)))
            count += 1
    print(f"{count} programs: the pass made {listen.kernels} kernels, {listen.skips} of them with skipping. "
          f"We went through all {listen.places} steps of their lanes")  # fmt: skip
    with open(options.out, "w", encoding="utf-8", newline="\n") as file:
        file.writelines(x + "\n" for x in listen.found)
        file.writelines(json.dumps({"wrong": why}) + "\n" for why in dict.fromkeys(listen.wrong))
        file.writelines(json.dumps({"unclear": why, "times": n}) + "\n" for why, n in listen.unclear.items())


if __name__ == "__main__":
    sys.exit(main())
