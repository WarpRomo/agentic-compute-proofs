"""Writes down what agentic-attention's `skip_masked` skips, for bridge/CompareMasks.lean.

    python bridge/masks.py AGENTIC_ATTENTION OUT.jsonl

Usually run by bridge/check.py. The compiler's own programs are compiled with all of its Intel passes. No
GPU: tinygrad's NULL device writes OpenCL code but runs nothing. We look at each kernel right before and after the
pass changes its loops, rebuild the change ourselves, and note the mask and the formula that decides.
"""

import argparse
import importlib
import json
import math
import os
import random
import sys
from pathlib import Path

import numpy as np

chip = os.environ.get("CHECK_ON", "NULL:OPENCL:cl_khr_fp16")
os.environ.update(DEV=chip, SCACHE="0", CCACHE="0", PARALLEL="0")
from tinygrad import Tensor, dtypes  # noqa: E402
from tinygrad.uop.ops import AxisType, GroupOp, Ops, UOp  # noqa: E402


INT_NAMES = {d.name for d in (dtypes.int8, dtypes.int16, dtypes.int32, dtypes.int64, dtypes.uint8, dtypes.uint16, dtypes.uint32, dtypes.uint64)}


class CantSay(Exception):
    """The pass did something that this check doesn't know."""


def need(true, why):
    if not true:
        raise CantSay(why)


def span(place):
    """The smallest and largest value of a position in our words."""
    if place[0] == "num":
        return place[1], place[1]
    if place[0] == "loop":
        return 0, place[2] - 1
    (a, b), (c, d) = map(span, place[1:])
    ends = [a + c, b + d] if place[0] == "add" else [a * c, a * d, b * c, b * d]
    return min(ends), max(ends)


def limits(dtype):
    """The numbers that fit into this kind of whole number. Everything fits into the kind that tinygrad uses for positions before it picks a size."""
    return (-math.inf, math.inf) if dtype.bitsize > 64 or dtype.name not in INT_NAMES else (dtype.min, dtype.max)


def bare(u):
    """Without steps that only hand on or move a single number."""
    while u.op is Ops.STAGE or u.op in GroupOp.Movement and u.op is not Ops.PAD and math.prod(u.src[0].shape) == 1:
        u = u.src[0]
    return u


class Words:
    """tinygrad's formulas in the words of Model/Blocks.lean."""

    def __init__(self):
        self.loops, self.memory = {}, {}

    def loop(self, r):
        need(r.src[0].op is Ops.CONST, "a loop of unknown length")
        number, size = self.loops.setdefault(r.arg, (len(self.loops) + 1, int(r.src[0].val)))
        need(size == int(r.src[0].val), "two loops with one name")
        return number

    def place(self, u):
        found, (low, high) = self.place_in_words(u), limits(u.dtype)
        smallest, largest = span(found)
        need(low <= smallest and largest <= high, f"a position that may not fit into {u.dtype}")
        return found

    def place_in_words(self, u):
        if u.op is Ops.CONST:
            return ["num", int(u.val)]
        if u.op is Ops.RANGE:
            number = self.loop(u)
            return ["loop", number, int(u.src[0].val)]
        if u.op is Ops.CAST and dtypes.is_int(u.src[0].dtype):
            return self.place(u.src[0])
        if u.op in (Ops.ADD, Ops.MUL):
            return [u.op.name.lower(), self.place(u.src[0]), self.place(u.src[1])]
        raise CantSay(f"a position with {u.op.name} in it")

    def mask(self, u):
        if u.op is Ops.CONST:
            return ["always", bool(u.val)]
        if u.op is Ops.CAST and u.src[0].dtype is dtypes.bool:
            return self.mask(u.src[0])
        if u.op is Ops.CMPLT and dtypes.is_int(u.src[0].dtype):
            return ["less", self.place(u.src[0]), self.place(u.src[1])]
        if u.op in (Ops.AND, Ops.OR):
            return [u.op.name.lower(), self.mask(u.src[0]), self.mask(u.src[1])]
        if u.op in (Ops.CMPEQ, Ops.CMPNE) and u.src[0].dtype is dtypes.bool and u.src[1].op is Ops.CONST:
            same = bool(u.src[1].val) == (u.op is Ops.CMPEQ)
            return self.mask(u.src[0]) if same else ["not", self.mask(u.src[0])]
        if u.op is Ops.WHERE:
            return ["choose", *map(self.mask, u.src)]
        if u.op is Ops.LOAD:
            return self.mask(u.src[0])
        if u.op is Ops.INDEX and len(u.src) == 2:
            name = self.memory.setdefault(u.src[0], f"table {len(self.memory) + 1}")
            return ["memory", name, self.place(u.src[1])]
        raise CantSay(f"a mask with {u.op.name} in it")


def notes(u):
    """The pass writes down the mask as a division, and takes it out again at the end."""
    return [x for x in u.toposort() if x.op is Ops.FDIV and x.arg == "masked"]


def from_team(u):
    """On Intel, one lane can give its number to its whole team. The formula covers the team as a whole, so
    it doesn't matter which of its lanes that is."""
    if u.op is not Ops.FDIV or u.arg != "broadcast" or u.src[1].op is not Ops.RANGE:
        return False
    team = [r for r in u.src[0].toposort() if r.op is Ops.RANGE and r.arg[0] is AxisType.WARP]
    return len(team) == 1 and u.src[1].src[0] is team[0].src[0]


def after_exp(body, note):
    """From the note up to the sum: exp first, then only products and conversions, so a 0 stays a 0."""
    ways = [x for x in body.toposort() if note in x.backward_slice_with_self]
    exps = [x for x in ways if x.op is Ops.EXP2]
    if exps:
        need(len(exps) == 1 and exps[0].src[0] is note, "a note that isn't right inside the only exp")
        ways = [x for x in ways if exps[0] in x.backward_slice]
        need(all(x.op in (Ops.MUL, Ops.CAST) or from_team(x) for x in ways), "a weight that isn't just multiplied or converted")
    else:
        need(ways == [note], "a score that changes after the note")
    return bool(exps)


def skipped(before, after, total):
    """What the pass did to this kernel, if it's one of the two changes that we know."""
    words = Words()
    lanes = {r for r in before.toposort() if r.op is Ops.RANGE and r.arg[0] in (AxisType.UPCAST, AxisType.WARP)}
    new = {r for r in after.toposort() if r.op is Ops.RANGE} - set(before.toposort())
    short = [r for r in new if r.src[0].op is Ops.WHERE]
    need(len(short) == 1, "not exactly one loop that may be skipped")
    short = short[0]
    needed, full, none = short.src[0].src
    need(full.op is none.op is Ops.CONST and none.val == 0, "a loop that isn't either whole or skipped")
    if len(new) == 1:  # the whole sum is thrown away wherever the mask is false
        old = [r for r in total.src[1:] if r.arg == short.arg]
        need(len(old) == 1 and old[0].src[0] is full, "a shorter loop that isn't the sum's")
        need(before.substitute({old[0]: short}) is after, "the pass did more than skip a loop")
        need(old[0] not in before.substitute({total: total.const_like(0)}).toposort(), "a loop used elsewhere")
        thrown = [u for u in before.toposort() if u.op is Ops.WHERE and total in u.src[1].backward_slice
                  and total not in before.substitute({u: u.src[2]}).backward_slice]  # fmt: skip
        need(thrown, "a sum that is needed after all")
        kind, mask, block = "whole", thrown[0].src[0], lanes
    else:  # pairs of blocks, and an inner loop that does both or nothing
        need(len(new) == 2 and len(notes(total)) == 1, "a change that isn't pairs of blocks")
        (pair,), (note,) = new - {short}, notes(total)
        gone = [r for r in total.src[1:] if r not in after.toposort()]
        need(len(gone) == 1, "more than one loop is gone")
        need(pair.src[0].op is gone[0].src[0].op is Ops.CONST, "a loop of unknown length")
        need(pair.src[0].val * full.val == gone[0].src[0].val, "a split that doesn't come out even")
        place = pair * full.val + short
        body = total.src[0].substitute({note: note.src[0]}).substitute({gone[0]: place})
        rest = [r for r in total.src[1:] if r is not gone[0]]
        need(before.substitute({total: total.replace(src=(body, pair, short, *rest))}) is after,
             "the pass did more than split the loop and skip a part")  # fmt: skip
        need(all(r.arg[0] in (AxisType.LOCAL, AxisType.UPCAST) for r in rest), "a loop between blocks and lanes")
        kind = ("sum" if after_exp(total.src[0], note) else "maximum")
        need((kind == "sum") == (total.arg[0] is Ops.ADD), "a sum without exp, or a maximum with one")
        inner = short.replace(src=(full,))
        mask, block = note.src[1].substitute({gone[0]: pair * full.val + inner}), lanes | {inner}
    need(not any(r in block or r is short for r in needed.toposort()), "a formula that uses the block's own loops")
    found = {"kind": kind, "mask": words.mask(mask), "needed": words.mask(needed)}
    # A loop counts as inside the block even if only the formula was expected to know it.
    inside = [words.loops[r.arg][0] for r in block if r.arg in words.loops]
    return found | {"block": sorted(inside), "loops": sorted(words.loops.values())}


def moved(before, after):
    """First the pass puts each note right inside the last exp, and may write its mask in another way."""
    found, new = [], {}
    old, now = notes(before), notes(after)
    need(len(old) == len(now) <= 1, "more than one note, or a note that is gone")
    for a, b in zip(old, now, strict=True):
        x = a.src[0]
        exps = [e for e in x.toposort() if e.op is Ops.EXP2]
        inside = exps[-1].src[0] if exps else x
        need(b.src[0] is inside, "a note in another place")
        need(before.substitute({a: x.substitute({inside: b}, walk=True)}) is after, "the pass did more than move a note")
        words = Words()
        found.append({"kind": "note", "mask": words.mask(a.src[1]), "needed": words.mask(b.src[1]), "block": [],
                      "loops": sorted(words.loops.values())})  # fmt: skip
    return found


def looked_at(u, exp=False, others=(), way=()):
    """Our own walk from the numbers that are added up down to the mask: what is a hidden key combined with,
    and how are the numbers moved around on the way? `others` also notes if something joins before the exp."""
    if u.op is Ops.WHERE and u.src[2].base.op is Ops.CONST and u.src[2].base.val == -float("inf"):
        return u, exp, others, way
    down, way = [], (*way, u)
    if u.op in GroupOp.Movement or u.op is Ops.CAST:
        down = [(u.src[0], exp, others, way)]
    elif u.op is Ops.EXP2:
        down = [(u.src[0], True, others, way)]
    elif u.op in (Ops.ADD, Ops.MUL):
        down = [(x, exp, (*others, (u, y, exp)), way) for x, y in (u.src, u.src[::-1])]
    return next((x for d in down if (x := looked_at(*d))), None)


class Listen:
    def __init__(self, code):
        self.code, self.found, self.unclear = code, {}, {}
        self.seen, self.kinds, self.flags = 0, {}, 0
        self.skip, self.mask, code.skip = code.skip, code.mask, self.on_skip
        self.graph, code.graph = code.graph, self.on_graph
        self.plan, code.plan, self.start = code.plan, self.on_plan, None
        for part in (code.neighbours, code.matmul):  # the pass calls one of these right after moving its notes
            part.plan = self.after_moving(part.plan)

    def note(self, why):
        self.unclear[str(why)] = self.unclear.get(str(why), 0) + 1

    def on_plan(self, k):
        self.start = k.ast
        return self.plan(k)

    def after_moving(self, plan):
        def listen(k):
            if self.start is not None and k.ast is not self.start:
                try:
                    self.found |= {json.dumps(x): x for x in moved(self.start, k.ast)}
                except CantSay as why:
                    self.note(why)
            self.start = None
            return plan(k)

        return listen

    def on_skip(self, k):
        before, total = k.ast, k.reduceops[0]
        result = self.skip(k)
        self.seen += 1
        if k.ast is not before:
            try:
                x = skipped(before, k.ast, total)
                self.kinds[x["kind"]] = self.kinds.get(x["kind"], 0) + 1
                self.found[json.dumps(x)] = x
            except CantSay as why:
                self.note(why)
        return result

    def on_graph(self, tensors):
        """Before the kernels are cut out: did the pass look at everything a hidden key is combined with?"""
        result = self.graph(tensors)
        for total in result.toposort():
            if total.op is Ops.REDUCE and (total.src[0].op is Ops.FDIV and total.src[0].arg == "masked"):
                try:
                    self.finite(total, *total.src[0].src)
                except CantSay as why:
                    self.note(why)
        return result

    def finite(self, total, body, needed):
        need(found := looked_at(body), "a note without a mask under it")
        hidden, exp, others, way = found
        needed = needed.src[0] if needed.op is Ops.CAST else needed
        # It has to be the scores' own mask, perhaps "or the test failed", moved around like the scores.
        mask = hidden.src[0]._broadcast_to(hidden.shape)
        starts = [u for u in needed.toposort() if u is mask or (u.op is Ops.OR and u.src[0] is mask)]
        starts = [u for u in starts if self.along(way, u) is needed]
        need(starts, "a note with another mask than the scores have")
        tested = {bare(x) for u in starts if u is not mask for x in self.joined(u.src[1])}
        for step, x, score in others[::-1]:  # score: x joins before the exp. Otherwise it joins the weight, after it
            op, weight, base, casts = step.op, exp and not score, x, [step.dtype]
            need(op is Ops.MUL or not weight, "something added to a weight, so a 0 doesn't stay a 0")
            while base.op in GroupOp.Movement or base.op is Ops.CAST:
                casts += [base.dtype] * (base.op is Ops.CAST)
                base = base.src[0]
            if base.op is Ops.CONST:
                number = float(base.val)
                for dtype in casts[::-1]:  # a small number can become 0 in 16 bits, and a large one infinite
                    number = float(np.asarray(number).astype({dtypes.half: np.float16, dtypes.float: np.float32}.get(dtype, np.float64)))
                need(math.isfinite(number), "a hidden key is combined with an infinite number or NaN")
                need(op is Ops.ADD or weight or number > 0, "a hidden score times something that isn't positive")
                continue
            need(op is Ops.ADD or weight, "a hidden score times something unknown, which may be negative or 0")
            need(self.asked(x, tested), "something a hidden key is combined with is never tested for infinity and NaN")
            self.flags += 1

    @staticmethod
    def along(way, u):
        """The mask, moved around in the same way as the scores."""
        for x in reversed(way):
            u = x.replace(src=(u, *x.src[1:])) if x.op in GroupOp.Movement else u._broadcast_to(x.shape)
        return u

    def asked(self, x, tested):
        """Is one of the joined tests exactly "x has a number that isn't finite", for x or for what x is a view of?"""
        views = [x]
        while views[-1].op in GroupOp.Movement and views[-1].op is not Ops.PAD:
            views.append(views[-1].src[0])
        return any(bare(v.isfinite().logical_not().any(-1).contiguous().any()) in tested for v in views)

    def joined(self, u):
        """The parts of "a or b or c", so that one of them is enough to run the block."""
        u = bare(u)
        return [u] if u.op is not Ops.OR else [x for s in u.src for x in self.joined(s)]


def every(module, seen):
    """A pass can load others by itself."""
    if id(module) not in seen:
        seen[id(module)] = module
        for x in list(vars(module).values()):
            if type(x) is type(json) and "passes" in Path(getattr(x, "__file__", None) or "").parts:
                every(x, seen)
    return seen


def any_size(r):
    return r.choice([1, 2]), r.choice([1, 2, 3]), 16 * r.randint(2, 40) - r.choice([0, 0, 0, 1, 7]), r.choice([16, 32, 48, 64])


def programs_with_masks(theirs, r, count, size=any_size):
    kinds = [v[0] for k, v in theirs.PRACTICE.items() if k in ("causal", "sliding-window", "normal")]
    yield from ((fn, shapes) for group in (theirs.PRACTICE, theirs.SMALL, theirs.EDGES) for fn, shapes in group.values())
    for _ in range(count):
        shape = size(r)
        yield r.choice(kinds), [shape] * 3


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("folder", help="a copy of agentic-attention")
    parser.add_argument("out")
    parser.add_argument("--programs", type=int, default=20, help="programs of random sizes, besides the compiler's own")
    options = parser.parse_args()
    sys.path.insert(0, options.folder)
    compiler, theirs = importlib.import_module("compiler"), importlib.import_module("programs")
    passes = [p for p in compiler.saved(Path(options.folder) / "passes") if "CL" in p.CHIPS]
    everything = {}
    for p in passes:
        p.CHIPS = ["NULL"]
        every(p, everything)
    for module in everything.values():
        if isinstance(getattr(module, "LANES", None), dict):
            module.LANES["NULL"] = module.LANES["CL"]
    listen = Listen(next(p for p in passes if p.__name__ == "skip_masked"))
    count, done = 0, set()
    with compiler.use(passes):
        for fn, shapes in programs_with_masks(theirs, random.Random(0), options.programs):
            if (fn, str(shapes)) in done:
                continue
            done.add((fn, str(shapes)))
            out = fn(*(Tensor.empty(*s, dtype=dtypes.half) for s in shapes))
            Tensor.realize(*(out if isinstance(out, tuple) else (out,)))
            count += 1
    kinds = ", ".join(f"{n} {k}" for k, n in sorted(listen.kinds.items())) or "none"
    print(f"{count} programs: the pass looked at {listen.seen} ways to cut up a kernel and skipped blocks in these: {kinds}. "
          f"{listen.flags} times it had to test numbers for infinity and NaN, and did")  # fmt: skip
    with open(options.out, "w", encoding="utf-8", newline="\n") as file:
        file.writelines(x + "\n" for x in listen.found)
        file.writelines(json.dumps({"unclear": why, "times": n}) + "\n" for why, n in listen.unclear.items())


if __name__ == "__main__":
    sys.exit(main())
