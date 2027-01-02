"""Puts a proved rule into a JAX program: finds the places where the rule's old version stands, and swaps in the new one.

    python tools/rewrite.py PROGRAM.py RULE.py [RULE.py ...] [--time]

RULE.py is a question, as tools/search.py reads it, with `before`, `after` and maybe `applies`. PROGRAM.py has a function `program` and a
function `inputs` that gives a tuple of example inputs. In your own code:

    faster = jax.jit(rewrite.use(program, [rewrite.Rule(Path("RULE.py"))]))

A place is only changed if all of this holds:
- The rule is proved: claims/ has its claim as "Proved", word for word as tools/translate.py writes it for this file.
- The program does exactly what `before` does there. JAX traces both, for the sizes of this place. Every step, number, direction and kind of number has to be
  the same. Only these differences are allowed: a * b or b * a, a + b or b + a, a turned table inside a matrix multiply, and how directions of size 1 are added or dropped.
- The kind of number is the rule's (`bits`), and no size is above the rule's `sizes`.
- `applies` says yes. That's checked when the program runs, with the numbers it has then. If it says no, the old version runs.

Everything else is left alone, and the report says why for places that are close. Tables of size 1 are often left alone, because JAX then does other steps.

Not covered: the proof is about math without rounding, so answers can differ by rounding. Loops and branches are looked into, but a rule has to fit inside one step of a loop, or
have the whole loop in it. Custom gradients are lost, so rewrite last, also after jax.grad or jax.vmap.
The new version isn't always faster, so measure it. Needs JAX, see tools/speed.py.
"""

import argparse
import hashlib
import importlib.util
import itertools
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import search  # noqa: E402
import speed  # noqa: E402

HOME = Path(__file__).resolve().parent.parent
CALLS = {"jit", "pjit", "xla_call", "core_call", "core_closed_call", "remat", "remat2", "checkpoint", "custom_jvp_call", "custom_vjp_call"}  # only wrap other steps
SAME_BOTH_WAYS = {"add", "mul"}
INSIDE = {"scan": ["jaxpr"], "while": ["body_jaxpr"], "cond": ["branches"]}  # loops and branches that are looked into
ONLY = itertools.count()  # a new number for everything that can't be compared, so it's never equal to anything
MOST_BATCHES, MOST_TRIES = 2, 20000


class Rule:
    """A question whose two versions are proved to be equal."""

    def __init__(self, path, unproved=False):
        text = Path(path).read_text(encoding="utf-8") if not isinstance(path, str) or "\n" not in path else path
        self.text, self.q, self.name = text, search.load(text), "rule" if isinstance(path, str) and "\n" in path else Path(path).stem
        if self.q.bits not in (16, 32, 64):
            raise ValueError("only rules about numbers with a fraction can be used so far")
        self.kind = np.dtype({16: np.float16, 32: np.float32, 64: np.float64}[self.q.bits])
        self.claim = None if unproved else proof_of(text)
        self.sizes = dict(getattr(self.q, "sizes", {}) or {})
        self.conditions = "applies" in self.q.exact
        in_order = lambda f: lambda *x: f(**dict(zip(self.q.inputs, x, strict=True)))  # noqa: E731  a version may list its inputs in another order
        found = [in_order(f) for f in speed.functions(text, self.kind, *["applies"] * self.conditions)]
        self.patterns = {}
        self.before, self.after, self.applies = *found[:2], found[2] if self.conditions else None

    def shapes(self, sizes, batch=()):
        """What JAX needs to trace the rule for these sizes."""
        import jax

        found = []
        for shape in self.q.inputs.values():
            kind = np.dtype(bool) if bool in shape else np.dtype(np.int32) if int in shape else self.kind
            found.append(jax.ShapeDtypeStruct((*batch, *(s if isinstance(s, int) else sizes[s] for s in shape if s not in (bool, int))), kind))
        return found

    def names(self):
        return sorted({s for shape in self.q.inputs.values() for s in shape if isinstance(s, str)})

    def many(self, f, batches):
        import jax

        for _ in range(batches):
            f = jax.vmap(f)
        return f


def proof_of(text):
    """The name of the claim in claims/ that is the translation of this question and proved."""
    import translate

    plain = lambda x: x.replace(" (F := F)", "").replace("\r\n", "\n")  # noqa: E731  older claims leave this out
    claim = plain(translate.translate(text)[0])
    table = dict((name, verdict) for verdict, name in re.findall(r"\[?\*\*(Proved|Broken)\*\*\]?\((?:claims/)?(\w+)/", (HOME / "claims/README.md").read_text(encoding="utf-8")))
    for folder in sorted((HOME / "claims").iterdir()):
        if (folder / "Claim.lean").exists() and plain((folder / "Claim.lean").read_text(encoding="utf-8")) == claim:
            if table.get(folder.name) == "Proved" and (folder / "Proof.lean").exists():
                return folder.name
            raise ValueError(f"claims/{folder.name} isn't proved, so this rule can't be used")
    raise ValueError("claims/ has no claim that is the translation of this rule, so it can't be used. Get a proof first, see AGENTS.md")


def mark(x):
    """Something that is equal for two parameters only if they surely mean the same."""
    if x is None or isinstance(x, (bool, int, str)):
        return type(x).__name__, x
    if isinstance(x, float):
        return "float", np.float64(x).tobytes()
    if isinstance(x, (np.dtype, type)):
        return "kind", str(np.dtype(x)) if isinstance(x, np.dtype) or issubclass(x, np.generic) else x.__qualname__
    if isinstance(x, (tuple, list)):
        return type(x).__name__, *map(mark, x)
    if isinstance(x, dict):
        return "dict", *sorted((str(k), mark(v)) for k, v in x.items())
    if isinstance(x, (np.ndarray, np.generic)) or hasattr(x, "__array__") and hasattr(x, "dtype") and not unknown(x):
        try:
            x = np.asarray(x)
            return "table", str(x.dtype), x.shape, hashlib.sha256(x.tobytes()).hexdigest() if x.dtype != object else next(ONLY)
        except TypeError:
            return "only itself", next(ONLY)
    if hasattr(x, "eqns") or hasattr(getattr(x, "jaxpr", None), "eqns"):
        return steps_of(x)
    if type(x).__module__.startswith("jax") and re.search(r"Mode|Precision|DimensionNumbers|AccuracyMode|Algorithm", type(x).__name__):
        return type(x).__name__, str(x)
    return "only itself", next(ONLY)


def unknown(x):
    """A number that a program around this one will only know when it runs."""
    import jax

    return isinstance(x, jax.core.Tracer)


def steps_of(program):
    """The same for a whole traced program inside a step, such as the body of a loop."""
    graph, (steps, _) = Graph(), opened(program)
    inputs = [graph.input(v) for v in steps.invars]
    ends, names = graph.read(program, inputs), {}
    for k, ((node, _), v) in enumerate(zip(inputs, steps.invars)):
        names[node.at] = f"input {k} {kind_of(v)}"
    for at in sorted(graph.needed(ends)[0]):  # what a step is given always comes before it
        node = graph.nodes[at]
        if at not in names:
            given = [f"{names[x.at]}.{i}" for x, i in node.given]
            given = sorted(given) if node.name in SAME_BOTH_WAYS else given
            out = [kind_of_aval(x) for x in node.aval] if isinstance(node.aval, list) else kind_of_aval(node.aval)
            names[at] = hashlib.sha256(repr((node.form, given, out)).encode()).hexdigest()
    return "steps", tuple(kind_of(v) for v in steps.invars), tuple(f"{names[x.at]}.{i}" for x, i in ends)


def opened(program):
    """(the steps, their constants). Older versions of JAX keep these in two objects."""
    return getattr(program, "jaxpr", program), list(getattr(program, "consts", []))


def kind_of(v):
    return kind_of_aval(v.aval)


def kind_of_aval(x):
    return tuple(getattr(x, "shape", ())), str(getattr(x, "dtype", x))


def settled(e):
    """A step's parameters without what changes nothing about the result."""
    found = {k: v for k, v in e.params.items() if k not in ("weak_type", "name", "jvp_jaxpr_fun", "unroll", "_split_transpose")}
    if e.primitive.name == "scan":  # how many constants, kept values and rows go in and out. How the program groups them in Python doesn't matter
        found |= {k: tuple(len(part) for part in found[k].unpack()) for k in ("ft_in", "ft_out") if hasattr(found.get(k), "unpack")}
    if e.primitive.name == "dot_general" and found.get("preferred_element_type") is not None and np.dtype(found["preferred_element_type"]) == e.outvars[0].aval.dtype:
        found["preferred_element_type"] = None
    return found


class Node:
    def __init__(self, at, name, form, given, run=None, value=None, aval=None):
        self.at, self.name, self.form, self.given, self.run, self.value, self.aval = at, name, form, given, run, value, aval


class Graph:
    """A traced program in which the same step on the same numbers is only there once. So two calculations are the same if they end in the same place."""

    def __init__(self):
        self.nodes, self.known = [], {}

    def node(self, key, *rest, **more):
        if key not in self.known:
            self.known[key] = Node(len(self.nodes), *rest, **more)
            self.nodes.append(self.known[key])
        return self.known[key]

    def input(self, v):
        return self.node(("input", next(ONLY)), "input", None, (), aval=v.aval), 0

    def constant(self, x, aval):
        try:
            key = mark(np.asarray(x, aval.dtype)) if not unknown(x) else ("only itself", next(ONLY))
        except (TypeError, ValueError, AttributeError):
            key = "only itself", next(ONLY)
        return self.node(("constant", key), "constant", key, (), value=x, aval=aval), 0

    def read(self, program, given):
        """Adds a traced program whose inputs are these places, and gives the places of its results."""
        program, consts = opened(program)
        at = dict(zip(program.invars, given, strict=True)) | {v: self.constant(x, v.aval) for v, x in zip(program.constvars, consts, strict=True)}
        find = lambda v: self.constant(v.val, v.aval) if hasattr(v, "val") else at[v]  # noqa: E731
        for e in program.eqns:
            inputs, name = tuple(map(find, e.invars)), e.primitive.name
            inner = next((e.params[k] for k in ("jaxpr", "call_jaxpr", "fun_jaxpr") if k in e.params), None) if name in CALLS else None
            at |= zip(e.outvars, self.read(inner, inputs) if inner is not None else self.step(e, name, inputs), strict=True)
        return [find(v) for v in program.outvars]

    def step(self, e, name, inputs):
        params, out = settled(e), e.outvars[0].aval if e.outvars else None
        shape = self.shape
        if name == "copy" or name == "copy_p" or name == "convert_element_type" and shape(inputs[0])[1] == str(out.dtype):
            return [inputs[0]]
        form, given = (name, mark(params)), inputs
        if name in ("reshape", "squeeze", "expand_dims", "broadcast_in_dim") and params.get("dimensions") is None or name in ("squeeze", "broadcast_in_dim"):
            if np.prod(out.shape, dtype=int) == np.prod(shape(inputs[0])[0], dtype=int):  # the numbers stay in the same order
                while given[0][0].name == "reshape to":
                    given = given[0][0].given
                if tuple(out.shape) == shape(given[0])[0]:
                    return [given[0]]
                name, form = "reshape to", ("reshape to", tuple(out.shape))
        if name == "dot_general":
            form, given = self.multiply(params, inputs)
        order = tuple((x.at, i) for x, i in given)
        key = form, tuple(sorted(order)) if name in SAME_BOTH_WAYS else order, tuple(kind_of(v) for v in e.outvars)
        made = self.node(key, name, form, given, run=(e, inputs), aval=[v.aval for v in e.outvars])
        return [(made, i) for i in range(len(e.outvars))]

    def multiply(self, params, inputs):
        """A matrix multiply that reads turned tables directly, if the result keeps its order."""
        (sums, both), given = params["dimension_numbers"], list(inputs)
        sums, both = [list(x) for x in sums], [list(x) for x in both]
        for side in (0, 1):
            while given[side][0].name == "transpose":
                turned = given[side][0].run[0].params["permutation"]
                free = [turned[i] for i in range(len(turned)) if i not in sums[side] and i not in both[side]]
                if free != sorted(free):
                    break
                sums[side], both[side] = [turned[i] for i in sums[side]], [turned[i] for i in both[side]]
                given[side] = given[side][0].given[0]
        pairs = sorted(zip(*sums))
        rest = {k: v for k, v in params.items() if k != "dimension_numbers"}
        return ("dot_general", tuple((int(a), int(b)) for a, b in pairs), tuple(map(tuple, both)), mark(rest)), tuple(given)

    def shape(self, place):
        node, i = place
        aval = node.aval[i] if isinstance(node.aval, list) else node.aval
        return kind_of_aval(aval)

    def difference(self, a, b):
        """The first step at which two calculations of the same kind differ."""
        while True:
            (x, i), (y, j) = a, b
            inner = next(((v, w) for v, w in zip(x.given, y.given) if (v[0].at, v[1]) != (w[0].at, w[1])), None)
            if x.name != y.name or x.form != y.form or i != j or not inner:
                return f"`{y.name}`" if y.name != "constant" else "a number"
            a, b = inner

    def needed(self, outputs, swaps=()):
        """The steps that these results need, if the places in `swaps` are calculated from other places."""
        found, todo, seen = set(), list(outputs), set()
        while todo:
            node, i = todo.pop()
            if (node.at, i) in seen:
                continue
            seen.add((node.at, i))
            if (node.at, i) in swaps:
                todo += swaps[node.at, i][1]
            elif node.at not in found:
                found.add(node.at)
                todo += (*node.run[1], *node.given) if node.run else ()
        return found, seen


def fits(rule, graph, place, batches):
    """The places of the rule's inputs if the rule's old version ends here. Gives (places, sizes, batch) or None, or a reason if it was close."""
    import jax

    if rule.kind == np.float64 and not jax.config.jax_enable_x64:
        return None  # JAX only has 64-bit numbers if they're turned on, so no place can fit
    if batches not in rule.patterns:  # the rule's old version for some small sizes. Which ones doesn't matter here
        pattern, primes = Graph(), dict(zip(rule.names(), (5, 7, 11, 13, 17, 19, 23, 29)))
        traced = jax.make_jaxpr(rule.many(rule.before, batches))(*rule.shapes(primes, (2, 3)[:batches]))
        leaves = [pattern.input(v) for v in opened(traced)[0].invars]
        rule.patterns[batches] = leaves, *pattern.read(traced, leaves)
    leaves, end = rule.patterns[batches]
    tries = itertools.count()

    def match(old, new, have):
        """Every way to read `new` as `old`. Only the steps count here. Their parameters are compared afterwards."""
        if next(tries) > MOST_TRIES:
            return
        (a, i), (b, j) = old, new
        if a.name == "input":
            if a.at not in have:
                yield have | {a.at: new}
            elif (have[a.at][0].at, have[a.at][1]) == (b.at, j):
                yield have
            return
        if a.name != b.name or i != j or len(a.given) != len(b.given):
            return
        orders = [b.given, b.given[::-1]] if a.name in SAME_BOTH_WAYS else [b.given]
        for order in orders:
            found = [have]
            for x, y in zip(a.given, order):
                found = [new_ for old_ in found for new_ in match(x, y, old_)]
            yield from found

    reason = None
    for have in match(end, place, {}):
        places = [have.get(x.at) for x, _ in leaves]
        if None in places:
            reason = "an input of the rule isn't used in it"
            continue
        sizes, batch, wrong = {}, None, None
        for (name, shape), at in zip(rule.q.inputs.items(), places):
            dims, (real, kind) = [s for s in shape if s not in (bool, int)], graph.shape(at)
            wanted = "bool" if bool in shape else "int32" if int in shape else str(rule.kind)
            if kind != wanted:
                wrong = f"`{name}` is {kind} here, and the rule is about {wanted}"
            elif len(real) != batches + len(dims) or batch not in (None, real[:batches]):
                wrong = f"`{name}` has the sizes {real} here, which the rule's {tuple(dims)} doesn't fit"
            else:
                batch = real[:batches]
                for s, n in zip(dims, real[batches:]):
                    if sizes.setdefault(s, n) != n if isinstance(s, str) else s != n:
                        wrong = f"`{name}` has the sizes {real} here, which the rule's {tuple(dims)} doesn't fit"
        wrong = wrong or next((f"{k} is {v:,} here, and the rule is only proved up to {rule.sizes[k]:,}" for k, v in sizes.items() if rule.sizes.get(k) and v > rule.sizes[k]), None)
        wrong = wrong or ("a table without numbers" if 0 in (*sizes.values(), *(batch or ())) else None)
        if wrong:
            reason = wrong
            continue
        exact = graph.read(jax.make_jaxpr(rule.many(rule.before, batches))(*rule.shapes(sizes, batch or ())), places)
        if (exact[0][0].at, exact[0][1]) != (place[0].at, place[1]):
            reason = f"the steps look the same, but {graph.difference(exact[0], place)} differs"
            continue
        return places, sizes, batch or ()
    return reason


def plan(outputs, graph, rules):
    """Where which rule fits: ({place: (rule, inputs, batches)}, [what was found], [what was close])."""
    swaps, found, close = {}, [], []
    todo, looked = graph.needed(outputs)[1], set()
    while todo:
        at, i = max(todo)  # from the end to the start, so the largest place comes first
        looked.add((at, i))
        node = graph.nodes[at]
        for rule, batches in itertools.product(rules, range(MOST_BATCHES + 1)):
            if (at, i) in swaps or node.run is None:
                break
            got = fits(rule, graph, (node, i), batches)
            if isinstance(got, tuple):
                places, sizes, batch = got
                swaps[at, i] = rule, places, batches
                found.append({"rule": rule.name, "claim": rule.claim, "sizes": sizes, "times": int(np.prod(batch, dtype=int)), "checked when it runs": rule.conditions})
            elif got:
                close.append({"rule": rule.name, "why": got})
        todo = graph.needed(outputs, swaps)[1] - looked if (at, i) in swaps else todo - looked
    return swaps, found, close


def swapped(rule, batches, given):
    """The new version, if the rule's conditions hold for these numbers. Else the old one."""
    import jax
    import jax.numpy as jnp

    old, new = rule.many(rule.before, batches), rule.many(rule.after, batches)
    kind = jax.eval_shape(old, *given)
    same = lambda f: lambda *x: jnp.asarray(f(*x), kind.dtype)  # noqa: E731
    if jax.eval_shape(new, *given).shape != kind.shape:
        raise ValueError(f"{rule.name}: the new version gives a table of another size")
    if not rule.conditions:
        return same(new)(*given)
    return jax.lax.cond(jnp.all(rule.many(rule.applies, batches)(*given)), same(new), same(old), *given)


def rebuilt(traced, rules, said):
    """A function that does what this traced program does, with the rules put in. None if no rule fits. Also looks inside loops and branches."""
    import jax

    graph, (steps, _) = Graph(), opened(traced)
    inputs = [graph.input(v) for v in steps.invars]
    outputs = graph.read(traced, inputs)
    swaps, found, close = plan(outputs, graph, rules)
    needed, seen = graph.needed(outputs, swaps)
    inside = {}
    for at in sorted(needed):
        node = graph.nodes[at]
        for key in INSIDE.get(node.name, ()) if node.run else ():
            parts, deeper = node.run[0].params[key], {"found": [], "close": []}
            new = [other_inside(x, rules, deeper) for x in (parts if isinstance(parts, (tuple, list)) else [parts])]
            for x in deeper["found"]:
                x["inside"] = [node.name, *x.get("inside", [])]
            found, close = found + deeper["found"], close + deeper["close"]
            if any(x is not None for x in new):
                old = parts if isinstance(parts, (tuple, list)) else [parts]
                new = [x if y is None else y for x, y in zip(old, new)]
                inside.setdefault(at, {})[key] = type(parts)(new) if isinstance(parts, (tuple, list)) else new[0]
    said["found"] += found
    said["close"] += close
    if not swaps and not inside:
        return None
    places_at = {at: sorted(i for a, i in seen if a == at and (a, i) in swaps) for at, _ in seen}

    def run(*flat):
        values, done = {x.at: [v] for (x, _), v in zip(inputs, flat, strict=True)}, {}
        now = lambda place: done[place[0].at, place[1]] if (place[0].at, place[1]) in done else values[place[0].at][place[1]]  # noqa: E731
        for at in sorted(needed | set(places_at)):
            node = graph.nodes[at]
            if at in needed and node.run:
                e, given = node.run
                with e.ctx.manager:
                    out = e.primitive.bind(*map(now, given), **e.primitive.get_bind_params(e.params | inside.get(at, {})))
                values[at] = list(out) if e.primitive.multiple_results else [out]
            elif node.name == "constant":
                values[at] = [node.value if hasattr(node.value, "dtype") else jax.numpy.asarray(node.value, node.aval.dtype)]
            for i in places_at.get(at, ()):
                rule, places, batches = swaps[at, i]
                done[at, i] = swapped(rule, batches, [now(x) for x in places])
        return [now(x) for x in outputs]

    return run


def other_inside(program, rules, said):
    """The body of a loop or a branch with the rules put in, traced again. None if no rule fits."""
    import jax

    steps, _ = opened(program)
    run = rebuilt(program, rules, said)
    if run is None:
        return None
    kinds = [v.aval for v in steps.outvars]
    exact = lambda *x: [jax.lax.convert_element_type(y, k.dtype) if hasattr(k, "dtype") and y.dtype != k.dtype else y for y, k in zip(run(*x), kinds)]  # noqa: E731
    return jax.make_jaxpr(exact)(*(jax.ShapeDtypeStruct(v.aval.shape, v.aval.dtype, weak_type=getattr(v.aval, "weak_type", False)) for v in steps.invars))


def use(program, rules, report=None):
    """The same program with the rules in every place where they fit. `report` gets {"found": [...], "close": [...]} whenever it's traced."""
    import jax

    def rewritten(*args):
        flat, form = jax.tree.flatten(args)
        traced, shape = jax.make_jaxpr(lambda *x: program(*jax.tree.unflatten(form, x)), return_shape=True)(*flat)
        said, run = {"found": [], "close": []}, None
        if getattr(opened(traced)[0], "effects", None):
            said["close"].append({"rule": "all", "why": "the program does more than calculate, such as printing"})
        else:
            run = rebuilt(traced, rules, said)
        if report:
            report(said)
        return jax.tree.unflatten(jax.tree.structure(shape), run(*flat)) if run else program(*args)

    return rewritten


def in_words(x):
    lines = [f"{'CHANGED' if x['found'] else 'NOTHING CHANGED'}: {len(x['found'])} place{'s' * (len(x['found']) != 1)}"]
    for f in x["found"]:
        sizes = ", ".join(f"{k} = {v:,}" for k, v in f["sizes"].items())
        proof = f"proved in claims/{f['claim']}" if f["claim"] else "NOT PROVED"
        lines.append(f"  {f['rule']} ({proof}), {sizes or 'single numbers'}" + (f", {f['times']:,} times" if f["times"] > 1 else "")
                     + (f", inside a {' in a '.join(f['inside'])}" if f.get("inside") else "") + (". Its conditions are checked when the program runs" if f["checked when it runs"] else ""))  # fmt: skip
    for why in dict.fromkeys(f"  left alone, {c['rule']}: {c['why']}" for c in x["close"]):
        lines.append(why)
    return "\n".join(lines)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("program")
    parser.add_argument("rules", nargs="+")
    parser.add_argument("--time", action="store_true", help="also measure both programs, in turns")
    parser.add_argument("--here", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if os.environ.get("PROOFS_JAX") and not options.here:
        sys.exit(speed.elsewhere(os.environ["PROOFS_JAX"], [str(Path(__file__).resolve()), options.program, *options.rules, *["--time"] * options.time]))
    import jax

    try:
        rules = [Rule(Path(x)) for x in options.rules]
    except ValueError as error:
        raise SystemExit(f"NOT USED: {error}") from None
    spec = importlib.util.spec_from_file_location("program", options.program)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    given, said = jax.tree.map(jax.numpy.asarray, tuple(module.inputs())), []
    old, new = jax.jit(module.program), jax.jit(use(module.program, rules, said.append))
    a, b = jax.tree.leaves(old(*given)), jax.tree.leaves(new(*given))
    print(in_words(said[0]))
    with np.errstate(all="ignore"):
        apart = max(float(np.nanmax(np.abs(np.asarray(x, np.float64) - np.asarray(y, np.float64)), initial=0) / max(np.nanmax(np.abs(np.asarray(x, np.float64)), initial=0), 1e-300)) for x, y in zip(a, b))
    print(f"For the example inputs, the two programs are at most {apart:.2g} of the largest number apart.")
    if options.time and said[0]["found"]:
        taken = np.zeros((speed.TURNS, 2))
        for turn in range(speed.TURNS):
            for i in (0, 1) if turn % 2 else (1, 0):
                f, times, start = (old, new)[i], 0, time.perf_counter()
                while time.perf_counter() - start < speed.LEAST or not times:
                    jax.block_until_ready(f(*given))
                    times += 1
                taken[turn, i] = (time.perf_counter() - start) / times
        ratio = taken[:, 0] / taken[:, 1]
        print(f"{np.median(ratio):.2f}x as fast, between {ratio.min():.2f}x and {ratio.max():.2f}x in {speed.TURNS} turns. {np.median(taken[:, 0]) * 1e3:.4g} ms before, "
              f"{np.median(taken[:, 1]) * 1e3:.4g} ms after, on {jax.devices()[0].device_kind}.")  # fmt: skip


if __name__ == "__main__":
    main()
