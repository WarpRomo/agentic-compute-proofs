"""How much faster is the new version of a question on a real chip? JAX compiles both versions, and they run in turns.

    python tools/speed.py QUESTION.py --size n=4096 [--size m=64] [--on gpu]

The question is the same file that tools/search.py reads: `before` and `after` as small functions, with `bits` and `inputs`. Each
version is compiled as a whole, so the compiler can already do what it knows. What's left is the gain of the idea itself.

- Needs JAX (`pip install jax`, or `jax[cuda12]` for an NVIDIA GPU). If it lives in another Python, name that in PROOFS_JAX,
  for example PROOFS_JAX="wsl.exe /home/me/venv/bin/python".
- The inputs are random numbers that fit `applies`, the same for both.
- Both versions take turns, 15 times each. FASTER or SLOWER means that the middle times differ by 5% or more and that at least 12 of the 15 turns agree.
- It also says how far apart the two answers are for these inputs. That's no test: use the search for that.

A gain holds for these sizes, this chip and this compiler. A `for` becomes one real loop on the chip, and `a if test else b` becomes `where`.
"""

import argparse
import ast
import functools
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
TURNS, LEAST = 15, 0.02  # each measured part runs for at least this many seconds


class Loops(ast.NodeTransformer):
    """Turns `for` into one loop on the chip, `y[i] = v` into a changed copy, and `a if test else b` into where(test, a, b)."""

    def visit_FunctionDef(self, x):
        known = {a.arg for a in x.args.args}
        x.body = self.lines(x.body, known)
        return x

    def lines(self, body, known):
        out = []
        for x in body:
            if isinstance(x, (ast.While, ast.Break, ast.Continue)):
                raise ValueError(f"line {x.lineno}: {type(x).__name__.lower()} doesn't work here. Use where()")
            if isinstance(x, (ast.For, ast.If)):
                out += self.loop(x, known) if isinstance(x, ast.For) else self.branch(x, known)
                continue
            x = self.visit(x)
            if isinstance(x, ast.AugAssign) and isinstance(x.target, ast.Subscript):
                x = ast.Assign([x.target], ast.BinOp(x.target, x.op, x.value))
            if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Subscript):
                place, table = x.targets[0].slice, ast.unparse(x.targets[0].value)
                x = ast.parse(f"{table} = _put({table}, _places[{ast.unparse(place)}], {ast.unparse(x.value)})").body[0]
            known |= {n.id for n in ast.walk(x) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
            out.append(x)
        return out

    def kept(self, x, known):
        """What a loop or a branch changes, out of what was there before it."""
        if any(isinstance(y, ast.Return) for y in ast.walk(x)):
            raise ValueError(f"line {x.lineno}: a return inside doesn't work here")
        changed = {ast.unparse(n.value) if isinstance(n, ast.Subscript) else n.id for n in ast.walk(x) if isinstance(n, (ast.Name, ast.Subscript)) and isinstance(n.ctx, ast.Store)}
        if not changed & known:
            raise ValueError(f"line {x.lineno}: this changes nothing that existed before it")
        return ", ".join(sorted(changed & known)) + ","

    def branch(self, x, known):
        kept, out = self.kept(x, known), []
        for name, body in (("yes", x.body), ("no", x.orelse)):
            made = ast.parse(f"def _{name}{x.lineno}(_kept):\n    ({kept}) = _kept\n    return ({kept})")
            made.body[0].body[1:1] = self.lines(body, set(known))
            out += made.body
        return [*out, *ast.parse(f"({kept}) = _branch({ast.unparse(self.visit(x.test))}, _yes{x.lineno}, _no{x.lineno}, ({kept}))").body]

    def loop(self, x, known):
        if x.orelse:
            raise ValueError(f"line {x.lineno}: a loop with else doesn't work here")
        kept = self.kept(x, known)
        name = f"_step{x.lineno}"
        inner = self.lines(x.body, set(known))
        start = ast.parse(f"def {name}(_kept, _at):\n    ({kept}) = _kept\n    {ast.unparse(x.target)} = _at\n    return ({kept})")
        start.body[0].body[2:2] = inner
        return [*start.body, *ast.parse(f"({kept}) = _loop({name}, ({kept}), {ast.unparse(self.visit(x.iter))})").body]

    def visit_UnaryOp(self, x):
        self.generic_visit(x)
        return ast.Call(ast.Name("_not", ast.Load()), [x.operand], []) if isinstance(x.op, ast.Not) else x

    def visit_BoolOp(self, x):
        self.generic_visit(x)
        both = ast.Name("_and" if isinstance(x.op, ast.And) else "_or", ast.Load())
        return functools.reduce(lambda a, b: ast.Call(both, [a, b], []), x.values)

    def visit_Compare(self, x):
        self.generic_visit(x)
        if len(x.ops) == 1:
            return x
        sides = [x.left, *x.comparators]
        return self.visit_BoolOp(ast.BoolOp(ast.And(), [ast.Compare(a, [op], [b]) for a, op, b in zip(sides, x.ops, sides[1:])]))

    def visit_IfExp(self, x):
        self.generic_visit(x)
        return ast.Call(ast.Name("where", ast.Load()), [x.test, x.body, x.orelse], [])


def functions(text, kind, *also):
    """The question's two versions, calculating with JAX. With "applies", that one too."""
    import jax
    import jax.numpy as jnp
    import search

    def loop(step, kept, over):
        """What is kept has to stay the same kind of number in every step."""
        kept = tuple(jnp.asarray(x, None if hasattr(x, "dtype") else kind if isinstance(x, float) else None) for x in kept)

        def one(now, at):
            new = step(now, at)
            return tuple(jnp.broadcast_to(jnp.asarray(y, x.dtype), x.shape) for x, y in zip(now, new, strict=True)), None

        return jax.lax.scan(one, kept, over)[0]

    def branch(test, yes, no, kept):
        """Only one of the two sides is calculated."""
        kept = tuple(map(jnp.asarray, kept))
        same = lambda side: lambda now: tuple(jnp.broadcast_to(jnp.asarray(y, x.dtype), x.shape) for x, y in zip(now, side(now), strict=True))  # noqa: E731
        return jax.lax.cond(test, same(yes), same(no), kept)

    search.only_calculates(text)  # refuses everything but calculating
    names = {x: getattr(jnp, x) for x in search.WORDS if hasattr(jnp, x)} | {"inf": jnp.inf, "nan": jnp.nan, "__builtins__": search.PYTHON}
    names |= {"_np": jnp, "np": jnp, "_shape": jnp.shape, "_size": jnp.size, "_float": lambda x: x, "_int": lambda x: x.astype(int) if hasattr(x, "astype") else int(x)}
    names |= {"_changed": lambda old, new: new, "_loop": loop, "_branch": branch, "_and": jnp.logical_and, "_or": jnp.logical_or, "_not": jnp.logical_not, "_put": lambda table, at, x: table.at[at].set(x), "_places": np.s_,
              "range": jnp.arange, "zip": lambda *tables: tables, "enumerate": lambda x: (jnp.arange(len(x)), x)}  # fmt: skip
    for make in ("zeros", "ones"):
        names[make] = functools.partial(getattr(jnp, make), dtype=kind)
    exec(search.compiled(Loops().visit(search.read(text))), names)  # noqa: S102
    return tuple(jax.jit(names[x]) for x in ("before", "after", *also))


def example(q, sizes, random, tries=60):
    """Random inputs of these sizes that fit `applies`."""
    kind = {16: np.float16, 32: np.float32, 64: np.float64}[q.bits]
    for at in range(tries):
        given = {}
        for name, shape in q.inputs.items():
            dims = [s if isinstance(s, int) else sizes[s] for s in shape if s not in (bool, int)]
            if shape and shape[-1] in (bool, int):
                given[name] = np.asarray(random.random(dims) < 0.5 if shape[-1] is bool else random.integers(0, 5, dims))
                continue
            x = [random.normal(size=dims), random.random(dims), random.random(dims) + 1][at % 3]
            given[name] = np.asarray(x * 10.0 ** -(at // 15)).astype(kind)
        if "applies" not in q.exact or bool(np.all(q.calculate(q.exact, "applies", given))):
            return given
    raise ValueError(f"no random input fits `applies`, in {tries} tries")


def measure(text, sizes, device=None):
    """{"gain", "turns", "times", "apart", ...} for this question on this chip."""
    import jax
    import search

    q = search.load(text)
    if isinstance(q.bits, str):
        raise ValueError("this only times numbers with a fraction so far")
    if q.bits == 64:
        jax.config.update("jax_enable_x64", True)
    missing = {s for shape in q.inputs.values() for s in shape if isinstance(s, str)} - set(sizes)
    if missing:
        raise ValueError(f"give a size for {', '.join(sorted(missing))}, such as --size {sorted(missing)[0]}=1024")
    chip = (jax.devices(device) if device else jax.devices())[0]
    given = {k: jax.device_put(v, chip) for k, v in example(q, sizes, np.random.default_rng(0)).items()}
    versions = functions(text, {16: np.float16, 32: np.float32, 64: np.float64}[q.bits])
    answers = [np.asarray(f(**given), np.float64) for f in versions]  # this compiles them, too
    if answers[0].shape != answers[1].shape:
        raise ValueError(f"`before` gives a table of {answers[0].shape} and `after` one of {answers[1].shape}")

    def run(f, times):
        start = time.perf_counter()
        for _ in range(times):
            found = f(**given)
        found.block_until_ready()
        return (time.perf_counter() - start) / times

    often = []
    for f in versions:
        times = 1
        while (took := run(f, times) * times) < LEAST and times < 100000:
            times = min(100000, max(times * 2, int(times * LEAST / max(took, 1e-7) * 1.2)))
        often.append(times)
    taken = np.zeros((TURNS, 2))
    for turn in range(TURNS):
        for i in (0, 1) if turn % 2 else (1, 0):  # so that neither always goes first
            taken[turn, i] = run(versions[i], often[i])
    ratio = taken[:, 0] / taken[:, 1]
    gain, size = float(np.median(ratio)), np.max(np.abs(answers[0]), initial=0)
    faster, slower = int(np.sum(ratio > 1)), int(np.sum(ratio < 1))
    verdict = "faster" if gain >= 1.05 and faster >= 12 else "slower" if gain <= 1 / 1.05 and slower >= 12 else "no clear difference"
    with np.errstate(all="ignore"):
        apart = float(np.max(np.abs(answers[0] - answers[1]), initial=0) / size) if size else 0.0
    return {"verdict": verdict, "gain": round(gain, 3), "from": round(float(ratio.min()), 3), "to": round(float(ratio.max()), 3), "turns faster": faster,
            "before, ms": float(f"{np.median(taken[:, 0]) * 1e3:.4g}"), "after, ms": float(f"{np.median(taken[:, 1]) * 1e3:.4g}"), "apart": apart,
            "sizes": sizes, "bits": q.bits, "chip": chip.device_kind, "compiler": f"JAX {jax.__version__}"}  # fmt: skip


def in_words(x):
    if x["verdict"] == "error":
        return f"ERROR: {x['problem']}"
    head = {"faster": f"FASTER: {x['gain']:.2f}x", "slower": f"SLOWER: {x['gain']:.2f}x"}.get(x["verdict"], f"NO CLEAR DIFFERENCE: {x['gain']:.2f}x")
    sizes = ", ".join(f"{k} = {v:,}" for k, v in x["sizes"].items())
    return (f"{head}, between {x['from']:.2f}x and {x['to']:.2f}x in {TURNS} turns. {x['before, ms']:g} ms before, {x['after, ms']:g} ms after.\n"
            f"{x['chip']}, {x['compiler']}, {x['bits']}-bit numbers, {sizes or 'single numbers'}.\n"
            f"For these inputs the two answers are at most {x['apart']:.2g} of the largest one apart. That's no test of the idea.")  # fmt: skip


def elsewhere(python, arguments):
    """Run this file in another Python, which may be in WSL and then has other names for folders."""
    words = shlex.split(python)
    if "wsl" in Path(words[0]).name.lower():
        place = lambda p: f"/mnt/{p[0].lower()}{p[2:]}" if p[1:2] == ":" else p  # noqa: E731
        arguments = [place(Path(x).resolve().as_posix()) if Path(x).is_file() else x for x in arguments]
    here = {k: v for k, v in os.environ.items() if k != "PROOFS_JAX"} | {"MSYS_NO_PATHCONV": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([*words, *arguments, "--here"], capture_output=True, text=True, encoding="utf-8", env=here, stdin=subprocess.DEVNULL)
    print(done.stdout or f"ERROR: {done.stderr.strip()[-800:]}", end="" if done.stdout else "\n")
    return done.returncode


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--size", action="append", default=[], metavar="n=4096")
    parser.add_argument("--on", choices=("cpu", "gpu"), help="without it, what JAX takes first")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--here", action="store_true", help="don't look at PROOFS_JAX. It adds this itself, since the other Python may read the same settings")
    options = parser.parse_args()
    if os.environ.get("PROOFS_JAX") and not options.here:
        return elsewhere(os.environ["PROOFS_JAX"], [str(Path(__file__).resolve()), *sys.argv[1:]])
    try:
        sizes = {k: int(v) for k, v in (x.split("=") for x in options.size)}
        found = measure(Path(options.question).read_text(encoding="utf-8"), sizes, options.on)
    except ModuleNotFoundError as problem:
        found = {"verdict": "error", "problem": f"{problem}. This needs JAX: pip install jax"}
    except (ArithmeticError, AttributeError, LookupError, NameError, RuntimeError, SyntaxError, TypeError, ValueError) as problem:
        found = {"verdict": "error", "problem": f"{type(problem).__name__}: {str(problem)[:600]}"}
    print(json.dumps(found, ensure_ascii=False) if options.json else in_words(found))
    return 2 if found["verdict"] == "error" else 0


if __name__ == "__main__":
    sys.exit(main())
