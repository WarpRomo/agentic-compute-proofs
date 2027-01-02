"""tools/rewrite.py has to put a proved rule in where it fits, leave every near miss alone, and never change an answer by more than rounding.
Needs JAX. `python tests/test_rewrite.py` uses the Python that PROOFS_JAX names, if it's set."""

import os
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "tools"), str(HERE)]
import rewrite  # noqa: E402
import speed  # noqa: E402

inf, nan = np.inf, np.nan
# Not proved, and only for this test. They have what the proved rules don't: matrix multiplies, sums along one direction, numbers from sizes, and inputs in another order
MATRIX = "bits = 32\ninputs = {'q': ('n', 'd'), 'k': ('m', 'd')}\ndef before(q, k):\n    s = q @ k.T\n    return s / sum(s, axis=1, keepdims=True)\ndef after(q, k): return (q @ k.T) * (1 / sum(q @ k.T, axis=1, keepdims=True))\n"
ORDER = "bits = 32\ninputs = {'x': ('n',), 'a': ()}\ndef applies(a, x): return a > 0\ndef before(a, x): return x * a - arange(len(x)) * 1.0\ndef after(a, x): return a * x - arange(len(x)) * 1.0\n"


def run(program, rules, *given):
    """(the report, the old answer, the new answer), both compiled."""
    import jax

    said = []
    old, new = jax.jit(program)(*given), jax.jit(rewrite.use(program, rules, said.append))(*given)
    for a, b in zip(jax.tree.leaves(old), jax.tree.leaves(new), strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype, (a.shape, b.shape, a.dtype, b.dtype)
        rough = {"float16": 2e-2, "float32": 1e-4, "float64": 1e-9}.get(str(a.dtype), 0)
        assert np.allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), rtol=rough, atol=rough, equal_nan=True), (said, a, b)
    return said[0], old, new


def changed(program, rules, *given, times=1, places=1):
    said = run(program, rules, *given)[0]
    assert len(said["found"]) == places and all(x["times"] == times for x in said["found"]), (program.__name__, said)
    return said


def left(program, rules, *given, why=""):
    said = run(program, rules, *given)[0]
    assert not said["found"] and (not why or any(why in x["why"] for x in said["close"])), (program.__name__, said)


def test_rules():
    """Only a proved rule is taken."""
    for name, claim in (("skip_masked", "skip_masked_asked"), ("divide_at_the_end", "divide_at_the_end"), ("softmax_of_half_squared", "softmax_of_half_squared")):
        assert rewrite.Rule(HERE / f"questions/{name}.py").claim == claim
    text = (HERE / "questions/divide_at_the_end.py").read_text(encoding="utf-8")
    for other in (text.replace("65000", "65001"), text.replace('"n": 2048', '"n": 4096'), text.replace("plain / total", "plain / total + 0", 1), MATRIX):
        try:
            rewrite.Rule(other)
        except ValueError as error:
            assert "no claim" in str(error), error
            continue
        raise AssertionError("a rule without a proof was taken")


def test_average():
    """A proved rule in programs that were written apart from it. Each near miss differs in one thing."""
    import jax
    import jax.numpy as jnp

    rule, random = [rewrite.Rule(HERE / "questions/divide_at_the_end.py")], np.random.default_rng(0)
    table = lambda *size, kind=np.float16: jnp.asarray(random.normal(size=size), kind)  # noqa: E731

    def average(s, v, *, top=jnp.max, bottom=jnp.sum, more=0.0, end=jnp.sum):
        w = jnp.exp(s - top(s))
        return end(w / (bottom(w) + more if more else bottom(w)) * v)

    def other_order(s, v):
        w = jnp.exp(s - jnp.max(s))
        return jnp.sum(v * (w / jnp.sum(w)))

    def inside(s, v):
        """In the middle of a larger program, with other things before and after, and with one of its steps also used elsewhere."""
        scores = jnp.tanh(s) * 3
        w = jnp.exp(scores - jnp.max(scores))
        return {"answer": jnp.sum(w / jnp.sum(w) * (v + 1)) * 2, "weights": w}

    def twice(s, v):
        return average(s, v) + average(v, s)

    def no_shift(s, v):
        return jnp.sum(jnp.exp(s) / jnp.sum(jnp.exp(s)) * v)

    def other_sum(s, v):
        w = jnp.exp(s - jnp.max(s))
        return jnp.sum(w / jnp.sum(w * 2) * v)

    def other_place(s, v):
        w = jnp.exp(s - jnp.max(v))
        return jnp.sum(w / jnp.sum(w) * v)

    s, v = table(300), table(300)
    said = changed(average, rule, s, v)
    assert said["found"][0]["claim"] == "divide_at_the_end" and said["found"][0]["sizes"] == {"n": 300}
    changed(other_order, rule, s, v)
    changed(inside, rule, s, v)
    changed(twice, rule, s, v, places=2)
    changed(jax.jit(average), rule, s, v)
    changed(jax.vmap(average), rule, table(7, 50), table(7, 50), times=7)
    changed(jax.vmap(jax.vmap(average)), rule, table(3, 5, 20), table(3, 5, 20), times=15)
    changed(average, rule, table(2048), table(2048))
    left(average, rule, table(2049), table(2049), why="only proved up to 2,048")
    left(average, rule, table(300, kind=np.float32), table(300, kind=np.float32))  # JAX adds up 16-bit numbers in 32 bits, so these are other steps
    for near in (no_shift, other_sum, other_place, lambda s, v: average(s, v, top=jnp.min), lambda s, v: average(s, v, bottom=jnp.max), lambda s, v: average(s, v, more=1e-3),
                 lambda s, v: average(s, v, end=jnp.mean), lambda s, v: average(s, v, end=jnp.max)):  # fmt: skip
        left(near, rule, s, v)
    left(jax.vmap(average, (0, None)), rule, table(7, 50), table(50))  # the values are shared, and that isn't the rule
    for strange in ([inf, 1, 2], [-inf, -inf, -inf], [nan, 1, 2], [1, 2, -inf]):
        for values in ([1, 2, 3], [inf, 1, 2], [0, -inf, inf]):
            changed(average, rule, jnp.asarray(strange, np.float16), jnp.asarray(values, np.float16))


def test_conditions():
    """The rule needs finite values and a positive scale. Where that doesn't hold, the old version has to run."""
    import jax
    import jax.numpy as jnp

    rule, random = [rewrite.Rule(HERE / "questions/skip_masked.py")], np.random.default_rng(1)

    def attention(score, hidden, value, shift, scale, start=0.0, turned=False, late=False):
        def one(total, x):
            s, h, v = x
            h = ~h if turned else h
            s = jnp.where(h, -jnp.inf, s)
            return total + jnp.exp(s * scale + shift if late else (s + shift) * scale) * v, None

        return jax.lax.scan(one, jnp.asarray(start, value.dtype), (score, hidden, value))[0]

    # The rule's own way to write it, as JAX sees it. A scan is only found as a whole
    own = speed.functions(rule[0].text, np.float64)[0]
    program = lambda *x: jnp.sin(own(*x)) + 1  # noqa: E731
    n = 40
    score, hidden, value = random.normal(size=n), random.random(n) < 0.5, random.normal(size=n)
    assert changed(program, rule, score, hidden, value, 0.5, 2.0)["found"][0]["checked when it runs"]
    for spoil in (inf, -inf, nan):
        for at in (np.flatnonzero(hidden)[0], np.flatnonzero(~hidden)[0]):
            strange = value.copy()
            strange[at] = spoil
            changed(program, rule, score, hidden, strange, 0.5, 2.0)
            old, new = run(own, rule, score, hidden, strange, 0.5, 2.0)[1:]
            assert np.isnan(old) == np.isnan(new) and (not hidden[at] or np.isnan(new)), "the old version has to run here"
    for shift, scale in ((0.5, -1.0), (0.5, 0.0), (inf, 1.0), (nan, 1.0), (0.5, inf), (0.5, nan)):
        changed(program, rule, score, hidden, value, shift, scale)
    def like_it(score, hidden, value, shift, scale, *, hide=-np.inf, start=0.0):
        """The same loop, written apart from the rule."""
        def one(kept, x):
            s, h, v = x
            return (kept[0] + jnp.exp((jnp.where(h, hide, s) + shift) * scale) * v,), None

        return jax.lax.scan(one, (jnp.asarray(start, value.dtype),), (score, hidden, value))[0][0]

    print("       a loop that was written apart from the rule:", run(like_it, rule, score, hidden, value, 0.5, 2.0)[0])
    left(lambda *x: like_it(*x, hide=-1e9), rule, score, hidden, value, 0.5, 2.0)
    left(lambda *x: like_it(*x, start=1.0), rule, score, hidden, value, 0.5, 2.0)
    for other in ({"start": 1.0}, {"turned": True}, {"late": True}):
        left(lambda *x, other=other: attention(*x, **other), rule, score, hidden, value, 0.5, 2.0)


def test_tables():
    """Matrix multiplies, directions and sizes, with rules that are only for this test."""
    import jax
    import jax.numpy as jnp

    rule, random = [rewrite.Rule(MATRIX, unproved=True)], np.random.default_rng(2)
    table = lambda *size: jnp.asarray(random.random(size) + 0.5, np.float32)  # noqa: E731
    q, k = table(6, 4), table(5, 4)

    def plain(q, k):
        s = q @ k.T
        return s / s.sum(axis=-1, keepdims=True)

    def einsum(q, k):
        s = jnp.einsum("nd,md->nm", q, k)
        return s / jnp.sum(s, 1)[:, None]

    def wrong_direction(q, k):
        s = q @ k.T
        return s / s.sum(axis=0, keepdims=True)

    def scaled(q, k):
        s = q @ k.T
        return s / (s * 2).sum(axis=1, keepdims=True)

    def wrong_result(q, k):
        s = q @ k.T
        return s / s.sum(axis=1)[None, :]  # only possible if n = m

    for good in (plain, einsum):
        assert changed(good, rule, q, k)["found"][0]["sizes"] == {"n": 6, "d": 4, "m": 5}
        changed(good, rule, q, q)
        changed(jax.vmap(good), rule, table(3, 6, 4), table(3, 5, 4), times=3)
    for near in (wrong_direction, scaled):
        left(near, rule, q, k)
    for near in (wrong_direction, wrong_result):
        left(near, rule, q, q)
        left(near, rule, q, table(6, 4))
    left(plain, rule, np.asarray(q, np.float16), np.asarray(k, np.float16))
    left(lambda q, k: plain(q, k.T), rule, table(4, 4), table(4, 4))  # `k` is turned, so this is another matrix multiply
    for sizes in ((1, 5, 4), (6, 1, 4), (6, 5, 1), (1, 1, 1)):
        n, m, d = sizes
        run(plain, rule, table(n, d), table(m, d))  # found or not, the answer has to be right

    order, x = [rewrite.Rule(ORDER, unproved=True)], table(9)
    changed(lambda x, a: a * x - jnp.arange(9) * 1.0, order, x, np.float32(2))
    left(lambda x, a: a * x - jnp.arange(1, 10) * 1.0, order, x, np.float32(2))
    left(lambda x, a: a * x - jnp.arange(9) * 2.0, order, x, np.float32(2))
    left(lambda x, a: a * x + jnp.arange(9) * 1.0, order, x, np.float32(2))


def test_programs():
    """What the rest of a program may do."""
    import jax
    import jax.numpy as jnp

    rule, random = [rewrite.Rule(MATRIX, unproved=True)], np.random.default_rng(3)
    w, x, y = (jnp.asarray(random.random(s) + 0.5, np.float32) for s in ((8, 8), (6, 8), (5, 8)))

    def match(q, k):
        s = q @ k.T
        return s / s.sum(axis=1, keepdims=True)

    def model(weights, x, y):
        """Layers, a loop, a random number, a custom gradient, and a table from outside."""
        h = jax.nn.relu(x @ weights["first"]) + w[:6] * 0.1
        h, _ = jax.lax.scan(lambda h, _: (jnp.tanh(h @ weights["first"]) + 1.5, h[0]), h, None, length=3)
        noise = jax.random.uniform(jax.random.key(0), h.shape) * 0.01
        return match(h + noise, y), jax.nn.softmax(h)

    weights = {"first": w}
    changed(model, rule, weights, x, y)
    loss = lambda weights, x, y: jnp.sum(model(weights, x, y)[0][:, 0] ** 2)  # noqa: E731
    run(jax.grad(loss), rule, weights, x, y)

    def layers(weights, x, y):
        """A stack of layers in a loop, as most models have it, with the rule's place in every layer and in one branch."""
        def layer(h, w):
            h = match(h @ w, y) @ y + 1
            return jax.lax.cond(h[0, 0] > 1.2, lambda h: match(h, h) @ h, lambda h: h * 0.5 + 1, h), h.sum()

        return jax.lax.scan(layer, x, weights)

    stack = jnp.stack([w, w * 0.5, w + 0.1])
    said = changed(layers, rule, stack, x, y, places=2)
    assert sorted(x["inside"] for x in said["found"]) == [["scan"], ["scan", "cond"]], said
    run(jax.grad(lambda *x: layers(*x)[0].sum()), rule, stack, x, y)
    after = jax.grad(lambda *x: rewrite.use(layers, rule)(*x)[0].sum())(stack, x, y)
    assert np.allclose(after, jax.grad(lambda *x: layers(*x)[0].sum())(stack, x, y), rtol=1e-3, atol=1e-5)
    counting = lambda x, y: jax.lax.while_loop(lambda s: s[0] < 3, lambda s: (s[0] + 1, match(s[1], y) @ y + 1), (0, x))  # noqa: E731
    assert changed(counting, rule, x, y)["found"][0]["inside"] == ["while"]
    printing = lambda q, k: (jax.debug.print("hello"), match(q, k))[1]  # noqa: E731
    left(printing, rule, x, y, why="more than calculate")
    outer = jax.jit(lambda x, y: rewrite.use(lambda x: match(x, y), rule)(x) + 1)  # `y` comes from a program around it
    assert np.allclose(outer(x, y), match(x, y) + 1, rtol=1e-5)
    left(lambda x, y: x + 1, rule, x, y)


CHANGES = [(r"\+", "-"), (r"-", "+"), (r" \* ", " + "), (r" / ", " * "), (r"axis=0", "axis=1"), (r"axis=-1", "axis=0"), (r"axis=1", "axis=0"), (r"\bmax\(", "min("), (r"\bmin\(", "max("), (r"\bsum\(", "mean("),
           (r"\bmean\(", "sum("), (r"\bexp\(", "exp2("), (r"\bx\b", "y"), (r"\by\b", "x"), (r"\ba\b", "b"), (r"\bb\b", "a"), (r"\bp\b", "m.T"), (r"\bm\b", "p.T"), (r"\bp\b", "m"), (r"1:", ":-1"), (r":-1", "1:"),
           (r"::-1", ":"), (r"\[0\]", "[-1]"), (r"\[-1\]", "[0]"), (r"<", "<="), (r">", ">="), (r"==", "!="), (r"&", "|"), (r"~", ""), (r"\btril\b", "triu"), (r"\btriu\b", "tril"), (r"2\.0", "2.5"), (r"2\.5", "2.0"),
           (r"0\.5", "0.25"), (r"\b1\b", "2"), (r"\b2\b", "3"), (r"-0\.0", "0.0"), (r"maximum", "minimum"), (r"\.T", ""), (r"cumsum\(", "("), (r"keepdims=True", "keepdims=False"), (r"zeros", "ones"), (r"square", "abs")]  # fmt: skip


def test_random(count=600, seed=0):
    """Takes one random program as the rule and looks for it in another that mostly differs in one place. Where the tool finds it, the rule's own version then runs.
    So if it took something else for the rule, the answers would differ."""
    import random
    import re

    import jax
    import test_random as writes

    warnings.simplefilter("ignore", SyntaxWarning)
    make, pick, numbers = writes.Questions(seed), random.Random(seed), np.random.default_rng(seed)
    same = other = missed = part = 0
    while same + part + other + missed < count:
        head, body = make.question().replace("\nafter = before\n", "\n").split("):\n", 1)
        places = [(p, new) for p, new in CHANGES for _ in re.finditer(p, body)]
        if not places:
            continue
        changed_ = body
        if pick.random() < 0.8:
            pattern, new = pick.choice(places)
            at = pick.choice(list(re.finditer(pattern, body)))
            changed_ = body[: at.start()] + new + body[at.end() :]
        used = [x for x in writes.INPUTS if re.search(rf"\b{x}\b", body) and re.search(rf"\b{x}\b", changed_)]
        if not used or any(re.search(rf"\b{x}\b", body + changed_) for x in writes.INPUTS if x not in used):
            continue
        given = "{" + ", ".join(f"'{x}': ({''.join(f'{s.__name__ if s is bool else repr(s)}, ' for s in writes.INPUTS[x])})" for x in used) + "}"
        texts = [f"bits = 64\ninputs = {given}\ndef before({', '.join(used)}):\n{x}\nafter = before\n" for x in (body, changed_)]
        try:
            inputs = [[values[x] for x in used] for _, values in (writes.given(numbers) for _ in range(6))]
            rule, program, said = rewrite.Rule(texts[0], unproved=True), speed.functions(texts[1], np.float64)[0], []
            in_order = lambda *x: program(**dict(zip(used, x)))  # noqa: E731
            rule.before(*inputs[0])
            jax.eval_shape(rewrite.use(in_order, [rule], said.append), *inputs[0])
        except (ArithmeticError, AttributeError, IndexError, NameError, NotImplementedError, TypeError, ValueError, AssertionError, SyntaxError):
            continue  # not a program that JAX can run
        graph, traced = rewrite.Graph(), jax.make_jaxpr(rule.before)(*inputs[0])
        places = [graph.input(v) for v in traced.invars]
        [end] = graph.read(traced, places)
        if end[0].run is None or any(x.at not in graph.needed([end])[0] for x, _ in places):
            continue  # it gives back an input, or doesn't use one
        if not said[0]["found"]:
            missed, other = missed + (body == changed_), other + (body != changed_)
            continue
        same, part = same + (body == changed_), part + (body != changed_)
        for x in inputs:
            try:
                b = np.asarray(jax.jit(rewrite.use(in_order, [rule]))(*x), np.float64)
                c = np.asarray(in_order(*x), np.float64)
            except (IndexError, TypeError, ValueError):
                continue  # only these sizes don't work
            assert c.shape == b.shape and np.allclose(c, b, rtol=1e-9, atol=1e-9, equal_nan=True), (texts, x, c, b)
    assert same > 4 * missed and part > count / 20 and other > count / 4, (same, part, other, missed)
    print(f"       Random programs: {same} of {same + missed} were found in themselves. Of {part + other} that differ in one place, {part} still have the rule in them.")
    print("       All gave the same answers as before.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if os.environ.get("PROOFS_JAX") and "--here" not in sys.argv:
        sys.exit(speed.elsewhere(os.environ["PROOFS_JAX"], [str(Path(__file__).resolve())]))
    import jax

    failed = 0
    for test in (test_rules, test_average, test_conditions, test_tables, test_programs, test_random):
        try:
            jax.config.update("jax_enable_x64", test in (test_conditions, test_random))  # their rules are about 64-bit numbers
            test()
            print("ok    ", test.__name__, flush=True)
        except Exception:
            import traceback

            failed += 1
            print("FAILED", test.__name__, traceback.format_exc()[-1800:], flush=True)
    if failed:
        sys.exit(1)
    print("Proved rules go in where they fit, near misses are left alone, and the answers stay the same.")
