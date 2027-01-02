"""The 60 digits of tools/digits.py against NumPy's 64 bits, for everything a question can say, and steps whose answers we know."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import search  # noqa: E402

SAME = """exp(x); exp2(x); log(abs(x) + 1); log2(abs(x) + 1); log(x); sqrt(x); square(x); tanh(x); tanh(x * 1e-20); sin(x); cos(x); floor(x); ceil(x)
sign(x); abs(x); -x; x / y; abs(x) ** y; x ** 3; x ** 2.0; 0 * x ** 0; x ** -1.0; clip(x, -1, 1); maximum(x, y); minimum(x, y); sum(x); mean(x)
mean(outer(x, y), axis=1); cumsum(x); cumsum(outer(x, y), axis=0); cumsum(outer(x, y), axis=1); prod(x); x @ y; outer(x, y) @ x
outer(x, y) @ outer(y, x); dot(x, y); dot(outer(x, y), x); einsum('i,j->ij', x, y); einsum('ij,jk->i', outer(x, y), outer(x, y)); argsort(x, kind='stable'); argmax(x)
x[argsort(x)]; max(outer(x, y), axis=1, keepdims=True); min(x); where(x > y, x, 0); triu(outer(x, y)); tril(outer(x, y)); pad(x, (1, 2)); tile(x, 2)
repeat(x, 2); stack([x, y]); concatenate([x, y]); diag(x); eye(3) * x[0]; isfinite(x); isinf(x); isnan(x - x); x.sum(); x.max(); x.mean(); x.T
reshape(x, (1, -1)); zeros_like(x) + x; full_like(x, 0.5) * x; arange(5) * 0.1; sum(outer(x, y), axis=(0, 1)); sum(outer(x, y), axis=-1)
exp(x - max(x)) / sum(exp(x - max(x))); all(x > y); any(x > y); ones(3) / 3; zeros(3) + x[0]; logical_and(x > 0, y > 0); float(x[0]) * y; (x > 0) * y
array([1, 2, 3]) / 2; array([x[0], 2.0]); sum(x * y); sum(outer(x, y) * y, axis=1); maximum(x, 0); x >= y; x == x; x != x; min(x) - max(y); full(3, 2) * x[1]"""
FINITE = "x // y; x % y; sin(floor(x * 4) * 2.0 ** 40); cos(floor(x * 4) * 2.0 ** 45)"  # not for infinity and NaN
QUESTION = "bits = 64\ninputs = {{'x': ('n',), 'y': ('n',)}}\ndef before(x, y): return {}\ndef after(x, y): return {}\n"


def test_same_as_numpy():
    random = np.random.default_rng(1)
    for formulas, kinds in ((SAME, 7), (FINITE, 4)):
        for formula in formulas.replace("\n", ";").split(";"):
            q = search.load(QUESTION.format(formula.strip(), "x"))
            for kind in range(kinds):
                x, y = random.normal(size=(2, 5)) * [1, 3, 10, 0.01][kind % 4]
                x, y = (np.round(x), np.round(y) + (formula in FINITE)) if kind == 3 else (x, y)
                x[:3] = {4: [np.inf, -np.inf, 1], 5: [np.nan, 0, -0.0], 6: [0, -0.0, 1]}.get(kind, x[:3])
                y[:3] = {4: [2, 3, np.inf], 5: [1, -0.0, 0], 6: [-np.inf, np.nan, 0]}.get(kind, y[:3])
                right, found = q.calculate(q.exact, "before", {"x": x, "y": y}), q.digits.work_out("before", {"x": x, "y": y}, 1e308)
                assert found, (formula, kind)
                assert found[0].shape == right.shape and np.allclose(found[0], right, rtol=1e-9, atol=1e-12, equal_nan=True), (
                    formula, x, y, right, found[0])  # fmt: skip


KNOWN = {  # formula, x: the right answer, or None if nobody can know it with a fixed number of digits
    ("sum(array([1e17, x, -1e17]))", 1): 1,
    ("log(sum(exp(array([x, x]))))", 65408): 65408 + np.log(2),
    ("ceil(x / 3)", 6): 2,
    ("x * 0.5 >= 1", 2): 1,
    ("x / 3 * 3 >= 1", 1): None,
    ("x * 0.1 >= 1", 10): None,
    ("log(exp(-x))", 1e30): None,  # too small even for these numbers
    ("1 / exp(-x)", 1e30): None,
    ("sin(x)", 1e22): -0.8522008497671888,
    ("x ** 0.5", -1): np.nan,
    ("(x + 1e-30) - x == 0", 1): 0,
}


def test_known():
    for (formula, x), right in KNOWN.items():
        q = search.load(f"bits = 64\ninputs = {{'x': ()}}\ndef before(x): return {formula}\ndef after(x): return x\n")
        found, doubt, _ = q.digits.work_out("before", {"x": np.float64(x)}, 1e308)
        assert np.isinf(doubt) or doubt > 0.5 if right is None else doubt < 1e-12 and np.isclose(found, right, rtol=1e-14, atol=0, equal_nan=True), (formula, x, found, doubt)


if __name__ == "__main__":
    test_same_as_numpy()
    test_known()
    print("60 digits give what 64 bits give, and know where the answer isn't certain.")
