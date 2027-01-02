"""bridge/masks.py has to refuse a hidden key that is combined with something the proof doesn't allow. Needs tinygrad, like bridge/check.py."""

import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bridge"))
import masks  # noqa: E402
from tinygrad import Tensor, dtypes  # noqa: E402

INF = float("inf")


def right(x):
    """Is one of these numbers infinite or NaN? As the pass writes it."""
    return x.isfinite().logical_not().any(-1).contiguous().any().contiguous()


def says(change_score, change_weight, tested=(), dtype=dtypes.float, test=right, join=None):
    """What our check says, if the numbers in `tested` were tested for infinity and NaN."""
    score, value, other = (Tensor.empty(4, dtype=dtype) for _ in range(3))
    hidden, numbers = Tensor.empty(4, dtype=dtypes.bool), {"value": value, "other": other}
    top = hidden.where(score, -INF)
    body = change_weight(change_score(top, numbers).exp2(), numbers)
    mask = next(u for u in top.uop.toposort() if u.op is masks.Ops.WHERE).src[0]._broadcast_to((4,))
    bad = [test(numbers[x].uop) for x in tested]
    needed = mask
    if bad:
        joined = functools.reduce(join or (lambda a, b: a | b), bad)
        needed = masks.UOp(masks.Ops.OR, src=(mask, joined.contiguous()._broadcast_to((4,))))
    listen = masks.Listen.__new__(masks.Listen)
    listen.flags = 0
    try:
        listen.finite(None, body.uop, needed)
    except masks.CantSay as why:
        return str(why)
    return "accepted"


def same(x, _):
    return x


VALUE = ["value"]
FINE = [
    (same, lambda w, n: w * n["value"], VALUE),
    (lambda s, _: s * 0.125, lambda w, n: w * n["value"], VALUE),
    (lambda s, n: s + n["other"], lambda w, n: w * n["value"], ["value", "other"]),
    (lambda s, _: s + -3, lambda w, n: w * -2 * n["value"], VALUE),  # a weight may become -0
]
REFUSED = [
    (same, lambda w, n: w * n["value"], [], "never tested"),
    (lambda s, _: s * -1, lambda w, n: w * n["value"], VALUE, "isn't positive"),
    (lambda s, _: s * 0, lambda w, n: w * n["value"], VALUE, "isn't positive"),
    (lambda s, n: s * n["other"], lambda w, n: w * n["value"], ["value", "other"], "may be negative"),
    (lambda s, _: s + INF, lambda w, n: w * n["value"], VALUE, "infinite"),
    (same, lambda w, n: w * INF * n["value"], VALUE, "infinite"),
    (same, lambda w, n: w + n["value"], VALUE, "added to a weight"),
]


WRONG_TESTS = [
    lambda x: x.isfinite().logical_not().all(-1).contiguous().all().contiguous(),  # only if all are bad
    lambda x: x.isfinite().any(-1).contiguous().any().contiguous(),  # if any is fine
    lambda x: right(x) & right(x).const_like(False),
    lambda x: x.isnan().any(-1).contiguous().any().contiguous(),
    lambda x: x.isfinite().logical_not()[:2].any(-1).contiguous().any().contiguous() if hasattr(x, "__getitem__") else right(x).logical_not(),
]


def test_factors():
    for *parts, tested in FINE:
        assert (found := says(*parts, tested)) == "accepted", (FINE.index((*parts, tested)), found)
    for *parts, tested, why in REFUSED:
        assert why in (found := says(*parts, tested)), (why, found)
    for test in WRONG_TESTS:
        assert "never tested" in (found := says(*FINE[0], test=test)), found
    assert "never tested" in says(*FINE[2], join=lambda a, b: a & b)
    words, many = masks.Words(), masks.UOp.range(40, 0)
    assert words.place(many * 16) == ["mul", ["loop", 1, 40], ["num", 16]]
    for narrow in ((many * 16).cast(dtypes.uint8), many.cast(dtypes.uint8) * masks.UOp.const(16).cast(dtypes.uint8), (many + -1).cast(dtypes.uint32)):
        try:
            words.place(narrow)
        except masks.CantSay as why:
            assert "may not fit" in str(why)
        else:
            raise AssertionError("a position that wraps around, and nobody noticed")
    # 2^-30 is 0 in 16 bits, and minus infinity times 0 is NaN
    assert "isn't positive" in says(lambda s, _: s * 2**-30, FINE[0][1], VALUE, dtypes.half)


if __name__ == "__main__":
    test_factors()
    print("The check of skip_masked refuses factors that the proof doesn't allow.")
