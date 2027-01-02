"""bridge/masks.py has to refuse a hidden key that is combined with something the proof doesn't allow. Needs tinygrad, like bridge/check.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bridge"))
import masks  # noqa: E402
from tinygrad import Tensor, dtypes  # noqa: E402

INF = float("inf")


def says(change_score, change_weight, tested=(), dtype=dtypes.float):
    """What our check says, if the numbers in `tested` were tested for infinity and NaN."""
    score, value, other = (Tensor.empty(4, dtype=dtype) for _ in range(3))
    hidden, numbers = Tensor.empty(4, dtype=dtypes.bool), {"value": value, "other": other}
    top = hidden.where(score, -INF)
    body = change_weight(change_score(top, numbers).exp2(), numbers)
    mask = next(u for u in top.uop.toposort() if u.op is masks.Ops.WHERE).src[0]._broadcast_to((4,))
    bad = [numbers[x].uop.isfinite().logical_not() for x in tested]
    needed = mask
    if bad:
        for b in bad[1:]:
            bad[0] = bad[0] | b
        needed = masks.UOp(masks.Ops.OR, src=(mask, bad[0]))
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


def test_factors():
    for *parts, tested in FINE:
        assert (found := says(*parts, tested)) == "accepted", (FINE.index((*parts, tested)), found)
    for *parts, tested, why in REFUSED:
        assert why in (found := says(*parts, tested)), (why, found)
    # 2^-30 is 0 in 16 bits, and minus infinity times 0 is NaN
    assert "isn't positive" in says(lambda s, _: s * 2**-30, FINE[0][1], VALUE, dtypes.half)


if __name__ == "__main__":
    test_factors()
    print("The check of skip_masked refuses factors that the proof doesn't allow.")
