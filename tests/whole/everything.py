"""Everything that a question about whole numbers can say, once."""

bits = "int8"
inputs = {"x": ("n",), "m": ("k", "n"), "a": (), "h": ("n", bool)}


def applies(x, m, a, h):
    return a + 100 > 0


def before(x, m, a, h):
    t = cumsum(x) + dot(x, x) - outer(x, x).sum(axis=0) + prod(x) + (m @ x).max() + clip(x, -5, a) + len(x) * arange(x.shape[0])
    for v in x:
        a = a * 3 + (v >> 1)
    u = where(h, t % 7, ~t) ^ (x & a) | (x << 2) + rest_toward_0(x, 3) + minimum(x, a) + abs(x) + x**2
    return where(x != 0, u // x, u) + divide_toward_0(t, x - 1) + (x << maximum(a, x)) - (1 << 4)


after = before
