"""The part of a factorization machine that looks at every pair of features (Rendle, 2010, equation 1, for many rows at once)."""

bits = 32
inputs = {"x": ("n", "f"), "v": ("f", "d")}


def applies(x, v):
    return all(isfinite(x)) and all(isfinite(v))


def before(x, v):
    i = arange(len(v))
    like = where(i.reshape(-1, 1) < i, v @ v.T, 0)
    return sum(x @ like * x, axis=1)
