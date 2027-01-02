"""The same in 32 bits, where c * d can get too large."""

bits = "int32"
inputs = {"x": (), "c": (), "d": ()}


def applies(x, c, d):
    return c > 0 and d > 0


def before(x, c, d):
    return x // c // d


def after(x, c, d):
    return x // (c * d)
