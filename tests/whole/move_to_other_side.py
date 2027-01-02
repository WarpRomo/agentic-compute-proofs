"""x + c < d becomes x < d - c. Wrong if one of them wraps around."""

bits = "int32"
inputs = {"x": (), "c": (), "d": ()}


def before(x, c, d):
    return x + c < d


def after(x, c, d):
    return x < d - c
