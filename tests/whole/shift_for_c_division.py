"""A shift instead of the division of C, which rounds towards 0."""

bits = "int32"
inputs = {"x": ()}


def before(x):
    return divide_toward_0(x, 4)


def after(x):
    return x >> 2
