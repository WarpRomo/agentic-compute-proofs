"""A shift instead of a division that rounds down."""

bits = "int32"
inputs = {"x": ()}


def before(x):
    return x // 4


def after(x):
    return x >> 2
