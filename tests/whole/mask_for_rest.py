"""Keep the last three bits instead of taking the rest of a division by 8."""

bits = "int32"
inputs = {"x": ()}


def before(x):
    return x % 8


def after(x):
    return x & 7
