"""Adding up in another order can get too large on the way, where the old order doesn't."""

bits = "int32"
overflow = "no answer"
inputs = {"a": (), "b": (), "c": ()}


def before(a, b, c):
    return a + b + c


def after(a, b, c):
    return a + c + b
