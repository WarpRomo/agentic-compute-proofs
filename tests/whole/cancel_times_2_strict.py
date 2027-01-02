"""x*2//2 is x where x*2 getting too large has no answer, as in C."""

bits = "int32"
overflow = "no answer"
inputs = {"x": ()}


def before(x):
    return x * 2 // 2


def after(x):
    return x
