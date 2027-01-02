"""tinygrad and others turn x*2//2 into x. Right only if x*2 fits."""

bits = "int32"
inputs = {"x": ()}


def before(x):
    return x * 2 // 2


def after(x):
    return x
