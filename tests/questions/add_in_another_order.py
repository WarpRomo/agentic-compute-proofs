# Only rounding differs, and large numbers overflow either way
bits = 16
inputs = {"a": ("n",), "b": ("n",)}


def before(a, b):
    return sum(a) + sum(b)


def after(a, b):
    return sum(b + 0) + sum(a[::-1])
