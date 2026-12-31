# Only rounding differs, which shouldn't be blamed
bits = 16
inputs = {"a": ("n",), "b": ("n",)}


def applies(a, b):
    return all(abs(a) < 1000) and all(abs(b) < 1000)


def before(a, b):
    return sum(a) + sum(b)


def after(a, b):
    return sum(b + 0) + sum(a[::-1])
