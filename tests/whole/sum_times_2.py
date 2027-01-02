"""Wrapping around doesn't change which order a sum is calculated in."""

bits = "int32"
inputs = {"x": ("n",)}


def before(x):
    return sum(x * 2)


def after(x):
    return sum(x) * 2
