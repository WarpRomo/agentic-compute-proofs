"""The average of two numbers, without adding them up first. The old version can get too large."""

bits = "uint32"
inputs = {"a": (), "b": ()}


def before(a, b):
    return (a + b) >> 1


def after(a, b):
    return (a & b) + ((a ^ b) >> 1)
