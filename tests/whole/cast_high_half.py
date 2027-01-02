"""Two 32-bit numbers in one of 64 bits: the lower one comes back."""

bits = "whole"
inputs = {"x": ("uint64",), "y": ("uint32",)}


def before(x, y):
    return cast(cast(x << 32, "uint64") | cast(y, "uint64"), "uint32")


def after(x, y):
    return y
