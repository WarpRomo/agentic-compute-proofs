"""Wrong: a sum that fits into 64 bits may not fit into 32."""

bits = "whole"
inputs = {"x": ("int64",), "y": ("int32",)}


def applies(x, y):
    return (x >= -(2**31)) & (x < 2**31)


def before(x, y):
    return must_fit(x + y, "int64")


def after(x, y):
    return cast(cast(x, "int32") + y, "int32")
