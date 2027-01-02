"""A cast to more bits and back changes nothing, also without a sign on the way."""

bits = "whole"
inputs = {"x": ("n", "int8")}


def before(x):
    return cast(cast(x, "uint32"), "int8")


def after(x):
    return x
