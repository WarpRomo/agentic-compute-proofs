"""Wrong: int8 can't hold every uint8 number, so the sign gets lost on the way to more bits."""

bits = "whole"
inputs = {"x": ("uint8",)}


def before(x):
    return cast(x, "int32")


def after(x):
    return cast(cast(x, "int8"), "int32")
