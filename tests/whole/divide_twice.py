"""Two divisions become one. Without a limit on the size, and for numbers above 0 to divide by."""

bits = "whole"
inputs = {"x": (), "c": (), "d": ()}


def applies(x, c, d):
    return c > 0 and d > 0


def before(x, c, d):
    return x // c // d


def after(x, c, d):
    return x // (c * d)
