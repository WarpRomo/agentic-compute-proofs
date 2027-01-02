"""Dividing by what you just multiplied with, where the product fits."""

bits = "int32"
inputs = {"x": (), "y": ()}


def applies(x, y):
    return -2147483648 <= x * y and x * y <= 2147483647 and y != 0


def before(x, y):
    return x * y // y


def after(x, y):
    return x
