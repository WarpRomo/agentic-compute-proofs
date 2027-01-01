"""The size of a row, sqrt(mean(x * x) + 1e-5), in 16-bit numbers. Squares above 65504 don't fit."""
bits, sums = 16, 32
loops = {"n": 128}
exact = ["n"]
inputs = {"x": (-1000, 1000, "n")}
within = 10


def kernel(x):
    return sqrt(total(x**2, "n") / 128 + 1e-5)
