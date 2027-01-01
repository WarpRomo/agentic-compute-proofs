"""The same size, but the row is divided by its largest number first. That's what `row_size` does."""
bits, sums = 16, 32
loops = {"n": 128}
inputs = {"x": (-40000, 40000, "n")}


def kernel(x):
    return row_size(x, "n", 2**-8)
