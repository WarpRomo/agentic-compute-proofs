"""Every token adds up the values of all earlier ones, and each counts more the further back it is: 1 for the last one, 2 for the one before it."""

bits = 32
inputs = {"v": ("n", "d")}


def applies(v):
    return all(isfinite(v))


def before(v):
    i = arange(len(v)) * 1.0
    far = i.reshape(-1, 1) - i
    return maximum(far, 0) @ v
