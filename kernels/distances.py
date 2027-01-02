"""The squared distance between every point and every center, as in k-means, written with a big table of differences."""

bits = 32
inputs = {"x": ("n", "d"), "c": ("m", "d")}


def applies(x, c):
    return all(isfinite(x)) and all(isfinite(c))


def before(x, c):
    return sum((x.reshape(len(x), 1, -1) - c) ** 2, axis=2)
