bits = 64
inputs = {"score": ("n",), "hidden": ("n", bool)}


def larger(a, b):
    return b if a < b else a


def before(score, hidden):
    most = -inf
    for s, h in zip(score, hidden):
        most = larger(most, -inf if h else s)
    return most


def after(score, hidden):
    most = -inf
    for s, h in zip(score, hidden):
        if not h:
            most = larger(most, s)
    return most
