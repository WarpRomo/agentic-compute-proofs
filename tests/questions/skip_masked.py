bits = 64
inputs = {"score": ("n",), "hidden": ("n", bool), "value": ("n",), "shift": (), "scale": ()}


def applies(score, hidden, value, shift, scale):
    return 0 < scale < inf and isfinite(shift) and all(isfinite(value))


def before(score, hidden, value, shift, scale):
    total = 0.0
    for s, h, v in zip(score, hidden, value):
        total = total + exp(((-inf if h else s) + shift) * scale) * v
    return total


def after(score, hidden, value, shift, scale):
    total = 0.0
    for s, h, v in zip(score, hidden, value):
        if not h:
            total = total + exp((s + shift) * scale) * v
    return total
