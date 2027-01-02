"""Every token adds up all earlier ones, each worth less the further back it is: 0.9 for one step, 0.81 for two.
Instead of a table with every pair, keep one sum and shrink it at each step."""

bits = 32
inputs = {"x": ("n",)}


def before(x):
    i = arange(len(x))
    far = i.reshape(-1, 1) - i
    return sum(where(far >= 0, 0.9 ** maximum(far, 0), 0) * x, axis=1)


def after(x):
    y, total = zeros(len(x)), 0.0
    for i in range(len(x)):
        total = 0.9 * total + x[i]
        y[i] = total
    return y
