"""What only questions about whole numbers without a limit can say: sizes and places are numbers like all others there."""

bits = "whole"
inputs = {"x": ("n",), "a": ()}


def before(x, a):
    count = 0
    for i, v in enumerate(x):
        count = count + 1
        a = a - i * v
    y = zeros(len(x)) + full(len(x), 3) * arange(len(x)) - ones(x.shape)
    return where(x > len(x), cast(x, "int8"), y * count) + sum(where(x > 0, 1, 0)) * a + (0 - len(x)) // 3


after = before
