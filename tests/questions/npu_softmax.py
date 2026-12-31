# The usual softmax on Intel's NPU, which turns results below 2^-14 into 0
bits = 16
zero_below = 2**-14
sizes = {"n": 4000}
inputs = {"score": ("n",), "value": ("n",)}


def before(score, value):
    weight = exp(score - max(score))
    return sum(weight / sum(weight) * value)


after = before
