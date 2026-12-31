# Softmax without taking away the maximum first
bits = 16
inputs = {"score": ("n",), "value": ("n",)}


def before(score, value):
    weight = exp(score - max(score))
    return sum(weight / sum(weight) * value)


def after(score, value):
    weight = exp(score)
    return sum(weight * value) / sum(weight)
