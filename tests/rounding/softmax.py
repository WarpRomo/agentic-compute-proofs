"""Softmax attention with 128 keys in 16-bit numbers, added up in 32 bits."""
bits, sums = 16, 32
loops = {"key": 128}
inputs = {"score": (-8, 8, "key"), "value": (-1, 1, "key")}
within = 0.02


def kernel(score, value):
    weight = exp(score - top(score, "key"))
    return dot(weight, value, "key") / total(weight, "key")
