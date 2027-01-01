"""All of attention for one query: scores q * k with 64 numbers each, 1,024 keys. In 16 bits, added up in 32."""
bits, sums = 16, 32
loops = {"key": 1024, "d": 64}
inputs = {"q": (-1, 1, "d"), "k": (-1, 1, "key", "d"), "v": (-1, 1, "key")}


def kernel(q, k, v):
    score = dot(q, k, "d") / 8
    weight = exp(score - top(score, "key"))
    return dot(weight, v, "key") / total(weight, "key")
