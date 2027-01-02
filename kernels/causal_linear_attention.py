"""Causal linear attention: every token only looks at itself and earlier ones, and weights are divided by their sum.
From "Transformers are RNNs" (Katharopoulos et al., 2020), equations 8 and 9."""

bits = 32
inputs = {"q": ("n", "d"), "k": ("n", "d"), "v": ("n", "d")}


def applies(q, k, v):
    return all(q > 0) and all(k > 0) and all(isfinite(q)) and all(isfinite(k)) and all(isfinite(v))


def before(q, k, v):
    i = arange(len(q))
    scores = where(i.reshape(-1, 1) >= i, q @ k.T, 0)
    return scores @ v / sum(scores, axis=1, keepdims=True)
