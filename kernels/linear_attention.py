"""Linear attention written like ordinary attention: all pairs of tokens first, then the values.
From "Transformers are RNNs" (Katharopoulos et al., 2020), equation 4, with features that are already positive."""

bits = 32
inputs = {"q": ("n", "d"), "k": ("m", "d"), "v": ("m", "d")}


def applies(q, k, v):
    return all(q > 0) and all(k > 0) and all(isfinite(q)) and all(isfinite(k)) and all(isfinite(v))


def before(q, k, v):
    scores = q @ k.T
    return scores @ v / sum(scores, axis=1, keepdims=True)
