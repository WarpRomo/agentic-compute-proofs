"""Retention in its parallel form: every token adds up the values of all earlier ones, weighted by query times key and by how far back they are.
From "Retentive Network" (Sun et al., 2023), equation 5, without the scaling and rotation around it."""

bits = 32
inputs = {"q": ("n", "d"), "k": ("n", "d"), "v": ("n", "d")}
sizes = {"d": 4}


def applies(q, k, v):
    return all(isfinite(q)) and all(isfinite(k)) and all(isfinite(v))


def before(q, k, v):
    i = arange(len(q)) * 1.0
    far = i.reshape(-1, 1) - i
    decay = where(far >= 0, 0.9 ** maximum(far, 0), 0)
    return (q @ k.T * decay) @ v
