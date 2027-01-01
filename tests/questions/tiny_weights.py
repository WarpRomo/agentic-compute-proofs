bits = 16
error = 0.01
sizes = {"n": 64}
inputs = {"score": ("n",), "v": ("n",)}

def applies(score, v):
    return all(isfinite(score)) and all(v >= 0) and all(v <= 1000)

def before(score, v):
    e = exp(score - max(score))
    return sum(e * v) / sum(e) + 1000

def after(score, v):
    e = exp(score - max(score))
    e = where(e < 2**-12, 0, e)
    return sum(e * v) / sum(e) + 1000
