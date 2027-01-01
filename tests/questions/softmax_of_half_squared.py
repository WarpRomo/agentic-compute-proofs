# An agent's question about its compiler pass for Intel's NPU: weights from half the scores, squared, lose fewer small ones
bits = 16
zero_below = 2**-14
error = 0.01
sizes = {"n": 2048}
inputs = {"score": ("n",), "v": ("n",)}

def before(score, v):
    e = exp(score - max(score))
    return sum(e / sum(e) * v)

def after(score, v):
    half = score * 0.5
    e = exp(half - max(half))
    p = e / sum(e) * 64
    w = p * p
    share = 1 / sum(w)
    plain, small = sum(w * v), sum(w * (v / 4096)) * share
    small = where(abs(small) < 16.16, clip(small, -65504 / 4096, 65504 / 4096), small)
    return where(abs(plain) < 65000, plain * share, small * 4096)
