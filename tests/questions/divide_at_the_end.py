# An agent's question about an earlier version of the same pass: divide the answer by the sum, and not every weight
bits = 16
zero_below = 2**-14
error = 0.01
sizes = {"n": 2048}
inputs = {"score": ("n",), "v": ("n",)}

def before(score, v):
    e = exp(score - max(score))
    return sum(e / sum(e) * v)

def after(score, v):
    e = exp(score - max(score))
    total = sum(e)
    plain, small = sum(e * v), sum(e * (v / 2048))
    return where(abs(plain) < 65000, plain / total, where(abs(small / total) < 32.3, clip(small / total, -65504 / 2048, 65504 / 2048), small / total) * 2048)
