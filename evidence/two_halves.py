"""The prediction in EXPLAINED.md, part 9: the steps of agentic-attention's pass `two_halves` in NumPy's 16-bit and 32-bit numbers.

    python evidence/two_halves.py

Written by hand from the pass for one number of an answer: a row of 32-bit numbers x times 16-bit weights w. It needs no GPU. The
last column of the table was measured on an RTX 5060 and is only written down here."""

import numpy as np
from fractions import Fraction as Fr
f, h = np.float32, np.float16
S, L, FINER, TINY = f(2.0**-23), f(2.0**15), f(4096), f(1e-30)
np.seterr(all="ignore")

def size_of(x):
    steps = len(x) // 16
    best = []
    for four in range(4):
        seen = np.concatenate([x[k * (steps // 4) * 16 + four * 4:][:4] for k in range(4)])
        seen = np.sort(np.where(np.abs(seen) > 0, np.abs(seen), f(np.inf)))
        best.append(seen[1])
    least = min(best)
    return max(least if least < np.inf else TINY, TINY)

def total(w, half):
    s = f(0)
    for a, b in zip(w, half):
        s = f(s + f(f(a) * f(b)))
    return s

def both(w, fit):
    r = fit.astype(h)
    left = ((fit - r.astype(f)) * FINER).astype(h)
    return f(total(w, r) + total(w, left) * f(1 / 4096))

def plain(x, w):
    return total(w, x)

def run(x, w):
    """(answer, which rounds ran)"""
    x, w = x.astype(f), w.astype(h)
    size = size_of(x)
    sc = x * (f(1) / size)
    a = np.abs(sc)
    ans = f(both(w, np.where((a >= S) & (a < L), sc, f(0))) * size)
    large, small = bool(np.any(~(a < L))), bool(np.any((x != 0) & (a < S)))
    if large or small:
        y = sc * (S / L)
        ans = f(ans + f(f(both(w, np.where(np.abs(y) < S, f(0), y)) * size) * (L / S)))
    if small:
        y = sc * (L / S)
        b = np.abs(y)
        y = np.where(b >= L, f(0), np.where((x != 0) & (b < S), f(np.nan), y))
        ans = f(ans + f(f(both(w, y) * size) * (S / L)))
    if not f(ans * ans) < np.inf:
        return plain(x, w), "32 bits"
    return ans, f"large={large} small={small}"

def right(x, w): return float(sum(Fr(float(a)) * Fr(float(b)) for a, b in zip(x.astype(f), w.astype(h))))


MEASURED = 32831, 62, 0  # on an RTX 5060, by the agentic-attention project

if __name__ == "__main__":
    x, w = np.ones(64, f), np.ones(64, h)
    x[20] = 32770
    asked = [("one 32,770, the rest 1", x, w)]
    x = x.copy()
    x[21] = -32768
    asked.append(("32,770 and -32,768, the rest 1", x, w))
    w = np.zeros(64, h)
    w[20:22] = 1
    asked.append(("the same, and only these two have a weight", x, w))
    for (name, x, w), measured in zip(asked, MEASURED):
        predicted = run(x, w)[0]
        print(f"{name:45} right {right(x, w):7g}  plain 32 bits {plain(x, w):7g}  predicted {predicted:7g}  measured {measured:7g}")
        assert predicted == measured
