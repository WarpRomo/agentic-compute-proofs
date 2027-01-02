"""The fixed test of docs/NPU-SOFTMAX.md:  python chips/npu_softmax.py [NPU]     Prints one line per case, and every exception.

Does Intel's softmax do what claims/npu_softmax_limit assumes, and does the whole formula stay within the proved limit?
"""

import json
import sys

import numpy as np
import openvino as ov
from openvino import opset13 as op

DEVICE = sys.argv[1] if len(sys.argv) > 1 else "NPU"
SEEDS, KEYS, ROWS = (101, 102, 103, 104, 105), (16, 64, 128, 256, 512, 768, 1000, 1024), 256
SCALE, BOOST = 4096.0, 64.0


def scores(rng, n, rows):
    """Nine kinds, in turn: ordinary, and made to push small weights to the border where they become 0."""
    out = []
    for i in range(rows):
        few, gap = int(rng.choice([x for x in (1, 2, 4, 16, 64, n // 4, n // 2) if x <= n])), rng.uniform(4, 20)
        x = np.where(rng.permutation(n) < few, 0.0, -gap)
        kind = i % 9
        if kind == 0:
            x = rng.normal(size=n) * rng.choice([0.1, 0.5, 1, 2, 4, 8, 16])
        elif kind == 1:
            x = x + rng.normal(size=n) * 0.5
        elif kind == 2:
            x = -rng.uniform(0, gap, n)
        elif kind == 3:
            x = x + rng.uniform(-0.1, 0.1, n) + rng.uniform(-3, 3)
        elif kind == 4:  # the small weights are about 2 ** -14 after halving
            x = np.where(x == 0, 0, 2 * np.log(rng.uniform(0.9, 1.1) * few / 2**14)) + rng.uniform(-0.02, 0.02, n)
        elif kind == 5:
            x = np.where(x == 0, rng.uniform(-0.5, 0, n), -rng.uniform(16, 20, n))
        elif kind == 6:
            x = rng.normal(size=n) * 4 + rng.choice([-1, 1]) * rng.choice([10, 100, 1000, 10000])
        elif kind == 7:  # a causal mask
            x = np.where(np.arange(n) <= rng.integers(0, n), rng.normal(size=n) * 4, -np.inf)
        else:
            x = np.full(n, rng.normal() * 8)
        out.append(x)
    return np.array(out).astype(np.float16)


def formula(rows, n, columns):
    """What passes/softmax_trips.py of agentic-attention (844cf1c) builds, written by hand in OpenVINO."""
    half = lambda x: op.constant(np.asarray(x, np.float16))
    score, v = op.parameter([rows, n], ov.Type.f16), op.parameter([n, columns], ov.Type.f16)
    w = op.multiply(op.softmax(op.multiply(score, half(0.5)), 1), half(BOOST))
    w = op.multiply(w, w)
    total = op.matmul(w, half(np.ones((n, 1))), False, False)
    share = op.select(op.greater(total, half(0)), op.divide(half(1), total), half(np.nan))
    plain = op.matmul(w, v, False, False)
    small = op.multiply(op.matmul(w, op.multiply(v, half(1 / SCALE)), False, False), share)
    small = op.select(op.less(op.abs(small), half(1.01 * 65536 / SCALE)), op.clamp(small, -65504 / SCALE, 65504 / SCALE), small)
    return ov.Model([op.select(op.less(op.abs(plain), half(65000)), op.multiply(plain, share), op.multiply(small, half(SCALE)))], [score, v])


def only_softmax(rows, n):
    score = op.parameter([rows, n], ov.Type.f16)
    return ov.Model([op.softmax(op.multiply(score, op.constant(np.float16(0.5))), 1)], [score])


def exact(score, times):
    x = score.astype(np.float64) * times
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    core, worst, broken, rows_tried = ov.Core(), {"zero": 0, "apart": 0, "factor": [9, 0], "limit": 0}, [], 0
    print(f"{core.get_property(DEVICE, 'FULL_DEVICE_NAME')}, OpenVINO {ov.__version__}")
    for n, rows in [(n, ROWS) for n in KEYS] + [(1024, 8192)]:
        columns = min(rows, 512)
        soft, whole = core.compile_model(only_softmax(rows, n), DEVICE), core.compile_model(formula(rows, n, columns), DEVICE)
        for seed in SEEDS if rows == ROWS else SEEDS[:1]:
            rng = np.random.default_rng([seed, n, rows])
            score = scores(rng, n, rows)
            p, q, right = np.asarray(soft([score])[0]).astype(np.float64), exact(score, 0.5), exact(score, 1)
            zero = np.where(p == 0, q, 0).max(1) * 16000
            ratio = np.where(p == 0, np.nan, p / np.where(q == 0, np.nan, q))
            high, low = np.nanmax(ratio, 1), np.nanmin(ratio, 1)
            apart, factor = (high - low) / (high + low) * 128, (high + low) / 2
            for name, x in (("zero", zero), ("apart", apart)):
                worst[name] = max(worst[name], x.max())
            worst["factor"] = [min(worst["factor"][0], factor.min()), max(worst["factor"][1], factor.max())]
            strange = (~np.isfinite(p) | (p < 0) | ((p > 0) & (q == 0))).any(1)  # q is 0 for a hidden key
            bad = strange | ~((zero <= 1) & (apart <= 1) & (factor >= 0.95) & (factor <= 1.05))
            broken += [f"softmax: {n} keys, seed {seed}, row {i}" for i in np.flatnonzero(bad)]
            aim = p * p / (p * p).sum(1, keepdims=True) > right
            plan = {"random": rng.uniform(-14, 14, (n, columns)), "against": 14.0 * np.where(aim[:columns], 1, -1).T,
                    "lost": 14.0 * np.where(p[:columns] == 0, 1, -1).T, "small": rng.uniform(-0.01, 0.01, (n, columns))}  # fmt: skip
            for name, v in plan.items():
                v = v.astype(np.float16)
                off = np.abs(np.asarray(whole([score, v])[0]).astype(np.float64) - right @ v.astype(np.float64))
                most = np.abs(v.astype(np.float64)).max(0)
                part = off / (most / 40 + 1e-6)
                worst["limit"] = max(worst["limit"], np.nanmax(part))
                broken += [f"formula: {n} keys, seed {seed}, {name}, row {i}, column {j}" for i, j in np.argwhere(~(part <= 1))]
            rows_tried += rows
        print(f"{n} keys, {rows} rows: worst so far as a part of what is assumed: {json.dumps(worst, default=float)}, exceptions {len(broken)}", flush=True)
    print("\n".join(broken[:20]))
    print(f"{rows_tried} rows, {len(broken)} exceptions. Largest error of the formula: {worst['limit'] * 2.5:.2f}% of the largest value, limit 2.5%")
    return len(broken) > 0


if __name__ == "__main__":
    sys.exit(main())
