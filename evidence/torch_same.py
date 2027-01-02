"""Does the simulation give what PyTorch gives on an NVIDIA GPU? 13 programs, with ordinary and with large numbers.

    python evidence/torch_same.py make FILE.npz       the simulation, with NumPy
    python evidence/torch_same.py compare FILE.npz    the same programs in PyTorch, on the GPU. May run on another system

What it printed is in torch_same.txt. "Steps" rounds every step, as PyTorch does. "Kept" keeps more digits until a matrix multiply
or the end, as `torch.compile` does."""

import sys
from pathlib import Path

import numpy as np

SOFTMAX = "exp(c - max(c, axis=-1, keepdims=True))"
PROGRAMS = {
    "mul-mul": "(a * b) * c", "mul-add-mul": "(a * b + a) * c", "div": "(a * b) / (b * b + 1)", "sub": "(a + c) - a",
    "matmul-mul": "(a @ b) * c", "mul-matmul": "(a * b) @ c", "mul-sum-mul": "sum(a * b, axis=-1, keepdims=True) * c",
    "exp-mul": "exp(c) * a * b", "sqrt": "sqrt(a * a + b * b) * c", "max": "maximum(a * b, c) * c", "where": "where(a > b, a * b, c) * c",
    "softmax": f"{SOFTMAX} / sum({SOFTMAX}, axis=-1, keepdims=True)", "einsum": "einsum('ij,jk->ik', a, b) * c",
}  # fmt: skip
QUESTION = """chip = "nvidia-gpu-torch-compile"
bits = 16
inputs = {{"a": (32, 32), "b": (32, 32), "c": (32, 32)}}
def before(a, b, c): return {0}
def after(a, b, c): return {0}
"""


def make(path):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    import search

    random, out = np.random.default_rng(3), {}
    for name, program in PROGRAMS.items():
        for size in (1, 300):
            a, b = (random.normal(size=(32, 32)) * size for _ in "ab")
            given = {k: v.astype(np.float16) for k, v in zip("abc", (a, b, random.normal(size=(32, 32)) / size))}
            out |= {f"{name}.{size}.{k}": v for k, v in given.items()}
            for way, keeps in (("steps", False), ("kept", True)):
                q = search.load(QUESTION.format(program), keeps)
                out[f"{name}.{size}.{way}"] = q.calculate(q.real, "before", given).astype(np.float16)
    np.savez(path, **out)


def apart(x, y):
    """In steps between neighbouring 16-bit numbers."""
    place = [np.where(v.view(np.int16) < 0, -(v.view(np.int16).astype(int) & 0x7FFF), v.view(np.int16).astype(int)) for v in (x, y)]
    same, both = (x == y) | (np.isnan(x) & np.isnan(y)), np.isfinite(x) & np.isfinite(y)
    steps = np.where(same, 0, np.abs(place[0] - place[1]))
    return f"{same.sum():,} of {same.size:,} the same, at most {steps[both].max(initial=0)} steps apart, {np.sum(np.isfinite(x) != np.isfinite(y)) + np.sum(np.isnan(x) != np.isnan(y))} differ in infinity or NaN"


def compare(path):
    import torch

    found = dict(np.load(path))
    words = {k: getattr(torch, k) for k in ("exp", "sqrt", "maximum", "where", "einsum")}
    words |= {"sum": lambda x, axis, keepdims=False: x.sum(axis, keepdim=keepdims), "max": lambda x, axis, keepdims=False: x.amax(axis, keepdim=keepdims)}
    print(f"PyTorch {torch.__version__} on {torch.cuda.get_device_name()}")
    for name, program in PROGRAMS.items():
        run = eval("lambda a, b, c: " + program, words)  # noqa: S307
        for size in (1, 300):
            given = [torch.from_numpy(found[f"{name}.{size}.{k}"]).cuda() for k in "abc"]
            for what, f, way in (("PyTorch", run, "steps"), ("torch.compile", torch.compile(run, fullgraph=True), "kept")):
                print(f"{name:12} numbers x{size:<4} {what:14} {apart(f(*given).cpu().numpy(), found[f'{name}.{size}.{way}'])}")


if __name__ == "__main__":
    {"make": make, "compare": compare}[sys.argv[1]](sys.argv[2])
