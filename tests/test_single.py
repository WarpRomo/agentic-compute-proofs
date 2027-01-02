"""Model/Single.lean against NumPy: plus, minus, times, divide, less than, and rounding to 16 bits, on the same numbers.

NumPy uses the processor's own 32-bit steps. Every result has to have the same bits, except that all NaNs count as one."""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
import check  # noqa: E402

LEAN = """import Model.Single
open ComputeProofs.Rounded Single

/-- 32 bits to a number, by its parts: sign, exponent and digits. -/
def read (w : ℕ) : Single :=
  let s := w / 2 ^ 31 == 1
  let e := w / 2 ^ 23 % 256
  let m := w % 2 ^ 23
  if e = 255 then if m = 0 then .inf s else .nan
  else
    let units := if e = 0 then m else (2 ^ 23 + m) * 2 ^ (e - 1)
    round32 s units 1 one_pos

def write : Single → ℕ
  | .nan => 0x7fc00000
  | .inf s => (if s then 2 ^ 31 else 0) + 0x7f800000
  | .finite s k _ =>
    let e := k.size - 24
    (if s then 2 ^ 31 else 0) + (if k < 2 ^ 23 then k else (e + 1) * 2 ^ 23 + (k / 2 ^ e - 2 ^ 23))

def main (args : List String) : IO Unit := do
  for line in (← IO.FS.lines args[0]!) do
    if let [a, b] := (line.splitOn " ").map String.toNat! then
      let x := read a
      let y := read b
      IO.println s!"{write x} {write (x.add y)} {write (x.sub y)} {write (x.mul y)} {write (x.div y)} {if x.less y then 1 else 0} {write (x.convert true)}"
"""


def numbers(draw, n):
    """Random bits, ordinary numbers, neighbours of 16-bit numbers and of the points between them, and special ones."""
    special = np.array([0, -0.0, 1, -1, np.inf, -np.inf, np.nan, 65504, 65519.996, 65520, 2**-24, 2**-25, 2**-149, 2**-126, 3.4028235e38], np.float32)
    half = draw.integers(0, 2**16, n, dtype=np.uint16).view(np.float16).astype(np.float32)
    after = np.nextafter(half, np.float32(np.inf))
    between = (half * np.float32(1 + 2**-11)).astype(np.float32)
    parts = [draw.integers(0, 2**32, n, dtype=np.uint32).view(np.float32), draw.normal(0, 1, n).astype(np.float32), half, after, between,
             draw.choice(special, n), (draw.integers(-9, 9, n) * np.float32(2**-149)).astype(np.float32)]  # fmt: skip
    return np.stack(parts)[draw.integers(0, len(parts), n), np.arange(n)]


def bits(x):
    return np.where(np.isnan(x), np.uint32(0x7FC00000), x.view(np.uint32))


def test_same_as_numpy(n=20000):
    draw = np.random.default_rng(1)
    with np.errstate(all="ignore"):
        x, y = numbers(draw, n), numbers(draw, n)
        near = draw.random(n) < 0.3  # close numbers, so that subtracting cancels
        y = np.where(near, (x * (1 + draw.integers(-4, 5, n) * 2.0**-23)).astype(np.float32), y)
        right = np.stack([bits(x), bits(x + y), bits(x - y), bits(x * y), bits(x / y), (x < y).astype(np.uint32),
                          bits(x.astype(np.float16).astype(np.float32))], 1)  # fmt: skip
    with tempfile.TemporaryDirectory() as folder:
        program, given = Path(folder) / "Same.lean", Path(folder) / "numbers.txt"
        program.write_text(LEAN, encoding="utf-8")
        given.write_text("\n".join(f"{a} {b}" for a, b in zip(x.view(np.uint32), y.view(np.uint32))), encoding="utf-8")
        ran = subprocess.run(["lake", "env", "lean", "--run", str(program), str(given)], cwd=HERE.parent, capture_output=True, text=True, timeout=1200)
    assert ran.returncode == 0, ran.stdout + ran.stderr
    found = np.array([line.split() for line in ran.stdout.splitlines()], np.uint32)
    assert found.shape == right.shape, (found.shape, right.shape)
    wrong = np.argwhere(found != right)
    assert not len(wrong), [(x[i], y[i], j, found[i, j], right[i, j]) for i, j in wrong[:5]]
    return n, [int(np.isnan(right[:, j].astype(np.uint32).view(np.float32)).sum()) for j in range(1, 5)]


if __name__ == "__main__":
    with check.alone():
        n, nans = test_same_as_numpy()
    print(f"Model/Single.lean gives the same bits as NumPy on {n} pairs of numbers, for 5 steps and a comparison.")
