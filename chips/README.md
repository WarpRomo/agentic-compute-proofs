# How a chip calculates

Two chips can give different answers for the same program, even if both use 16-bit numbers. They differ in what they do with results
that are too large or too small, and in how often they round. [tools/chip.py](../tools/chip.py) finds that out with 74 small test
programs, and writes one file for each chip. A question can then just name the chip:

```python
chip = "intel-npu"
bits = 16
```

The [search](../tools/search.py) and the [rounding tool](../tools/rounding.py) both read the file.

## Measure a chip

```
python tools/chip.py tests work/my-chip                 # write the programs and their inputs
python chips/run_openvino.py work/my-chip NPU           # run them on the chip
python tools/chip.py read work/my-chip --name my-chip   # work out the rules, and write chips/my-chip.toml
```

There are runners for OpenVINO, tinygrad, PyTorch and NumPy. The programs are plain lists of steps, so any other software can run them too.
`tools/chip.py` starts with the format.

## Measured and assumed

- Everything in a file under a heading like `[16."multiply"]` was measured. `tested` says on how many inputs, where that differs.
- Everything under `assumed` was not.
- A rule can be shown wrong by one input, but no number of inputs proves it.
- **The software counts too.** The same chip can follow other rules with another compiler, version or setting. So the file names them,
  and a file made through OpenVINO says nothing certain about the same chip with tinygrad.

**Corrected on January 1, 2027:** until then, `tools/rounding.py` gave some limits for a measured `chip` that were too small, and called them
proved. It didn't know that the NPU takes tiny inputs of `/` and `sqrt` as 0. And it counted on 24 digits in `total()` where we had only
measured at least 15: on the NPU, and on three GPU settings. If you asked about one of these chips before, ask again. The limits in the
README and in EXPLAINED are for chips described by hand, so they don't change.

## What we measured

On one laptop, January 1, 2027. All for 16-bit numbers:

| | [Intel NPU](intel-npu.toml) | [Intel GPU](intel-gpu.toml) | [Intel CPU](intel-cpu.toml) | [NVIDIA GPU](nvidia-gpu.toml) |
|---|---|---|---|---|
| Measured through | OpenVINO | OpenVINO | OpenVINO | tinygrad |
| `+` `-` `*` and matrix multiply, too large | 65,504 | infinity | infinity | infinity |
| Divide and exp, too large | infinity | infinity | infinity | infinity |
| Results below 2^-14 | 0 after divide and exp, and for products that are then added up. Kept after a single `+` `-` `*` | kept, apart from some products that are then added up | kept | kept |
| A matrix multiply rounds | once, at the end | on the way | once, at the end | once, at the end |
| Between two steps | rounds | rounds | keeps more digits | rounds |
| `exp(x) / sum(exp(x))`, furthest off | **1.4%** | 0.3% | 0.01% | 0.01% |

Three things that are easy to miss:

- **32-bit programs may run in 16 bits.** OpenVINO does that by default on the Intel NPU and the Intel GPU. On the GPU,
  `INFERENCE_PRECISION_HINT=f32` gives real 32-bit numbers ([measured](intel-gpu-32.toml)), and 16-bit programs then keep more digits
  between steps. The NPU refuses that setting: it only takes `f16` and `i8`.
- **A compiler may replace what you wrote.** On the Intel chips, `exp(x) / sum(exp(x))` gave exactly the same bits as OpenVINO's own
  softmax, on four inputs. On the NPU, one of them was 1.2% off this way, and 0.01% with the steps run one by one. The search and the
  rounding tool don't imitate this, and their answers say so.
- **The Intel CPU turns exp(NaN) into infinity** through OpenVINO. That can hide a NaN.

The NPU has two compilers, `DRIVER` and `PLUGIN`. Both gave the same rules in every test here.

## The same GPUs through PyTorch

With PyTorch 2.16, also for 16-bit numbers:

| | [NVIDIA GPU](nvidia-gpu-torch.toml) | [NVIDIA GPU, `torch.compile`](nvidia-gpu-torch-compile.toml) | [Intel GPU](intel-gpu-torch.toml) |
|---|---|---|---|
| Too large | infinity | infinity | infinity |
| Results below 2^-14 | kept | kept | kept |
| A matrix multiply rounds | once, at the end | once, at the end | once, at the end |
| Between two steps | rounds | **keeps more digits**, until a result is stored | rounds |
| `exp(x) / sum(exp(x))`, furthest off | 0.01% | 0.01% | 0.01% |

- **`torch.compile` can hide a number that's too large.** It joins steps into one kernel, which reads 16-bit numbers and calculates in
  32 bits. So `(a * a) * c` gave 256 where PyTorch without it gave infinity, because `a * a` didn't fit in 16 bits. With a matrix multiply
  as one of the two steps, both gave infinity: the result in between was stored in 16 bits. So test a program the way it will run.
- **The search tries both ways for such a chip,** since the compiler decides where it stores a result: once rounding after every step, and
  once keeping digits until a matrix multiply or the end. If the new version breaks either way, the answer is "broken", and it says
  which way that was.
- **The simulation fits.** [We ran](../evidence/torch_same.py) 13 small programs with ordinary and with large numbers, and compared 26 tables of 1,024 numbers with
  what PyTorch gave, and as many with `torch.compile`. Every number was at most two 16-bit steps away, with infinity and NaN in the same places.
- **The Intel GPU is more exact here than through OpenVINO,** where a matrix multiply rounds on the way and a written-out softmax was up to
  0.3% off.
- **Not measured:** `torch.compile` on the Intel GPU. It needs Intel's `ocloc`, which this laptop doesn't have.
