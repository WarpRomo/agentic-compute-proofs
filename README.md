# agentic-compute-proofs

An agentic system for checking and proving optimizations in compilers and kernels, the code that runs on a chip. An AI agent asks
"is this shortcut always right?" and gets back **proved**, **broken** or **not settled**.

One of three connected projects. [agentic-attention](https://github.com/WarpRomo/agentic-attention) is an agentic system for improving ML
compilers, and [agentic-kernels](https://github.com/WarpRomo/agentic-kernels) is one for writing and tuning kernels across chips.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    A["<b>AI agent</b> working on a compiler or kernel"] -- "always right?" --> S["<b>Quick search</b> tries thousands of inputs"]
    S -- "nothing found" --> P["<b>Proving agent</b>"]
    P -- "proof" --> L["<b>Lean</b> checks every step"]
    L -- "errors" --> P
    S -- "found one that breaks it" --> R["<b>Answer:</b> proved, broken or not settled"]
    L -- "accepted, or out of tries" --> R
    R -- "keep, fix or drop it" --> A
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class A,P ours
```

[Lean](https://lean-lang.org) is a language in which a computer checks every step of a proof.

**It isn't tied to one kind of chip.** Ideas for GPUs, CPUs and NPUs are asked in the same way, and a question can include a chip's own
rules, such as 16-bit numbers or what it does with very small ones. So far it has checked compiler passes for NVIDIA and Intel GPUs
and answered questions from an agent working on an Intel NPU. Nobody has asked about a CPU yet.

## Why not just test?

Tests try some inputs. A proof covers every input that meets its assumptions. For example, attention adds up values, each times a
weight. It's the core step of a language model. A mask hides some values by giving them weight 0. So why not skip those?

![Skipping a hidden key gives the same answer, 5, until its value is infinite. Then the full sum is NaN and the short one is 5](pictures/skip-masked.svg)

0 times infinity is NaN, "not a number", which spoils the whole sum. Skipping is only safe if the values are finite.

## Results

Agents proved or refuted each of these. The links go to their proofs.

| Claim | Answer |
|---|---|
| **Attention** | |
| Hidden values can be skipped if they are finite | [**Proved**](claims/skip_masked/Proof.lean) |
| Hidden values can be skipped without checking that | [**Broken**](claims/skip_masked_unchecked/Proof.lean) |
| Hidden values can be skipped when looking for the largest score, with `(largest < x) ? x : largest` | [**Proved**](claims/skip_masked_max/Proof.lean) |
| The same with `(x < largest) ? largest : x` | [**Broken**](claims/skip_masked_max_right/Proof.lean) |
| If a compiler pass's formula says that a mask hides a whole block, it does, for every mask | [**Proved**](claims/masked_blocks/Proof.lean) |
| Flash Attention, which computes attention in pieces, may guess the largest score: any guess gives the same answer | [**Proved**](claims/any_reference/Proof.lean) |
| **Loops and memory** | |
| Loops inside each other can go in any order | [**Proved**](claims/loop_order/Proof.lean) |
| A memory can be kept as its old version plus a list of changes | [**Proved**](claims/small_changes/Proof.lean) |
| **Rounding** | |
| If our calculation gives a limit on a kernel's rounding error, that limit is right | [**Proved**](claims/rounding/Proof.lean) |

[All 19 claims](claims/)

**Real compiler passes:** a proof is about the math of a shortcut, and the code could still do something else. So we also checked
what three passes of agentic-attention really did. They followed the proved rules every time:

| Pass | What it does | Checked in |
|---|---|---|
| `shared_heads` | Splits a loop in two | all 2,150 kernels it changed |
| `skip_masked` | Skips blocks that a mask hides | all 57 programs compiled with it |
| `one_kernel` | Computes attention in one kernel on NVIDIA GPUs | all 25 kernels where it skips something |

[What that leaves open](EXPLAINED.md#5-three-real-compiler-passes-checked)

**Agents asking:** one agent has asked during its own work and changed its code twice because of the answers. Tests on the chip later
showed no need for either change. [More](EXPLAINED.md#7-the-first-agent-that-asked)

## How far off can it be?

Small number formats are fast, but they round. One command works out how much that can hurt, usually in under a minute. The
calculation is proved once, so a new kernel needs no new proof. This is attention in 16-bit numbers:

```python
bits, sums = 16, 32                       # 16-bit numbers, added up in 32 bits
loops = {"key": 1024, "d": 64}            # at most this many steps
inputs = {"q": (-1, 1, "d"), "k": (-1, 1, "key", "d"), "v": (-1, 1, "key")}

def kernel(q, k, v):
    score = dot(q, k, "d") / 8
    weight = exp(score - top(score, "key"))        # top: the largest score
    return dot(weight, v, "key") / total(weight, "key")
```

| Kernel, in 16-bit numbers | Proved: never off by more than | Worst we found |
|---|---|---|
| The attention above | 5.3% | 0.11% |
| Softmax (turns scores into weights) with 128 keys, scores up to 8 | 1.9% | 0.11% |
| The same on a chip that turns numbers below 2^-14 into 0 | 3.5% | 1.4% |
| The size of a row, sqrt(mean(x²)), with numbers up to 1,000 | **Broken:** x² gets too large | infinitely far |
| The same with numbers up to 40,000, divided by the largest first | 0.26% | 0.11% |

Percentages are of the largest possible value, or of the result in the last row. If the command finds no limit, it says which step
is the problem. [How it works](EXPLAINED.md#6-how-far-off-can-rounding-make-a-kernel)

## How it works

1. **Ask.** An agent writes the old and the new version as two small Python functions.
2. **Search.** A program looks for an input where only the new version is wrong. It knows about small number formats, infinity, NaN
   and a chip's own rules. This takes seconds, so wrong ideas end here.
3. **Prove.** If it finds nothing, a program translates the two functions into a claim in Lean. Lean runs the translation too, and
   it has to give what Python gives. A fresh agent then tries to prove or refute the claim, and isn't told which one we expect.
   Lean sends its errors back, and the agent has 10 tries. These claims leave out rounding, so for that there is only the search.
4. **Check.** A separate checker refuses proofs with gaps, extra assumptions or a changed claim. So we don't have to trust the agent.

**An example of what an agent found:** the two claims about the largest score look the same, but one is broken. Every comparison with
NaN is false. So in the second form, a hidden score of minus infinity replaces a NaN that was found before, and the error disappears
without a trace. In the first form, hidden scores change nothing.

## Try it

With Python 3.11 or newer and NumPy:

```
git clone https://github.com/WarpRomo/agentic-compute-proofs && cd agentic-compute-proofs
python tools/search.py tests/questions/skip_masked_unchecked.py
```

For proofs, install [elan](https://github.com/leanprover/elan), which brings Lean. They need about 10 GB of disk and 5 GB of memory.

```
lake exe cache get                                    # Lean's library of mathematics
python tools/rounding.py tests/rounding/attention.py  # the example above
python tools/check.py                                 # check every proof, about 8 minutes
python loop/loop.py start any_reference --name first  # prints the prompt for a proving agent
```

[How to ask your own question](loop/)

## Limitations

- Most proofs are about the math of a shortcut, not the code of a pass or a kernel. Only the three passes above were compared with proofs.
- The search simulates a chip. A real one can round differently, so test there too.
- "Nothing found" is not a proof.
- Proved rounding limits are careful. Real errors are usually much smaller.

## More

[The proofs in plain words](EXPLAINED.md) · [What isn't proved](EXPLAINED.md#what-is-not-proved) · [Related work](notes/READING.md)

[Apache-2.0](LICENSE). Built with Claude Code.
