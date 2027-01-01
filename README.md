# agentic-compute-proofs

An agentic system for checking and proving optimizations in compilers and kernels, the code that runs on a chip. An AI agent asks
"is this shortcut always right?" and gets back **proved**, **broken** or **not settled**.

One of three connected projects. [agentic-attention](https://github.com/WarpRomo/agentic-attention) is an agentic system for improving ML
compilers, and [agentic-kernels](https://github.com/WarpRomo/agentic-kernels) is one for writing and tuning kernels across chips.

**Why not just test?** Tests try some inputs. A proof covers every input that meets its assumptions. For example, attention, the core step
of a language model, adds up values, each times a weight. Some are hidden by giving them weight 0. So why not skip those?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pictures/skip-masked-dark.svg">
  <img alt="Attention adds up weight times value. A hidden value has weight 0. Usually the sum is 5 with or without it. If it is infinite, the full sum is NaN and the short one is 5." src="pictures/skip-masked-light.svg" width="600">
</picture>

0 times infinity is NaN, "not a number", and it spoils the whole sum. So skipping is only safe if the hidden values are finite.

## What you can use it for

- **Find an input that breaks a shortcut,** usually in under a minute. It also tries infinity, NaN and very large numbers.
  [Example](tests/questions/skip_masked_unchecked.py)
- **Have an agent prove that a rewrite is always right.** You write the old and the new version as two small Python functions.
  [How to ask](loop/)
- **Get a proved limit on rounding errors:** attention in 16-bit numbers, with up to 1,024 keys and
  inputs from -1 to 1, is never more than
  [5.3% off](#how-far-off-can-it-be).
- **Measure how your chip rounds,** and use that in a question. [Done](chips/) for an NVIDIA GPU, and for an Intel GPU, CPU and NPU.
- **Check what a real compiler pass did** against proved rules. [Done](bridge/check.py) for three passes, on NVIDIA and Intel GPUs.
- **Let your own agent ask while it works.** [Done](EXPLAINED.md#7-the-first-agent-that-asked) with an agent that was improving a compiler
  for an Intel NPU.

## How it works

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

1. **Search.** A program looks for an input where only the new version is wrong, with a chip's own number rules. Wrong ideas
   often end here.
2. **Prove.** If it finds nothing, a program turns the two functions into a claim in [Lean](https://lean-lang.org), a language in which
   a computer checks every step of a proof. A fresh agent tries to prove or refute it, and isn't told which one we expect. Lean sends
   its errors back, and the agent has 10 tries.
3. **Check.** A separate checker refuses proofs with gaps, extra assumptions or a changed claim. So we don't have to trust the agent.

These proofs are about the math without rounding, unless a claim says otherwise. Rounding is a question of its own, see below.

## Results

Agents proved or refuted each of these. The links go to their proofs.

| Claim | Answer |
|---|---|
| Attention can skip hidden values if they are finite | [**Proved**](claims/skip_masked/Proof.lean) |
| It can skip them without checking that | [**Broken**](claims/skip_masked_unchecked/Proof.lean) |
| It can leave out every weight below 1/4096 of the largest and stay within 1% | [**Broken**](claims/tiny_weights/Proof.lean) |
| Flash Attention, which computes attention in pieces, may guess the largest score: any guess gives the same answer | [**Proved**](claims/any_reference/Proof.lean) |
| The limits on rounding errors below are right, for every kernel built from the same steps | [**Proved**](claims/rounding/Proof.lean) |

[All 21 claims](claims/)

**What an agent found:** for the third claim, the search had tried 1,762 inputs and found nothing. The proving agent used 63 weights
of 1/5000. Each is too small to matter, but together they move the answer from 1,000 to 1,012.

**A prediction that held on a real chip:** a compiler pass of agentic-attention splits each 32-bit number into two 16-bit halves. It had
passed all of that project's checks. We simulated its rounding and named three inputs where it's less exact, for example 32,831 instead
of 32,833. An NVIDIA GPU then gave exactly the numbers we had predicted. In a real model this hardly matters, so it's
[listed as a limit](EXPLAINED.md#9-a-prediction-that-held-on-a-real-chip).

**Real compiler passes:** the code of a pass could still do something else than the math. So we checked what three passes really did,
in 2,150 changed kernels, 57 programs and 25 kernels. They followed the proved rules every time.
[What that leaves open](EXPLAINED.md#5-three-real-compiler-passes-checked)

## How far off can it be?

Small number formats are fast, but they round. [One command](tools/rounding.py) works out how much that can hurt, usually in under a
minute. A new kernel needs no new proof. [The attention kernel as a question](tests/rounding/attention.py)

| Kernel, in 16-bit numbers | Proved: never off by more than | Worst we found |
|---|---|---|
| Attention with up to 1,024 keys, 64 numbers each, inputs from -1 to 1 | 5.3% | 0.11% |
| Softmax attention (turns scores into weights) with up to 128 keys, scores from -8 to 8, values from -1 to 1 | 1.9% | 0.11% |
| The same on a chip that turns numbers below 2^-14 into 0 | 3.5% | 1.4% |
| The size of a row of 128 numbers, sqrt(mean(x²)), numbers from -1,000 to 1,000 | **Broken:** x² gets too large | infinitely far |
| The same from -40,000 to 40,000, divided by the largest first | 0.26% | 0.11% |

The limits hold for these inputs, on a chip that rounds as the question says and adds up in 32 bits. Percentages are of the largest
possible value, or of the result in the last row. [How it works](EXPLAINED.md#6-how-far-off-can-rounding-make-a-kernel)

## Try it

With Python 3.11 or newer and NumPy:

```
git clone https://github.com/WarpRomo/agentic-compute-proofs && cd agentic-compute-proofs
python tools/search.py tests/questions/skip_masked_unchecked.py
```

For proofs, install [elan](https://github.com/leanprover/elan), which brings Lean. They need about 10 GB of disk and 5 GB of memory.

```
lake exe cache get                                    # Lean's library of mathematics
python tools/rounding.py tests/rounding/attention.py  # the first limit in the table
python tools/check.py                                 # check every proof, about 8 minutes
python loop/loop.py start any_reference --name first  # prints the prompt for a proving agent
```

You start the proving agent yourself, for example in Claude Code.

## Limitations

- Most proofs are about the math of a shortcut, not the code of a pass or a kernel.
- The search and the proved limits use a model of a chip. A compiler can also put its own steps in place of yours, so
  [test on the chip too](chips/#what-we-measured).
- "Nothing found" is not a proof.
- Proved rounding limits are careful. Real errors are usually much smaller.

## More

[The proofs in plain words](EXPLAINED.md) · [What isn't proved](EXPLAINED.md#what-is-not-proved) · [Related work](notes/READING.md)

[Apache-2.0](LICENSE). Built with Claude Code.
