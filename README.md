# agentic-compute-proofs

An agentic system for checking and proving optimizations in compilers and kernels, the code that runs on a chip. An AI agent asks
"is this shortcut always right?" and gets back **proved**, **broken** or **not settled**. Tests try some inputs. A proof covers every
input that meets its assumptions.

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

## What you can use it for

- **Find an input that breaks a shortcut,** usually in under a minute. It also tries infinity, NaN ("not a number") and very large numbers.
  [Example](tests/questions/skip_masked_unchecked.py)
- **Have an agent prove that a rewrite is always right.** You write the old and the new version as two small Python functions.
  [How to ask](AGENTS.md#get-a-proof)
- **Put a proved rewrite into a JAX program.** [One command](tools/rewrite.py) finds the places where it fits, also inside loops over layers, and swaps the code.
  The rewrite's conditions are checked while the program runs. If they don't hold, the old code runs. [Example](tests/rewrite/attention_layers.py)
- **Get a proved limit on rounding errors** in a small kernel. [Results](#results)
- **Measure how your chip rounds,** and use that in a question. [Done](chips/) for an Intel NPU, GPU and CPU, and for an NVIDIA GPU.
- **Check what a real compiler pass did** against proved rules. [Done](bridge/check.py) for three passes, on programs compiled for NVIDIA and Intel GPUs. They didn't run on one for this.
- **Let your own agent ask while it works.** [Done once](EXPLAINED.md#7-the-first-agent-that-asked), with an agent that was improving a
  compiler for an Intel NPU.

## Results

**Is it always right?** Agents proved or refuted each of these. They are about attention, the core step of a language model: it adds up
values, each times a weight, and some are hidden by giving them weight 0. The links go to the proofs.

| Claim | Answer |
|---|---|
| Attention can skip hidden values if everything they are combined with is finite, and the scores are only multiplied by positive numbers | [**Proved**](claims/skip_masked/Proof.lean) |
| It can skip them without checking that | [**Broken**](claims/skip_masked_unchecked/Proof.lean) |
| For 64 numbers from 1,000 to 2,000, it can leave out every weight below 1/4096 of the largest and stay within 1% | [**Broken**](claims/tiny_weights/Proof.lean) |
| Flash Attention, which computes attention in pieces, may guess the largest score: in exact numbers, any finite guess gives the same answer | [**Proved**](claims/any_reference/Proof.lean) |
| The limits on rounding errors below are right, for every kernel built from the same steps | [**Proved**](claims/rounding/Proof.lean) |

[All 24 claims](claims/)

**How far off can it be?** Small number formats are fast, but they round. [One command](tools/rounding.py) works out a limit, and a new
kernel needs no new proof:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pictures/limits-dark.svg">
  <img alt="Proved limits on the error in 16-bit numbers, and the worst error found. Attention 1,024 keys: 5.3% proved, 0.11% found; Softmax attention 128 keys: 1.9% proved, 0.11% found; The same, if the chip turns tiny numbers into 0: 3.5% proved, 1.5% found; Size of a row divided by its largest first: 0.26% proved, 0.11% found" src="pictures/limits-light.svg" width="600">
</picture>

The limits are careful: the worst errors we found are 2 to 50 times smaller. They hold for certain inputs, and for a chip that rounds as the
question says, also for `exp`. [Inputs and details](EXPLAINED.md#6-how-far-off-can-rounding-make-a-kernel)

**Do real compiler passes follow the proved rules?** Three did, every time we checked: in 1,701 changed kernels, most of them random, 57 programs and 25 kernels.
[What that leaves open](EXPLAINED.md#5-three-real-compiler-passes-checked)

## Try it

With Python 3.11 or newer and NumPy:

```
git clone https://github.com/WarpRomo/agentic-compute-proofs && cd agentic-compute-proofs
python tools/search.py tests/questions/skip_masked_unchecked.py
```

For proofs, install [elan](https://github.com/leanprover/elan), which brings Lean. They need about 10 GB of disk and 5 GB of memory.

```
lake exe cache get                                    # Lean's library of mathematics
python tools/rounding.py tests/rounding/attention.py  # the first limit in the picture
python tools/check.py                                 # check every proof, about 8 minutes
python loop/loop.py start any_reference --name first  # prints the prompt for a proving agent
```

**With your coding agent:** open this folder and ask it, for example, "Is this rewrite always right?" The instructions are in
[AGENTS.md](AGENTS.md). Claude Code is the agent we tested with.

## How it works

1. **Search.** A program looks for an input where only the new version is wrong, with a chip's own number rules. Wrong ideas
   often end here.
2. **Prove.** If it finds nothing, a program turns the two functions into a claim in [Lean](https://lean-lang.org), a language in which
   a computer checks every step of a proof. A fresh agent tries to prove or refute it, and isn't told which one we expect. Lean sends
   its errors back, and the agent has 10 tries.
3. **Check.** A separate checker refuses proofs with gaps, extra assumptions or a changed claim. So you don't have to take the agent's word for it,
   as long as its files can't change the checker or Lean itself. To be sure, check the proof in a fresh copy of this repo, where it can do no harm.

These proofs are about the math without rounding, unless a claim says otherwise.

## What an agent found

May attention leave out every weight below 1/4096 of the largest, if the answer may be off by 1%? The question was for up to 64 numbers from 1,000 to
2,000. The search found nothing, today
in 3,622 inputs. The proving agent found the mistake: many small weights.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pictures/small-weights-dark.svg">
  <img alt="Leaving out one weight of 1/5000 moves the answer from 1,000.2 to 1,000, which is fine. Leaving out 63 of them moves it from 1,012.4 to 1,000, which is 1.2% off" src="pictures/small-weights-light.svg" width="600">
</picture>

## How we test and measure

- **We test the tools with planted mistakes.** The checker refuses 12 bad files. The translation into Lean is compared with Python on
  random inputs.
- **We compare with real chips.** For one compiler pass, we predicted three slightly wrong results on an NVIDIA GPU, and it gave
  [exactly those numbers](EXPLAINED.md#9-a-prediction-that-held-on-a-real-chip). On an Intel NPU, [our second description of its softmax](docs/NPU-SOFTMAX.md)
  held in all 18,432 new rows. For a chip that follows it, the formula is [proved](claims/npu_softmax_limit/Claim.lean) to be off by at most 4%.
- **Agents settled 22 of the 24 claims on their first try, and two on their second.** Before a try, they may test parts of a proof in Lean as often as they like, and most did. We picked these claims ourselves, so that's no measure of how often agents succeed.

[What we claim about the system, how sure we are, and what would prove it wrong](docs/CLAIMS.md)

**What you should read yourself:** the claim you rely on, not its proof. Each is in its own folder in [claims/](claims/), with what it
assumes. The rounding limits rest on four: [rounding](claims/rounding/Claim.lean), [ranges](claims/ranges/Claim.lean),
[average_facts](claims/average_facts/Claim.lean) for softmax, and [row_size_facts](claims/row_size_facts/Claim.lean) for the size of a row.

**What you have to trust:** Lean, the [definitions](Model/) that a claim uses, the [translation](tools/translate.py) from Python, and the
[measured chip rules](chips/). The last two are tested, not proved. [More on each](docs/CLAIMS.md#what-you-have-to-trust)

## Limitations

- Most proofs are about the math of a shortcut, not the code of a pass or a kernel.
- The search and the proved limits use a model of a chip. A compiler can also put its own steps in place of yours, so
  [test on the chip too](chips/#what-we-measured).
- "Nothing found" is not a proof.
- Questions can use [a short list of steps](tools/steps.py), each tested against Python. Anything else gets "not supported". This is stricter since
  January 2, 2027, so ask again if you have an older answer. [What changed](docs/CLAIMS.md#changed-on-january-2-2027)
- It isn't shown that asking makes an agent's result better.
- All measured on one laptop.

## More

[The proofs in plain words](EXPLAINED.md) · [What isn't proved](EXPLAINED.md#what-is-not-proved) · [Related work](notes/READING.md)

[Apache-2.0](LICENSE). The code was written with Claude Code.
