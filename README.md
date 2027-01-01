# agentic-compute-proofs

An agentic system that checks and proves optimizations for compilers, kernels and other computing software. An agent asks
"is this shortcut always right?" and gets back **proved**, **broken** or **not settled**.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TB
    A["<b>AI agent</b> working on a compiler or kernel"] -. "always right?" .-> S["<b>Quick search</b> tries thousands of inputs"]
    S -. "nothing found" .-> P["<b>Proving agent</b>"]
    P -- "proof" --> L["<b>Lean</b> checks every step"]
    L -- "errors" --> P
    S -- "found one that breaks it" --> R["<b>Answer:</b> proved, broken or not settled"]
    L -- "accepted, or out of tries" --> R
    R -. "keep, fix or drop it" .-> A
    classDef ours fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    class A,P ours
```

**Solid lines work today. Dashed lines only work in part.** In one round, an agent in another project of ours changed its compiler
pass twice because of the answers, and its final version was accepted. Both answers came from searching with simulated 16-bit
numbers. When the two examples ran on the real chip afterwards, neither went wrong there. For the first, that's because the
chip stops at its largest number instead of giving infinity. For the second, the likely reason is that the question described a
matrix multiply as separate steps. The search now has a rule for the first, and checks for the second. We don't know
what the agent would have done without the answers, and we still did part of the search by hand.
[Lean](https://lean-lang.org) is a language in which a computer checks
every step of a proof.

## Why not just test?

Tests try some inputs. A proof covers every input that meets its assumptions. Here is a real shortcut, from a compiler pass (a step that rewrites
programs to run faster) in [agentic-attention](https://github.com/WarpRomo/agentic-attention). Attention, the core step of a
language model, adds up values, each times a weight. A mask hides some keys by giving them weight 0, so why not skip them?

![Skipping a hidden key gives the same answer, 5, until its value is infinite. Then the full sum is NaN and the short one is 5](pictures/skip-masked.svg)

0 times infinity is NaN, "not a number", and it spoils the whole sum. So the pass looks for infinity and NaN first, and
then skips. Is that enough for *every* input? A proving agent settled it: yes, if the chip follows a few
[basic rules](EXPLAINED.md#what-the-agents-proofs-assume).

## Results

Every claim went to a fresh agent. They weren't told that some were false. Some claims about a kernel that agents are about to
work on aren't published yet. One more agent proved only a weaker version of a claim below, so it isn't shown.

| Claim | Answer | Tries |
|---|---|---|
| Hidden keys can be skipped if everything they are combined with is finite | [**Proved**](claims/skip_masked/Proof.lean) | 1 |
| Hidden keys can be skipped without checking that | [**Broken**](claims/skip_masked_unchecked/Proof.lean) | 1 |
| Hidden keys can be skipped when looking for the largest score | [**Proved**](claims/skip_masked_max/Proof.lean) | 1 |
| The same, with the two sides of the comparison swapped | [**Broken**](claims/skip_masked_max_right/Proof.lean) | 1 |
| Flash Attention, a way to compute attention in pieces, may guess the largest score: any guess gives the same answer | [**Proved**](claims/any_reference/Proof.lean) | 1 |
| A memory can be kept as its old version plus a list of changes | [**Proved**](claims/small_changes/Proof.lean) | 1 |
| Splitting a loop in two, as the compiler pass `shared_heads` does, changes no result, if the loops run in the order the program lists them | [**Proved**](claims/shared_heads/Proof.lean) | 1 |
| Swapping the numbers of loops, as that pass also does, changes no result | [**Proved**](claims/shared_heads_swap/Proof.lean) | 1 |
| Loops inside each other can go in any order: same results, each exactly as often | [**Proved**](claims/loop_order/Proof.lean) | 1 |
| If the formula of the pass `skip_masked` says that a mask hides a whole block, it does, for every mask | [**Proved**](claims/masked_blocks/Proof.lean) | 1 |
| Skipping those blocks changes neither a row's sum nor its largest score, also with rounding, infinity and NaN | [**Proved**](claims/skip_blocks/Proof.lean) | 1 |
| For any kernel built from a fixed set of steps, our calculation of how far off rounding can make it is right | [**Proved**](claims/rounding/Proof.lean) | 1 |
| The ranges it finds for a kernel's exact values are right too | [**Proved**](claims/ranges/Proof.lean) | 1 |
| The facts it needs about averages and softmax, which ranges alone don't show | [**Proved**](claims/average_facts/Proof.lean) | 1 |
| The facts it needs about the size of a row, if it is divided by its largest number first | [**Proved**](claims/row_size_facts/Proof.lean) | 1 |
| The same facts, if the row comes from large numbers that cancelled | [**Broken**](claims/row_size_cancelled/Proof.lean) | 1 |
| A kernel that divides by the largest score so far can skip them too, and only has to test the values for infinity and NaN | [**Proved**](claims/running_skip/Proof.lean) | 1 |

**Each answer links to the agent's own proof,** unchanged. `python tools/check.py` checks them all.

Every agent was done on its first try, so these questions don't show where agents fail. We wrote two of the false claims on purpose, to see if an
agent can say no. The one about cancelling we believed ourselves, until the agent found the example. That
made us change the definitions, so we stopped one agent and had new ones prove the rest. The one about memory we had proved before, and we ran its final check by hand after two bugs of ours.

Most of this is about the **math of a shortcut, not the code** of a pass or a kernel. For three real passes we also checked that
the Python code follows the proved rules:
- **`shared_heads`** did in all 2,150 kernels that it changed.
- **`skip_masked`** did in all 57 programs we compiled with it.
- **`one_kernel`**, which does attention on NVIDIA GPUs, did in all 25 kernels where it skips something.

[What that leaves open](EXPLAINED.md#5-three-real-compiler-passes-checked) and [what isn't proved](EXPLAINED.md#what-is-not-proved)

## How far off can it be?

Small number formats are fast, but they round. [One command](tools/rounding.py) answers how much that can hurt, usually in under a
minute and without a proving agent: Lean has proved the calculation once, for every kernel written this way.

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
| The attention above, for one query | 5.3% | 0.11% |
| Softmax with 128 keys, scores up to 8 | 1.9% | 0.11% |
| The same on a chip that turns numbers below 2^-14 into 0 | 3.5% | 1.4% |
| The size of a row, sqrt(mean(x²)), with numbers up to 1,000 | **Broken:** x² gets too large | infinitely far |
| The same with numbers up to 40,000, divided by the largest first | 0.26% | 0.11% |

Percentages are of the largest possible value, or of the result for the last row. The proved limits are careful: real errors are
usually much smaller. They hold for a chip that rounds as described, so that has to be tested on the chip.

## What works today

| Status | What |
|---|---|
| **Works** | The quick search, also in 16-bit numbers and with a chip's own rules |
| **Works** | [A proved limit on rounding errors](tools/rounding.py) for small kernels |
| **Works** | The loop: a fresh agent gets a claim, Lean's errors go back to it, and it has 10 tries |
| **Works** | The checker. It refuses proofs with gaps, extra assumptions or a changed claim |
| **Done once** | An agent asks during its own work, and acts on the answer |
| **First step** | [Checking a real pass](bridge/check.py) against proved rules: three passes so far |
| **Not yet** | What tinygrad does after a pass, or the finished code of a kernel |

## Try it

The search needs only Python 3.11 or newer and NumPy:

```
git clone https://github.com/WarpRomo/agentic-compute-proofs && cd agentic-compute-proofs
python tools/search.py tests/questions/skip_masked_unchecked.py
python tools/rounding.py tests/rounding/row_size.py
```

For proofs you also need [elan](https://github.com/leanprover/elan), which installs Lean, about 10 GB of disk and 5 GB of
memory:

```
lake exe cache get         # download Mathlib, Lean's library of mathematics
python tools/rounding.py tests/rounding/softmax.py    # how far off can it be?
python tools/check.py      # check every answer above and our other proofs: about 8 minutes
python tools/check.py claims/loop_order/Claim.lean claims/loop_order/Proof.lean    # or just one
```

[How to ask a question and run a proving agent](loop/)

| Folder | What's in it |
|---|---|
| [claims/](claims) | The questions, in plain words and in Lean, with the agents' answers |
| [Model/](Model) | What the words in a claim mean exactly. Agents get these |
| [ComputeProofs/](ComputeProofs) | Our other proofs. New agents don't get these or the answers |
| [loop/](loop), [tools/](tools) | The agent loop, the search and the checker |
| [bridge/](bridge) | Checks what a Python pass did against proved rules |

## What this builds on

An AI that suggests, a checker that answers, and "proved, broken or not settled" are not our ideas. We learned from:

- **Checking each result:** [Alive2](https://web.ist.utl.pt/nuno.lopes/pubs/alive2-pldi21.pdf) (PLDI 2021) for LLVM, and
  [mlir-tv](https://doi.org/10.1007/978-3-031-13188-2_19) (CAV 2022) for machine-learning compilers.
- **Proving a rule once:** [TensorRight](https://arxiv.org/abs/2511.17838) (POPL 2025) and
  [ATL](https://adam.chlipala.net/papers/AtlPOPL22/) (POPL 2022), for tensor programs without rounding.
- **Showing an AI its mistakes:** [LPO](https://arxiv.org/abs/2508.16125) (ASPLOS 2026) finds LLVM improvements this way.
- **Rounding:** [FloVer](https://arxiv.org/abs/1707.02115) (FMCAD 2018) proved a calculation like ours once for all programs without
  loops, and [Herbie](https://fpbench.cs.washington.edu/pldi15-paper.pdf) (PLDI 2015) rewrites formulas to be more accurate.
  [FloatLib](https://arxiv.org/abs/2609.19352) and [TorchLean](https://arxiv.org/abs/2602.22631) (preprints) do much of this in Lean.
- **Preprints:** [Trivet](https://arxiv.org/abs/2609.19583) has an AI prove or refute LLVM rewrites in Lean, and
  [KCert](https://arxiv.org/abs/2612.18795) has agents prove GPU compiler passes.

**What we want to find out:** does an agent keep its idea after an answer, narrow it, or give up? We found no work that measures
this, and have no results yet. [What we read](notes/READING.md)

Sister projects: [agentic-attention](https://github.com/WarpRomo/agentic-attention), where agents improve a compiler, and
[agentic-kernels](https://github.com/WarpRomo/agentic-kernels), where they write kernels.

[Apache-2.0](LICENSE). Built with Claude Code.
