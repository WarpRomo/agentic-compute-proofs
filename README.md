# agentic-compute-proofs

Infrastructure that lets AI agents check and prove their optimizations while they develop compilers, kernels and other
computing software. An agent asks "is this shortcut always right?" and gets back **proved**, **broken** or **not settled**.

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

**Solid lines work today. Dashed lines don't run on their own yet:** we still carry questions and answers by hand, and no
agent has asked one in the middle of its own work. [Lean](https://lean-lang.org) is a language in which a computer checks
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

Twelve fresh agents got one claim each. They weren't told that some were false. These are seven of them. The other five, four
proved and one broken, are about a kernel that agents are about to work on, so we don't publish them yet.

| Claim | Answer | Tries |
|---|---|---|
| Hidden keys can be skipped if everything they are combined with is finite | **Proved** | 1 |
| Hidden keys can be skipped without checking that | **Broken** | 1 |
| Hidden keys can be skipped when looking for the largest score | **Proved** | 1 |
| The same, with the two sides of the comparison swapped | **Broken** | 1 |
| Flash Attention, a way to compute attention in pieces, may guess the largest score: any guess gives the same answer | **Proved** | 1 |
| A memory can be kept as its old version plus a list of changes | **Proved** | 1 |
| Splitting loops the way the compiler pass `shared_heads` does changes no result, for any program graph, if the loops then run in the order the graph lists them | **Proved** | 1 |

- **These were short questions,** so they don't show how agents do on hard ones.
- **We wrote the false claims on purpose,** to see if an agent can say no. The quick search also finds the two shown here, in
  about a second each.
- **We had already proved the one about memory,** so it was a test of the loop. Two bugs of ours got in that agent's way, and we ran
  the final check by hand on its unchanged file.

Before that, an AI assistant proved the math behind [three speedups](EXPLAINED.md). Almost everything here is about the
**math of a shortcut, not the code** of a pass or a kernel. The first exception is the main step of `shared_heads`: its rule is
proved, and a checker confirmed that the real Python pass followed the rule in all 2,533 graphs we tried.
[What that leaves open](EXPLAINED.md#5-a-step-of-a-real-compiler-pass) and [what isn't proved](EXPLAINED.md#what-is-not-proved)

## What works today

| Status | What |
|---|---|
| **Works** | The quick search, also in 16-bit numbers and with a chip's own rules |
| **Works** | The loop: a fresh agent gets a claim, Lean's errors go back to it, and it has 10 tries |
| **Works** | The checker. It refuses proofs with gaps, extra assumptions or a changed claim |
| **Next** | An agent in agentic-attention asks during its own work, and acts on the answer |
| **First step** | Checking what a real pass did, against a proved rule: the main step of one pass so far |
| **Not yet** | A whole pass, or the finished code of a kernel |

## Try it

The search needs only Python 3.11 or newer and NumPy:

```
git clone https://github.com/WarpRomo/agentic-compute-proofs && cd agentic-compute-proofs
python tools/search.py tests/questions/skip_masked_unchecked.py
```

For proofs you also need [elan](https://github.com/leanprover/elan), which installs Lean, about 10 GB of disk and 5 GB of
memory:

```
lake exe cache get         # download Mathlib, Lean's library of mathematics
python tools/check.py      # build, and check every result: a few minutes
```

[How to ask a question and run a proving agent](loop/)

| Folder | What's in it |
|---|---|
| [claims/](claims) | The questions, in plain words and in Lean |
| [Model/](Model) | What the words in a claim mean exactly. Agents get these |
| [ComputeProofs/](ComputeProofs) | Finished proofs. Agents don't get these |
| [loop/](loop), [tools/](tools) | The agent loop, the search and the checker |
| [bridge/](bridge) | Checks what a Python pass did against a proved rule |

## What this builds on

An AI that suggests, a checker that answers, and "proved, broken or not settled" are not our ideas. Peer-reviewed work we
learned from:

- **Check each result:** [Alive2](https://web.ist.utl.pt/nuno.lopes/pubs/alive2-pldi21.pdf) (PLDI 2021) looks for an input
  where code changed by the LLVM compiler misbehaves. [mlir-tv](https://doi.org/10.1007/978-3-031-13188-2_19) (CAV 2022)
  does this for machine-learning compilers.
- **Prove a rule once:** [TensorRight](https://arxiv.org/abs/2511.17838) (POPL 2025) proves tensor rewrites for every shape,
  and [ATL](https://adam.chlipala.net/papers/AtlPOPL22/) (POPL 2022) speeds up tensor programs in proved steps. Neither covers
  rounding.
- **Let an AI use the answers:** in [LPO](https://arxiv.org/abs/2508.16125) (ASPLOS 2026) a model suggests small LLVM
  improvements. All six models tested found more when they were shown their mistakes.
- **Rounding:** [Herbie](https://fpbench.cs.washington.edu/pldi15-paper.pdf) (PLDI 2015) rewrites formulas to lose less
  accuracy, judged on sampled inputs.

Among preprints, [Trivet](https://arxiv.org/abs/2609.19583) already has an AI prove or refute LLVM rewrites in Lean, and
[KCert](https://arxiv.org/abs/2612.18795) has agents that write and prove GPU compiler passes.

**What we want to find out:** what an agent does after each kind of answer. Does it keep the idea, make it narrower or slower,
or give up? We haven't found work that measures this, and we have no results yet. [What we read](notes/READING.md)

Sister projects: [agentic-attention](https://github.com/WarpRomo/agentic-attention), where agents improve a compiler, and
[agentic-kernels](https://github.com/WarpRomo/agentic-kernels), where they write kernels.

[Apache-2.0](LICENSE). Built with Claude Code.
