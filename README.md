# agentic-compute-proofs

Infrastructure that lets AI agents check and prove their optimizations while they develop compilers, kernels and other computing software.

An agent that makes such software faster has ideas it isn't sure about: is this shortcut right for *every* input? Here that question goes to a proving agent, and [Lean](https://lean-lang.org), a language in which a computer checks every step of a proof, decides. The answer is **proved**, **broken** (proved to be false) or **not settled**.

The proving part works on small questions. Asking from inside another agent's work is the goal, and doesn't work yet. The first two projects it is built for:

- [agentic-attention](https://github.com/WarpRomo/agentic-attention): agents add passes to an ML compiler. A pass is a step that rewrites programs to run faster.
- [agentic-kernels](https://github.com/WarpRomo/agentic-kernels): agents write kernels, the small programs that do the heavy work on a chip.

Tests try many inputs. A proof covers every input that meets its assumptions.

## What works today, and what doesn't

| | |
|---|---|
| Works | A checker that agents can't talk their way around by leaving gaps, adding assumptions or changing the claim |
| Works | A loop that gives a claim to a fresh agent, sends back Lean's exact errors, and counts tries |
| Works | A quick search for an input that breaks an idea, before anyone tries to prove it. Two false claims that agents had disproved in Lean took it about a second each |
| Works so far | Five fresh agents have each settled one claim, all on their first try: three proved, two proved false. They weren't told that some claims are false. These were short questions, so this doesn't show how the loop does on hard ones |
| Not yet | An agent in one of the sister projects asks a question during its work and changes course because of the answer. This is the next goal |
| Not yet | Proofs about a real compiler pass or a kernel's code. So far everything is about the math behind them |
| Not yet | Lessons from finished claims are saved, but it's unknown whether they help the next agent |

## How an agent settles a claim

1. Someone we trust writes the **claim**, in plain words and in Lean. Agents never write claims.
2. A fresh agent gets the claim and the definitions it uses, but no finished proofs. It may prove the claim or prove that it's false.
3. It can try things in Lean as often as it likes, and has 10 real tries. After each one it gets Lean's errors.
4. The answer comes with what was assumed, what isn't covered, and what kind of numbers it's about. "Proved" alone is too easy to read as "the code is correct".

```
python loop/loop.py start any_reference --name my-first-run    # prints a prompt for a new agent
python loop/loop.py report my-first-run
```

You start the agent yourself, for example as a Claude Code subagent. The prompt tells it to stay in its folder. That is a rule, not a wall: the loop reads the agent's log afterwards and lists everything it touched elsewhere.

To look for a counterexample first, write what is calculated before and after as two small Python functions, like [this one](tests/questions/skip_masked_unchecked.py):

```
python tools/search.py tests/questions/skip_masked_unchecked.py
```

It tries thousands of inputs with zeros, infinity, NaN and very large numbers, in the chip's own number type. A question can add a chip's rule, such as "results below 2^-14 become 0". It says if the old version was just as wrong. If it finds nothing, that isn't a proof. It needs NumPy.

This is a simple picture of a chip: every result of a NumPy operation is rounded, but real chips may keep more digits inside a sum.

To check one answer without the loop:

```
python tools/check.py example/Claim.lean example/Proof.lean
```

The checker refuses gaps (`sorry`), new axioms, a changed claim, `native_decide`, and commands that run code. It isn't a sandbox, so run agents' files where they can do no harm. And a person has to read the claim: a correct proof of the wrong claim is worth nothing.

## What the agents have settled

| Claim | Answer |
|---|---|
| A pass may leave out keys that a mask hides, if everything they are combined with is finite | **Proved.** Also for rounded numbers, infinity and NaN ("not a number"), if the chip follows a [short list of rules](Model/Masked.lean) |
| The same without looking for infinities first | **Broken.** A hidden key's weight is 0, and 0 times infinity is NaN |
| Hidden keys may be left out of the row's maximum, written as `(a < b) ? b : a` with the running maximum as `a` | **Proved**, for the same kinds of numbers |
| The same with the running maximum as `b` | **Broken.** A hidden key can wipe out a NaN that was there before |
| Keeping the old memory and a list of changes gives the same answers | **Proved**, for exact numbers |

The first two pairs are about `skip_masked`, a pass in agentic-attention. We wrote the broken ones ourselves, to see whether an agent can say no. The last claim is one we had already proved (first row of the next table), so it tested the loop more than the agent. Two bugs in the loop got in the way there: it didn't find Lean, and the checker crashed. We fixed them and ran the final check ourselves on the agent's unchanged file.

The agents' proofs aren't published yet, because we may give the same claims to other agents.

Still waiting for an answer in [claims/](claims):

- Flash Attention with a guessed maximum: is the answer the same for every guess?

Some claims and one finished proof are about a kernel that agents are about to work on. We keep those private until they're done, so that nobody's agent can look up the answer.

## What was proved before the loop

Written by an AI assistant with Lean at hand, not by the loop's agents. All of it is about **exact numbers**: no rounding, and not the code of a pass or a kernel.

| Speedup | What is proved | Where it's used |
|---|---|---|
| Keep the old memory and a list of changes | Every reading, and the memory at the end, are the same as when the memory is rewritten for every token | `small_changes`, Intel NPU |
| Round uneven sizes up | Padding with zeros and dropping the extra answers changes nothing. In softmax attention, the extra keys must be masked | `even_sizes`, GPUs |
| Softmax attention in pieces | A running maximum and running sums give the same answer as doing it at once, however the keys are cut | Flash Attention kernels |

There is also a first step towards 16-bit numbers. On an Intel NPU, softmax weights below 2^-14 were measured to become 0. **If that is the only error**, an answer is off by at most (number of keys) x 2^-14 x (largest value). So 163 keys are always safe for an error of 1% of the largest value.

[EXPLAINED.md](EXPLAINED.md) goes through each proof in plain words, and [results.toml](results.toml) is the full list.

## What is not proved

- **Rounding.** A faster algorithm can be exact on paper and still lose accuracy in 16 bits.
- **The passes.** A pass also has to recognise the right programs, and handle infinity and NaN. `small_changes` has extra code for that. These proofs don't cover it.
- **The kernels.** They could contain a bug that the math doesn't have.
- **All masked.** If a mask hides every key, a chip works out 0 / 0 = NaN. In Lean, 0 / 0 is 0. The padding theorem says the sums themselves are equal, so there both programs meet 0 / 0 together.

The definitions were compared with the projects' code by reading only. A proof about the wrong program is worth nothing, so read them too.

## Others have done much of this

- **Agents that write optimizations and prove them:** [KCert](https://github.com/UT-InfraAI/kcert) already does this for GPU compiler passes, in another proof language and on another compiler.
- **Softmax attention in pieces** was already proved in Lean by [TorchLean](https://github.com/lean-dojo/TorchLean), also with rounding. **Padding** for masked attention was proved in [masked-attention-lean](https://github.com/y2x0/masked-attention-lean). Our versions are written from scratch, so that they say what our own programs do.

More in [notes/READING.md](notes/READING.md), with what we take from each.

## Try it

You need [elan](https://github.com/leanprover/elan), which installs the right Lean, and Python 3.11 or newer. Lean and Mathlib, its library of mathematics, take about 10 GB of disk. Checking needs about 5 GB of memory.

```
lake exe cache get         # download Mathlib, already built
python tools/check.py      # build, and check every result: a few minutes
python tests/test_check.py # the checker says yes to a real proof and no to every trick
python tests/test_search.py # the search agrees with Lean on four settled claims
```

If Lean isn't on your PATH, put `PATH=folder/with/lake` in a file called `local.env`.

| | |
|---|---|
| `claims/` | questions, each with a plain-word version |
| `Model/` | definitions only. Agents may read these |
| `ComputeProofs/` | finished proofs. `General` belongs to no project |
| `loop/`, `tools/` | the loop, the checker and the search |

Apache-2.0. Built with AI agents.
