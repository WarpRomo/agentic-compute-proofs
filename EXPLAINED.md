# The proofs in plain words

Written for someone who knows linear algebra and is new to Lean. Each part says what is claimed, why it's true, and what has to be assumed. If a claim here sounds wrong to you, that matters more than any proof: tell us.

## Reading Lean in two minutes

- `theorem name (assumptions) : claim := by proof`. To judge a result, read the assumptions and the claim. Lean has checked the proof.
- `∀` is "for all", `∑ s ∈ range t` is the sum over s = 0, 1, ..., t - 1, and `∏` is a product.
- `M *ᵥ q` is a table times a vector. `r ⬝ᵥ q` is a dot product. `vecMulVec c r` is column times row, a table whose entry (i, j) is `c i * r j`.
- `CommRing R` means that R is any kind of number you can add, subtract and multiply by the usual rules. Real numbers fit. **16-bit numbers don't**, because after rounding (a + b) + c can differ from a + (b + c).
- `induction t` proves something for 0 tokens, then shows that if it holds for t tokens it holds for t + 1.

The definitions are in `Model/`, our own proofs in `ComputeProofs/`, and the agents' proofs in `claims/`.

## 1. Old memory plus a list of changes

*File: `ComputeProofs/AgenticAttention/SmallChanges.lean`. Main results: `same` and `later_reading`.*

**The setting.** Recurrent attention keeps a memory table M. Each token fades it and adds a column times a row:

    M(t+1) = f(t) * M(t) + c(t) r(t)ᵀ

**The idea.** Write out two tokens: `M(2) = f(1) f(0) M(0) + f(1) c(0) r(0)ᵀ + c(1) r(1)ᵀ`. So the memory is always the faded old table plus a list of faded changes. To read it with a row q, multiply it out:

    M(2) q = f(1) f(0) * (M(0) q) + f(1) (r(0) · q) * c(0) + (r(1) · q) * c(1)

The table M(0) is multiplied once, and the rest is a few short vectors. The new table never has to be built in between.

**The catch.** What a token writes, c(t), depends on what it just read. So the two programs feed on their own answers, and it isn't obvious that they stay together. In Lean, `column` is *any* function of all readings so far. The proof goes by induction: if both programs agree on every reading up to token t, they write the same column, so they agree on the next one.

**Assumed:** exact numbers. Fades and rows don't depend on the memory. The pass checks that too.

**Not covered:** the pass's code for infinity and NaN.

## 2. Padding

*Files: `ComputeProofs/General/Pad.lean` (`cut_mul_pad`, `attention_extra_keys`) and `ComputeProofs/AgenticAttention/EvenSizes.lean` (`same`).*

**The idea.** An entry of a matrix product is a sum. Padding with zeros adds terms that are 0, so the sum stays the same. The extra rows and columns of the answer are dropped.

In softmax attention zeros aren't harmless, because e^0 = 1: an extra key with score 0 would get real weight. So extra keys get the score minus infinity, and we define e^(-∞) = 0. Then both the sum of weights and the weighted sum stay the same.

**Assumed:** exact numbers. The larger mask agrees with the old one on the old keys, and hides every extra key.

**A detail worth knowing:** Lean says 0 / 0 = 0, and a chip says NaN. If all keys are masked, that would hide a difference. So a [second theorem](ComputeProofs/General/Pad.lean) says that the two sums themselves are equal, before dividing.

## 3. Softmax attention in pieces

*File: `ComputeProofs/General/SoftmaxPieces.lean`. Main results: `running_eq_attention` and `running_range`.*

**The setting.** The answer is `(Σ e^s(j) v(j)) / (Σ e^s(j))`. If a score is 100, e^100 is far too large for a 16-bit number and even for a 32-bit one. So kernels work out `e^(s - top)` instead, where top is the largest score so far.

**The idea.** Dividing the top and bottom of a fraction by the same number, e^top, changes nothing. If a later piece has a larger score, the old sums are multiplied by `e^(old top - new top)`, which corrects them to the new top. What stays true after every piece: *kept sum * e^top = true sum*. At the end e^top cancels.

**Why use the largest score?** The first result holds for any number in place of the top. `running_range` shows what the largest one buys: no weight is above 1, and the number divided by is between 1 and the number of keys. So it can't overflow, and it's never 0.

**Assumed:** exact numbers. For the range, at least one key is visible. If every key is masked, Lean says 0 for both programs, and a real kernel has to take care of that case itself.

## 4. A first look at tiny softmax weights

*File: `ComputeProofs/General/Flush.lean`. Results: `flush_error`, `safe_keys`, `flush_loses_all`, `flush_error_is_near`.*

**The setting.** Intel's NPU returned 0 for softmax weights below 2^-14 = 0.000061. That was measured by agentic-attention. With many keys most weights are that small, and together they can matter.

**The idea.** Each lost weight is below 2^-14, so it changes the answer by less than 2^-14 * V, where V is the largest value. With n keys that is at most n * 2^-14 * V.

| Keys | The most the answer can move, as a share of V |
|---|---|
| 163 | 1% |
| 512 | 3.1% |
| 2,048 | 12.5% |
| 16,385, all equal | 100%: every weight is 0 |

These are worst cases. agentic-attention measured a typical error of 1.2% with 2,048 keys. (That number is measured differently, relative to the answer, so don't compare it directly.) `flush_error_is_near` gives weights that really lose half of the limit, so the limit is at most about twice too careful.

**Assumed:** flushing is the *only* error, and the limit is exactly 2^-14. Neither is proved about the chip.

## 5. Three real compiler passes, checked

### Splitting loops: `shared_heads`

**The pass** in agentic-attention does two things.
1. **Split a loop.** When several query heads share a key head, tinygrad merges two loops into one, and then can't use the GPU's matrix units. The pass takes the loop apart again: a loop of 1024 steps becomes 2 pieces of 512, and step `r` becomes `piece * 512 + inside`.
2. **Swap the numbers of loops.** tinygrad puts loops inside each other by their number. Some chips can't start a kernel if a loop of unknown length ends up in the wrong place, so the pass gives such loops the lowest numbers. A length is unknown if it depends on how many tokens a language model has read so far.

**Proved, for every graph and whatever the unknown lengths turn out to be.** A graph is tinygrad's picture of a program. The proofs let every operation mean anything, so rounding, infinity and NaN are covered.
- [Splitting](claims/shared_heads/Claim.lean) gives exactly the same results in the same order. The rule refuses a split that doesn't surely come out even.
- [Swapping numbers](claims/shared_heads_swap/Claim.lean) alone changes no result.
- [Loops in another order](claims/loop_order/Claim.lean), which is what the swap is for, give the same results, each exactly as often, but maybe one after the other in another order.

**Does that say anything about the Python file?** Yes, one graph at a time. The pass shows us which loops it split and swapped. A [small Lean program](bridge/Compare.lean) makes the same steps with the proved rules and compares the outcome with what the Python pass made. If they are equal, the proofs cover this result, however the Python code got there. This is an old idea called translation validation: check each result instead of proving the program that makes it. Between the two steps the pass runs tinygrad's own simplifier. We run it too and compare, so we know that the pass did nothing else.

**We checked 1,701 kernels that the Python pass changed, and it followed the rules in all of them.** 76 came from programs, 46 of these with a loop of unknown length, and 1,625 were random. [The output](evidence/passes.txt). In only three of the programs' kernels did the pass really move a loop. Those programs read a table of earlier tokens, and we compiled them with all of the compiler's NVIDIA passes, but without a GPU.

**Why not prove the Python pass itself?** Then every change to it would need a new proof. In [one comparison](https://arxiv.org/abs/2605.08927) (preprint) an AI agent wrote three simple optimizations both ways. Proving them took about 9 to 25 times as many tokens as checking their results, or about 4 times if work on the checker is counted. The agent also kept making the proved ones do less. So we prove a rule once, and check each use of it.

**What lies between this and the finished kernel:**
- tinygrad's simplifier, which runs between the two steps, and the many steps tinygrad does afterwards. None of that is proved.
- **Sums can be added in another order.** The new loop from a split gets the highest number, so tinygrad puts it innermost. If a split loop belongs to a sum over several loops, that can change the last digits. We saw it in code tinygrad wrote for a small made-up kernel. It could happen in 541 of the random kernels and in none of the 174 from attention programs.
- **Every step has to write to its own place.** Otherwise the order of loops matters for what is stored. We assume this and don't check it.
- Whole numbers have no limit in Lean, so a position that's too large for the chip isn't covered.
- Whether a chip really starts the kernel after the swap. Only running it shows that.

We also tried seven changed versions of the pass, such as wrong splits, wrong swaps, an extra change in between, and a pass that does nothing. None was accepted.

### Skipping hidden blocks: `skip_masked`

**The pass:** with a causal mask, half of all scores are thrown away. A GPU works on blocks of numbers, so the pass works out from the mask's formula if a whole block is hidden, and then skips it. For example, a block of tokens 32 to 47 reading keys 64 to 79 is hidden, because its smallest key, 64, comes after its last token, 47.

**What could go wrong?** The formula could be off by one somewhere. And 0 times infinity is NaN, so a hidden number can still matter:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="pictures/skip-masked-dark.svg">
  <img alt="Attention adds up weight times value. A hidden value has weight 0. Usually the sum is 5 with or without it. If it is infinite, the full sum is NaN and the short one is 5." src="pictures/skip-masked-light.svg" width="600">
</picture>

The program therefore looks for infinity and NaN first, and skips nothing if there is any.

**Proved, for every mask made of comparisons, and, or, not and if:**
- [If the formula says a block is hidden](claims/masked_blocks/Claim.lean), every number in it is.
- [Skipping those blocks](claims/skip_blocks/Claim.lean) gives exactly the same sum and the same largest score, with rounding, infinity and NaN, if nothing that a hidden number is combined with is infinite or NaN, and scores are only multiplied by positive numbers.

**Checked on the real pass:** we compiled 57 attention programs with all of the compiler's Intel passes, without a GPU. For each kernel, [our script](bridge/masks.py) makes the pass's change once more and compares, checks that the mask is the program's own, and that everything a hidden number is combined with is tested for infinity and NaN. Then [Lean](bridge/CompareMasks.lean) works out the proved formula and compares it with the pass's. All 91 formulas agree, word for word or at every place of their kernels, 2.7 million in all. Some of them only copy a mask and skip nothing. The test for infinity and NaN has to be exactly the one that the proof needs. [The output](evidence/passes.txt)

**Does the check notice mistakes?** We plant 18 in copies of this pass, for example a wrong edge, "and" and "or" mixed up, the mask turned around, or a wrong test for infinity. [The list](tests/test_passes.py). 17 aren't accepted, and the other one is in a line that none of our programs use. So the check covers these programs, not every program.

**What earlier versions of the check missed:** one mistake in the first version, and a wrong test for infinity, which a reviewer found. We also wrote that one mistake was harmless because the pass skipped less. In fact the pass crashed, the compiler went on without it, and our check said that all was fine. Now a crash counts as not checked.

**What it leaves open,** besides the list above:
- That the test for infinity and NaN itself gives the right answer when it runs.
- How another pass, `neighbours` or `intel_matmul`, cuts up the loops before the skipping.
- How the lanes and threads put their parts together.

### Skipping in one kernel: `one_kernel`

**The pass** does all of attention in one kernel on NVIDIA GPUs. It doesn't know a row's largest score until the end, so it divides by the largest one so far. When a larger one turns up, it scales down what it has added up already. It skips hidden blocks with the same kind of formula as `skip_masked`, two steps of the loop at a time.

**What could go wrong?** The kernel only tests the values for infinity and NaN, not the scores or the largest one so far. Is that enough?

**[Proved](claims/running_skip_signed/Claim.lean): yes,** with rounding, whatever the scores are, if the total starts at 0 and weights never have a minus sign. We read that in the pass's code, and our script below doesn't check it. If the largest score becomes infinite or NaN, the answer is NaN with and without skipping, so skipping hides nothing. The rules this needs are in [Model/SignedKernel.lean](Model/SignedKernel.lean), and [rounded 32-bit numbers follow them](claims/rounded_numbers/Claim.lean).

**An earlier claim said less than we thought.** [It](claims/running_skip/Claim.lean) needs the rule that dividing by 0 and by -0 gives the same. Real chips give infinity and minus infinity, so it says nothing about them. We noticed that while trying to show that rounded numbers follow the rules, and a reviewer who read the older version found it too.

**Checked on the real pass,** in 57 programs compiled with all of the compiler's NVIDIA passes, without a GPU. It skips something in 25 kernels. For each of them, [our script](bridge/walk.py) checks that:
- the kernel is the one without skipping, plus a test in front of every two steps, and nothing else
- the test uses the table that says where the values hold infinity or NaN
- no lane skips a score that isn't hidden, or a value that wasn't tested. It goes through every step of every lane, 9.6 million in all

Lean then compares the pass's formula with the proved one, as above. They agree at every place.

**Planted mistakes:** of 17, 15 aren't accepted. One of the other two is off by one, but blocks start at multiples of 64, so it skips the same blocks in all these programs. The other is in a line that none of them use.

**What it leaves open:** how the matrix units add up, how the kernel's code is written for the chip, and whether the table is filled in correctly when it runs.

### Try it

Linux, tinygrad 0.15.0, no GPU, about two minutes:

```
lake build Model
python bridge/check.py path/to/agentic-attention
```

It answers that the passes follow the rules, that the proofs don't cover them, or that it can't tell. A pass that isn't covered may still be right.

## 6. How far off can rounding make a kernel?

**The problem:** a 16-bit number has about three digits. Every step rounds a little, and errors can grow. Numbers above 65,504 don't fit at all, and some chips turn very small ones into 0.

**The idea:** follow the kernel step by step, and keep four things about each number: its range, its size, how far off it can be as a part of its size, and how far off on top of that. Each kind of step has a rule for how these change. For example, multiplying two numbers that are each 1% off gives at most about 2%.

**Size** is what the result would be if nothing cancelled. 1000 - 999 is 1, but its size is 1999. That matters, because if 1000 is off by 0.1%, the answer 1 is off by 100%.

**[Proved](claims/rounding/Claim.lean), once, for every kernel built from these steps:** plus, minus, times, divide, square, root, exp, largest, absolute value, and sums over loops in any order. So a new kernel needs no new proof. Lean only has to work out its number, and that's what `tools/rounding.py` asks it to do. If a step could overflow or divide by 0, there is no number, and it says which step.

**What it gives,** for the kernels in [tests/rounding](tests/rounding):

| Kernel, in 16-bit numbers | Proved: never off by more than | Worst we found |
|---|---|---|
| Attention with up to 1,024 keys, 64 numbers each, inputs from -1 to 1 | 5.3% | 0.11% |
| Softmax attention (turns scores into weights) with up to 128 keys, scores from -8 to 8, values from -1 to 1 | 1.9% | 0.11% |
| The same on a chip that turns numbers below 2^-14 into 0 | 3.5% | 1.5% |
| The size of a row of 128 numbers, sqrt(mean(x²)), numbers from -1,000 to 1,000 | **Broken:** x² gets too large | infinitely far |
| The same from -40,000 to 40,000, divided by the largest first | 0.26% | 0.11% |

The limits hold for these inputs, on a chip that rounds as the question says and adds up in 32 bits. In these questions `exp` rounds as well as any other step. On the NPU we measured up to 0.064% for it, more than the 0.049% that these limits allow, so the third row isn't a limit for that NPU. `chip = "intel-npu"` uses the measured number. Whether a chip does has to be tested on it. Percentages are of the largest possible value, or of the result in the last row. The limits are careful: real errors are usually much smaller.

**What ranges can't show:** softmax is an average, so its answer can't be larger than the largest value. The calculation only looks at ranges, so it can't see that. `tools/rounding.py` recognises averages, also with the weights divided first or the factors swapped, and uses [proved facts](claims/average_facts/Claim.lean) about them. Facts that you add yourself with `known` are only tested. The answer lists them as assumed.

**What an agent corrected:** we claimed a similar fact about the size of a row, for any row. [It's false](claims/row_size_cancelled/Proof.lean): errors are counted relative to the larger numbers that a row was made from, and those can be larger than the row itself. The agent's example is the single number max(-2, 0), which is 0 and has size 2. Only our way of counting errors was wrong here. Nobody showed that the two sizes of a row differ. Now the calculation first counts the error again, relative to the row itself (`afresh`), and [the fact holds](claims/row_size_facts/Claim.lean).

**What it leaves open:**
- Whether the chip rounds as described. [chips/](chips) has measured rules for four chips, and `chip = "intel-npu"` uses them. Measuring can show that a rule is wrong, but not that it always holds. And a compiler can replace steps by its own: on the NPU, a written-out softmax was up to 1.4% off, more than its steps explain.
- Whether the small Python kernel is the one that really runs. A person or a pass has to compare them.
- Masks, infinity and NaN in the inputs.
- How close the limit is. It assumes that every rounding goes the wrong way at once. Long sums in 16 bits often get no useful limit for that reason.

## 7. The first agent that asked

In one round of agentic-attention, an agent asked about its compiler pass while it was working on it. It changed the pass twice because of the answers, and its final version was accepted. Both answers came from searching with simulated 16-bit numbers, and we still did part of the search by hand.

When the two examples ran on the real chip afterwards, neither went wrong there:
- **The first,** because the chip stops at its largest number instead of giving infinity. A question can now name that as a rule of its chip.
- **The second,** most likely because the question described a matrix multiply as separate steps. The search now tries sums of products both ways, and says if the answer depends on it.

So on the evidence we have, neither change was needed. We don't know what the agent would have done without the answers. It's one agent and one pass.

**The formula is right as math.** [The pass is public now](https://github.com/WarpRomo/agentic-attention/blob/844cf1c/passes/softmax_trips.py). It takes the softmax of half the scores, squares those weights, and divides the answer by their sum, so that fewer small weights become 0. After the round, other agents proved two things for up to 2,048 keys, also with infinity and NaN:
- [Squaring the weights of half the scores](claims/softmax_of_half_squared/Claim.lean), the formula in the pass, gives the same numbers as plain softmax attention.
- [Dividing at the end](claims/divide_at_the_end/Claim.lean), from an earlier version that wasn't accepted, does too.

**This proves the math, not what the NPU calculates.** The proofs have no rounding, and no number in them gets too large or too small for 16 bits. They take softmax as exact, while the pass uses Intel's own softmax, which rounds and turns small weights into 0. And they are about the formula in the question, not about the Python code of the pass. The pass also has a line that gives NaN for a row in which every key is hidden, because Intel's softmax gives zeros there. In the claim, exact softmax gives NaN by itself.

## 8. From a question to a claim, without a person

The claim used to be written by hand. Now [a program](tools/translate.py) translates the question's two Python functions into Lean, and the sentence about them is always the same: without rounding, both give the same numbers, or numbers within the allowed error.

No agent writes the claim, because then it could make its own task easier without anyone noticing. But a program can be wrong too. So Lean runs the translated functions on random inputs, and the results have to match Python's.

**An example:** [may attention leave out weights below 1/4096 of the largest](tests/questions/tiny_weights.py), if the result may be off by 1%? The search found nothing, in the version of that day and in today's. The agent proved that it's broken: 63 weights of 1/5000 are each too small to count, but together they hold more than 1% of the result. In simulated 16-bit numbers, the example gives 1000 instead of 1012.5.

**Whole numbers** are used for places in a table, sizes and loop counters. Nothing is rounded there, so the claim is about the numbers that a chip has: results that get too large wrap around at every step. Some steps have no answer, such as `x // 0`. Whatever calculates or compares with that has no answer either. If the old version has no answer, the new one may give anything. If only the new one has none, the claim is false. A question can also say that getting too large has no answer. That's close to C's rule for numbers with a sign, and compilers count on it: then `x * 2 // 2` is `x`, and with wrapping around it isn't. [Examples](tests/whole)

**What it leaves open:**
- Rounding, for numbers with a fraction. A proved answer says that the idea is right, not that 16 bits are enough for it.
- Small mistakes in the translation that no test input shows.
- Some Python. Then `ask` says which part it doesn't know.

## 9. A prediction that held on a real chip

**The pass:** `two_halves` of agentic-attention splits each 32-bit number into two 16-bit halves, so that a GPU's matrix units can multiply it. Much larger numbers get a round of their own, and keep about 14 bits or more there, where the others keep about 22.

**What we did:** the pass had passed all of that project's checks. We wrote its arithmetic down step by step in simulated 16-bit and 32-bit numbers, and looked for inputs where it's less exact than plain 32 bits. That was a [simulation written for this pass](evidence/two_halves.py), not the search tool, and not a proof.

**What came out,** for 64 numbers that are all 1 except one or two:

| The other numbers | Right answer | Plain 32 bits | We predicted | Measured on an RTX 5060 |
|---|---|---|---|---|
| 32,770 | 32,833 | 32,833 | 32,831 | 32,831 |
| 32,770 and -32,768 | 64 | 64 | 62 | 62 |
| The same, and only these two have a weight | 2 | 2 | 0 | 0 |

The script with the simulation is here, but the one that measured the GPU isn't.

**How much it matters:** little. agentic-attention worked out that in Qwen3.5-0.8B it changes a layer's answer by at most 0.004%. So it kept the pass and [lists the limit](https://github.com/WarpRomo/agentic-attention/blob/main/docs/PASSES.md#the-passes).

## What the agents' proofs assume

The two proofs about skipping hidden keys hold for any numbers that follow a [short list of rules](Model/Masked.lean), rounded or not, with infinity and NaN. For example: 0 times a finite number is a zero, and adding a zero changes nothing. Exact numbers follow them, and so do [rounded 32-bit numbers](claims/rounded_numbers/Claim.lean), if `exp` gets a few special values right. Both of these are proved. They don't cover a multiply and add in one step, or chips that turn tiny numbers into 0. Whether a chip follows them has to be tested on the chip. The proof about `one_kernel` for chips with 0 and -0 has [its own list](Model/SignedKernel.lean), which also says that exp(0) is exactly 1.

For the largest score the order matters. Chips may write it as `(a < b) ? b : a`, and every comparison with NaN is false. With the largest score so far as `a`, a hidden key changes nothing. As `b`, a hidden key can wipe out a NaN that was there before.

The proof about Flash Attention's guess is for exact numbers. Every guess has to be finite, and 2^x is exact, while the kernel uses a fast approximation.

Each claim's `claim.toml` in [claims/](claims) lists what it assumes and what it doesn't cover.

## What is not proved

- **Rounding,** in the proofs above. A faster algorithm can be exact on paper and still lose accuracy in 16 bits. Only the proofs about hidden keys and about loops allow rounding, and part 6 is about nothing else.
- **The passes.** For three passes, what they did is checked against proved rules, see part 5. The others are only tested. A pass also has to recognise the right programs. Where a mask hides its result, `skip_masked` also leaves out the product of query and key itself. No theorem here says that. Our script only checks that the mask is the program's own. The proof about `small_changes` is for one pattern: one fade, one reading and one write for each token. `small_changes` and `even_sizes` also have to handle infinity and NaN, which their proofs here don't cover.
- **The kernels.** They could contain a bug that the math doesn't have.
- **All masked.** If a mask hides every key, a chip works out 0 / 0 = NaN. In Lean, 0 / 0 is 0. The padding theorem says the sums themselves are equal, so there both programs meet 0 / 0 together.
- **That the definitions match the code.** Part 5 checks it for real passes, and tests compare 32-bit numbers, translated questions and rounding with Python. The other definitions were compared by reading only. A proof about the wrong program is worth nothing, so read them too.

## What works today

| Status | What |
|---|---|
| **Works** | The quick search, also in 16-bit numbers and with a chip's own rules |
| **Works** | [Small programs that measure a chip's rules](chips). Done for two GPUs, a CPU and an NPU |
| **Works** | [A proved limit on rounding errors](tools/rounding.py) for small kernels |
| **Works** | The loop: a fresh agent gets a claim, Lean's errors go back to it, and it has 10 tries |
| **Works** | Turning a question into a claim, if the translation knows the Python in it. Without rounding. For whole numbers of 8, 16 or 32 bits, wrapping around is part of the claim |
| **Works** | The checker. It refuses proofs with gaps, extra assumptions or a changed claim |
| **Done once** | An agent asks during its own work, and acts on the answer |
| **Works** | [Checking what a real pass did](bridge/check.py) against proved rules, for three passes |
| **Not covered** | What tinygrad does after a pass, and the finished code of a kernel |

## Where things are

| Folder | What's in it |
|---|---|
| [claims/](claims) | The questions, in plain words and in Lean, with the agents' answers |
| [Model/](Model) | What the words in a claim mean exactly. Agents get these |
| [ComputeProofs/](ComputeProofs) | Our other proofs. New agents don't get these or the answers |
| [loop/](loop), [tools/](tools) | The agent loop, the search and the checker |
| [chips/](chips) | How four chips round, and what they do with very large and tiny numbers |
| [bridge/](bridge) | Checks what a Python pass did against proved rules |
