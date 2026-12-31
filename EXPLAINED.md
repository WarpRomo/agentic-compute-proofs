# The proofs in plain words

Written for someone who knows linear algebra and is new to Lean. Each part says what is claimed, why it's true, and what has to be assumed. If a claim here sounds wrong to you, that matters more than any proof: tell us.

## Reading Lean in two minutes

- `theorem name (assumptions) : claim := by proof`. To judge a result, read the assumptions and the claim. Lean has checked the proof.
- `∀` is "for all", `∑ s ∈ range t` is the sum over s = 0, 1, ..., t - 1, and `∏` is a product.
- `M *ᵥ q` is a table times a vector. `r ⬝ᵥ q` is a dot product. `vecMulVec c r` is column times row, a table whose entry (i, j) is `c i * r j`.
- `CommRing R` means that R is any kind of number you can add, subtract and multiply by the usual rules. Real numbers fit. **16-bit numbers don't**, because after rounding (a + b) + c can differ from a + (b + c).
- `induction t` proves something for 0 tokens, then shows that if it holds for t tokens it holds for t + 1.

The definitions are in `Model/`, the proofs in `ComputeProofs/`.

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

**A detail worth knowing:** Lean says 0 / 0 = 0, and a chip says NaN. If all keys are masked, that would hide a difference. So the theorem also says that the two sums themselves are equal, before dividing.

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

## What the agents' proofs assume

The two proofs about skipping hidden keys hold for any numbers that follow a [short list of rules](Model/Masked.lean), rounded or not, with infinity and NaN. For example: 0 times a finite number is a zero, and adding a zero changes nothing. Whether a chip follows them has to be tested on the chip.

For the largest score the order matters. Chips may write it as `(a < b) ? b : a`, and every comparison with NaN is false. With the largest score so far as `a`, a hidden key changes nothing. As `b`, a hidden key can wipe out a NaN that was there before.

The proof about Flash Attention's guess is for exact numbers. Every guess has to be finite, and 2^x is exact, while the kernel uses a fast approximation.

Each claim's `claim.toml` in [claims/](claims) lists what it assumes and what it doesn't cover.

## What is not proved

- **Rounding,** in the proofs above. A faster algorithm can be exact on paper and still lose accuracy in 16 bits. Only the two proofs about hidden keys allow rounding.
- **The passes.** A pass also has to recognise the right programs. `small_changes` and `even_sizes` also have to handle infinity and NaN, which their proofs here don't cover.
- **The kernels.** They could contain a bug that the math doesn't have.
- **All masked.** If a mask hides every key, a chip works out 0 / 0 = NaN. In Lean, 0 / 0 is 0. The padding theorem says the sums themselves are equal, so there both programs meet 0 / 0 together.
- **That the definitions match the code.** They were compared by reading only. A proof about the wrong program is worth nothing, so read them too.
